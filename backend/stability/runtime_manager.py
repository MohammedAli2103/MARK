"""
Runtime Task Isolation, Memory/Resource Limits, Context Exhaustion Recovery,
and User-Facing Error Reporting for Mark (Parts 1, 5 & 6).
"""

from dataclasses import dataclass, field, asdict
from enum import Enum
import gc
import json
import logging
import os
import threading
import time
import traceback
from typing import Any, Callable, Dict, List, Optional, Tuple
import uuid

try:
    import psutil
except ImportError:
    psutil = None

from backend.persistence.database import mark_db

logger = logging.getLogger("Mark.Stability")


class TaskLifecycleState(str, Enum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    RECOVERING = "RECOVERING"


@dataclass
class TaskRecord:
    task_id: str
    task_type: str
    state: TaskLifecycleState = TaskLifecycleState.PENDING
    error_category: str = ""
    error_message: str = ""
    user_message: str = ""
    traceback_text: str = ""
    recovery_attempts: int = 0
    checkpoint_id: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["state"] = self.state.value
        return d


def build_user_facing_error(category: str, detail: str = "", checkpoint_id: str = "") -> str:
    """Part 6: Generates honest, informative user-facing error explanations from actual error info."""
    cp_note = f" (checkpoint {checkpoint_id})" if checkpoint_id else ""
    cat = (category or "").upper()
    if cat == "CONTEXT_EXHAUSTION":
        return f"I've reached the current context limit{cp_note}. I've saved the task state and compacted the conversation before continuing."
    if cat == "RESEARCH_FAILURE":
        return f"The research provider encountered an issue{cp_note}: {detail or 'temporarily unavailable'}. Existing research results and your session remain available."
    if cat == "PDF_FAILURE":
        return f"I couldn't generate the PDF because the document export failed ({detail or 'renderer error'}). Your original task and conversation are still available."
    if cat == "WORKER_CRASH":
        return f"One of my execution workers encountered an error{cp_note} ({detail or 'worker stopped'}). The main assistant is still running, and I've preserved the task state."
    if cat == "RESOURCE_EXHAUSTION":
        return f"Memory guard triggered ({detail or 'available system RAM is below the configured safety threshold'}). I've paused this heavy operation to protect system stability."
    if cat == "NETWORK_TIMEOUT":
        return f"A network operation timed out{cp_note}: {detail or 'upstream timed out'}. Mark remains online and ready."
    if cat == "LLM_FAILURE":
        return f"The model call failed{cp_note}: {detail or 'inference error'}. The main assistant is still running cleanly."
    if cat in ("VOICE_FAILURE", "TTS_FAILURE"):
        return f"The voice subsystem reported a recoverable error ({detail or 'audio device issue'}). Text chat and backend services remain online."
    return f"The task encountered a recoverable error{cp_note}: {detail or 'unexpected failure'}. Mark remains operational."


class MemoryPressureLevel(str, Enum):
    NORMAL = "normal"
    WARNING = "warning"
    CRITICAL = "critical"


class ResourceMonitor:
    """Monitors system memory, distinguishes warning vs critical pressure, and manages graceful recovery."""

    def __init__(
        self,
        max_concurrent_heavy: int = int(os.environ.get("MARK_MAX_CONCURRENT_TASKS", "4")),
        min_free_ram_mb: Optional[float] = None,
        max_ram_percent: Optional[float] = None,
        warn_free_ram_mb: Optional[float] = None,
        warn_ram_percent: Optional[float] = None,
    ):
        self.max_concurrent_heavy = max_concurrent_heavy
        crit_mb_env = os.environ.get("MARK_CRITICAL_FREE_RAM_MB") or os.environ.get("MARK_MIN_FREE_RAM_MB") or "350.0"
        crit_pct_env = os.environ.get("MARK_CRITICAL_RAM_PERCENT") or os.environ.get("MARK_MAX_RAM_PERCENT") or "98.0"
        warn_mb_env = os.environ.get("MARK_WARN_FREE_RAM_MB", "1024.0")
        warn_pct_env = os.environ.get("MARK_WARN_RAM_PERCENT", "90.0")

        self.critical_free_ram_mb = float(min_free_ram_mb if min_free_ram_mb is not None else crit_mb_env)
        self.critical_ram_percent = float(max_ram_percent if max_ram_percent is not None else crit_pct_env)
        self.warn_free_ram_mb = float(warn_free_ram_mb if warn_free_ram_mb is not None else warn_mb_env)
        self.warn_ram_percent = float(warn_ram_percent if warn_ram_percent is not None else warn_pct_env)

        # Preserve legacy attribute aliases for backwards compatibility
        self.min_free_ram_mb = self.critical_free_ram_mb
        self.max_ram_percent = self.critical_ram_percent

        self._semaphore = threading.BoundedSemaphore(max_concurrent_heavy)
        self._active_lock = threading.Lock()
        self._active_count = 0
        self._last_pressure_level = MemoryPressureLevel.NORMAL
        self._runtime_inspectors: List[Callable[[], Dict[str, Any]]] = []
        self._cleanup_hooks: List[Tuple[str, Callable[[bool], Dict[str, Any]]]] = []
        self._reclaim_lock = threading.Lock()

    def register_runtime_inspector(self, fn: Callable[[], Dict[str, Any]]) -> None:
        if callable(fn) and fn not in self._runtime_inspectors:
            self._runtime_inspectors.append(fn)

    def register_cleanup_hook(self, name: str, fn: Callable[[bool], Dict[str, Any]]) -> None:
        if callable(fn):
            self._cleanup_hooks.append((name, fn))

    def _read_memory_counters(self) -> Dict[str, float]:
        if psutil is None:
            return {
                "total_mb": 0.0,
                "available_mb": 0.0,
                "used_mb": 0.0,
                "percent": 0.0,
            }
        vm = psutil.virtual_memory()
        mib = 1024.0 * 1024.0
        total_mb = float(vm.total) / mib
        avail_mb = float(vm.available) / mib
        used_mb = float(vm.total - vm.available) / mib
        return {
            "total_mb": total_mb,
            "available_mb": avail_mb,
            "used_mb": used_mb,
            "percent": float(vm.percent),
        }

    def assess_memory(self, min_required_mb: Optional[float] = None) -> Dict[str, Any]:
        """Evaluates current RAM against consistent warning and critical thresholds."""
        if psutil is None:
            return {
                "level": MemoryPressureLevel.NORMAL.value,
                "can_run_heavy": True,
                "can_run_lightweight": True,
                "lightweight_mode": False,
                "reason": "OK (psutil unavailable)",
                "triggers": [],
                "total_mb": 0.0,
                "available_mb": 0.0,
                "used_mb": 0.0,
                "ram_percent": 0.0,
            }

        try:
            mem = self._read_memory_counters()
        except Exception as exc:
            return {
                "level": MemoryPressureLevel.NORMAL.value,
                "can_run_heavy": True,
                "can_run_lightweight": True,
                "lightweight_mode": False,
                "reason": f"OK (sampling error: {exc})",
                "triggers": [],
                "total_mb": 0.0,
                "available_mb": 0.0,
                "used_mb": 0.0,
                "ram_percent": 0.0,
            }

        avail_mb = mem["available_mb"]
        pct = mem["percent"]
        total_mb = mem["total_mb"]
        used_mb = mem["used_mb"]

        crit_mb = float(min_required_mb if min_required_mb is not None else self.critical_free_ram_mb)
        crit_pct = float(self.critical_ram_percent)
        warn_mb = max(self.warn_free_ram_mb, crit_mb)
        warn_pct = min(self.warn_ram_percent, crit_pct)

        crit_triggers: List[str] = []
        if avail_mb < crit_mb:
            crit_triggers.append(f"available RAM {avail_mb:.0f} MB < {crit_mb:.0f} MB critical floor")
        if min_required_mb is None and pct >= crit_pct:
            crit_triggers.append(f"RAM utilization {pct:.1f}% >= {crit_pct:.1f}% critical ceiling")

        if crit_triggers:
            self._last_pressure_level = MemoryPressureLevel.CRITICAL
            reason = (
                f"Critical memory pressure: {'; '.join(crit_triggers)} "
                f"({avail_mb:.0f} MB available / {total_mb:.0f} MB total, {pct:.1f}% used)"
            )
            return {
                "level": MemoryPressureLevel.CRITICAL.value,
                "can_run_heavy": False,
                "can_run_lightweight": avail_mb >= 120.0,
                "lightweight_mode": True,
                "reason": reason,
                "triggers": crit_triggers,
                "total_mb": round(total_mb, 1),
                "available_mb": round(avail_mb, 1),
                "used_mb": round(used_mb, 1),
                "ram_percent": round(pct, 1),
            }

        warn_triggers: List[str] = []
        if avail_mb < warn_mb:
            warn_triggers.append(f"available RAM {avail_mb:.0f} MB < {warn_mb:.0f} MB warning target")
        if pct >= warn_pct:
            warn_triggers.append(f"RAM utilization {pct:.1f}% >= {warn_pct:.1f}% warning threshold")

        if warn_triggers:
            self._last_pressure_level = MemoryPressureLevel.WARNING
            reason = (
                f"Memory warning (lightweight mode active): {'; '.join(warn_triggers)} "
                f"({avail_mb:.0f} MB available, critical floor {crit_mb:.0f} MB)"
            )
            return {
                "level": MemoryPressureLevel.WARNING.value,
                "can_run_heavy": True,
                "can_run_lightweight": True,
                "lightweight_mode": True,
                "reason": reason,
                "triggers": warn_triggers,
                "total_mb": round(total_mb, 1),
                "available_mb": round(avail_mb, 1),
                "used_mb": round(used_mb, 1),
                "ram_percent": round(pct, 1),
            }

        self._last_pressure_level = MemoryPressureLevel.NORMAL
        return {
            "level": MemoryPressureLevel.NORMAL.value,
            "can_run_heavy": True,
            "can_run_lightweight": True,
            "lightweight_mode": False,
            "reason": f"OK ({avail_mb:.0f} MB available, {pct:.1f}% used)",
            "triggers": [],
            "total_mb": round(total_mb, 1),
            "available_mb": round(avail_mb, 1),
            "used_mb": round(used_mb, 1),
            "ram_percent": round(pct, 1),
        }

    def is_lightweight_mode(self) -> bool:
        return self.assess_memory()["level"] != MemoryPressureLevel.NORMAL.value

    def snapshot(self) -> Dict[str, Any]:
        assessment = self.assess_memory()
        return {
            "active_heavy_tasks": self._active_count,
            "max_concurrent_heavy": self.max_concurrent_heavy,
            "pressure_level": assessment["level"],
            "lightweight_mode": assessment["lightweight_mode"],
            "status_message": assessment["reason"],
            "min_free_ram_mb": self.critical_free_ram_mb,
            "max_ram_percent": self.critical_ram_percent,
            "critical_free_ram_mb": self.critical_free_ram_mb,
            "critical_ram_percent": self.critical_ram_percent,
            "warning_free_ram_mb": self.warn_free_ram_mb,
            "warning_ram_percent": self.warn_ram_percent,
            "ram_percent": assessment["ram_percent"],
            "available_ram_mb": assessment["available_mb"],
            "used_ram_mb": assessment["used_mb"],
            "total_ram_mb": assessment["total_mb"],
        }

    def reclaim_memory(self, aggressive: bool = False, unload_ollama: bool = True) -> Dict[str, Any]:
        """Frees idle RAM/VRAM by collecting Python garbage, running cleanup hooks, and unloading idle Ollama models."""
        with self._reclaim_lock:
            before = self.assess_memory()
            actions: List[str] = []

            collected = gc.collect()
            if collected:
                actions.append(f"gc_collected={collected}")

            try:
                import sys
                torch_mod = sys.modules.get("torch")
                if torch_mod is not None and getattr(torch_mod, "cuda", None) and torch_mod.cuda.is_available():
                    torch_mod.cuda.empty_cache()
                    actions.append("torch_cuda_cache_cleared")
            except Exception:
                pass

            if unload_ollama:
                try:
                    from backend.model_router.lifecycle import model_lifecycle_manager
                    loaded = model_lifecycle_manager.get_loaded_models(timeout=2.0)
                    for entry in loaded:
                        name = str(entry.get("name") or entry.get("model") or "").strip()
                        if not name:
                            continue
                        if model_lifecycle_manager.active_lease_count(name) > 0:
                            actions.append(f"skipped_busy_model:{name}")
                            continue
                        ok_u, _, msg_u = model_lifecycle_manager.unload_model(name, timeout=12.0, lock_timeout=5.0)
                        actions.append(f"unloaded_ollama:{name}" if ok_u else f"unload_failed:{name}:{msg_u}")
                except Exception as exc:
                    actions.append(f"ollama_unload_notice:{exc}")

            for hook_name, hook_fn in list(self._cleanup_hooks):
                try:
                    hook_res = hook_fn(aggressive)
                    if hook_res:
                        actions.append(f"{hook_name}:{hook_res}")
                except Exception as exc:
                    actions.append(f"{hook_name}_error:{exc}")

            gc.collect()
            after = self.assess_memory()
            freed_mb = round(max(0.0, after["available_mb"] - before["available_mb"]), 1)
            return {
                "before": before,
                "after": after,
                "freed_ram_mb": freed_mb,
                "actions": actions,
                "recovered_to_normal": after["level"] == MemoryPressureLevel.NORMAL.value,
            }

    def check_capacity(self, min_required_mb: Optional[float] = None, auto_reclaim: bool = False) -> Tuple[bool, str]:
        """Returns (True, status) unless CRITICAL RAM pressure exists; optionally attempts safe auto-reclaim first."""
        assessment = self.assess_memory(min_required_mb=min_required_mb)
        if assessment["can_run_heavy"]:
            return True, assessment["reason"]
        if auto_reclaim:
            reclaim_res = self.reclaim_memory(aggressive=True, unload_ollama=True)
            assessment = reclaim_res["after"]
            if min_required_mb is not None:
                assessment = self.assess_memory(min_required_mb=min_required_mb)
            if assessment["can_run_heavy"]:
                return True, f"Recovered after freeing {reclaim_res['freed_ram_mb']:.0f} MB RAM ({assessment['reason']})"
        return False, assessment["reason"]

    def get_detailed_diagnostics(self, include_processes: bool = True) -> Dict[str, Any]:
        """Returns full system RAM, GPU VRAM, Ollama process memory, Mark backend memory, and model status."""
        assessment = self.assess_memory()
        mib = 1024.0 * 1024.0
        gib = 1024.0 * 1024.0 * 1024.0

        total_mb = assessment["total_mb"]
        avail_mb = assessment["available_mb"]
        used_mb = assessment["used_mb"]

        # GPU + Ollama lifecycle metrics
        gpu_info: Dict[str, Any] = {
            "name": "Unknown GPU",
            "vram_total_mb": None,
            "vram_used_mb": None,
            "vram_free_mb": None,
            "vram_percent": None,
        }
        ollama_status: Dict[str, Any] = {
            "running": False,
            "process_ram_mb": 0.0,
            "process_count": 0,
            "loaded_models": [],
            "active_model": os.environ.get("MODEL", "qwen3.5:4b"),
            "model_loading_status": "unknown",
            "keep_alive_policy": os.environ.get("MARK_OLLAMA_KEEP_ALIVE", "3m"),
        }

        try:
            from backend.model_router.lifecycle import model_lifecycle_manager
            lc = model_lifecycle_manager.get_status()
            vram = lc.get("vram") or {}
            v_tot = vram.get("total_mb") if vram.get("total_mb") is not None else vram.get("vram_total_mb")
            v_used = vram.get("used_mb") if vram.get("used_mb") is not None else vram.get("vram_used_mb")
            v_free = vram.get("free_mb") if vram.get("free_mb") is not None else vram.get("vram_free_mb")
            gpu_info = {
                "name": vram.get("gpu_name") or "Unknown GPU",
                "vram_total_mb": v_tot,
                "vram_used_mb": v_used,
                "vram_free_mb": v_free,
                "vram_percent": round((v_used / v_tot) * 100.0, 1) if (v_tot and v_used is not None) else None,
            }
            loaded = vram.get("loaded_models") or lc.get("loaded_models") or []
            leases = lc.get("active_leases") or {}
            last_t = lc.get("recent_transitions") or []
            if any(v > 0 for v in leases.values()):
                load_state = "in_use"
            elif loaded:
                load_state = "loaded"
            elif last_t and str(last_t[-1].get("action", "")).startswith("load"):
                load_state = str(last_t[-1].get("action"))
            else:
                load_state = "unloaded"
            ollama_status["loaded_models"] = loaded
            ollama_status["active_model"] = (
                (loaded[0].get("name") if loaded else None)
                or lc.get("tracked_active_model")
                or lc.get("active_model")
                or ollama_status["active_model"]
            )
            ollama_status["model_loading_status"] = load_state
            ollama_status["running"] = len(loaded) > 0 or bool(lc.get("installed_models"))
        except Exception as exc:
            logger.debug("Lifecycle diagnostics fallback: %s", exc)

        # Process RSS inspection (Mark backend & Ollama processes)
        mark_rss_mb = 0.0
        ollama_rss_mb = 0.0
        ollama_procs = 0
        if psutil is not None:
            try:
                proc = psutil.Process(os.getpid())
                mark_rss_mb = round(proc.memory_info().rss / mib, 1)
            except Exception:
                pass
            if include_processes:
                try:
                    for p in psutil.process_iter(["name", "memory_info"]):
                        pname = (p.info.get("name") or "").lower()
                        if "ollama" in pname:
                            ollama_procs += 1
                            mi = p.info.get("memory_info")
                            if mi is not None:
                                ollama_rss_mb += float(mi.rss) / mib
                except Exception:
                    pass

        if ollama_procs > 0:
            ollama_status["running"] = True
        ollama_status["process_ram_mb"] = round(ollama_rss_mb, 1)
        ollama_status["process_count"] = ollama_procs

        components: Dict[str, Any] = {}
        for fn in list(self._runtime_inspectors):
            try:
                res = fn()
                if isinstance(res, dict):
                    components.update(res)
            except Exception:
                pass

        return {
            "pressure_level": assessment["level"],
            "lightweight_mode": assessment["lightweight_mode"],
            "can_run_heavy": assessment["can_run_heavy"],
            "can_run_lightweight": assessment["can_run_lightweight"],
            "status_message": assessment["reason"],
            "triggers": assessment["triggers"],
            "ram": {
                "total_mb": round(total_mb, 1),
                "total_gb": round((total_mb * mib) / gib, 2),
                "available_mb": round(avail_mb, 1),
                "available_gb": round((avail_mb * mib) / gib, 2),
                "used_mb": round(used_mb, 1),
                "used_gb": round((used_mb * mib) / gib, 2),
                "percent": assessment["ram_percent"],
            },
            "thresholds": {
                "warning_free_ram_mb": self.warn_free_ram_mb,
                "warning_ram_percent": self.warn_ram_percent,
                "critical_free_ram_mb": self.critical_free_ram_mb,
                "critical_ram_percent": self.critical_ram_percent,
            },
            "gpu": gpu_info,
            "ollama": ollama_status,
            "mark_backend": {
                "pid": os.getpid(),
                "process_ram_mb": mark_rss_mb,
                "active_heavy_tasks": self._active_count,
                "max_concurrent_heavy": self.max_concurrent_heavy,
                "components": components,
            },
        }

    def try_acquire_slot(self, timeout: float = 0.25) -> bool:
        acquired = self._semaphore.acquire(timeout=timeout)
        if acquired:
            with self._active_lock:
                self._active_count += 1
        return acquired

    def release_slot(self) -> None:
        with self._active_lock:
            self._active_count = max(0, self._active_count - 1)
        try:
            self._semaphore.release()
        except ValueError:
            pass


class ContextExhaustionHandler:
    """Detects LLM context window exhaustion, checkpoints state, and compacts conversation safely."""

    CONTEXT_ERROR_RE = (
        "context length",
        "context_length_exceeded",
        "maximum context",
        "too many tokens",
        "prompt is too long",
        "exceeds the available context",
        "token count exceeds",
        "kv cache",
    )

    def is_context_error(self, error_text: str) -> bool:
        low = (error_text or "").lower()
        return any(sig in low for sig in self.CONTEXT_ERROR_RE)

    def compact_and_checkpoint(
        self,
        conversation_manager: Any,
        conversation_id: str,
        task_id: str,
        user_message: str,
        keep_recent_turns: int = 4,
    ) -> str:
        cp_id = f"cp_ctx_{uuid.uuid4().hex[:8]}"
        turns = conversation_manager.get_raw_history() if conversation_manager else []
        state = {
            "task_id": task_id,
            "reason": "context_exhaustion",
            "user_message": user_message[:500],
            "original_turn_count": len(turns),
            "saved_turns_tail": turns[-6:],
        }
        try:
            with mark_db.connection() as conn:
                conn.execute(
                    """
                    INSERT INTO task_checkpoints (checkpoint_id, plan_id, conversation_id, state_json, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (cp_id, f"ctx_{task_id}", conversation_id, json.dumps(state), time.time()),
                )
        except Exception as exc:
            logger.warning("Context checkpoint write notice: %s", exc)

        # Compact conversation history cleanly
        try:
            if conversation_manager is not None and len(turns) > keep_recent_turns:
                with conversation_manager._lock:
                    older = conversation_manager._turns[:-keep_recent_turns]
                    summary_part = conversation_manager._generate_rolling_summary(older)
                    if summary_part:
                        conversation_manager._rolling_summary = (
                            (conversation_manager._rolling_summary + "\n" + summary_part).strip()
                        )[-2000:]
                    conversation_manager._summarized_turn_count += len(older)
                    conversation_manager._turns = conversation_manager._turns[-keep_recent_turns:]
        except Exception as exc:
            logger.warning("Context compaction warning: %s", exc)

        return cp_id


class RuntimeTaskTracker:
    """
    Tracks active, recovering, completed, cancelled, and failed tasks across subsystems,
    persisting structured failures into SQLite without ever terminating the server.
    """

    def __init__(self):
        self._lock = threading.RLock()
        self._tasks: Dict[str, TaskRecord] = {}

    def start_task(self, task_type: str, task_id: Optional[str] = None, metadata: Optional[Dict[str, Any]] = None) -> TaskRecord:
        tid = task_id or f"task_{uuid.uuid4().hex[:10]}"
        now = time.time()
        rec = TaskRecord(
            task_id=tid,
            task_type=task_type,
            state=TaskLifecycleState.RUNNING,
            metadata=metadata or {},
            created_at=now,
            updated_at=now,
        )
        with self._lock:
            self._tasks[tid] = rec
            if len(self._tasks) > 200:
                oldest = sorted(self._tasks.values(), key=lambda r: r.updated_at)[:50]
                for o in oldest:
                    self._tasks.pop(o.task_id, None)
        self._persist(rec)
        return rec

    def complete_task(self, task_id: str, metadata: Optional[Dict[str, Any]] = None) -> Optional[TaskRecord]:
        with self._lock:
            rec = self._tasks.get(task_id)
            if not rec:
                return None
            rec.state = TaskLifecycleState.COMPLETED
            rec.updated_at = time.time()
            if metadata:
                rec.metadata.update(metadata)
        self._persist(rec)
        return rec

    def cancel_task(self, task_id: str, reason: str = "cancelled") -> Optional[TaskRecord]:
        with self._lock:
            rec = self._tasks.get(task_id)
            if not rec:
                return None
            rec.state = TaskLifecycleState.CANCELLED
            rec.error_message = reason
            rec.updated_at = time.time()
        self._persist(rec)
        return rec

    def mark_recovering(self, task_id: str, reason: str, checkpoint_id: str = "") -> Optional[TaskRecord]:
        with self._lock:
            rec = self._tasks.get(task_id)
            if not rec:
                return None
            rec.state = TaskLifecycleState.RECOVERING
            rec.recovery_attempts += 1
            rec.error_message = reason
            if checkpoint_id:
                rec.checkpoint_id = checkpoint_id
            rec.updated_at = time.time()
        self._persist(rec)
        return rec

    def fail_task(
        self,
        task_id: str,
        category: str,
        error: Any,
        checkpoint_id: str = "",
        tb_text: Optional[str] = None,
    ) -> Optional[TaskRecord]:
        err_msg = str(error)
        tb = tb_text if tb_text is not None else traceback.format_exc()
        if tb.strip() == "NoneType: None":
            tb = ""
        user_msg = build_user_facing_error(category, err_msg, checkpoint_id=checkpoint_id)
        with self._lock:
            rec = self._tasks.get(task_id)
            if not rec:
                rec = TaskRecord(task_id=task_id, task_type="unknown")
                self._tasks[task_id] = rec
            rec.state = TaskLifecycleState.FAILED
            rec.error_category = category
            rec.error_message = err_msg[:1000]
            rec.user_message = user_msg
            rec.traceback_text = tb[:4000]
            if checkpoint_id:
                rec.checkpoint_id = checkpoint_id
            rec.updated_at = time.time()
        self._persist(rec)
        return rec

    def _persist(self, rec: TaskRecord) -> None:
        try:
            with mark_db.connection() as conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO runtime_tasks
                    (task_id, task_type, state, error_category, error_message, user_message,
                     traceback_text, recovery_attempts, checkpoint_id, metadata_json, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        rec.task_id,
                        rec.task_type,
                        rec.state.value,
                        rec.error_category,
                        rec.error_message,
                        rec.user_message,
                        rec.traceback_text,
                        rec.recovery_attempts,
                        rec.checkpoint_id,
                        json.dumps(rec.metadata),
                        rec.created_at,
                        rec.updated_at,
                    ),
                )
        except Exception as exc:
            logger.warning("Failed to persist runtime task %s: %s", rec.task_id, exc)

    def get_task(self, task_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            rec = self._tasks.get(task_id)
            if rec:
                return rec.to_dict()
        try:
            with mark_db.connection() as conn:
                row = conn.execute("SELECT * FROM runtime_tasks WHERE task_id = ?", (task_id,)).fetchone()
                return dict(row) if row else None
        except Exception:
            return None

    def get_snapshot(self, limit: int = 20) -> Dict[str, Any]:
        with self._lock:
            recent = sorted(self._tasks.values(), key=lambda r: r.updated_at, reverse=True)[:limit]
            recent_dicts = [r.to_dict() for r in recent]
        counts: Dict[str, int] = {s.value: 0 for s in TaskLifecycleState}
        for r in recent_dicts:
            counts[r["state"]] = counts.get(r["state"], 0) + 1
        return {
            "counts": counts,
            "recent_tasks": recent_dicts,
            "resources": resource_monitor.snapshot(),
        }


resource_monitor = ResourceMonitor()
context_exhaustion_handler = ContextExhaustionHandler()
runtime_task_tracker = RuntimeTaskTracker()
