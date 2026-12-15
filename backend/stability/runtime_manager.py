"""
Runtime Task Isolation, Memory/Resource Limits, Context Exhaustion Recovery,
and User-Facing Error Reporting for Mark (Parts 1, 5 & 6).
"""

from dataclasses import dataclass, field, asdict
from enum import Enum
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
        return f"I'm running low on available memory ({detail or 'resource guard triggered'}). I've paused this resource-intensive operation to protect the rest of the application."
    if cat == "NETWORK_TIMEOUT":
        return f"A network operation timed out{cp_note}: {detail or 'upstream timed out'}. Mark remains online and ready."
    if cat == "LLM_FAILURE":
        return f"The model call failed{cp_note}: {detail or 'inference error'}. The main assistant is still running cleanly."
    if cat in ("VOICE_FAILURE", "TTS_FAILURE"):
        return f"The voice subsystem reported a recoverable error ({detail or 'audio device issue'}). Text chat and backend services remain online."
    return f"The task encountered a recoverable error{cp_note}: {detail or 'unexpected failure'}. Mark remains operational."


class ResourceMonitor:
    """Monitors system memory and bounds concurrent heavy task execution."""

    def __init__(
        self,
        max_concurrent_heavy: int = int(os.environ.get("MARK_MAX_CONCURRENT_TASKS", "4")),
        min_free_ram_mb: float = float(os.environ.get("MARK_MIN_FREE_RAM_MB", "450.0")),
        max_ram_percent: float = float(os.environ.get("MARK_MAX_RAM_PERCENT", "95.0")),
    ):
        self.max_concurrent_heavy = max_concurrent_heavy
        self.min_free_ram_mb = min_free_ram_mb
        self.max_ram_percent = max_ram_percent
        self._semaphore = threading.BoundedSemaphore(max_concurrent_heavy)
        self._active_lock = threading.Lock()
        self._active_count = 0

    def snapshot(self) -> Dict[str, Any]:
        info: Dict[str, Any] = {
            "active_heavy_tasks": self._active_count,
            "max_concurrent_heavy": self.max_concurrent_heavy,
            "min_free_ram_mb": self.min_free_ram_mb,
            "max_ram_percent": self.max_ram_percent,
        }
        if psutil is not None:
            try:
                vm = psutil.virtual_memory()
                info["ram_percent"] = round(float(vm.percent), 1)
                info["available_ram_mb"] = round(vm.available / (1024 * 1024), 1)
                info["total_ram_mb"] = round(vm.total / (1024 * 1024), 1)
            except Exception:
                pass
        return info

    def check_capacity(self, min_required_mb: Optional[float] = None) -> Tuple[bool, str]:
        if psutil is None:
            return True, "OK"
        try:
            vm = psutil.virtual_memory()
            avail_mb = vm.available / (1024 * 1024)
            req = float(min_required_mb if min_required_mb is not None else self.min_free_ram_mb)
            if avail_mb < req or vm.percent >= self.max_ram_percent:
                return (
                    False,
                    f"Available RAM {avail_mb:.0f} MB (< {req:.0f} MB threshold, {vm.percent:.1f}% used)",
                )
        except Exception:
            pass
        return True, "OK"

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
