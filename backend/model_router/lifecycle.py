"""
Central Model Lifecycle Manager for Mark (Phase 2).
Enforces strict sequential GPU residency on constrained VRAM (e.g. 6 GB RTX 3050):
- Planner & Reviewer: qwen3.5:4b
- Coding Executor:  qwen2.5-coder:7b

Guarantees:
1. Global transition lock with bounded acquisition timeout and try/finally release.
2. Active-request lease tracking: never unloads a model while an active call is using it.
3. Explicit unload (`keep_alive: 0` + `ollama stop` fallback) verified via `/api/ps`
   before loading any competing model.
4. Real GPU/VRAM observation via `nvidia-smi` (never fabricates zero VRAM).
5. Deadlock protection, cancellation support, and stale-state recovery.
"""

from contextlib import contextmanager
from dataclasses import dataclass, field
import json
import logging
import os
import shutil
import subprocess
import threading
import time
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple
from urllib.error import URLError
from urllib.request import Request, urlopen

logger = logging.getLogger("Mark.ModelLifecycle")

PLANNER_MODEL_DEFAULT = os.environ.get("PLANNER_MODEL", "qwen3.5:4b").strip() or "qwen3.5:4b"
CODER_MODEL_DEFAULT = os.environ.get("CODER_MODEL", "qwen2.5-coder:7b").strip() or "qwen2.5-coder:7b"


class ModelLifecycleError(RuntimeError):
    """Raised when model availability, lock acquisition, loading, or unloading fails."""

    def __init__(self, message: str, category: str = "MODEL_LIFECYCLE_ERROR", retryable: bool = True):
        super().__init__(message)
        self.category = category
        self.retryable = retryable


@dataclass
class VRAMObservation:
    available: bool
    gpu_name: str = ""
    total_mb: Optional[int] = None
    used_mb: Optional[int] = None
    free_mb: Optional[int] = None
    gpu_util_pct: Optional[int] = None
    loaded_models: List[Dict[str, Any]] = field(default_factory=list)
    observed_at: float = field(default_factory=time.time)
    note: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "available": self.available,
            "gpu_name": self.gpu_name,
            "total_mb": self.total_mb,
            "used_mb": self.used_mb,
            "free_mb": self.free_mb,
            "gpu_util_pct": self.gpu_util_pct,
            "loaded_models": self.loaded_models,
            "observed_at": self.observed_at,
            "note": self.note,
        }


@dataclass
class ModelLease:
    model_name: str
    purpose: str
    load_duration_sec: float = 0.0
    unload_prior_sec: float = 0.0
    unload_after_sec: float = 0.0
    vram_before: Optional[Dict[str, Any]] = None
    vram_after_load: Optional[Dict[str, Any]] = None
    vram_after_unload: Optional[Dict[str, Any]] = None
    was_already_loaded: bool = False
    unloaded_models: List[str] = field(default_factory=list)
    error: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_name": self.model_name,
            "purpose": self.purpose,
            "load_duration_sec": round(self.load_duration_sec, 4),
            "unload_prior_sec": round(self.unload_prior_sec, 4),
            "unload_after_sec": round(self.unload_after_sec, 4),
            "was_already_loaded": self.was_already_loaded,
            "unloaded_models": list(self.unloaded_models),
            "vram_before": self.vram_before,
            "vram_after_load": self.vram_after_load,
            "vram_after_unload": self.vram_after_unload,
            "error": self.error,
        }


class ModelLifecycleManager:
    """Centralized, thread-safe sequential GPU lifecycle controller for Ollama models."""

    def __init__(self, ollama_base_url: Optional[str] = None):
        raw = ollama_base_url or os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434/api/chat")
        self.base_url = raw.split("/api/")[0].rstrip("/")
        self.planner_model = PLANNER_MODEL_DEFAULT
        self.coder_model = CODER_MODEL_DEFAULT

        self._lock = threading.RLock()
        self._state_lock = threading.Lock()
        self._active_leases: Dict[str, int] = {}
        self._thread_local = threading.local()
        self._active_model: Optional[str] = None
        self._transition_history: List[Dict[str, Any]] = []
        self._event_listeners: List[Callable[[Dict[str, Any]], None]] = []

    def add_event_listener(self, fn: Callable[[Dict[str, Any]], None]) -> None:
        with self._state_lock:
            if fn not in self._event_listeners:
                self._event_listeners.append(fn)

    def remove_event_listener(self, fn: Callable[[Dict[str, Any]], None]) -> None:
        with self._state_lock:
            if fn in self._event_listeners:
                self._event_listeners.remove(fn)

    def _emit_lifecycle_event(self, event_name: str, stage: str, model_name: str, status: str, message: str, **extra: Any) -> None:
        with self._state_lock:
            listeners = list(self._event_listeners)
        if not listeners:
            return
        evt = {
            "event": event_name,
            "stage": stage,
            "model": model_name,
            "status": status,
            "message": message,
            "timestamp": time.time(),
            **extra,
        }
        for fn in listeners:
            try:
                fn(evt)
            except Exception:
                pass

    @staticmethod
    def _norm(name: str) -> str:
        return (name or "").strip().lower()

    def _same_model(self, a: str, b: str) -> bool:
        na, nb = self._norm(a), self._norm(b)
        if not na or not nb:
            return False
        if na == nb:
            return True
        if ":" not in na and nb == f"{na}:latest":
            return True
        if ":" not in nb and na == f"{nb}:latest":
            return True
        return False

    def list_installed_models(self, timeout: float = 3.0) -> Tuple[bool, List[str], str]:
        """Checks Ollama health and returns (reachable, installed_model_names, error)."""
        try:
            req = Request(f"{self.base_url}/api/tags", headers={"User-Agent": "Mark-Lifecycle/2.0"})
            with urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                names = [str(m.get("name", "")) for m in data.get("models", []) if m.get("name")]
                return True, names, ""
        except Exception as exc:
            return False, [], f"Ollama unreachable at {self.base_url}: {exc}"

    def is_model_installed(self, model_name: str) -> Tuple[bool, str]:
        reachable, names, err = self.list_installed_models()
        if not reachable:
            return False, err
        if any(self._same_model(model_name, n) for n in names):
            return True, ""
        return False, f"Required Ollama model '{model_name}' is not installed (installed: {names})."

    def get_loaded_models(self, timeout: float = 3.0) -> List[Dict[str, Any]]:
        """Queries Ollama `/api/ps` for models currently residing in VRAM/RAM."""
        try:
            req = Request(f"{self.base_url}/api/ps", headers={"User-Agent": "Mark-Lifecycle/2.0"})
            with urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                out = []
                for m in data.get("models", []):
                    out.append({
                        "name": m.get("name", ""),
                        "model": m.get("model", m.get("name", "")),
                        "size_mb": round(int(m.get("size", 0)) / (1024 * 1024), 1),
                        "size_vram_mb": round(int(m.get("size_vram", 0)) / (1024 * 1024), 1),
                        "context_length": m.get("context_length"),
                        "expires_at": m.get("expires_at", ""),
                    })
                return out
        except Exception as exc:
            logger.debug(f"[Lifecycle] /api/ps query failed: {exc}")
            return []

    def observe_vram(self) -> VRAMObservation:
        """Captures real GPU memory stats from nvidia-smi plus Ollama /api/ps."""
        loaded = self.get_loaded_models()
        nvsmi = shutil.which("nvidia-smi")
        if not nvsmi:
            return VRAMObservation(
                available=False,
                loaded_models=loaded,
                note="nvidia-smi not found; reporting Ollama /api/ps only.",
            )
        try:
            proc = subprocess.run(
                [
                    nvsmi,
                    "--query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=3.0,
            )
            if proc.returncode != 0 or not proc.stdout.strip():
                return VRAMObservation(
                    available=False,
                    loaded_models=loaded,
                    note=f"nvidia-smi returned exit {proc.returncode}",
                )
            line = proc.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in line.split(",")]
            return VRAMObservation(
                available=True,
                gpu_name=parts[0] if len(parts) > 0 else "",
                total_mb=int(float(parts[1])) if len(parts) > 1 and parts[1].replace(".", "").isdigit() else None,
                used_mb=int(float(parts[2])) if len(parts) > 2 and parts[2].replace(".", "").isdigit() else None,
                free_mb=int(float(parts[3])) if len(parts) > 3 and parts[3].replace(".", "").isdigit() else None,
                gpu_util_pct=int(float(parts[4])) if len(parts) > 4 and parts[4].replace(".", "").isdigit() else None,
                loaded_models=loaded,
            )
        except Exception as exc:
            return VRAMObservation(available=False, loaded_models=loaded, note=str(exc))

    def active_lease_count(self, model_name: Optional[str] = None) -> int:
        with self._state_lock:
            if model_name is None:
                return sum(self._active_leases.values())
            return sum(v for k, v in self._active_leases.items() if self._same_model(k, model_name))

    def get_status(self) -> Dict[str, Any]:
        with self._state_lock:
            leases = dict(self._active_leases)
            active = self._active_model
            history = list(self._transition_history[-20:])
        vram = self.observe_vram()
        return {
            "planner_model": self.planner_model,
            "coder_model": self.coder_model,
            "tracked_active_model": active,
            "active_leases": leases,
            "vram": vram.to_dict(),
            "recent_transitions": history,
        }

    def _record_transition(self, action: str, model_name: str, ok: bool, duration_sec: float, detail: str = "") -> None:
        with self._state_lock:
            self._transition_history.append({
                "timestamp": time.time(),
                "action": action,
                "model": model_name,
                "ok": ok,
                "duration_sec": round(duration_sec, 4),
                "detail": detail,
            })
            if len(self._transition_history) > 60:
                self._transition_history = self._transition_history[-40:]

    def _acquire_lock_with_timeout(
        self,
        timeout: float,
        cancel_event: Optional[threading.Event] = None,
    ) -> bool:
        deadline = time.monotonic() + max(0.1, timeout)
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise ModelLifecycleError("Operation cancelled while waiting for model lifecycle lock.", "CANCELLED", retryable=False)
            if self._lock.acquire(blocking=False):
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.05)

    def _send_unload_request(self, model_name: str, timeout: float = 10.0) -> Tuple[bool, str]:
        """Requests immediate Ollama model eviction via keep_alive=0."""
        last_err = ""
        for endpoint, payload in (
            ("/api/generate", {"model": model_name, "keep_alive": 0, "prompt": "", "stream": False}),
            ("/api/chat", {"model": model_name, "keep_alive": 0, "messages": [], "stream": False}),
        ):
            try:
                req = Request(
                    f"{self.base_url}{endpoint}",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urlopen(req, timeout=timeout) as resp:
                    resp.read()
                return True, ""
            except Exception as exc:
                last_err = str(exc)
        return False, last_err

    def _wait_until_unloaded(self, model_name: str, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            loaded = self.get_loaded_models(timeout=2.5)
            if not any(self._same_model(model_name, m.get("name", "")) for m in loaded):
                return True
            time.sleep(0.15)
        loaded = self.get_loaded_models(timeout=2.5)
        return not any(self._same_model(model_name, m.get("name", "")) for m in loaded)

    def unload_model(
        self,
        model_name: str,
        timeout: float = 18.0,
        lock_timeout: float = 30.0,
    ) -> Tuple[bool, float, str]:
        """
        Safely unloads `model_name` and verifies via `/api/ps` that it is gone.
        Refuses to unload while an active request holds a lease on `model_name`.
        Returns (success, duration_sec, message).
        """
        t0 = time.perf_counter()
        if not self._acquire_lock_with_timeout(lock_timeout):
            raise ModelLifecycleError(
                f"Timed out after {lock_timeout}s acquiring model lifecycle lock to unload '{model_name}'.",
                "LOCK_TIMEOUT",
            )
        try:
            if self.active_lease_count(model_name) > 0:
                raise ModelLifecycleError(
                    f"Cannot unload '{model_name}': active request is still using it.",
                    "MODEL_IN_USE",
                )

            loaded = self.get_loaded_models()
            if not any(self._same_model(model_name, m.get("name", "")) for m in loaded):
                with self._state_lock:
                    if self._same_model(self._active_model or "", model_name):
                        self._active_model = None
                dur = time.perf_counter() - t0
                self._record_transition("unload_noop", model_name, True, dur, "Already unloaded")
                return True, dur, "Already unloaded"

            ok_req, req_err = self._send_unload_request(model_name, timeout=min(10.0, timeout))
            self._emit_lifecycle_event("model.unloading", "model_unloading", model_name, "running", f"Unloading {model_name} from GPU…")
            if self._wait_until_unloaded(model_name, timeout=min(8.0, timeout)):
                with self._state_lock:
                    if self._same_model(self._active_model or "", model_name):
                        self._active_model = None
                dur = time.perf_counter() - t0
                self._record_transition("unload", model_name, True, dur, "Unloaded via API keep_alive=0")
                return True, dur, "Unloaded via API"

            # Fallback to `ollama stop <model>` CLI if API keep_alive=0 did not evict in time
            ollama_exe = shutil.which("ollama")
            cli_err = ""
            if ollama_exe:
                try:
                    proc = subprocess.run(
                        [ollama_exe, "stop", model_name],
                        capture_output=True,
                        text=True,
                        timeout=min(10.0, timeout),
                    )
                    if proc.returncode != 0:
                        cli_err = (proc.stderr or proc.stdout or "").strip()
                except Exception as exc:
                    cli_err = str(exc)

            if self._wait_until_unloaded(model_name, timeout=max(2.0, timeout / 2.0)):
                with self._state_lock:
                    if self._same_model(self._active_model or "", model_name):
                        self._active_model = None
                dur = time.perf_counter() - t0
                self._record_transition("unload_cli", model_name, True, dur, "Unloaded via ollama stop")
                return True, dur, "Unloaded via ollama stop"

            dur = time.perf_counter() - t0
            msg = f"Failed to verify unload of '{model_name}' via /api/ps (api_err={req_err!r}, cli_err={cli_err!r})"
            self._record_transition("unload_failed", model_name, False, dur, msg)
            return False, dur, msg
        finally:
            self._lock.release()

    def unload_other_models(
        self,
        keep_model: Optional[str] = None,
        timeout: float = 20.0,
    ) -> Tuple[List[str], float]:
        """Unloads all models currently in `/api/ps` except `keep_model`. Fails if any cannot unload."""
        t0 = time.perf_counter()
        unloaded: List[str] = []
        loaded = self.get_loaded_models()
        for entry in loaded:
            name = entry.get("name") or entry.get("model") or ""
            if not name:
                continue
            if keep_model and self._same_model(name, keep_model):
                continue
            if self.active_lease_count(name) > 0:
                raise ModelLifecycleError(
                    f"Cannot load '{keep_model}': competing model '{name}' has an active request.",
                    "CONCURRENT_MODEL_CONFLICT",
                )
            ok, _, msg = self.unload_model(name, timeout=timeout)
            if not ok:
                raise ModelLifecycleError(
                    f"Refusing to load '{keep_model}' because competing model '{name}' failed to unload: {msg}",
                    "UNLOAD_FAILED",
                )
            unloaded.append(name)
        return unloaded, time.perf_counter() - t0

    def load_model(
        self,
        model_name: str,
        num_ctx: int = 8192,
        keep_alive: str = "5m",
        timeout: float = 45.0,
        lock_timeout: float = 120.0,
        cancel_event: Optional[threading.Event] = None,
    ) -> Tuple[bool, float, bool, List[str], float]:
        """
        Ensures `model_name` is installed, all competing models are unloaded and verified gone,
        and `model_name` is warmed/loaded in Ollama.
        Returns (was_already_loaded, load_duration_sec, verified_in_ps, unloaded_others, unload_others_sec).
        """
        if not self._acquire_lock_with_timeout(lock_timeout, cancel_event=cancel_event):
            raise ModelLifecycleError(
                f"Timed out after {lock_timeout}s waiting for model lifecycle lock to load '{model_name}'.",
                "LOCK_TIMEOUT",
            )
        try:
            installed_ok, inst_err = self.is_model_installed(model_name)
            if not installed_ok:
                raise ModelLifecycleError(inst_err, "MODEL_UNAVAILABLE", retryable=False)

            unloaded_others, unload_others_sec = self.unload_other_models(keep_model=model_name, timeout=min(20.0, timeout))

            t0 = time.perf_counter()
            loaded_now = self.get_loaded_models()
            if any(self._same_model(model_name, m.get("name", "")) for m in loaded_now):
                with self._state_lock:
                    self._active_model = model_name
                dur = time.perf_counter() - t0
                self._record_transition("load_reuse", model_name, True, dur, f"Already warm; unloaded={unloaded_others}")
                return True, dur, True, unloaded_others, unload_others_sec

            if cancel_event is not None and cancel_event.is_set():
                raise ModelLifecycleError("Operation cancelled before model load.", "CANCELLED", retryable=False)

            self._emit_lifecycle_event("model.loading", "model_loading", model_name, "running", f"Loading {model_name} onto GPU…")
            # Preload model into VRAM with exact keep_alive and context allocation
            payload = {
                "model": model_name,
                "prompt": "",
                "stream": False,
                "keep_alive": keep_alive,
                "options": {"num_ctx": int(num_ctx)},
            }
            try:
                req = Request(
                    f"{self.base_url}/api/generate",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urlopen(req, timeout=timeout) as resp:
                    resp.read()
            except Exception as exc:
                dur = time.perf_counter() - t0
                self._record_transition("load_failed", model_name, False, dur, str(exc))
                raise ModelLifecycleError(
                    f"Failed to load model '{model_name}': {exc}",
                    "MODEL_LOAD_FAILED",
                ) from exc

            loaded_after = self.get_loaded_models()
            in_ps = any(self._same_model(model_name, m.get("name", "")) for m in loaded_after)
            competing = [
                m.get("name", "") for m in loaded_after
                if m.get("name") and not self._same_model(model_name, m.get("name", ""))
            ]
            if competing:
                raise ModelLifecycleError(
                    f"Safety invariant violation: competing models remained in /api/ps after loading '{model_name}': {competing}",
                    "SIMULTANEOUS_MODEL_VIOLATION",
                )
            with self._state_lock:
                self._active_model = model_name
            dur = time.perf_counter() - t0
            self._record_transition("load", model_name, in_ps, dur, f"unloaded={unloaded_others}")
            return False, dur, in_ps, unloaded_others, unload_others_sec
        finally:
            self._lock.release()

    def recover_stale_state(self) -> Dict[str, Any]:
        """Reconciles tracked state with live Ollama `/api/ps` and clears zero-lease stale state."""
        with self._state_lock:
            stale_leases = {k: v for k, v in self._active_leases.items() if v <= 0}
            for k in stale_leases:
                self._active_leases.pop(k, None)
            loaded = self.get_loaded_models()
            if not loaded and not self._active_leases:
                self._active_model = None
            elif len(loaded) == 1:
                self._active_model = loaded[0].get("name")
        return self.get_status()

    def thread_holds_model(self, model_name: str) -> bool:
        stack: List[str] = getattr(self._thread_local, "held_models", [])
        return any(self._same_model(m, model_name) for m in stack)

    @contextmanager
    def use_model(
        self,
        model_name: str,
        purpose: str = "inference",
        num_ctx: int = 8192,
        keep_alive: str = "5m",
        unload_after: bool = True,
        lock_timeout: float = 120.0,
        load_timeout: float = 45.0,
        unload_timeout: float = 18.0,
        cancel_event: Optional[threading.Event] = None,
    ) -> Iterator[ModelLease]:
        """
        Sequential exclusive GPU lease for `model_name`.
        - Acquires global lifecycle lock (with timeout + cancellation check).
        - Unloads any competing model and verifies `/api/ps` clearance.
        - Loads `model_name` and tracks active lease count.
        - On exit (`finally`): decrements active lease, optionally unloads `model_name`
          (when `unload_after=True` and no nested lease holds it), and releases lock.
        """
        t_start = time.perf_counter()
        if not self._acquire_lock_with_timeout(lock_timeout, cancel_event=cancel_event):
            raise ModelLifecycleError(
                f"Timed out after {lock_timeout}s waiting for GPU lifecycle lock ({purpose}: {model_name}).",
                "LOCK_TIMEOUT",
            )

        lease = ModelLease(model_name=model_name, purpose=purpose)
        lease_added = False
        held_stack: List[str] = getattr(self._thread_local, "held_models", [])
        is_nested_same = any(self._same_model(m, model_name) for m in held_stack)

        try:
            lease.vram_before = self.observe_vram().to_dict()

            if not is_nested_same:
                already, load_dur, in_ps, unloaded, unload_prior_dur = self.load_model(
                    model_name=model_name,
                    num_ctx=num_ctx,
                    keep_alive=keep_alive,
                    timeout=load_timeout,
                    lock_timeout=lock_timeout,
                    cancel_event=cancel_event,
                )
                lease.was_already_loaded = already
                lease.unloaded_models = unloaded
                lease.load_duration_sec = load_dur if not already else 0.0
                lease.unload_prior_sec = unload_prior_dur
                lease.vram_after_load = self.observe_vram().to_dict()
                if not in_ps:
                    raise ModelLifecycleError(
                        f"Model '{model_name}' failed to register in Ollama /api/ps after load.",
                        "MODEL_LOAD_FAILED",
                    )

            with self._state_lock:
                self._active_leases[model_name] = self._active_leases.get(model_name, 0) + 1
                lease_added = True

            held_stack.append(model_name)
            self._thread_local.held_models = held_stack
            yield lease
        except Exception as exc:
            lease.error = str(exc)
            raise
        finally:
            try:
                if held_stack and self._same_model(held_stack[-1], model_name):
                    held_stack.pop()
                if lease_added:
                    with self._state_lock:
                        cur = self._active_leases.get(model_name, 0) - 1
                        if cur <= 0:
                            self._active_leases.pop(model_name, None)
                        else:
                            self._active_leases[model_name] = cur

                if unload_after and not is_nested_same and self.active_lease_count(model_name) == 0:
                    try:
                        ok_u, u_dur, u_msg = self.unload_model(model_name, timeout=unload_timeout, lock_timeout=15.0)
                        lease.unload_after_sec = u_dur
                        if not ok_u:
                            logger.warning(f"[Lifecycle] Post-use unload warning for {model_name}: {u_msg}")
                        lease.vram_after_unload = self.observe_vram().to_dict()
                    except Exception as u_exc:
                        logger.warning(f"[Lifecycle] Error unloading {model_name} in cleanup: {u_exc}")
            finally:
                try:
                    self._lock.release()
                except RuntimeError:
                    pass
                logger.debug(
                    f"[Lifecycle] Released lease for {model_name} ({purpose}) in {time.perf_counter() - t_start:.2f}s"
                )


model_lifecycle_manager = ModelLifecycleManager()
