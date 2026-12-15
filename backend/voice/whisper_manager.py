"""
Whisper STT Automatic Idle-Unloading & Concurrency-Safe Lifecycle Manager.
- Lazy-loads Faster-Whisper on demand.
- Tracks active transcriptions so unload never races with in-flight inference.
- Resets a configurable idle timer (default 120s) after every transcription.
- Automatically defers unloading during active voice conversation sessions.
- Integrates cleanly with Mark's ResourceMonitor memory reclamation and diagnostics.
"""

from contextlib import contextmanager
import gc
import logging
import os
import sys
import threading
import time
from typing import Any, Callable, Dict, Iterator, Optional

logger = logging.getLogger("Mark.WhisperLifecycle")


class WhisperLifecycleManager:
    """Thread-safe lifecycle manager for Faster-Whisper STT with configurable idle unloading."""

    def __init__(
        self,
        model_name: str = os.environ.get("MARK_WHISPER_MODEL", "small"),
        device: str = "cpu",
        compute_type: str = "int8",
        idle_timeout_sec: Optional[float] = None,
        loader_fn: Optional[Callable[[str, str, str], Any]] = None,
    ):
        self.model_name = model_name
        self.device = device
        self.compute_type = compute_type
        env_timeout = float(os.environ.get("MARK_WHISPER_IDLE_TIMEOUT", "120.0"))
        self.idle_timeout_sec: float = float(idle_timeout_sec if idle_timeout_sec is not None else env_timeout)
        self._loader_fn = loader_fn

        self._lock = threading.RLock()
        self._model: Any = None
        self._status: str = "unloaded"  # unloaded | loading | loaded | transcribing | unloading
        self._active_transcriptions: int = 0
        self._last_loaded_at: Optional[float] = None
        self._last_used_at: Optional[float] = None
        self._last_unloaded_at: Optional[float] = None
        self._last_unload_reason: str = ""
        self._last_load_duration_sec: Optional[float] = None
        self._load_count: int = 0
        self._unload_count: int = 0
        self._idle_timer: Optional[threading.Timer] = None
        self._session_active_fn: Optional[Callable[[], bool]] = None
        self._sync_callback: Optional[Callable[[Any], None]] = None

    def configure(
        self,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
        compute_type: Optional[str] = None,
        idle_timeout_sec: Optional[float] = None,
        loader_fn: Optional[Callable[[str, str, str], Any]] = None,
        session_active_fn: Optional[Callable[[], bool]] = None,
        sync_callback: Optional[Callable[[Any], None]] = None,
    ) -> None:
        with self._lock:
            if model_name is not None:
                self.model_name = model_name
            if device is not None:
                self.device = device
            if compute_type is not None:
                self.compute_type = compute_type
            if idle_timeout_sec is not None:
                self.idle_timeout_sec = max(0.0, float(idle_timeout_sec))
            if loader_fn is not None:
                self._loader_fn = loader_fn
            if session_active_fn is not None:
                self._session_active_fn = session_active_fn
            if sync_callback is not None:
                self._sync_callback = sync_callback

    def set_idle_timeout(self, seconds: float) -> float:
        with self._lock:
            self.idle_timeout_sec = max(0.0, float(seconds))
            if self._model is not None and self._active_transcriptions == 0:
                self._schedule_idle_timer_locked()
            return self.idle_timeout_sec

    def _cancel_timer_locked(self) -> None:
        if self._idle_timer is not None:
            try:
                self._idle_timer.cancel()
            except Exception:
                pass
            self._idle_timer = None

    def _schedule_idle_timer_locked(self) -> None:
        self._cancel_timer_locked()
        if self.idle_timeout_sec <= 0 or self._model is None:
            return
        t = threading.Timer(self.idle_timeout_sec, self._on_idle_timer)
        t.daemon = True
        t.name = "WhisperIdleUnloadTimer"
        self._idle_timer = t
        t.start()

    def _on_idle_timer(self) -> None:
        with self._lock:
            if self._model is None:
                return
            if self._active_transcriptions > 0:
                # Never unload during active transcription; wait another interval
                self._schedule_idle_timer_locked()
                return
            if callable(self._session_active_fn):
                try:
                    if self._session_active_fn():
                        # Keep warm during continuous active voice conversation
                        self._schedule_idle_timer_locked()
                        return
                except Exception:
                    pass
            if self._last_used_at is not None and self.idle_timeout_sec > 0:
                elapsed = time.time() - self._last_used_at
                if elapsed + 0.05 < self.idle_timeout_sec:
                    remaining = max(0.05, self.idle_timeout_sec - elapsed)
                    t = threading.Timer(remaining, self._on_idle_timer)
                    t.daemon = True
                    t.name = "WhisperIdleUnloadTimer"
                    self._idle_timer = t
                    t.start()
                    return
        self.unload(reason="idle_timeout")

    def _default_load(self, name: str, device: str, compute_type: str) -> Any:
        from faster_whisper import WhisperModel
        try:
            return WhisperModel(name, device=device, compute_type=compute_type)
        except Exception as exc:
            if device != "cpu":
                logger.warning("Whisper %s load failed (%s); falling back to CPU int8", device, exc)
                self.device = "cpu"
                self.compute_type = "int8"
                return WhisperModel(name, device="cpu", compute_type="int8")
            raise

    def _ensure_loaded_locked(self) -> Any:
        if self._model is not None:
            return self._model
        self._status = "loading"
        t0 = time.perf_counter()
        loader = self._loader_fn or self._default_load
        try:
            model = loader(self.model_name, self.device, self.compute_type)
        except Exception:
            self._status = "unloaded"
            raise
        self._model = model
        now = time.time()
        self._last_loaded_at = now
        self._last_used_at = now
        self._last_load_duration_sec = round(time.perf_counter() - t0, 3)
        self._load_count += 1
        self._status = "loaded"
        if callable(self._sync_callback):
            try:
                self._sync_callback(self._model)
            except Exception:
                pass
        return self._model

    def get_model(self) -> Any:
        """Returns the loaded Whisper model (loading lazily if needed) and resets the idle timer."""
        with self._lock:
            model = self._ensure_loaded_locked()
            self._last_used_at = time.time()
            if self._active_transcriptions == 0:
                self._schedule_idle_timer_locked()
            return model

    @contextmanager
    def use_model(self) -> Iterator[Any]:
        """
        Acquires Whisper cleanly for an active transcription or LID pass:
        - Lazy-loads if unloaded.
        - Increments `_active_transcriptions` so concurrent unload cannot run.
        - Resets idle timeout immediately upon completion.
        """
        with self._lock:
            model = self._ensure_loaded_locked()
            self._active_transcriptions += 1
            self._status = "transcribing"
            self._last_used_at = time.time()
            self._cancel_timer_locked()
        try:
            yield model
        finally:
            with self._lock:
                self._active_transcriptions = max(0, self._active_transcriptions - 1)
                self._last_used_at = time.time()
                if self._model is not None and self._active_transcriptions == 0:
                    self._status = "loaded"
                    self._schedule_idle_timer_locked()
                elif self._model is None:
                    self._status = "unloaded"

    def unload(self, reason: str = "manual") -> Dict[str, Any]:
        """Safely unloads Whisper unless an active transcription holds it."""
        with self._lock:
            if self._active_transcriptions > 0:
                return {
                    "unloaded": False,
                    "skipped_reason": "active_transcription",
                    "active_transcriptions": self._active_transcriptions,
                    "status": self._status,
                }
            if self._model is None:
                self._cancel_timer_locked()
                self._status = "unloaded"
                return {
                    "unloaded": False,
                    "already_unloaded": True,
                    "status": self._status,
                }
            self._cancel_timer_locked()
            self._status = "unloading"
            self._model = None
            self._last_unloaded_at = time.time()
            self._last_unload_reason = reason
            self._unload_count += 1
            if callable(self._sync_callback):
                try:
                    self._sync_callback(None)
                except Exception:
                    pass

        gc.collect()
        try:
            torch_mod = sys.modules.get("torch")
            if torch_mod is not None and getattr(torch_mod, "cuda", None) and torch_mod.cuda.is_available():
                torch_mod.cuda.empty_cache()
        except Exception:
            pass

        with self._lock:
            if self._model is None:
                self._status = "unloaded"
        logger.info("[WhisperLifecycle] Model unloaded cleanly (reason=%s).", reason)
        return {
            "unloaded": True,
            "reason": reason,
            "status": "unloaded",
            "unload_count": self._unload_count,
        }

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            now = time.time()
            idle_elapsed = round(max(0.0, now - self._last_used_at), 1) if (self._model is not None and self._last_used_at is not None) else None
            idle_remaining = (
                round(max(0.0, self.idle_timeout_sec - idle_elapsed), 1)
                if (idle_elapsed is not None and self.idle_timeout_sec > 0 and self._active_transcriptions == 0)
                else None
            )
            return {
                "status": self._status,
                "loaded": self._model is not None,
                "model_name": self.model_name,
                "device": self.device,
                "compute_type": self.compute_type,
                "active_transcriptions": self._active_transcriptions,
                "idle_timeout_sec": self.idle_timeout_sec,
                "idle_elapsed_sec": idle_elapsed,
                "idle_remaining_sec": idle_remaining,
                "last_loaded_at": self._last_loaded_at,
                "last_used_at": self._last_used_at,
                "last_unloaded_at": self._last_unloaded_at,
                "last_unload_reason": self._last_unload_reason,
                "last_load_duration_sec": self._last_load_duration_sec,
                "load_count": self._load_count,
                "unload_count": self._unload_count,
            }

    def shutdown(self) -> None:
        with self._lock:
            self._cancel_timer_locked()
        self.unload(reason="shutdown")


whisper_lifecycle_manager = WhisperLifecycleManager()
