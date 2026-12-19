"""
Central Intelligent Adaptive Model Router for Mark.
Routes all requests to qwen3.5:4b with task classification and parameter optimization.
"""

import logging
import os
import threading
from typing import Any, Dict, Optional

from backend.model_router.fallback import fallback_handler
from backend.model_router.model_health import model_health
from backend.model_router.model_registry import model_registry
from backend.model_router.routing_policy import ModelRouteDecision, routing_policy
from backend.model_router.task_classifier import TaskClassifier, TaskType, task_classifier

logger = logging.getLogger("Mark.ModelRouter")


class ModelRouter:
    """Orchestrates hardware-aware model routing and inference tuning."""

    _instance = None
    _lock = threading.Lock()

    def __new__(cls, *args, **kwargs):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super(ModelRouter, cls).__new__(cls)
                cls._instance._initialized = False
            return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._current_mode = "BALANCED"  # FAST, BALANCED, QUALITY, EXPERIMENTAL
        self._default_model = "qwen3.5:4b"
        self._mode_lock = threading.Lock()
        self._initialized = True

    @property
    def current_mode(self) -> str:
        with self._mode_lock:
            return self._current_mode

    def set_performance_mode(self, mode: str):
        """Sets active performance mode ('FAST', 'BALANCED', 'QUALITY', or 'EXPERIMENTAL')."""
        mode_upper = mode.upper().strip()
        if mode_upper in ("FAST", "BALANCED", "QUALITY", "EXPERIMENTAL"):
            with self._mode_lock:
                self._current_mode = mode_upper
            logger.info(f"[ModelRouter] Performance mode set to {self._current_mode}")

    def get_active_model(self) -> str:
        """Returns the primary active model identifier."""
        return self._default_model

    def _check_experimental_vram_safety(self) -> bool:
        """
        Inspects free VRAM and system RAM to verify whether large 24K/32K contexts can be safely allocated.
        If free VRAM < 1800 MB or RAM is under pressure, returns False to avoid spilling KV cache to system RAM.
        """
        try:
            from backend.performance.monitor import performance_monitor
            snap = performance_monitor.sample_system()
            if snap.vram_free_mb is not None and snap.vram_free_mb < 1800:
                logger.warning(
                    f"[ModelRouter] Low VRAM headroom ({snap.vram_free_mb} MB free). "
                    "Auto-downgrading large context to prevent RAM spillover."
                )
                return False
        except Exception:
            pass
        try:
            from backend.stability.runtime_manager import resource_monitor
            if resource_monitor.is_lightweight_mode():
                return False
        except Exception:
            pass
        return True

    def route(
        self,
        prompt: str = "",
        is_voice: bool = False,
        is_pdf: bool = False,
        has_code_error: bool = False,
        explicit_mode: Optional[str] = None,
        stream: bool = True,
    ) -> ModelRouteDecision:
        """
        Determines the optimal routing and inference configuration.
        Applies lightweight context and bounded keep_alive when system RAM or VRAM is constrained.
        """
        mode = (explicit_mode or self.current_mode).upper()
        lightweight = False
        try:
            from backend.stability.runtime_manager import resource_monitor
            lightweight = resource_monitor.is_lightweight_mode()
        except Exception:
            pass

        if lightweight and explicit_mode is None:
            mode = "FAST"
        elif mode == "EXPERIMENTAL" and not self._check_experimental_vram_safety():
            mode = "QUALITY"

        task_type = task_classifier.classify(
            prompt,
            is_voice=is_voice,
            is_pdf=is_pdf,
            has_code_error=has_code_error,
        )

        decision = routing_policy.decide(
            task_type=task_type,
            performance_mode=mode,
            stream=stream,
        )

        # Bound keep_alive so idle Ollama instances release RAM/VRAM promptly
        default_keep = os.environ.get("MARK_OLLAMA_KEEP_ALIVE", "3m")
        if lightweight and explicit_mode is None:
            decision.keep_alive = "90s"
            decision.options["num_ctx"] = min(int(decision.options.get("num_ctx", 4096)), 4096)
            decision.options["num_predict"] = min(
                int(decision.options.get("num_predict", 512)),
                int(decision.options["num_ctx"] * 0.45),
            )
            decision.think = False
        else:
            decision.keep_alive = default_keep

        logger.debug(
            f"[ModelRouter] Routed task '{task_type.value}' to {decision.model} "
            f"(mode={mode}, lightweight={lightweight}, num_ctx={decision.options.get('num_ctx')}, keep_alive={decision.keep_alive})"
        )
        return decision

    def prewarm(self):
        """Pre-warms active model with bounded keep_alive (skipped under memory pressure)."""
        try:
            from backend.stability.runtime_manager import resource_monitor
            if resource_monitor.is_lightweight_mode():
                return
        except Exception:
            pass
        keep = os.environ.get("MARK_OLLAMA_KEEP_ALIVE", "3m")
        threading.Thread(
            target=lambda: model_health.keep_warm(self._default_model, keep),
            daemon=True
        ).start()


# Global model router instance
model_router = ModelRouter()
