"""
Central Intelligent Adaptive Model Router for Mark.
Routes all requests to qwen3.5:4b with task classification and parameter optimization.
"""

import logging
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
        Inspects free VRAM to verify whether 32K EXPERIMENTAL context can be safely allocated.
        If free VRAM is below 750 MB, returns False to trigger automatic fallback to 24K QUALITY.
        """
        try:
            from backend.performance.monitor import performance_monitor
            snap = performance_monitor.sample_system()
            if snap.gpu_vram_free_mb is not None and snap.gpu_vram_free_mb < 750:
                logger.warning(
                    f"[ModelRouter] Low VRAM headroom ({snap.gpu_vram_free_mb} MB free). "
                    "Auto-fallback from EXPERIMENTAL (32K) to QUALITY (24K)."
                )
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
        Pins the model to qwen3.5:4b while tailoring options, temperature,
        and system guidance based on the classified task.
        Safely falls back from EXPERIMENTAL (32K) to QUALITY (24K) if VRAM is constrained.
        """
        mode = (explicit_mode or self.current_mode).upper()
        if mode == "EXPERIMENTAL" and not self._check_experimental_vram_safety():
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

        logger.debug(
            f"[ModelRouter] Routed task '{task_type.value}' to {decision.model} "
            f"(mode={mode}, temp={decision.options.get('temperature')})"
        )
        return decision

    def prewarm(self):
        """Pre-warms qwen3.5:4b in VRAM with 10-minute keep_alive."""
        threading.Thread(
            target=lambda: model_health.keep_warm(self._default_model, "10m"),
            daemon=True
        ).start()


# Global model router instance
model_router = ModelRouter()
