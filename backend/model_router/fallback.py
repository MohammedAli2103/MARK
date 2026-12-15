"""
Resilient fallback handler for Mark model router.
Provides graceful degradation and automatic retries if Ollama experiences network hiccups.
"""

import logging
import time
from typing import Any, Callable, Dict, Optional

logger = logging.getLogger("Mark.ModelFallback")


class ModelFallbackHandler:
    """Manages inference retry cascades and degradation paths."""

    def __init__(self, max_retries: int = 2, base_delay: float = 0.5):
        self.max_retries = max_retries
        self.base_delay = base_delay

    def execute_with_fallback(
        self,
        call_fn: Callable[..., Any],
        model: str = "qwen3.5:4b",
        *args,
        **kwargs,
    ) -> Any:
        """Executes LLM call with exponential backoff on transient connection failures."""
        last_exc = None
        for attempt in range(self.max_retries + 1):
            try:
                return call_fn(*args, **kwargs)
            except Exception as exc:
                last_exc = exc
                err_str = str(exc).lower()
                # Check if transient connection error
                if any(k in err_str for k in ["connection refused", "timeout", "timed out", "reset by peer"]):
                    logger.warning(f"Ollama call attempt {attempt+1} failed: {exc}. Retrying...")
                    time.sleep(self.base_delay * (2 ** attempt))
                else:
                    raise exc

        raise RuntimeError(f"All inference attempts to Ollama for {model} failed: {last_exc}")


fallback_handler = ModelFallbackHandler()
