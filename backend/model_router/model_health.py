"""
Model Health and Ollama Connection Manager for Mark.
Monitors Ollama availability, active VRAM residency, and keep-alive state.
"""

import json
import logging
import time
from typing import Any, Dict, List, Optional
import urllib.error
import urllib.request

logger = logging.getLogger("Mark.ModelHealth")


class ModelHealthManager:
    """Monitors Ollama connectivity and model availability."""

    def __init__(self, ollama_url: str = "http://127.0.0.1:11434"):
        self.ollama_url = ollama_url.rstrip("/")
        self._last_health_check: float = 0.0
        self._is_healthy: bool = False
        self._available_models: List[str] = []

    def check_health(self, force: bool = False) -> bool:
        """Checks if Ollama is reachable and returns status."""
        now = time.time()
        if not force and now - self._last_health_check < 15.0:
            return self._is_healthy

        self._last_health_check = now
        tags_url = f"{self.ollama_url}/api/tags"
        try:
            req = urllib.request.Request(tags_url, headers={"User-Agent": "Mark/2.0"})
            with urllib.request.urlopen(req, timeout=3.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                models = [m.get("name") for m in data.get("models", [])]
                self._available_models = models
                self._is_healthy = True
                return True
        except Exception as e:
            logger.warning(f"Ollama health check failed on {tags_url}: {e}")
            self._is_healthy = False
            return False

    def is_model_available(self, model_name: str = "qwen3.5:4b") -> bool:
        """Verifies if the specified model is installed in Ollama."""
        if not self._available_models:
            self.check_health(force=True)
        # Match exact or tag prefix (e.g. qwen3.5:4b or qwen3.5:latest)
        base = model_name.split(":")[0]
        return any(m == model_name or m.startswith(f"{base}:") for m in self._available_models)

    def get_loaded_models(self) -> List[Dict[str, Any]]:
        """Queries /api/ps for currently loaded in-VRAM models."""
        ps_url = f"{self.ollama_url}/api/ps"
        try:
            req = urllib.request.Request(ps_url, headers={"User-Agent": "Mark/2.0"})
            with urllib.request.urlopen(req, timeout=2.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return data.get("models", [])
        except Exception:
            return []

    def keep_warm(self, model_name: str = "qwen3.5:4b", keep_alive: str = "10m"):
        """Ensures the target model is loaded and warm in VRAM."""
        generate_url = f"{self.ollama_url}/api/generate"
        payload = {"model": model_name, "keep_alive": keep_alive}
        try:
            req = urllib.request.Request(
                generate_url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST"
            )
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                resp.read()
        except Exception as e:
            logger.debug(f"Failed to pre-warm {model_name}: {e}")


model_health = ModelHealthManager()
