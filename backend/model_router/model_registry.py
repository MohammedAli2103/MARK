"""
Model Registry for Mark.
Maintains model profiles, capabilities, VRAM requirements, and task-specific generation options.
Enforces qwen3.5:4b as the exclusive, high-throughput model as requested by the user.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class ModelFamily(str, Enum):
    QWEN35 = "qwen35"
    QWEN25 = "qwen25"
    OTHER = "other"


@dataclass
class ModelProfile:
    """Hardware profile and configuration parameters for a local model."""
    name: str
    display_name: str
    family: ModelFamily
    parameter_size: str
    quantization: str
    estimated_vram_mb: int
    context_capacity: int
    supported_tasks: List[str]
    is_default: bool = False
    is_active: bool = True
    keep_alive: str = "10m"
    default_options: Dict[str, Any] = field(default_factory=dict)


class ModelRegistry:
    """Thread-safe catalog of supported models."""

    def __init__(self):
        # Exclusively configured for qwen3.5:4b per explicit user constraint
        self._models: Dict[str, ModelProfile] = {
            "qwen3.5:4b": ModelProfile(
                name="qwen3.5:4b",
                display_name="Qwen 3.5 4B (High-Throughput)",
                family=ModelFamily.QWEN35,
                parameter_size="4.2B",
                quantization="Q4_K_M",
                estimated_vram_mb=3140,
                context_capacity=32768,
                supported_tasks=[
                    "general_chat",
                    "code_generation",
                    "code_repair",
                    "complex_reasoning",
                    "research_synthesis",
                    "weather",
                    "pdf_generation",
                    "voice_conversation",
                ],
                is_default=True,
                is_active=True,
                keep_alive="10m",
                default_options={
                    "temperature": 0.3,
                    "num_ctx": 8192,
                    "top_p": 0.8,
                    "repeat_penalty": 1.1,
                },
            )
        }

    def get_profile(self, model_name: str = "qwen3.5:4b") -> ModelProfile:
        """Returns model profile, defaulting to qwen3.5:4b."""
        return self._models.get(model_name) or self._models["qwen3.5:4b"]

    def get_default_model(self) -> str:
        """Returns the primary active model."""
        return "qwen3.5:4b"

    def list_models(self) -> List[ModelProfile]:
        return list(self._models.values())

    def get_options_for_task(self, task_type: str, performance_mode: str = "BALANCED") -> Dict[str, Any]:
        """
        Provides tuned Ollama generation options for specific tasks and performance modes.
        Enforces new target context profiles:
          - FAST: 8K context (8192), 512 max output
          - BALANCED: 16K context (16384), 2048 max output
          - QUALITY: 24K context (24576), 4096 max output
          - EXPERIMENTAL: 32K context (32768), 6144-8192 max output
        """
        mode_upper = (performance_mode or "BALANCED").upper().strip()

        # Set baseline context and output budget according to performance profile
        if mode_upper == "FAST":
            default_ctx = 8192
            default_predict = 512
        elif mode_upper == "QUALITY":
            default_ctx = 24576
            default_predict = 4096
        elif mode_upper == "EXPERIMENTAL":
            default_ctx = 32768
            default_predict = 6144
        else:  # BALANCED (default)
            default_ctx = 16384
            default_predict = 2048

        base = {
            "temperature": 0.3,
            "top_p": 0.8,
            "repeat_penalty": 1.1,
            "num_ctx": default_ctx,
            "num_predict": default_predict,
        }

        # Task-specific refinements
        if task_type in ("code_generation", "code_repair", "debugging"):
            base["temperature"] = 0.1
            base["top_p"] = 0.9
            if mode_upper in ("QUALITY", "EXPERIMENTAL"):
                base["num_predict"] = 4096
            else:
                base["num_predict"] = min(default_predict, 2048)
            base["num_ctx"] = max(default_ctx, 16384)

        elif task_type == "complex_reasoning":
            base["temperature"] = 0.2
            base["top_p"] = 0.85
            if mode_upper in ("QUALITY", "EXPERIMENTAL"):
                base["num_predict"] = 4096
            else:
                base["num_predict"] = min(default_predict, 2048)
            base["num_ctx"] = max(default_ctx, 16384)

        elif task_type == "research_synthesis":
            base["temperature"] = 0.2
            base["top_p"] = 0.85
            base["num_ctx"] = max(default_ctx, 16384)
            if mode_upper in ("QUALITY", "EXPERIMENTAL"):
                base["num_predict"] = 4096
            else:
                base["num_predict"] = min(default_predict, 2048)

        elif task_type == "pdf_generation":
            base["temperature"] = 0.1
            base["num_ctx"] = max(default_ctx, 16384)
            if mode_upper == "EXPERIMENTAL":
                base["num_predict"] = 8192
            else:
                base["num_predict"] = 4096

        elif task_type == "technical_documentation":
            base["temperature"] = 0.1
            base["num_ctx"] = max(default_ctx, 24576 if mode_upper != "FAST" else 8192)
            if mode_upper == "EXPERIMENTAL":
                base["num_predict"] = 8192
            elif mode_upper in ("QUALITY", "BALANCED"):
                base["num_predict"] = 4096
            else:
                base["num_predict"] = 1024

        elif task_type == "large_project_implementation":
            base["temperature"] = 0.1
            if mode_upper == "EXPERIMENTAL":
                base["num_ctx"] = 32768
                base["num_predict"] = 8192
            elif mode_upper == "QUALITY":
                base["num_ctx"] = 24576
                base["num_predict"] = 6144
            else:
                base["num_ctx"] = 16384
                base["num_predict"] = 4096

        elif task_type == "voice_conversation":
            base["temperature"] = 0.6
            base["num_predict"] = 256  # Snappy responses for speech
            base["num_ctx"] = min(default_ctx, 8192)

        elif task_type in ("weather", "simple_chat", "general_chat"):
            base["temperature"] = 0.3
            base["num_predict"] = min(default_predict, 512)
            base["num_ctx"] = min(default_ctx, 8192) if mode_upper == "FAST" else default_ctx

        # Hard invariant: num_predict must never exceed 45% of total context window
        max_allowed_predict = int(base["num_ctx"] * 0.45)
        if base["num_predict"] > max_allowed_predict:
            base["num_predict"] = max_allowed_predict

        return base


model_registry = ModelRegistry()
