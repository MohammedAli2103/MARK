"""
Routing Policy and Generation Parameter Decision Engine for Mark.
Maps all tasks to qwen3.5:4b with task-tailored options and prompt prefixes.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from backend.model_router.model_registry import model_registry
from backend.model_router.task_classifier import TaskType


from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Optional

from backend.model_router.model_registry import model_registry
from backend.model_router.task_classifier import TaskType


class ContextPriority(str, Enum):
    LOW = "low"            # 4K - 8K
    MEDIUM = "medium"      # 8K - 16K
    HIGH = "high"          # 16K - 24K
    VERY_HIGH = "very_high"# 24K - 32K


class OutputPriority(str, Enum):
    SHORT = "short"        # 256 - 512
    MEDIUM = "medium"      # 1024 - 2048
    HIGH = "high"          # 2048 - 4096
    VERY_HIGH = "very_high"# 6144 - 8192


@dataclass
class ModelRouteDecision:
    """Detailed routing decision for an inference request."""
    model: str = "qwen3.5:4b"
    task_type: TaskType = TaskType.GENERAL_CHAT
    options: Dict[str, Any] = field(default_factory=dict)
    keep_alive: str = "10m"
    performance_mode: str = "BALANCED"
    system_prompt_prefix: str = ""
    stream_recommended: bool = True
    context_priority: ContextPriority = ContextPriority.MEDIUM
    output_priority: OutputPriority = OutputPriority.MEDIUM
    think: bool = False


class RoutingPolicy:
    """Calculates optimal model parameters and prompt conditioning."""

    @staticmethod
    def get_system_prefix_for_task(task_type: TaskType) -> str:
        """Generates task-specific prompt guidance for qwen3.5:4b."""
        if task_type in (TaskType.CODE_GENERATION, TaskType.CODE_REPAIR, TaskType.DEBUGGING):
            return (
                "You are Mark, an expert software engineer. Generate complete, syntactically valid, "
                "production-ready code inside standard fenced code blocks. Include self-contained tests "
                "or assertions wherever possible. Avoid unnecessary conversational fluff."
            )
        elif task_type == TaskType.COMPLEX_REASONING:
            return (
                "You are Mark, a rigorous technical analyst. Break down complex problems methodically, "
                "explaining architecture, tradeoffs, equations, and engineering principles clearly and accurately."
            )
        elif task_type == TaskType.RESEARCH_SYNTHESIS:
            return (
                "You are Mark, a research assistant. Ground all statements strictly in the provided sources. "
                "Include genuine citations and verified clickable links. Never invent facts or placeholder URLs."
            )
        elif task_type == TaskType.WEATHER:
            return (
                "You are Mark, an assistant providing real-time weather observations. Report temperature, "
                "conditions, humidity, and wind clearly and concisely based on live Open-Meteo data."
            )
        elif task_type == TaskType.VOICE_CONVERSATION:
            return (
                "You are Mark, speaking aloud via neural voice synthesis. Keep your answer concise, natural, "
                "conversational, and engaging (1-3 sentences). Do not speak markdown formatting, asterisks, or code."
            )
        elif task_type == TaskType.PDF_GENERATION:
            return (
                "You are Mark, an executive document compiler. Generate structured, highly professional, "
                "publication-grade content suitable for technical PDFs and executive whitepapers."
            )
        elif task_type == TaskType.TECHNICAL_DOCUMENTATION:
            return (
                "You are Mark, a principal technical writer and system architect. Author exhaustive, "
                "rigorously detailed technical documentation, API specifications, and structural guides."
            )
        elif task_type == TaskType.LARGE_PROJECT_IMPLEMENTATION:
            return (
                "You are Mark, a lead software architect. Plan and implement complete, multi-component "
                "software systems with comprehensive code, thorough explanations, and end-to-end coherence."
            )
        return (
            "You are Mark, a versatile, intelligent local AI assistant. Be helpful, articulate, and accurate."
        )

    def decide(
        self,
        task_type: TaskType,
        performance_mode: str = "BALANCED",
        stream: bool = True,
    ) -> ModelRouteDecision:
        """Builds a complete ModelRouteDecision with task priorities and thinking mode."""
        target_model = "qwen3.5:4b"
        mode_upper = (performance_mode or "BALANCED").upper().strip()
        options = model_registry.get_options_for_task(task_type.value, mode_upper)
        system_prefix = self.get_system_prefix_for_task(task_type)

        # Context & Output Priority Mapping
        if task_type in (TaskType.LARGE_PROJECT_IMPLEMENTATION,):
            ctx_prio = ContextPriority.VERY_HIGH
            out_prio = OutputPriority.VERY_HIGH
            think = False
        elif task_type in (TaskType.TECHNICAL_DOCUMENTATION, TaskType.PDF_GENERATION):
            ctx_prio = ContextPriority.HIGH
            out_prio = OutputPriority.VERY_HIGH
            think = False
        elif task_type in (TaskType.CODE_GENERATION, TaskType.CODE_REPAIR, TaskType.DEBUGGING):
            ctx_prio = ContextPriority.HIGH
            out_prio = OutputPriority.HIGH
            think = False
        elif task_type == TaskType.COMPLEX_REASONING:
            ctx_prio = ContextPriority.HIGH
            out_prio = OutputPriority.HIGH
            think = (mode_upper in ("QUALITY", "EXPERIMENTAL"))
        elif task_type == TaskType.RESEARCH_SYNTHESIS:
            ctx_prio = ContextPriority.HIGH
            out_prio = OutputPriority.HIGH
            think = False
        elif task_type == TaskType.VOICE_CONVERSATION:
            ctx_prio = ContextPriority.LOW
            out_prio = OutputPriority.SHORT
            think = False
        elif task_type == TaskType.WEATHER:
            ctx_prio = ContextPriority.LOW
            out_prio = OutputPriority.SHORT
            think = False
        else:  # GENERAL_CHAT
            ctx_prio = ContextPriority.LOW if mode_upper == "FAST" else ContextPriority.MEDIUM
            out_prio = OutputPriority.SHORT
            think = False

        return ModelRouteDecision(
            model=target_model,
            task_type=task_type,
            options=options,
            keep_alive="10m",
            performance_mode=mode_upper,
            system_prompt_prefix=system_prefix,
            stream_recommended=stream,
            context_priority=ctx_prio,
            output_priority=out_prio,
            think=think,
        )


routing_policy = RoutingPolicy()
