"""
Mark Reliable Output & Continuation Engine (MROCE) - Dynamic Output Budgeting.
Computes task-aware, hardware-safe token generation limits (num_predict) and context windows (num_ctx).
Guarantees the strict invariant: num_predict <= 0.45 * num_ctx across all tasks and performance modes.
"""

from dataclasses import dataclass
from enum import Enum
import logging
from typing import Any, Dict, Optional, Tuple

logger = logging.getLogger("Mark.MROCE.Budgeter")


class TaskCategory(str, Enum):
    SIMPLE_CHAT = "simple_chat"
    VOICE_CONVERSATION = "voice_conversation"
    WEATHER = "weather"
    TECHNICAL_EXPLANATION = "technical_explanation"
    CODE_GENERATION = "code_generation"
    CODE_REPAIR = "code_repair"
    DEBUGGING = "debugging"
    COMPLEX_REASONING = "complex_reasoning"
    RESEARCH_SYNTHESIS = "research_synthesis"
    PDF_ANALYSIS = "pdf_analysis"
    PDF_GENERATION = "pdf_generation"
    TECHNICAL_DOCUMENTATION = "technical_documentation"
    LARGE_PROJECT = "large_project_implementation"
    JSON_OUTPUT = "json_output"


@dataclass
class TokenBudget:
    """Represents an allocated token budget for a generation turn."""
    num_ctx: int
    num_predict: int
    task_category: TaskCategory
    performance_mode: str
    reserve_tokens: int = 512
    allow_continuation: bool = True
    max_continuations: int = 4
    estimated_output_tokens: int = 512

    def to_options_dict(self) -> Dict[str, Any]:
        return {
            "num_ctx": self.num_ctx,
            "num_predict": self.num_predict,
        }


class OutputBudgeter:
    """
    Task-aware dynamic token budgeter.
    Calculates appropriate num_predict and num_ctx bounds based on task type,
    performance mode, prompt size, and GPU VRAM headroom.
    """

    # Baseline limits per performance mode
    MODE_CONTEXT_LIMITS = {
        "FAST": 8192,
        "BALANCED": 16384,
        "QUALITY": 24576,
        "EXPERIMENTAL": 32768,
    }

    # Minimum and maximum num_predict budgets per task category
    TASK_BUDGET_PROFILES: Dict[TaskCategory, Dict[str, int]] = {
        TaskCategory.VOICE_CONVERSATION: {"default": 256, "min": 150, "max": 350},
        TaskCategory.SIMPLE_CHAT: {"default": 512, "min": 256, "max": 1024},
        TaskCategory.WEATHER: {"default": 384, "min": 200, "max": 512},
        TaskCategory.TECHNICAL_EXPLANATION: {"default": 2048, "min": 1024, "max": 4096},
        TaskCategory.CODE_GENERATION: {"default": 3072, "min": 1536, "max": 4096},
        TaskCategory.CODE_REPAIR: {"default": 2048, "min": 1024, "max": 4096},
        TaskCategory.DEBUGGING: {"default": 2048, "min": 1024, "max": 4096},
        TaskCategory.COMPLEX_REASONING: {"default": 3072, "min": 1536, "max": 4096},
        TaskCategory.RESEARCH_SYNTHESIS: {"default": 2560, "min": 1536, "max": 4096},
        TaskCategory.PDF_ANALYSIS: {"default": 4096, "min": 2048, "max": 6144},
        TaskCategory.PDF_GENERATION: {"default": 4096, "min": 2048, "max": 8192},
        TaskCategory.TECHNICAL_DOCUMENTATION: {"default": 4096, "min": 2048, "max": 8192},
        TaskCategory.LARGE_PROJECT: {"default": 6144, "min": 3072, "max": 8192},
        TaskCategory.JSON_OUTPUT: {"default": 1024, "min": 512, "max": 2048},
    }

    @classmethod
    def map_task_type(cls, raw_type: Any, is_voice: bool = False, is_pdf: bool = False) -> TaskCategory:
        """Normalizes task identifiers into canonical TaskCategory."""
        if is_voice:
            return TaskCategory.VOICE_CONVERSATION
        if is_pdf:
            return TaskCategory.PDF_GENERATION

        name = str(getattr(raw_type, "value", raw_type)).lower()
        if "voice" in name:
            return TaskCategory.VOICE_CONVERSATION
        if "weather" in name:
            return TaskCategory.WEATHER
        if "code_repair" in name:
            return TaskCategory.CODE_REPAIR
        if "debug" in name:
            return TaskCategory.DEBUGGING
        if "code" in name:
            return TaskCategory.CODE_GENERATION
        if "reason" in name:
            return TaskCategory.COMPLEX_REASONING
        if "research" in name:
            return TaskCategory.RESEARCH_SYNTHESIS
        if "pdf_analysis" in name or "doc_analysis" in name:
            return TaskCategory.PDF_ANALYSIS
        if "pdf" in name:
            return TaskCategory.PDF_GENERATION
        if "technical_doc" in name or "docs" in name:
            return TaskCategory.TECHNICAL_DOCUMENTATION
        if "large_project" in name or "project" in name:
            return TaskCategory.LARGE_PROJECT
        if "json" in name:
            return TaskCategory.JSON_OUTPUT
        if "technical" in name or "explain" in name:
            return TaskCategory.TECHNICAL_EXPLANATION
        return TaskCategory.SIMPLE_CHAT

    def calculate_budget(
        self,
        task_category: TaskCategory,
        performance_mode: str = "BALANCED",
        prompt_token_count: int = 100,
        vram_constrained: bool = False,
        lightweight_mode: bool = False,
    ) -> TokenBudget:
        """
        Calculates optimal token budget ensuring hard bounds, RAM conservation, and VRAM stability.
        """
        mode = (performance_mode or "BALANCED").upper().strip()
        if mode not in self.MODE_CONTEXT_LIMITS:
            mode = "BALANCED"

        if lightweight_mode:
            mode = "FAST"
        elif mode == "EXPERIMENTAL" and vram_constrained:
            logger.info("[MROCE.Budgeter] VRAM/RAM constrained: adjusting EXPERIMENTAL (32K) to QUALITY (24K)")
            mode = "QUALITY"

        ctx_limit = self.MODE_CONTEXT_LIMITS[mode]

        # Right-size KV cache memory for everyday/voice turns (big RAM/VRAM savings on 6GB GPUs)
        if lightweight_mode:
            ctx_limit = 2048 if task_category in (
                TaskCategory.SIMPLE_CHAT,
                TaskCategory.VOICE_CONVERSATION,
                TaskCategory.WEATHER,
            ) else 4096
        elif mode == "FAST" and task_category in (TaskCategory.SIMPLE_CHAT, TaskCategory.VOICE_CONVERSATION, TaskCategory.WEATHER):
            ctx_limit = 4096
        elif mode == "BALANCED" and task_category in (TaskCategory.SIMPLE_CHAT, TaskCategory.VOICE_CONVERSATION, TaskCategory.WEATHER):
            ctx_limit = 8192

        # Special context allocations for heavy documentation and project implementation (when not lightweight)
        if not lightweight_mode:
            if task_category == TaskCategory.LARGE_PROJECT:
                ctx_limit = max(ctx_limit, 24576 if mode != "FAST" else 16384)
            elif task_category in (TaskCategory.TECHNICAL_DOCUMENTATION, TaskCategory.PDF_ANALYSIS, TaskCategory.PDF_GENERATION):
                ctx_limit = max(ctx_limit, 16384 if not vram_constrained else 12288)
            if vram_constrained:
                ctx_limit = min(ctx_limit, 16384 if task_category != TaskCategory.LARGE_PROJECT else 24576)

        profile = self.TASK_BUDGET_PROFILES.get(task_category, self.TASK_BUDGET_PROFILES[TaskCategory.SIMPLE_CHAT])
        predict_target = profile["default"]

        # Scale predict based on mode
        if lightweight_mode or mode == "FAST":
            predict_target = min(predict_target, profile.get("min", predict_target))
        elif mode in ("QUALITY", "EXPERIMENTAL"):
            predict_target = max(predict_target, profile.get("max", predict_target))

        # Enforce Hard Invariant: num_predict <= 0.45 * num_ctx
        max_allowed_predict = int(ctx_limit * 0.45)
        final_predict = min(predict_target, max_allowed_predict)

        # Max continuations based on task
        if lightweight_mode:
            max_cont = 1
        elif task_category in (TaskCategory.LARGE_PROJECT, TaskCategory.TECHNICAL_DOCUMENTATION, TaskCategory.PDF_GENERATION):
            max_cont = 5
        elif task_category in (TaskCategory.CODE_GENERATION, TaskCategory.TECHNICAL_EXPLANATION, TaskCategory.PDF_ANALYSIS):
            max_cont = 4
        elif task_category == TaskCategory.VOICE_CONVERSATION:
            max_cont = 2
        else:
            max_cont = 3

        return TokenBudget(
            num_ctx=ctx_limit,
            num_predict=final_predict,
            task_category=task_category,
            performance_mode=mode,
            max_continuations=max_cont,
            estimated_output_tokens=final_predict,
        )


output_budgeter = OutputBudgeter()
