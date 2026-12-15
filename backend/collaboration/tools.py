"""Registers Module E (AI Collaboration) tools into OperatorToolRegistry."""

from typing import List, Optional
from pydantic import BaseModel, Field

from backend.collaboration.ai_collaborator import ai_collaborator
from backend.operator_core.permissions import PermissionScope
from backend.operator_core.tool_registry import ToolDefinition, operator_tool_registry


class CollaborateArgs(BaseModel):
    prompt: str = Field(..., min_length=2)
    models: List[str] = Field(default_factory=lambda: ["chatgpt", "gemini"])
    system_prompt: str = "Provide a clear, structured, accurate analysis."
    include_local_fallback_comparison: bool = False


def register_collaboration_tools() -> None:
    operator_tool_registry.register(ToolDefinition(
        name="ai.collaborate",
        category="ai_collaboration",
        description="Consult external/local AI models (ChatGPT, Gemini, Groq, Ollama), report failures honestly, and compare solutions.",
        scope=PermissionScope.ROUTINE_AI_COLLAB.value,
        args_schema=CollaborateArgs,
        handler=lambda a: ai_collaborator.collaborate(
            prompt=a.prompt,
            models=a.models,
            system_prompt=a.system_prompt,
            include_local_fallback_comparison=a.include_local_fallback_comparison,
        ),
    ))
