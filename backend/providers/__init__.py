"""Provider abstractions, strict zero-cost guard, and LLM clients for Mark."""

from backend.providers.cost_guard import (
    CostTier,
    ProviderCostGuard,
    ProviderQuotaStatus,
    cost_guard,
)
from backend.providers.llm_clients import (
    GeminiFlashClient,
    LLMCallResult,
    OllamaClient,
    VerifierClient,
    gemini_client,
    ollama_client,
    verifier_client,
)

__all__ = [
    "CostTier",
    "GeminiFlashClient",
    "LLMCallResult",
    "OllamaClient",
    "ProviderCostGuard",
    "ProviderQuotaStatus",
    "VerifierClient",
    "cost_guard",
    "gemini_client",
    "ollama_client",
    "verifier_client",
]
