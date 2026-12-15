"""
Mark Self-Improvement Engine (MSIE) — System Configuration.

Strict Architectural & Financial Rules:
1. Local Generator: Pinned strictly to 'qwen3.5:4b' on local Ollama (RTX 3050 Laptop GPU, 6GB VRAM).
2. External Critic: Groq API with pinned model 'openai/gpt-oss-120b'.
3. Financial Safety: ZERO EXPENDITURE (FREE_ONLY) architecture.
   - Never upgrade account/plan.
   - Never use paid endpoints.
   - Never switch to paid model.
   - Hard rate & token budget ceilings (20 req/min, 500 req/day, 5,000 tok/min, 100,000 tok/day).
   - On 429 or quota limit reached: immediately stop external calls and fallback to local-only Mark.
   - If Groq API key is missing or invalid: operate 100% locally with zero errors.
"""

from dataclasses import dataclass, field
import os
from pathlib import Path
import tempfile
from typing import Dict, Any, Optional


def _load_env_file() -> None:
    """Reads .env file from workspace root if present without external dependencies."""
    root_env = Path("C:/Projects/Mark/.env")
    if not root_env.is_file():
        root_env = Path(".env")
    if root_env.is_file():
        try:
            with open(root_env, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#") and "=" in line:
                        k, v = line.split("=", 1)
                        k = k.strip()
                        v = v.strip().strip("\"'")
                        if k and k not in os.environ:
                            os.environ[k] = v
        except Exception:
            pass


_load_env_file()


@dataclass
class MSIEConfig:
    """Configuration settings for Mark Self-Improvement Engine."""

    # Pinned Local Generation Model (Ollama)
    LOCAL_GENERATOR_MODEL: str = "qwen3.5:4b"
    OLLAMA_URL: str = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434/api/chat")

    # External Quality Critic (Groq Free Tier)
    GROQ_API_KEY: str = os.environ.get("GROQ_API_KEY", "").strip()
    GROQ_MODEL: str = "openai/gpt-oss-120b"  # Strictly pinned model
    GROQ_FREE_ONLY: bool = True              # Financial safety: hardcoded True, cannot be overridden

    # Quality Critic Switches
    QUALITY_CRITIC_ENABLED: bool = field(default_factory=lambda: (
        os.environ.get("QUALITY_CRITIC_ENABLED", "true").lower() in ("1", "true", "yes")
        and bool(os.environ.get("GROQ_API_KEY", "").strip())
    ))
    QUALITY_CRITIC_MAX_REVISIONS: int = 2
    QUALITY_PASS_THRESHOLD: float = 7.5
    REQUEST_TIMEOUT_SECONDS: float = 15.0

    # Strict Free-Tier Rate & Token Ceilings (Zero-Cost Financial Safety)
    MAX_REQUESTS_PER_MINUTE: int = 20
    MAX_REQUESTS_PER_DAY: int = 500
    MAX_TOKENS_PER_MINUTE: int = 5000
    MAX_TOKENS_PER_DAY: int = 100000

    # API Budget Protection (80-85% Stop Threshold for Optional/Batch Evaluations)
    DAILY_TOKEN_STOP_PERCENT: float = 0.85     # Stop optional evaluations at 85,000 tokens (85%)
    RESERVED_TOKEN_BUFFER: int = 15000         # Reserve remaining 15,000 tokens for critical production checks
    LOCAL_GENERATOR_TIMEOUT_SECONDS: int = 120 # Local Ollama refinement generation timeout (seconds)
    REGRESSION_SCORE_TOLERANCE: float = 0.0    # Zero tolerance for quality score regression

    # Circuit Breaker Cooldown
    CIRCUIT_BREAKER_COOLDOWN_SEC: float = 60.0
    CONSECUTIVE_ERRORS_THRESHOLD: int = 3

    # Storage Paths
    QUALITY_MEMORY_DIR: Path = field(default_factory=lambda: Path("C:/Projects/Mark/data/quality_memory"))
    FALLBACK_MEMORY_DIR: Path = field(default_factory=lambda: Path(tempfile.gettempdir()) / "mark_quality_memory")

    def get_effective_memory_dir(self) -> Path:
        """Returns valid directory for quality memory with tempfile fallback if permission denied."""
        try:
            target = self.QUALITY_MEMORY_DIR
            target.mkdir(parents=True, exist_ok=True)
            return target
        except Exception:
            self.FALLBACK_MEMORY_DIR.mkdir(parents=True, exist_ok=True)
            return self.FALLBACK_MEMORY_DIR

    def is_groq_available(self) -> bool:
        """Checks if Groq Critic is configured and enabled."""
        return bool(self.GROQ_API_KEY) and self.QUALITY_CRITIC_ENABLED


# Singleton instance
msie_config = MSIEConfig()
