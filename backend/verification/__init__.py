"""
Verification & Fact-Checking Engine for Mark.
"""

from backend.verification.fact_checker import (
    EvidenceStatus,
    FactCheckResult,
    FactChecker,
    fact_checker,
)
from backend.verification.math_verifier import MathVerifier, math_verifier

__all__ = [
    "EvidenceStatus",
    "FactCheckResult",
    "FactChecker",
    "fact_checker",
    "MathVerifier",
    "math_verifier",
]
