"""
Mark Self-Improvement Engine (MSIE) — Telemetry & Metrics Dashboard.

Collects real-time telemetry on evaluation actions, scores, revision success rates,
token usage, and financial safety compliance.
"""

from dataclasses import dataclass, field
import threading
import time
from typing import Dict, Any, List

from backend.msie.usage_manager import usage_manager
from backend.msie.learning_memory import quality_learning_memory


class QualityTelemetry:
    """Thread-safe telemetry collector for MSIE operations."""

    def __init__(self):
        self._lock = threading.Lock()
        self._total_evaluations: int = 0
        self._pass_count: int = 0
        self._revise_count: int = 0
        self._block_count: int = 0
        self._inconclusive_count: int = 0

        self._revisions_attempted: int = 0
        self._revisions_succeeded: int = 0
        self._revisions_failed: int = 0

        self._scores: List[float] = []
        self._latencies: List[float] = []
        self._secrets_redacted_total: int = 0
        self._empirical_overrides: int = 0

    def record_evaluation(
        self,
        action: str,
        score: float,
        latency_sec: float = 0.0,
        is_empirical_override: bool = False,
    ) -> None:
        """Records an evaluation outcome."""
        with self._lock:
            self._total_evaluations += 1
            act = action.upper()
            if act == "PASS":
                self._pass_count += 1
            elif act == "REVISE":
                self._revise_count += 1
            elif act == "BLOCK":
                self._block_count += 1
            else:
                self._inconclusive_count += 1

            if score > 0:
                self._scores.append(score)
                if len(self._scores) > 500:
                    self._scores.pop(0)

            if latency_sec > 0:
                self._latencies.append(latency_sec)
                if len(self._latencies) > 200:
                    self._latencies.pop(0)

            if is_empirical_override:
                self._empirical_overrides += 1

    def record_revision(self, success: bool) -> None:
        """Records an attempted refinement result."""
        with self._lock:
            self._revisions_attempted += 1
            if success:
                self._revisions_succeeded += 1
            else:
                self._revisions_failed += 1

    def record_redaction(self, count: int) -> None:
        """Records count of redacted secrets."""
        with self._lock:
            self._secrets_redacted_total += count

    def get_summary(self) -> Dict[str, Any]:
        """Returns comprehensive telemetry dictionary."""
        with self._lock:
            avg_score = round(sum(self._scores) / len(self._scores), 2) if self._scores else 0.0
            avg_latency = round(sum(self._latencies) / len(self._latencies), 3) if self._latencies else 0.0
            rev_rate = (
                round((self._revisions_succeeded / self._revisions_attempted) * 100, 1)
                if self._revisions_attempted > 0
                else 0.0
            )

            usage_snap = usage_manager.get_usage_metrics()

            return {
                "evaluations": {
                    "total": self._total_evaluations,
                    "pass": self._pass_count,
                    "revise": self._revise_count,
                    "block": self._block_count,
                    "inconclusive": self._inconclusive_count,
                    "pass_rate_pct": round((self._pass_count / self._total_evaluations * 100), 1) if self._total_evaluations > 0 else 0.0,
                    "empirical_overrides": self._empirical_overrides,
                },
                "refinements": {
                    "attempted": self._revisions_attempted,
                    "succeeded": self._revisions_succeeded,
                    "failed": self._revisions_failed,
                    "success_rate_pct": rev_rate,
                },
                "performance": {
                    "average_score": avg_score,
                    "average_latency_sec": avg_latency,
                },
                "security": {
                    "secrets_redacted_total": self._secrets_redacted_total,
                },
                "learning_memory": {
                    "total_lessons": quality_learning_memory.count(),
                },
                "groq_free_tier_budget": usage_snap,
            }

    def reset_for_testing(self) -> None:
        """Resets telemetry metrics for test isolation."""
        with self._lock:
            self._total_evaluations = 0
            self._pass_count = 0
            self._revise_count = 0
            self._block_count = 0
            self._inconclusive_count = 0
            self._revisions_attempted = 0
            self._revisions_succeeded = 0
            self._revisions_failed = 0
            self._scores.clear()
            self._latencies.clear()
            self._secrets_redacted_total = 0
            self._empirical_overrides = 0


# Singleton instance
quality_telemetry = QualityTelemetry()
