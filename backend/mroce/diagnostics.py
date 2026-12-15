"""
Mark Reliable Output & Continuation Engine (MROCE) - Diagnostics and Telemetry.
Tracks metrics for output completeness, continuation rate, truncation events,
and delivery verification without logging private user secrets.
"""

from dataclasses import dataclass, field
import json
import logging
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional

logger = logging.getLogger("Mark.MROCE.Diagnostics")


@dataclass
class ResponseDiagnosticRecord:
    """Telemetry diagnostic record for a single generation turn."""
    response_id: str
    model: str = "qwen3.5:4b"
    task_category: str = "general_chat"
    created_at: float = field(default_factory=time.time)
    duration_sec: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    num_predict_budget: int = 0
    finish_reason: str = "stop"
    continuation_attempts: int = 0
    continuation_successful: bool = False
    completeness_passed: bool = True
    completeness_reason: Optional[str] = None
    verification_status: str = "UNVERIFIED"
    delivery_status: str = "DELIVERED"
    error_details: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "response_id": self.response_id,
            "model": self.model,
            "task_category": self.task_category,
            "duration_sec": round(self.duration_sec, 3),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "num_predict_budget": self.num_predict_budget,
            "finish_reason": self.finish_reason,
            "continuation_attempts": self.continuation_attempts,
            "continuation_successful": self.continuation_successful,
            "completeness_passed": self.completeness_passed,
            "completeness_reason": self.completeness_reason,
            "verification_status": self.verification_status,
            "delivery_status": self.delivery_status,
            "error_details": self.error_details,
        }


class MROCEDiagnostics:
    """Aggregates and persists output reliability diagnostics."""

    def __init__(self, storage_path: Optional[Path] = None):
        self._lock = threading.Lock()
        self.records: List[ResponseDiagnosticRecord] = []
        self.storage_path = storage_path or Path("data/mroce_diagnostics.jsonl")

    def record_turn(self, record: ResponseDiagnosticRecord):
        """Records a completed turn in memory and persists to disk."""
        with self._lock:
            self.records.append(record)
            if len(self.records) > 1000:
                self.records = self.records[-1000:]
            self._persist_record(record)

    def _persist_record(self, record: ResponseDiagnosticRecord):
        try:
            self.storage_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.storage_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record.to_dict()) + "\n")
        except Exception as e:
            logger.warning(f"[MROCE.Diagnostics] Failed to persist diagnostic record: {e}")

    def get_summary_statistics(self) -> Dict[str, Any]:
        """Calculates operational statistics across recorded responses."""
        with self._lock:
            total = len(self.records)
            if total == 0:
                return {
                    "total_responses": 0,
                    "complete_responses": 0,
                    "incomplete_responses": 0,
                    "continuation_attempts_total": 0,
                    "continuation_success_rate": 0.0,
                    "completeness_pass_rate": 1.0,
                    "average_generation_duration_sec": 0.0,
                }

            complete = sum(1 for r in self.records if r.completeness_passed)
            cont_attempts = sum(r.continuation_attempts for r in self.records)
            cont_success = sum(1 for r in self.records if r.continuation_successful)
            total_dur = sum(r.duration_sec for r in self.records)

            return {
                "total_responses": total,
                "complete_responses": complete,
                "incomplete_responses": total - complete,
                "continuation_attempts_total": cont_attempts,
                "continuation_successes": cont_success,
                "continuation_success_rate": round(cont_success / max(1, sum(1 for r in self.records if r.continuation_attempts > 0)), 3),
                "completeness_pass_rate": round(complete / total, 3),
                "average_generation_duration_sec": round(total_dur / total, 3),
            }


mroce_diagnostics = MROCEDiagnostics()
