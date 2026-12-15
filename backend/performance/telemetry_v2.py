"""
Detailed Monotonic Timing & Cost Instrumentation (Phase 7 & Phase 12.6).
Records stage-level monotonic timestamps, per-agent durations, token counts
(explicitly distinguishing provider-reported vs estimated), cache hits/misses,
retries, peak RAM/VRAM, and strict zero-cost compliance.
"""

from dataclasses import asdict, dataclass, field
import subprocess
import time
from typing import Any, Dict, List, Optional

import psutil

from backend.persistence.database import mark_db


def _sample_vram_mb() -> Optional[float]:
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,nounits,noheader"],
            capture_output=True,
            text=True,
            timeout=1.5,
        )
        if res.returncode == 0 and res.stdout.strip():
            return float(res.stdout.strip().splitlines()[0].strip())
    except Exception:
        pass
    return None


@dataclass
class AgenticTelemetryTrace:
    run_id: str
    conversation_id: str = "default"
    task_type: str = "general"
    route: str = "direct"

    # Monotonic timestamps
    t_request_received: float = field(default_factory=time.perf_counter)
    t_orchestrator_start: float = 0.0
    t_orchestrator_end: float = 0.0
    t_research_start: float = 0.0
    t_research_end: float = 0.0
    t_search_start: float = 0.0
    t_search_end: float = 0.0
    t_extraction_start: float = 0.0
    t_extraction_end: float = 0.0
    t_planner_start: float = 0.0
    t_planner_end: float = 0.0
    t_execution_start: float = 0.0
    t_execution_end: float = 0.0
    t_verification_start: float = 0.0
    t_verification_end: float = 0.0
    t_first_token: float = 0.0
    t_response_delivered: float = 0.0

    # Counts & usage
    model_calls: int = 0
    local_model_calls: int = 0
    external_api_requests: int = 0
    search_requests: int = 0
    pages_retrieved: int = 0
    pages_extracted: int = 0
    reported_input_tokens: int = 0
    reported_output_tokens: int = 0
    estimated_tokens: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    retries: int = 0
    failed_operations: int = 0

    providers_used: List[str] = field(default_factory=list)
    quota_errors: int = 0
    paid_service_invoked: bool = False
    peak_ram_mb: float = 0.0
    peak_vram_mb: Optional[float] = None

    def sample_resources(self) -> None:
        ram = round(psutil.virtual_memory().used / (1024.0 * 1024.0), 1)
        self.peak_ram_mb = max(self.peak_ram_mb, ram)
        vram = _sample_vram_mb()
        if vram is not None:
            self.peak_vram_mb = max(self.peak_vram_mb or 0.0, vram)

    def add_provider(self, provider_label: str) -> None:
        if provider_label and provider_label not in self.providers_used:
            self.providers_used.append(provider_label)

    @staticmethod
    def _dur(start: float, end: float) -> float:
        if start > 0 and end >= start:
            return round(end - start, 4)
        return 0.0

    def finalize_and_persist(self) -> Dict[str, Any]:
        if self.t_response_delivered <= 0:
            self.t_response_delivered = time.perf_counter()
        self.sample_resources()

        total_elapsed = self._dur(self.t_request_received, self.t_response_delivered)
        ttft = self._dur(self.t_request_received, self.t_first_token) if self.t_first_token > 0 else total_elapsed

        payload = {
            "run_id": self.run_id,
            "task_type": self.task_type,
            "route": self.route,
            "total_elapsed_sec": total_elapsed,
            "ttft_sec": ttft,
            "orchestrator_duration_sec": self._dur(self.t_orchestrator_start, self.t_orchestrator_end),
            "research_duration_sec": self._dur(self.t_research_start, self.t_research_end),
            "search_duration_sec": self._dur(self.t_search_start, self.t_search_end),
            "extraction_duration_sec": self._dur(self.t_extraction_start, self.t_extraction_end),
            "planner_duration_sec": self._dur(self.t_planner_start, self.t_planner_end),
            "execution_duration_sec": self._dur(self.t_execution_start, self.t_execution_end),
            "verification_duration_sec": self._dur(self.t_verification_start, self.t_verification_end),
            "model_calls": self.model_calls,
            "local_model_calls": self.local_model_calls,
            "external_api_requests": self.external_api_requests,
            "search_requests": self.search_requests,
            "pages_retrieved": self.pages_retrieved,
            "pages_extracted": self.pages_extracted,
            "reported_tokens": self.reported_input_tokens + self.reported_output_tokens,
            "reported_input_tokens": self.reported_input_tokens,
            "reported_output_tokens": self.reported_output_tokens,
            "estimated_tokens": self.estimated_tokens,
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "retries": self.retries,
            "failed_operations": self.failed_operations,
            "peak_ram_mb": self.peak_ram_mb,
            "peak_vram_mb": self.peak_vram_mb,
            "cost_compliance": {
                "providers_used": self.providers_used,
                "api_requests": self.external_api_requests,
                "local_model_calls": self.local_model_calls,
                "estimated_tokens": self.estimated_tokens,
                "reported_tokens": self.reported_input_tokens + self.reported_output_tokens,
                "quota_errors": self.quota_errors,
                "paid_service_invoked": self.paid_service_invoked,
            },
        }
        try:
            mark_db.save_telemetry_run(
                run_id=self.run_id,
                conversation_id=self.conversation_id,
                task_type=self.task_type,
                route=self.route,
                total_elapsed_sec=total_elapsed,
                ttft_sec=ttft,
                metrics=payload,
                cost=payload["cost_compliance"],
            )
        except Exception:
            pass
        return payload
