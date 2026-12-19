"""
Centralized Performance Monitor and Hardware Sampler for Mark.
Tracks request-scoped latencies, GPU/CPU utilization, and resource contention.
Thread-safe with bounded in-memory diagnostic buffer.
"""

from collections import deque
import json
import logging
import os
from pathlib import Path
import subprocess
import threading
import time
from typing import Any, Dict, List, Optional

import psutil

from backend.performance.metrics import (
    CodeVerificationMetrics,
    LLMMetrics,
    PDFMetrics,
    RequestPerformanceRecord,
    ResearchMetrics,
    SystemResourceSnapshot,
    VoiceMetrics,
)

logger = logging.getLogger("Mark.PerformanceMonitor")


class PerformanceMonitor:
    """Centralized performance monitoring and hardware telemetry engine."""

    _instance = None
    _singleton_lock = threading.Lock()

    def __new__(cls, *args, **kwargs):
        with cls._singleton_lock:
            if cls._instance is None:
                cls._instance = super(PerformanceMonitor, cls).__new__(cls)
                cls._instance._initialized = False
            return cls._instance

    def __init__(self, history_limit: int = 100):
        if self._initialized:
            return
        self._history_limit = history_limit
        self._records: deque = deque(maxlen=history_limit)
        self._active_records: Dict[str, RequestPerformanceRecord] = {}
        self._lock = threading.RLock()
        self._gpu_cached_name: str = "NVIDIA GeForce RTX 3050 6GB Laptop GPU"
        self._cached_vram_used: Optional[int] = None
        self._cached_vram_free: Optional[int] = None
        self._cached_vram_total: Optional[int] = None
        self._vram_last_sampled_at: float = 0.0
        self._vram_ttl_sec: float = 5.0
        self._initialized = True

    def _refresh_vram_if_stale(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and self._cached_vram_total is not None and (now - self._vram_last_sampled_at) < self._vram_ttl_sec:
            return
        self._vram_last_sampled_at = now
        try:
            creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.total,memory.used,memory.free",
                    "--format=csv,noheader,nounits",
                ],
                timeout=1.5,
                text=True,
                creationflags=creationflags,
                stderr=subprocess.DEVNULL,
            ).strip()
            if out:
                first_line = out.splitlines()[0]
                parts = [p.strip() for p in first_line.split(",")]
                if len(parts) >= 4:
                    self._gpu_cached_name = parts[0]
                    self._cached_vram_total = int(float(parts[1]))
                    self._cached_vram_used = int(float(parts[2]))
                    self._cached_vram_free = int(float(parts[3]))
        except Exception as exc:
            logger.debug(f"nvidia-smi VRAM probe skipped/unavailable: {exc}")

    def sample_system(self, refresh_vram: bool = False) -> SystemResourceSnapshot:
        """Captures hardware utilization snapshot including TTL-cached live GPU VRAM telemetry."""
        snap = SystemResourceSnapshot()
        try:
            snap.cpu_percent = psutil.cpu_percent(interval=None)
            vm = psutil.virtual_memory()
            snap.ram_used_gb = round((vm.total - vm.available) / (1024 ** 3), 2)
            snap.ram_available_gb = round(vm.available / (1024 ** 3), 2)
            snap.ram_total_gb = round(vm.total / (1024 ** 3), 2)
            snap.ram_percent = vm.percent
        except Exception as e:
            logger.debug(f"psutil sampling error: {e}")

        self._refresh_vram_if_stale(force=refresh_vram)
        snap.gpu_name = self._gpu_cached_name
        snap.vram_used_mb = self._cached_vram_used
        snap.vram_free_mb = self._cached_vram_free
        snap.vram_total_mb = self._cached_vram_total

        with self._lock:
            snap.active_background_tasks = len(self._active_records)

        return snap

    def start_request(
        self,
        request_id: str,
        task_type: str = "general_chat",
        performance_mode: str = "BALANCED",
    ) -> RequestPerformanceRecord:
        """Initializes a new request performance trace."""
        record = RequestPerformanceRecord(
            request_id=request_id,
            task_type=task_type,
            performance_mode=performance_mode,
            start_time=time.time(),
            system_before=self.sample_system(),
        )
        with self._lock:
            self._active_records[request_id] = record
        return record

    def get_active_request(self, request_id: str) -> Optional[RequestPerformanceRecord]:
        with self._lock:
            return self._active_records.get(request_id)

    def record_llm_metrics(self, request_id: str, metrics: LLMMetrics):
        with self._lock:
            rec = self._active_records.get(request_id)
            if rec:
                rec.llm = metrics

    def record_research_metrics(self, request_id: str, metrics: ResearchMetrics):
        with self._lock:
            rec = self._active_records.get(request_id)
            if rec:
                rec.research = metrics

    def record_code_metrics(self, request_id: str, metrics: CodeVerificationMetrics):
        with self._lock:
            rec = self._active_records.get(request_id)
            if rec:
                rec.code_verification = metrics

    def record_pdf_metrics(self, request_id: str, metrics: PDFMetrics):
        with self._lock:
            rec = self._active_records.get(request_id)
            if rec:
                rec.pdf = metrics

    def record_voice_metrics(self, request_id: str, metrics: VoiceMetrics):
        with self._lock:
            rec = self._active_records.get(request_id)
            if rec:
                rec.voice = metrics

    def finish_request(
        self,
        request_id: str,
        error: Optional[str] = None,
        cancelled: bool = False,
    ) -> Optional[RequestPerformanceRecord]:
        """Finalizes request trace, calculates total duration, and archives into history."""
        with self._lock:
            rec = self._active_records.pop(request_id, None)
            if not rec:
                return None
            rec.end_time = time.time()
            rec.total_latency_sec = round(rec.end_time - rec.start_time, 3)
            rec.error = error
            rec.cancelled = cancelled
            rec.system_after = self.sample_system()
            self._records.append(rec)
            return rec

    def get_recent_records(self, limit: int = 20) -> List[Dict[str, Any]]:
        with self._lock:
            recs = list(self._records)[-limit:]
            return [r.to_dict() for r in reversed(recs)]

    def get_summary_statistics(self) -> Dict[str, Any]:
        """Calculates rolling aggregates for TTFT, tokens/sec, and research duration."""
        with self._lock:
            recs = list(self._records)

        if not recs:
            return {"requests_tracked": 0, "status": "No requests recorded yet"}

        ttfts = [r.llm.ttft_sec for r in recs if r.llm and r.llm.ttft_sec > 0]
        tps = [r.llm.tokens_per_second for r in recs if r.llm and r.llm.tokens_per_second > 0]
        research_times = [r.research.total_research_sec for r in recs if r.research and r.research.total_research_sec > 0]
        code_times = [r.code_verification.total_verification_sec for r in recs if r.code_verification and r.code_verification.total_verification_sec > 0]

        return {
            "requests_tracked": len(recs),
            "avg_ttft_sec": round(sum(ttfts) / len(ttfts), 3) if ttfts else 0.0,
            "min_ttft_sec": round(min(ttfts), 3) if ttfts else 0.0,
            "max_ttft_sec": round(max(ttfts), 3) if ttfts else 0.0,
            "avg_tokens_per_sec": round(sum(tps) / len(tps), 2) if tps else 0.0,
            "max_tokens_per_sec": round(max(tps), 2) if tps else 0.0,
            "avg_research_duration_sec": round(sum(research_times) / len(research_times), 3) if research_times else 0.0,
            "avg_code_verification_sec": round(sum(code_times) / len(code_times), 3) if code_times else 0.0,
        }


# Global singleton monitor
performance_monitor = PerformanceMonitor()
