"""
Centralized telemetry and performance metrics data structures for Mark.
Captures sub-millisecond timestamps, token throughput, resource utilization,
and stage durations across LLM inference, research, code verification, PDF generation, and voice.
"""

from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Any, Dict, List, Optional


@dataclass
class LLMMetrics:
    """Telemetry for local LLM inference via Ollama."""
    model: str = "qwen3.5:4b"
    prompt_tokens: int = 0
    eval_tokens: int = 0
    ttft_sec: float = 0.0               # Time-to-first-token in seconds
    prompt_eval_duration_sec: float = 0.0
    eval_duration_sec: float = 0.0       # Pure generation duration in seconds
    total_duration_sec: float = 0.0
    tokens_per_second: float = 0.0      # Sustained generation rate
    queue_wait_sec: float = 0.0
    context_size: int = 0
    finish_reason: str = "stop"
    vram_used_mb: Optional[int] = None
    vram_total_mb: Optional[int] = None


@dataclass
class ResearchMetrics:
    """Telemetry for web search, scraping, and information retrieval."""
    query: str = ""
    provider_used: str = ""
    providers_attempted: List[str] = field(default_factory=list)
    search_duration_sec: float = 0.0
    sources_retrieved_count: int = 0
    pages_scraped_count: int = 0
    scraping_duration_sec: float = 0.0
    verification_duration_sec: float = 0.0
    total_research_sec: float = 0.0
    cache_hit: bool = False
    circuit_breaker_tripped: bool = False


@dataclass
class CodeVerificationMetrics:
    """Telemetry for code engine analysis, compilation, and testing."""
    language: str = ""
    code_chars: int = 0
    cache_hit: bool = False
    static_analysis_sec: float = 0.0
    compilation_sec: float = 0.0
    execution_sec: float = 0.0
    doc_verification_sec: float = 0.0
    total_verification_sec: float = 0.0
    tests_total: int = 0
    tests_passed: int = 0
    repair_attempts: int = 0
    final_status: str = "unverified"


@dataclass
class PDFMetrics:
    """Telemetry for PDF document generation and inspection."""
    topic: str = ""
    pages_target: int = 0
    planning_duration_sec: float = 0.0
    research_duration_sec: float = 0.0
    content_generation_sec: float = 0.0
    rendering_duration_sec: float = 0.0
    validation_duration_sec: float = 0.0
    total_duration_sec: float = 0.0
    pages_rendered: int = 0
    reused_verified_artifacts_count: int = 0
    success: bool = False


@dataclass
class VoiceMetrics:
    """Telemetry for speech recognition and neural speech synthesis."""
    stt_duration_sec: float = 0.0
    stt_to_llm_delay_sec: float = 0.0
    llm_first_token_sec: float = 0.0
    tts_first_chunk_sec: float = 0.0
    time_to_first_audible_speech_sec: float = 0.0
    total_synthesis_sec: float = 0.0
    real_time_factor: float = 0.0
    audio_duration_sec: float = 0.0


@dataclass
class SystemResourceSnapshot:
    """Point-in-time snapshot of CPU, RAM, and GPU utilization."""
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    cpu_percent: float = 0.0
    ram_used_gb: float = 0.0
    ram_available_gb: float = 0.0
    ram_total_gb: float = 0.0
    ram_percent: float = 0.0
    gpu_name: str = ""
    vram_used_mb: int = 0
    vram_free_mb: int = 0
    vram_total_mb: int = 0
    active_background_tasks: int = 0


@dataclass
class RequestPerformanceRecord:
    """Comprehensive performance telemetry record for a single user request."""
    request_id: str
    task_type: str = "general_chat"
    performance_mode: str = "BALANCED"  # FAST, BALANCED, QUALITY
    start_time: float = 0.0
    end_time: float = 0.0
    total_latency_sec: float = 0.0
    llm: LLMMetrics = field(default_factory=LLMMetrics)
    research: Optional[ResearchMetrics] = None
    code_verification: Optional[CodeVerificationMetrics] = None
    pdf: Optional[PDFMetrics] = None
    voice: Optional[VoiceMetrics] = None
    system_before: Optional[SystemResourceSnapshot] = None
    system_after: Optional[SystemResourceSnapshot] = None
    error: Optional[str] = None
    cancelled: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
