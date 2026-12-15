"""
Mark Reliable Output & Continuation Engine (MROCE) Package.
"""

from backend.mroce.budgeter import (
    OutputBudgeter,
    TaskCategory,
    TokenBudget,
    output_budgeter,
)
from backend.mroce.continuation import (
    ContinuationManager,
    ContinuationState,
    TruncationInspectionResult,
    continuation_manager,
)
from backend.mroce.streaming import (
    CachedStreamResponse,
    StreamCoordinator,
    StreamLifecycleStage,
    stream_coordinator,
)
from backend.mroce.tts_filter import (
    TTSResponseBuffer,
)
from backend.mroce.diagnostics import (
    MROCEDiagnostics,
    ResponseDiagnosticRecord,
    mroce_diagnostics,
)

__all__ = [
    "OutputBudgeter",
    "TaskCategory",
    "TokenBudget",
    "output_budgeter",
    "ContinuationManager",
    "ContinuationState",
    "TruncationInspectionResult",
    "continuation_manager",
    "CachedStreamResponse",
    "StreamCoordinator",
    "StreamLifecycleStage",
    "stream_coordinator",
    "TTSResponseBuffer",
    "MROCEDiagnostics",
    "ResponseDiagnosticRecord",
    "mroce_diagnostics",
]
