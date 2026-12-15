"""
Mark Execution Environment (MEE) Package.
"""

from backend.execution.schemas import (
    ExecutionRecord,
    ExpectedSourceType,
    MEETestCase,
    MEEVerificationStatus,
)
from backend.execution.registry import (
    LanguageToolchainRegistry,
    ToolchainDescriptor,
    toolchain_registry,
)
from backend.execution.sandbox import (
    IsolatedSandbox,
    SandboxRunResult,
    isolated_sandbox,
)
from backend.execution.output_validator import (
    ExpectedOutputValidator,
    ValidationOutcome,
    output_validator,
)
from backend.execution.repair import (
    AutonomousRepair,
    autonomous_repair,
)
from backend.execution.manager import (
    MEEManager,
    mee_manager,
)

__all__ = [
    "ExecutionRecord",
    "ExpectedSourceType",
    "MEETestCase",
    "MEEVerificationStatus",
    "LanguageToolchainRegistry",
    "ToolchainDescriptor",
    "toolchain_registry",
    "IsolatedSandbox",
    "SandboxRunResult",
    "isolated_sandbox",
    "ExpectedOutputValidator",
    "ValidationOutcome",
    "output_validator",
    "AutonomousRepair",
    "autonomous_repair",
    "MEEManager",
    "mee_manager",
]
