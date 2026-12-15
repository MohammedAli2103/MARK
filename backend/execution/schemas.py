"""
Mark Execution Environment (MEE) - Execution Data Models and Schemas.
Stores complete execution records, source files, compiler commands, output comparison,
and verification status.
"""

from dataclasses import dataclass, field
from enum import Enum
import time
from typing import Any, Dict, List, Optional


class MEEVerificationStatus(str, Enum):
    VERIFIED_CORRECT = "VERIFIED_CORRECT"
    EXECUTED_SUCCESS = "EXECUTED_SUCCESS"
    OUTPUT_MISMATCH = "OUTPUT_MISMATCH"
    COMPILE_ERROR = "COMPILE_ERROR"
    RUNTIME_ERROR = "RUNTIME_ERROR"
    TIMED_OUT = "TIMED_OUT"
    BLOCKED_UNSAFE = "BLOCKED_UNSAFE"
    TOOLCHAIN_UNAVAILABLE = "TOOLCHAIN_UNAVAILABLE"
    SANDBOX_UNAVAILABLE = "SANDBOX_UNAVAILABLE"
    REPAIR_EXHAUSTED = "REPAIR_EXHAUSTED"


class ExpectedSourceType(str, Enum):
    USER_PROVIDED = "USER_PROVIDED"
    SPEC_TEST_CASE = "SPEC_TEST_CASE"
    REFERENCE_ORACLE = "REFERENCE_ORACLE"
    MATHEMATICAL_INVARIANT = "MATHEMATICAL_INVARIANT"
    NONE_SPECIFIED = "NONE_SPECIFIED"


@dataclass
class MEETestCase:
    name: str
    stdin: str = ""
    expected_output: Optional[str] = None
    expected_source: ExpectedSourceType = ExpectedSourceType.NONE_SPECIFIED
    tolerance: float = 1e-4
    passed: bool = False
    actual_output: str = ""
    error_message: str = ""
    duration_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "stdin": self.stdin,
            "expected_output": self.expected_output,
            "expected_source": self.expected_source.value,
            "passed": self.passed,
            "actual_output": self.actual_output,
            "error_message": self.error_message,
            "duration_ms": round(self.duration_ms, 2),
        }


@dataclass
class ExecutionRecord:
    """Complete forensic record of a program compilation and execution run."""
    run_id: str
    language: str
    source_code: str
    files: Dict[str, str] = field(default_factory=dict)
    compiler_or_runtime_version: str = ""
    compile_command: Optional[List[str]] = None
    execute_command: Optional[List[str]] = None
    exit_code: int = 0
    stdout: str = ""
    stderr: str = ""
    duration_ms: float = 0.0
    memory_peak_mb: float = 0.0
    timed_out: bool = False
    test_cases: List[MEETestCase] = field(default_factory=list)
    verification_status: MEEVerificationStatus = MEEVerificationStatus.EXECUTED_SUCCESS
    isolation_mode: str = "local_sandbox"  # "docker" or "local_sandbox"
    repair_attempts: int = 0
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    disclaimer: str = ""
    created_at: float = field(default_factory=time.time)

    @property
    def all_tests_passed(self) -> bool:
        return bool(self.test_cases) and all(t.passed for t in self.test_cases)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "run_id": self.run_id,
            "language": self.language,
            "version": self.compiler_or_runtime_version,
            "compile_command": self.compile_command,
            "execute_command": self.execute_command,
            "exit_code": self.exit_code,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "duration_ms": round(self.duration_ms, 2),
            "timed_out": self.timed_out,
            "test_cases": [t.to_dict() for t in self.test_cases],
            "verification_status": self.verification_status.value,
            "isolation_mode": self.isolation_mode,
            "repair_attempts": self.repair_attempts,
            "errors": self.errors,
            "disclaimer": self.disclaimer,
        }
