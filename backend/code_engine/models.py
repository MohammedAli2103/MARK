"""
Data models and contracts for Mark's shared Code Execution and Verification Engine.
"""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
import hashlib
from typing import Any, Dict, List, Optional


class VerificationStatus(str, Enum):
    # Backward compatible statuses
    GENERATED_UNVERIFIED = "generated_unverified"
    SYNTAX_CHECKED = "syntax_checked"
    EXECUTED_SUCCESS = "executed_success"
    TESTS_PASSED = "tests_passed"
    SYNTAX_ERROR = "syntax_error"
    COMPILE_ERROR = "compile_error"
    RUNTIME_ERROR = "runtime_error"
    TIMED_OUT = "timed_out"
    BLOCKED_UNSAFE = "blocked_unsafe"
    REQUIRES_PERMISSION = "requires_permission"
    MISSING_TOOLCHAIN = "missing_toolchain"

    # Standard High-Level Verification Statuses (Phase 15)
    VERIFIED = "verified"
    PARTIALLY_VERIFIED = "partially_verified"
    FAILED = "failed"
    UNVERIFIED = "unverified"
    CANCELLED = "cancelled"

    # Granular Error Classifications (Phase 8)
    LOGIC_ERROR = "logic_error"
    TYPE_ERROR = "type_error"
    TEST_FAILURE = "test_failure"
    MEMORY_ERROR = "memory_error"
    SECURITY_WARNING = "security_warning"
    API_MISMATCH = "api_mismatch"
    DEPRECATED_API = "deprecated_api"
    RESOURCE_LIMIT = "resource_limit"
    PROVIDER_UNAVAILABLE = "provider_unavailable"
    DOCUMENTATION_UNAVAILABLE = "documentation_unavailable"
    VERIFICATION_INCOMPLETE = "verification_incomplete"


@dataclass
class TestCase:
    name: str
    input_stdin: str = ""
    expected_stdout: str = ""
    description: str = ""
    is_edge_case: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "input_stdin": self.input_stdin,
            "expected_stdout": self.expected_stdout,
            "description": self.description,
            "is_edge_case": self.is_edge_case,
        }


@dataclass
class TestResult:
    name: str
    passed: bool
    input_val: str = ""
    expected: str = ""
    actual: str = ""
    error: str = ""
    duration_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "passed": self.passed,
            "input_val": self.input_val,
            "expected": self.expected,
            "actual": self.actual,
            "error": self.error,
            "duration_ms": round(self.duration_ms, 2),
        }


@dataclass
class CodeBlock:
    code: str
    language: str
    raw_tag: str = ""
    source: str = "chat"
    id: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "language": self.language,
            "raw_tag": self.raw_tag,
            "source": self.source,
            "code": self.code,
        }

    @property
    def source_hash(self) -> str:
        norm = "\n".join(line.rstrip() for line in self.code.strip().splitlines())
        return hashlib.sha256(norm.encode("utf-8")).hexdigest()


@dataclass
class VerificationResult:
    valid: bool
    status: VerificationStatus
    language: str
    toolchain_used: str = ""
    toolchain_version: str = ""
    runnable_status: bool = False
    exit_code: Optional[int] = None
    duration_ms: float = 0.0
    stdout: str = ""
    stderr: str = ""
    tests: List[TestResult] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    doc_references: List[Dict[str, str]] = field(default_factory=list)
    source_hash: str = ""
    execution_provider: str = "local"
    disclaimer: str = (
        "Execution verifies syntax and behavior on sample inputs; "
        "does not prove mathematical or production correctness for all inputs."
    )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "valid": self.valid,
            "status": self.status.value if isinstance(self.status, VerificationStatus) else str(self.status),
            "language": self.language,
            "toolchain_used": self.toolchain_used,
            "toolchain_version": self.toolchain_version,
            "runnable_status": self.runnable_status,
            "exit_code": self.exit_code,
            "duration_ms": round(self.duration_ms, 2),
            "stdout": self.stdout,
            "stderr": self.stderr,
            "tests": [t.to_dict() for t in self.tests],
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "doc_references": list(self.doc_references),
            "source_hash": self.source_hash,
            "execution_provider": self.execution_provider,
            "disclaimer": self.disclaimer,
        }

    def format_badge_text(self) -> str:
        """Returns a concise one-line badge for display in chat or PDF footers."""
        v_name = f"{self.language.upper()}"
        if self.toolchain_version:
            v_name += f" ({self.toolchain_version})"

        if self.status in (VerificationStatus.TESTS_PASSED, VerificationStatus.VERIFIED):
            p_count = sum(1 for t in self.tests if t.passed)
            t_total = len(self.tests)
            test_str = f"Verified & Passed {p_count} test(s)" if t_total > 0 else "Verified"
            return f"[PASSED] {v_name} | {test_str} ({self.duration_ms:.1f}ms) [{self.execution_provider}]"
        elif self.status == VerificationStatus.EXECUTED_SUCCESS:
            return f"[VERIFIED] {v_name} | Executed successfully ({self.duration_ms:.1f}ms) [{self.execution_provider}]"
        elif self.status == VerificationStatus.PARTIALLY_VERIFIED:
            return f"[PARTIALLY VERIFIED] {v_name} | Partial checks passed ({self.toolchain_used})"
        elif self.status == VerificationStatus.SYNTAX_CHECKED:
            return f"[SYNTAX OK] {v_name} | Syntax validated ({self.toolchain_used})"
        elif self.status == VerificationStatus.BLOCKED_UNSAFE:
            return f"[BLOCKED] {v_name} | Blocked by security sandbox: unsafe operation"
        elif self.status == VerificationStatus.REQUIRES_PERMISSION:
            return f"[REQUIRES PERMISSION] {v_name} | Execution requires explicit permission"
        elif self.status == VerificationStatus.MISSING_TOOLCHAIN:
            return f"[UNCOMPILED - NO HOST COMPILER] {v_name} | Toolchain not installed ({self.toolchain_used})"
        elif self.status == VerificationStatus.TIMED_OUT:
            return f"[TIMEOUT] {v_name} | Execution timed out"
        elif self.status == VerificationStatus.COMPILE_ERROR:
            return f"[COMPILE ERROR] {v_name} | Compilation failed"
        elif self.status == VerificationStatus.SYNTAX_ERROR:
            return f"[SYNTAX ERROR] {v_name} | Syntax error"
        elif self.status == VerificationStatus.RUNTIME_ERROR:
            return f"[RUNTIME ERROR] {v_name} | Runtime error (exit code {self.exit_code})"
        elif self.status == VerificationStatus.TEST_FAILURE:
            return f"[TEST FAILURE] {v_name} | Tests failed"
        elif self.status == VerificationStatus.CANCELLED:
            return f"[CANCELLED] {v_name} | Verification cancelled by user"
        else:
            return f"[UNVERIFIED] {v_name} | Generated"

    def format_badge_html(self) -> str:
        """Returns HTML markup for WeasyPrint PDF and web HUD presentation."""
        b_class = "badge-unverified"
        icon = "&#9432;"
        label = "Generated"

        if self.status in (VerificationStatus.TESTS_PASSED, VerificationStatus.VERIFIED, VerificationStatus.EXECUTED_SUCCESS):
            b_class = "badge-success"
            icon = "&#10003;"
            label = "Executed & Verified" if self.status in (VerificationStatus.TESTS_PASSED, VerificationStatus.VERIFIED) else "Executed Successfully"
        elif self.status == VerificationStatus.PARTIALLY_VERIFIED:
            b_class = "badge-syntax"
            icon = "&#9432;"
            label = "Partially Verified"
        elif self.status == VerificationStatus.SYNTAX_CHECKED:
            b_class = "badge-syntax"
            icon = "&#10003;"
            label = "Syntax Validated"
        elif self.status in (VerificationStatus.BLOCKED_UNSAFE, VerificationStatus.REQUIRES_PERMISSION):
            b_class = "badge-blocked"
            icon = "&#9888;"
            label = "Security Sandbox Gate"
        elif self.status == VerificationStatus.MISSING_TOOLCHAIN:
            b_class = "badge-missing"
            icon = "&#9432;"
            label = "Toolchain Missing"
        elif self.status == VerificationStatus.CANCELLED:
            b_class = "badge-blocked"
            icon = "&#9888;"
            label = "Cancelled"
        elif self.status in (
            VerificationStatus.COMPILE_ERROR,
            VerificationStatus.SYNTAX_ERROR,
            VerificationStatus.RUNTIME_ERROR,
            VerificationStatus.TIMED_OUT,
            VerificationStatus.TEST_FAILURE,
            VerificationStatus.FAILED,
        ):
            b_class = "badge-error"
            icon = "&#10007;"
            label = "Verification Failed"

        tc_info = self.toolchain_version or self.toolchain_used or self.language
        prov_info = f" via {self.execution_provider}" if self.execution_provider else ""
        dur_str = f" &bull; {self.duration_ms:.1f}ms" if self.duration_ms > 0 else ""
        return (
            f'<div class="code-verification-pill {b_class}">'
            f'<span class="pill-icon">{icon}</span> '
            f'<span class="pill-label">{label}</span> '
            f'<span class="pill-meta">({tc_info}{prov_info}{dur_str})</span>'
            f'</div>'
        )


@dataclass
class CodeArtifact:
    """Immutable, content-addressable verified code artifact."""
    artifact_id: str
    source_hash: str
    language: str
    code: str
    version: int = 1
    test_suite: List[Dict[str, Any]] = field(default_factory=list)
    static_analysis: Dict[str, Any] = field(default_factory=dict)
    doc_references: List[Dict[str, str]] = field(default_factory=list)
    verification_report: Optional[Dict[str, Any]] = None
    toolchain_info: str = ""
    final_status: VerificationStatus = VerificationStatus.UNVERIFIED
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    modified_at: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "artifact_id": self.artifact_id,
            "source_hash": self.source_hash,
            "language": self.language,
            "code": self.code,
            "version": self.version,
            "test_suite": self.test_suite,
            "static_analysis": self.static_analysis,
            "doc_references": self.doc_references,
            "verification_report": self.verification_report,
            "toolchain_info": self.toolchain_info,
            "final_status": self.final_status.value if isinstance(self.final_status, VerificationStatus) else str(self.final_status),
            "created_at": self.created_at,
            "modified_at": self.modified_at,
        }


@dataclass
class VerificationJob:
    """Full lifecycle tracking for an individual code verification task."""
    job_id: str
    language: str
    original_code: str
    normalized_code: str
    source_hash: str
    test_cases: List[TestCase] = field(default_factory=list)
    compiler_info: Dict[str, Any] = field(default_factory=dict)
    execution_provider: str = "none"
    results: List[TestResult] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    static_analysis: Dict[str, Any] = field(default_factory=dict)
    doc_references: List[Dict[str, str]] = field(default_factory=list)
    repair_attempts: int = 0
    start_time: float = 0.0
    end_time: float = 0.0
    final_status: VerificationStatus = VerificationStatus.UNVERIFIED

    def to_dict(self) -> Dict[str, Any]:
        return {
            "job_id": self.job_id,
            "language": self.language,
            "source_hash": self.source_hash,
            "test_cases": [t.to_dict() for t in self.test_cases],
            "compiler_info": self.compiler_info,
            "execution_provider": self.execution_provider,
            "results": [r.to_dict() for r in self.results],
            "errors": self.errors,
            "warnings": self.warnings,
            "static_analysis": self.static_analysis,
            "doc_references": self.doc_references,
            "repair_attempts": self.repair_attempts,
            "duration_ms": round((self.end_time - self.start_time) * 1000, 2) if self.end_time > self.start_time else 0.0,
            "final_status": self.final_status.value if isinstance(self.final_status, VerificationStatus) else str(self.final_status),
        }
