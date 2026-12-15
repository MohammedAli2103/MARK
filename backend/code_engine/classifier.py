"""
Intelligent Error Classification & Diagnostic Evidence Collector for Mark.
Categorizes compiler, static analysis, runtime, and algorithmic failures into standard taxonomies,
preserving exact line numbers, compiler diagnostics, and reproducible test failure evidence.
"""

from dataclasses import dataclass, field
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

from backend.code_engine.models import TestResult, VerificationStatus

logger = logging.getLogger("Mark.ErrorClassifier")


@dataclass
class DiagnosticReport:
    category: VerificationStatus
    summary: str
    detailed_lines: List[str] = field(default_factory=list)
    line_number: Optional[int] = None
    column_number: Optional[int] = None
    raw_stderr: str = ""
    failing_tests: List[Dict[str, Any]] = field(default_factory=list)
    suggested_action: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "category": self.category.value,
            "summary": self.summary,
            "detailed_lines": self.detailed_lines,
            "line_number": self.line_number,
            "column_number": self.column_number,
            "raw_stderr": self.raw_stderr,
            "failing_tests": self.failing_tests,
            "suggested_action": self.suggested_action,
        }

    def format_diagnostic_prompt(self, code: str, language: str) -> str:
        """Constructs rich, factual evidence for the LLM repair model."""
        prompt_lines = [
            f"The following {language.upper()} code failed verification with category '{self.category.value}':",
            f"```{language}",
            code,
            "```",
            "",
            "### Verification Diagnostic Evidence:",
            f"- Error Summary: {self.summary}",
        ]
        if self.line_number:
            prompt_lines.append(f"- Line Number: {self.line_number}")
        if self.detailed_lines:
            prompt_lines.append("- Details:")
            for d in self.detailed_lines[:6]:
                prompt_lines.append(f"  * {d}")
        if self.failing_tests:
            prompt_lines.append("- Failed Test Cases:")
            for t in self.failing_tests:
                prompt_lines.append(f"  * Test '{t.get('name')}': Input: '{t.get('input_val')}' | Expected: '{t.get('expected')}' | Got: '{t.get('actual')}'")
        if self.raw_stderr:
            prompt_lines.append("")
            prompt_lines.append("### Compiler / Runtime Output:")
            prompt_lines.append(f"```\n{self.raw_stderr.strip()[:1000]}\n```")

        prompt_lines.append("")
        prompt_lines.append("Please repair the code to eliminate these exact errors. Maintain clean, standalone, verifiable code. Return only the raw corrected code block.")
        return "\n".join(prompt_lines)


class ErrorClassifier:
    """Classifies verification errors into actionable diagnostic categories."""

    def classify(
        self,
        language: str,
        errors: List[str],
        stderr: str = "",
        stdout: str = "",
        exit_code: Optional[int] = None,
        test_results: Optional[List[TestResult]] = None,
        timed_out: bool = False,
    ) -> DiagnosticReport:
        """Analyzes error signatures, outputs, and test results to classify root failure."""
        combined_text = "\n".join(errors) + "\n" + stderr
        lang = language.lower()

        # 1. Timeout
        if timed_out or "timed out" in combined_text.lower():
            return DiagnosticReport(
                category=VerificationStatus.TIMED_OUT,
                summary="Execution exceeded time limit (potential infinite loop or excessive computation).",
                raw_stderr=stderr,
                suggested_action="Ensure loops terminate and base cases exist for recursive functions.",
            )

        # 2. Corrupted Operators / Syntax Error
        if any("corrupted operator" in e.lower() or "malformed" in e.lower() for e in errors):
            return DiagnosticReport(
                category=VerificationStatus.SYNTAX_ERROR,
                summary="Malformed or corrupted operator detected (e.g. '/= NULL' or '/>').",
                detailed_lines=errors,
                raw_stderr=stderr,
                suggested_action="Replace corrupted operators with standard C/C++ tokens ('!= NULL', '->').",
            )

        # 3. Delimiter balance error
        if any("delimiter" in e.lower() for e in errors):
            line_m = re.search(r"line\s+(\d+)", combined_text, re.I)
            l_no = int(line_m.group(1)) if line_m else None
            return DiagnosticReport(
                category=VerificationStatus.SYNTAX_ERROR,
                summary="Unbalanced or mismatched delimiters ({}, (), []).",
                detailed_lines=errors,
                line_number=l_no,
                raw_stderr=stderr,
                suggested_action="Verify all open braces and parentheses are properly closed.",
            )

        # 4. Compilation error
        if "compilation error" in combined_text.lower() or "error:" in combined_text.lower():
            line_m = re.search(r":(\d+):(?:\d+:)?\s*error:", combined_text)
            l_no = int(line_m.group(1)) if line_m else None
            return DiagnosticReport(
                category=VerificationStatus.COMPILATION_ERROR,
                summary="Compiler failed with fatal syntax/type errors.",
                detailed_lines=[l.strip() for l in combined_text.splitlines() if "error:" in l][:4],
                line_number=l_no,
                raw_stderr=stderr,
                suggested_action="Fix type declarations, missing includes, or function signatures.",
            )

        # 5. Memory error (Segmentation fault / SIGSEGV)
        if any(term in combined_text.lower() for term in ("segmentation fault", "sigsegv", "nullpointerexception", "heap-buffer-overflow")):
            return DiagnosticReport(
                category=VerificationStatus.MEMORY_ERROR,
                summary="Memory access violation (Segmentation fault or NullPointerException).",
                raw_stderr=stderr,
                suggested_action="Verify pointer bounds, validate NULL checks before dereferencing, and check dynamic allocations.",
            )

        # 6. Test Assertion / Logic Failure
        failing_tests = [t.to_dict() for t in (test_results or []) if not t.passed]
        if failing_tests:
            return DiagnosticReport(
                category=VerificationStatus.LOGIC_ERROR,
                summary=f"{len(failing_tests)} test case(s) produced incorrect output (algorithm logic defect).",
                failing_tests=failing_tests,
                raw_stderr=stderr,
                suggested_action="Correct algorithm branching and state updates to produce expected outputs.",
            )

        # 7. Runtime error
        if exit_code is not None and exit_code != 0:
            return DiagnosticReport(
                category=VerificationStatus.RUNTIME_ERROR,
                summary=f"Program terminated abnormally with non-zero exit code ({exit_code}).",
                detailed_lines=errors,
                raw_stderr=stderr,
                suggested_action="Check unhandled exceptions, zero divisions, or invalid array indices.",
            )

        return DiagnosticReport(
            category=VerificationStatus.FAILED,
            summary="Verification failed.",
            detailed_lines=errors,
            raw_stderr=stderr,
        )


# Global singleton instance
error_classifier = ErrorClassifier()
