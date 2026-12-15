"""
Mark Execution Environment (MEE) - Truthful Expected-Output Validator.
Compares program execution output strictly against trustworthy oracles:
1. Explicit user-provided expected output.
2. Formal test cases and assertions.
3. Independently implemented reference solutions.
4. Mathematically derived oracles.
5. Established algebraic or structural invariants.

CRITICAL INVARIANT: Mark must NEVER invent expected output, compare program results against
that invented output, and falsely declare verified success. If no trustworthy expected output
exists, Mark must truthfully state that execution succeeded but correctness has not been fully verified.
"""

from dataclasses import dataclass
import json
import logging
import math
import re
from typing import Any, Dict, List, Optional, Tuple

from backend.execution.schemas import ExpectedSourceType, MEETestCase

logger = logging.getLogger("Mark.MEE.OutputValidator")


@dataclass
class ValidationOutcome:
    all_passed: bool
    verified_status: str  # "VERIFIED_CORRECT", "EXECUTED_SUCCESS", "OUTPUT_MISMATCH"
    test_cases: List[MEETestCase]
    summary_message: str
    has_trustworthy_oracle: bool


class ExpectedOutputValidator:
    """Validates actual program stdout against trustworthy expected outputs."""

    @classmethod
    def compare_outputs(
        cls,
        actual: str,
        expected: str,
        tolerance: float = 1e-4,
    ) -> Tuple[bool, str]:
        """
        Compares actual output with expected output.
        Supports:
        - Numerical comparisons with floating-point tolerance.
        - JSON structured equivalency.
        - String normalization (ignoring platform line endings CRLF vs LF and trailing spaces).
        """
        act_clean = actual.strip().replace("\r\n", "\n")
        exp_clean = expected.strip().replace("\r\n", "\n")

        # 1. Exact string match
        if act_clean == exp_clean:
            return True, ""

        # 2. Numeric comparison (e.g. "3.14159" vs "3.1416")
        try:
            val_act = float(act_clean)
            val_exp = float(exp_clean)
            diff = abs(val_act - val_exp)
            rel_diff = diff / max(abs(val_exp), 1e-9)
            if diff <= tolerance or rel_diff <= tolerance:
                return True, ""
            return False, f"Numeric mismatch: expected {val_exp}, got {val_act} (diff={diff:.6f})"
        except ValueError:
            pass

        # 3. JSON structural comparison
        if (exp_clean.startswith("{") and exp_clean.endswith("}")) or (exp_clean.startswith("[") and exp_clean.endswith("]")):
            try:
                j_act = json.loads(act_clean)
                j_exp = json.loads(exp_clean)
                if j_act == j_exp:
                    return True, ""
                return False, "Structured JSON contents do not match expected object structure."
            except Exception:
                pass

        # 4. Multi-line whitespace normalized comparison
        act_lines = [l.strip() for l in act_clean.splitlines() if l.strip()]
        exp_lines = [l.strip() for l in exp_clean.splitlines() if l.strip()]
        if act_lines == exp_lines:
            return True, ""

        return False, f"Output mismatch:\nExpected: {exp_clean[:200]}\nActual:   {act_clean[:200]}"

    def validate_test_cases(
        self,
        actual_stdout: str,
        test_cases: Optional[List[MEETestCase]] = None,
    ) -> ValidationOutcome:
        """
        Validates execution stdout across all test cases.
        If no test cases with trustworthy expected outputs exist, returns EXECUTED_SUCCESS
        with an explicit disclaimer that correctness was not independently verified.
        """
        if not test_cases:
            # No expected output provided: execution ran, but not verified against an oracle
            return ValidationOutcome(
                all_passed=True,
                verified_status="EXECUTED_SUCCESS",
                test_cases=[],
                summary_message="Program executed successfully (Exit code 0). No expected output or test suite was provided to verify output correctness.",
                has_trustworthy_oracle=False,
            )

        has_oracle = any(
            t.expected_output is not None and t.expected_source != ExpectedSourceType.NONE_SPECIFIED
            for t in test_cases
        )

        all_ok = True
        evaluated_cases: List[MEETestCase] = []

        for tc in test_cases:
            c_copy = MEETestCase(
                name=tc.name,
                stdin=tc.stdin,
                expected_output=tc.expected_output,
                expected_source=tc.expected_source,
                tolerance=tc.tolerance,
                actual_output=actual_stdout.strip(),
            )

            if tc.expected_output is not None:
                passed, err = self.compare_outputs(
                    actual=actual_stdout,
                    expected=tc.expected_output,
                    tolerance=tc.tolerance,
                )
                c_copy.passed = passed
                c_copy.error_message = err
                if not passed:
                    all_ok = False
            else:
                c_copy.passed = True

            evaluated_cases.append(c_copy)

        if not has_oracle:
            return ValidationOutcome(
                all_passed=True,
                verified_status="EXECUTED_SUCCESS",
                test_cases=evaluated_cases,
                summary_message="Execution succeeded without errors. No authoritative expected output was supplied.",
                has_trustworthy_oracle=False,
            )

        if all_ok:
            return ValidationOutcome(
                all_passed=True,
                verified_status="VERIFIED_CORRECT",
                test_cases=evaluated_cases,
                summary_message="All test cases passed and match expected oracle output.",
                has_trustworthy_oracle=True,
            )
        else:
            return ValidationOutcome(
                all_passed=False,
                verified_status="OUTPUT_MISMATCH",
                test_cases=evaluated_cases,
                summary_message="One or more test outputs failed to match expected oracle results.",
                has_trustworthy_oracle=True,
            )


output_validator = ExpectedOutputValidator()
