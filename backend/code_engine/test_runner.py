"""
Automated Test Case Generation & Execution Runner for Mark.
Derives algorithm-specific test suites (BST, sorting, math, data structures),
synthesizes edge cases, and verifies runtime outputs against expected behavior.
"""

from dataclasses import dataclass
import json
import logging
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

from backend.code_engine.models import TestCase, TestResult, VerificationStatus

logger = logging.getLogger("Mark.TestRunner")


class TestRunner:
    """Generates and executes comprehensive test suites for algorithm implementations."""

    def derive_test_cases(self, code: str, language: str, prompt: str = "") -> List[TestCase]:
        """
        Derives targeted test cases based on prompt keywords, code signatures, and algorithmic patterns.
        """
        lower_prompt = (prompt + " " + code).lower()
        test_cases: List[TestCase] = []

        # 1. Binary Search Tree (BST) pattern
        if "binary search tree" in lower_prompt or "bst" in lower_prompt:
            test_cases.extend(self._get_bst_test_cases())

        # 2. Sorting algorithm pattern (Merge sort, Quicksort, Bubble sort)
        elif any(s in lower_prompt for s in ("sort", "merge sort", "quicksort", "bubble sort")):
            test_cases.extend(self._get_sorting_test_cases())

        # 3. Queue / Stack data structure pattern
        elif "queue" in lower_prompt:
            test_cases.extend(self._get_queue_test_cases())
        elif "stack" in lower_prompt:
            test_cases.extend(self._get_stack_test_cases())

        # 4. Math / Fibonacci / Factorial pattern
        elif "fibonacci" in lower_prompt:
            test_cases.extend(self._get_fibonacci_test_cases())
        elif "factorial" in lower_prompt:
            test_cases.extend(self._get_factorial_test_cases())

        # 5. Generic boundary tests if no specific algorithm identified
        if not test_cases:
            test_cases.append(TestCase(name="Smoke Test Execution", input_stdin="", expected_stdout=""))

        return test_cases

    def _get_bst_test_cases(self) -> List[TestCase]:
        """Comprehensive suite for Binary Search Tree operations (insert, search, delete, traversals)."""
        return [
            TestCase(
                name="BST: Insertion & In-Order Traversal",
                input_stdin="insert 50\ninsert 30\ninsert 20\ninsert 40\ninsert 70\ninsert 60\ninsert 80\ninorder\nexit\n",
                expected_stdout="20 30 40 50 60 70 80",
                description="Verify in-order traversal produces sorted sequence of elements.",
            ),
            TestCase(
                name="BST: Search Existing Key",
                input_stdin="insert 50\ninsert 30\ninsert 70\nsearch 30\nexit\n",
                expected_stdout="found",
                description="Search for key present in tree.",
            ),
            TestCase(
                name="BST: Search Missing Key",
                input_stdin="insert 50\ninsert 30\ninsert 70\nsearch 99\nexit\n",
                expected_stdout="not found",
                description="Search for key absent in tree.",
                is_edge_case=True,
            ),
            TestCase(
                name="BST: Delete Leaf Node",
                input_stdin="insert 50\ninsert 30\ninsert 20\ndelete 20\ninorder\nexit\n",
                expected_stdout="30 50",
                description="Delete node with zero children.",
            ),
            TestCase(
                name="BST: Delete Node With Two Children",
                input_stdin="insert 50\ninsert 30\ninsert 70\ninsert 60\ninsert 80\ndelete 70\ninorder\nexit\n",
                expected_stdout="30 50 60 80",
                description="Delete node with two children, ensuring in-order successor replacement.",
            ),
            TestCase(
                name="BST: Delete Root Node",
                input_stdin="insert 50\ninsert 30\ninsert 70\ndelete 50\ninorder\nexit\n",
                expected_stdout="30 70",
                description="Delete root node of tree.",
                is_edge_case=True,
            ),
        ]

    def _get_sorting_test_cases(self) -> List[TestCase]:
        """Comprehensive suite for sorting algorithms."""
        return [
            TestCase(
                name="Sort: Mixed Array",
                input_stdin="5\n64 25 12 22 11\n",
                expected_stdout="11 12 22 25 64",
                description="Standard unsorted array.",
            ),
            TestCase(
                name="Sort: Already Sorted Array",
                input_stdin="5\n1 2 3 4 5\n",
                expected_stdout="1 2 3 4 5",
                description="Array in ascending order.",
                is_edge_case=True,
            ),
            TestCase(
                name="Sort: Reverse Sorted Array",
                input_stdin="5\n5 4 3 2 1\n",
                expected_stdout="1 2 3 4 5",
                description="Array in descending order.",
            ),
            TestCase(
                name="Sort: Array with Duplicates",
                input_stdin="6\n5 2 8 5 2 8\n",
                expected_stdout="2 2 5 5 8 8",
                description="Array with duplicate and repeated values.",
                is_edge_case=True,
            ),
            TestCase(
                name="Sort: Array with Negative Numbers",
                input_stdin="5\n-5 10 -2 0 3\n",
                expected_stdout="-5 -2 0 3 10",
                description="Array containing negative numbers and zero.",
                is_edge_case=True,
            ),
            TestCase(
                name="Sort: Single Element",
                input_stdin="1\n42\n",
                expected_stdout="42",
                description="Array with a single element.",
                is_edge_case=True,
            ),
        ]

    def _get_queue_test_cases(self) -> List[TestCase]:
        return [
            TestCase(
                name="Queue: Enqueue and Dequeue FIFO",
                input_stdin="enqueue 10\nenqueue 20\ndequeue\nenqueue 30\ndequeue\nexit\n",
                expected_stdout="10\n20",
                description="Verify FIFO ordering.",
            )
        ]

    def _get_stack_test_cases(self) -> List[TestCase]:
        return [
            TestCase(
                name="Stack: Push and Pop LIFO",
                input_stdin="push 10\npush 20\npop\npop\nexit\n",
                expected_stdout="20\n10",
                description="Verify LIFO ordering.",
            )
        ]

    def _get_fibonacci_test_cases(self) -> List[TestCase]:
        return [
            TestCase(name="Fibonacci: Base Case 0", input_stdin="0\n", expected_stdout="0", is_edge_case=True),
            TestCase(name="Fibonacci: Base Case 1", input_stdin="1\n", expected_stdout="1", is_edge_case=True),
            TestCase(name="Fibonacci: Value 7", input_stdin="7\n", expected_stdout="13"),
            TestCase(name="Fibonacci: Value 10", input_stdin="10\n", expected_stdout="55"),
        ]

    def _get_factorial_test_cases(self) -> List[TestCase]:
        return [
            TestCase(name="Factorial: Base Case 0", input_stdin="0\n", expected_stdout="1", is_edge_case=True),
            TestCase(name="Factorial: Base Case 1", input_stdin="1\n", expected_stdout="1", is_edge_case=True),
            TestCase(name="Factorial: Value 5", input_stdin="5\n", expected_stdout="120"),
        ]

    def evaluate_test_output(
        self,
        test_case: TestCase,
        actual_stdout: str,
        actual_stderr: str = "",
        exit_code: int = 0,
    ) -> TestResult:
        """Compares actual execution output against expected output with normalization."""
        s_act = actual_stdout.strip()
        s_exp = test_case.expected_stdout.strip()

        # If no expected output was defined (smoke test), exit_code 0 is pass
        if not s_exp:
            passed = (exit_code == 0)
            return TestResult(
                name=test_case.name,
                passed=passed,
                input_val=test_case.input_stdin,
                expected="[Exit Code 0]",
                actual=f"[Exit Code {exit_code}] {s_act[:100]}",
                error=actual_stderr if not passed else "",
            )

        # Normalize whitespace (spaces, newlines, tabs)
        norm_act = " ".join(s_act.split()).lower()
        norm_exp = " ".join(s_exp.split()).lower()

        # Check either exact match or expected token sequence contained in output
        passed = (norm_exp in norm_act) or (norm_act == norm_exp)

        err_msg = ""
        if not passed:
            err_msg = f"Expected '{s_exp}' in stdout, but got '{s_act[:120]}'"

        return TestResult(
            name=test_case.name,
            passed=passed,
            input_val=test_case.input_stdin,
            expected=s_exp,
            actual=s_act,
            error=err_msg,
        )


# Global singleton instance
test_runner = TestRunner()
