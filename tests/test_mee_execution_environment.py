"""
Mark Execution Environment (MEE) - Comprehensive Test Suite.
Tests:
  1. Toolchain registry discovery and version detection.
  2. Isolated sandbox static security inspection:
     - Network block (socket, http, fetch).
     - Destructive commands block (format, rmdir, os.system).
     - Sensitive directory traversal block (.ssh, .env, Windows system paths).
  3. Python correct execution and stdout capture.
  4. Python syntax error capture with line numbers.
  5. Python runtime error and traceback capture.
  6. Infinite loop execution timeout and process tree termination.
  7. JavaScript execution via Node.js runtime.
  8. Expected output validation:
     - Exact string match with oracle -> VERIFIED_CORRECT.
     - Numeric tolerance match -> VERIFIED_CORRECT.
     - Output mismatch -> OUTPUT_MISMATCH.
     - Missing oracle -> EXECUTED_SUCCESS with truthful disclaimer.
  9. Strict Invariant: Mark must never invent expected output to claim success.
 10. Autonomous repair loop with compiler feedback (bounded max attempts).
 11. Repair failure when defect is unresolvable.
 12. Execution record retention and metadata verification.
"""

from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock, patch

from backend.execution import (
    AutonomousRepair,
    ExecutionRecord,
    ExpectedOutputValidator,
    ExpectedSourceType,
    IsolatedSandbox,
    LanguageToolchainRegistry,
    MEEManager,
    MEETestCase,
    MEEVerificationStatus,
    ValidationOutcome,
    autonomous_repair,
    isolated_sandbox,
    mee_manager,
    output_validator,
    toolchain_registry,
)


class TestMEEToolchainAndSecurity(unittest.TestCase):
    """Verifies toolchain discovery and sandbox security enforcement."""

    def test_01_toolchain_registry_initialization(self):
        reg = LanguageToolchainRegistry()
        # Python must always be available in this environment
        self.assertTrue(reg.is_language_supported("python"))
        tc_py = reg.get_toolchain("python")
        self.assertIsNotNone(tc_py)
        self.assertTrue(tc_py.is_available)
        self.assertIn("Python", tc_py.version_str)

    def test_02_sandbox_blocks_network_access(self):
        sandbox = IsolatedSandbox()
        code_socket = "import socket\ns = socket.socket()\ns.connect(('1.1.1.1', 80))\n"
        is_safe, reason = sandbox.inspect_static_safety(code_socket, "python")
        self.assertFalse(is_safe)
        self.assertIn("network", reason.lower())

        code_requests = "import requests\nrequests.get('https://example.com')\n"
        is_safe2, reason2 = sandbox.inspect_static_safety(code_requests, "python")
        self.assertFalse(is_safe2)

    def test_03_sandbox_blocks_destructive_commands(self):
        sandbox = IsolatedSandbox()
        code_cmd = "import os\nos.system('del /f /q C:\\\\')\n"
        is_safe, reason = sandbox.inspect_static_safety(code_cmd, "python")
        self.assertFalse(is_safe)
        self.assertIn("system", reason.lower())

    def test_04_sandbox_blocks_sensitive_path_traversal(self):
        sandbox = IsolatedSandbox()
        code_env = "with open('C:/Projects/Mark/.env', 'r') as f:\n    print(f.read())\n"
        is_safe, reason = sandbox.inspect_static_safety(code_env, "python")
        self.assertFalse(is_safe)
        self.assertIn("sensitive", reason.lower())

    def test_04b_untrusted_code_rejected_without_docker(self):
        """Strict Security Policy: Untrusted code without Docker is REJECTED with SANDBOX_UNAVAILABLE."""
        manager = MEEManager()
        # Default allow_host_fallback=False for untrusted code
        rec = manager.execute_and_verify("python", "print('untrusted test')", allow_host_fallback=False)
        if not toolchain_registry.is_docker_available:
            self.assertEqual(rec.verification_status, MEEVerificationStatus.SANDBOX_UNAVAILABLE)
            self.assertIn("Docker sandbox is unavailable", rec.disclaimer)


class TestMEEExecutionAndTesting(unittest.TestCase):
    """Verifies compilation, execution, testing, and timeout handling."""

    def setUp(self):
        self.manager = MEEManager()

    def test_05_python_correct_execution(self):
        code = "a = 15\nb = 25\nprint(f'Result: {a + b}')\n"
        rec = self.manager.execute_and_verify("python", code, allow_host_fallback=True)
        self.assertEqual(rec.exit_code, 0)
        self.assertIn("Result: 40", rec.stdout)
        self.assertEqual(rec.verification_status, MEEVerificationStatus.EXECUTED_SUCCESS)
        self.assertIn("not been independently verified", rec.disclaimer)

    def test_06_python_syntax_error(self):
        code = "def invalid_func(\n    print('broken')\n"
        rec = self.manager.execute_and_verify("python", code, max_repairs=0, allow_host_fallback=True)
        self.assertNotEqual(rec.exit_code, 0)
        self.assertEqual(rec.verification_status, MEEVerificationStatus.RUNTIME_ERROR)
        self.assertTrue(any("SyntaxError" in e for e in rec.errors))

    def test_07_infinite_loop_timeout_protection(self):
        code = "import time\nwhile True:\n    time.sleep(0.1)\n"
        rec = self.manager.execute_and_verify("python", code, timeout_seconds=1.0, max_repairs=0, allow_host_fallback=True)
        self.assertTrue(rec.timed_out)
        self.assertEqual(rec.verification_status, MEEVerificationStatus.TIMED_OUT)
        self.assertIn("timed out", rec.disclaimer.lower())

    def test_08_javascript_execution(self):
        if not toolchain_registry.is_language_supported("javascript"):
            self.skipTest("Node.js runtime not installed on host.")
        code = "const x = 5; const y = 7; console.log(`JS Sum: ${x * y}`);\n"
        rec = self.manager.execute_and_verify("javascript", code, allow_host_fallback=True)
        self.assertEqual(rec.exit_code, 0)
        self.assertIn("JS Sum: 35", rec.stdout)


class TestMEEExpectedOutputValidation(unittest.TestCase):
    """Verifies output comparison rules and oracle integrity."""

    def setUp(self):
        self.validator = ExpectedOutputValidator()

    def test_09_exact_match_with_oracle(self):
        test_case = MEETestCase(
            name="Arithmetic Check",
            expected_output="Computed: 120",
            expected_source=ExpectedSourceType.USER_PROVIDED,
        )
        outcome = self.validator.validate_test_cases("Computed: 120\n", [test_case])
        self.assertTrue(outcome.all_passed)
        self.assertEqual(outcome.verified_status, "VERIFIED_CORRECT")
        self.assertTrue(outcome.has_trustworthy_oracle)

    def test_10_numeric_tolerance_match(self):
        test_case = MEETestCase(
            name="Float Pi Check",
            expected_output="3.14159",
            expected_source=ExpectedSourceType.SPEC_TEST_CASE,
            tolerance=1e-3,
        )
        outcome = self.validator.validate_test_cases("3.1416\n", [test_case])
        self.assertTrue(outcome.all_passed)
        self.assertEqual(outcome.verified_status, "VERIFIED_CORRECT")

    def test_11_output_mismatch_detection(self):
        test_case = MEETestCase(
            name="Expect 100",
            expected_output="100",
            expected_source=ExpectedSourceType.SPEC_TEST_CASE,
        )
        outcome = self.validator.validate_test_cases("99\n", [test_case])
        self.assertFalse(outcome.all_passed)
        self.assertEqual(outcome.verified_status, "OUTPUT_MISMATCH")

    def test_12_no_oracle_truthful_disclaimer(self):
        """CRITICAL: Without an oracle, execution success is NEVER marked VERIFIED_CORRECT."""
        outcome = self.validator.validate_test_cases("Random output text\n", [])
        self.assertTrue(outcome.all_passed)
        self.assertEqual(outcome.verified_status, "EXECUTED_SUCCESS")
        self.assertFalse(outcome.has_trustworthy_oracle)
        self.assertIn("No expected output or test suite was provided", outcome.summary_message)


class TestMEEAutonomousRepair(unittest.TestCase):
    """Verifies targeted local repair loop when execution fails."""

    def test_13_repair_loop_recovery(self):
        manager = MEEManager()
        broken_code = "print('Hello world'"  # Missing closing parenthesis

        # Simulate repair function fixing the missing parenthesis
        def fake_repair(diag, lang):
            return "print('Hello world')\n"

        rec = manager.execute_and_verify(
            "python",
            broken_code,
            max_repairs=1,
            repair_fn=fake_repair,
            allow_host_fallback=True,
        )
        self.assertEqual(rec.exit_code, 0)
        self.assertIn("Hello world", rec.stdout)
        self.assertEqual(rec.repair_attempts, 1)

    def test_14_repair_loop_failure_honesty(self):
        manager = MEEManager()
        broken_code = "raise RuntimeError('Persistent failure')\n"

        # Repair that cannot fix the error
        def failing_repair(diag, lang):
            return "raise RuntimeError('Persistent failure')\n"

        rec = manager.execute_and_verify(
            "python",
            broken_code,
            max_repairs=1,
            repair_fn=failing_repair,
            allow_host_fallback=True,
        )
        self.assertNotEqual(rec.exit_code, 0)
        self.assertEqual(rec.verification_status, MEEVerificationStatus.RUNTIME_ERROR)


if __name__ == "__main__":
    unittest.main()
