"""
Comprehensive Test Suite for Mark Code Verification & Engineering System.
Validates Tests A through O covering all 15 operational areas of the specification.
"""

import asyncio
from datetime import datetime
import json
import os
from pathlib import Path
import sys
import time
import unittest

# Ensure project root is on sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from backend.code_engine import (
    CodeArtifact,
    CodeBlock,
    CodeVerificationEngine,
    DiagnosticReport,
    DocVerifier,
    ErrorClassifier,
    Judge0Client,
    LocalExecutor,
    RepairCoordinator,
    SecuritySandbox,
    StaticAnalyzer,
    TestCase,
    TestResult,
    TestRunner,
    VerificationJob,
    VerificationResult,
    VerificationStatus,
    code_artifact_store,
    code_engine,
    code_verification_engine,
    doc_verifier,
    error_classifier,
    judge0_client,
    local_executor,
    repair_coordinator,
    static_analyzer,
    test_runner,
)


class TestCodeVerificationSystem(unittest.TestCase):

    # -------------------------------------------------------------------------
    # TEST A: C Verification & Truthful Toolchain Handling
    # -------------------------------------------------------------------------
    def test_a_c_verification_and_toolchain(self):
        print("\n--- Running Test A: C Verification & Toolchain ---")
        valid_c = """
        #include <stdio.h>
        int main() {
            printf("Mark C Verification\\n");
            return 0;
        }
        """
        cb = CodeBlock(code=valid_c, language="c")
        res = code_engine.verify_code_block(cb, execute_if_safe=False)
        self.assertTrue(res.valid, "Valid C code should be structurally valid")

        # Verify truthful reporting when GCC is absent on host and Judge0 is unconfigured
        if not local_executor.is_language_supported_locally("c") and not judge0_client.is_configured_and_enabled():
            self.assertEqual(res.status, VerificationStatus.MISSING_TOOLCHAIN)
            self.assertFalse(res.runnable_status)
            self.assertIn("no host gcc/clang", res.toolchain_used)
        print("Test A Passed: C code structural check and truthful toolchain status verified.")

    # -------------------------------------------------------------------------
    # TEST B: Python Local Execution & Sandboxing
    # -------------------------------------------------------------------------
    def test_b_python_execution_and_sandboxing(self):
        print("\n--- Running Test B: Python Execution ---")
        py_code = """
import sys
line = sys.stdin.read().strip()
if line:
    print(f"Processed: {line.upper()}")
else:
    print("Processed: EMPTY")
"""
        tests = [
            {"stdin": "hello world", "expected": "Processed: HELLO WORLD", "name": "Uppercase conversion"},
            {"stdin": "", "expected": "Processed: EMPTY", "name": "Empty string handling"},
        ]
        res = local_executor.execute_python(py_code, test_inputs=tests)
        self.assertTrue(res.valid, f"Python execution failed: {res.errors}")
        self.assertEqual(res.status, VerificationStatus.TESTS_PASSED)
        self.assertEqual(len(res.tests), 2)
        self.assertTrue(all(t.passed for t in res.tests))
        print("Test B Passed: Python local execution and stdin/stdout test evaluation verified.")

    # -------------------------------------------------------------------------
    # TEST C: C++ Verification & Delimiter Checking
    # -------------------------------------------------------------------------
    def test_c_cpp_verification(self):
        print("\n--- Running Test C: C++ Verification ---")
        cpp_code = """
        #include <iostream>
        #include <vector>
        int main() {
            std::vector<int> v = {1, 2, 3};
            for (auto x : v) {
                std::cout << x << " ";
            }
            std::cout << std::endl;
            return 0;
        }
        """
        cb = CodeBlock(code=cpp_code, language="cpp")
        res = code_engine.verify_code_block(cb, execute_if_safe=False)
        self.assertTrue(res.valid)
        self.assertEqual(res.language, "cpp")
        print("Test C Passed: C++ verification and language mapping verified.")

    # -------------------------------------------------------------------------
    # TEST D: Algorithm Correctness (BST & Sorting Test Suites)
    # -------------------------------------------------------------------------
    def test_d_algorithm_test_derivation(self):
        print("\n--- Running Test D: Algorithm Correctness Test Suites ---")
        bst_cases = test_runner.derive_test_cases("", "c", prompt="Write a Binary Search Tree implementation with all traversals")
        self.assertGreaterEqual(len(bst_cases), 5, "Should derive at least 5 BST operations")
        case_names = [c.name.lower() for c in bst_cases]
        self.assertTrue(any("insertion" in n for n in case_names), "Must include insertion case")
        self.assertTrue(any("search" in n for n in case_names), "Must include search case")
        self.assertTrue(any("delete" in n for n in case_names), "Must include deletion case")

        # Test evaluation logic
        test_case = TestCase(name="BST Search Test", expected_stdout="found key 50")
        good_result = test_runner.evaluate_test_output(test_case, actual_stdout="Tree traversal complete. Found key 50 in tree.")
        self.assertTrue(good_result.passed)

        bad_result = test_runner.evaluate_test_output(test_case, actual_stdout="Tree traversal complete. Key not found.")
        self.assertFalse(bad_result.passed)
        print("Test D Passed: BST test derivation and evaluation logic verified.")

    # -------------------------------------------------------------------------
    # TEST E: Deliberately Corrupted Code Detection
    # -------------------------------------------------------------------------
    def test_e_deliberately_corrupted_code(self):
        print("\n--- Running Test E: Corrupted Code Detection ---")
        corrupted_snippets = [
            ("int* p = NULL; if (p /= NULL) return 1;", "/= NULL operator"),
            ("Node* next; next /> val = 5;", "/> operator"),
            ("if (ptr ->> data == 1) return 0;", "->> operator"),
            ("int x = (5 + 2 * (3 - 1);", "unclosed delimiter"),
        ]
        for snippet, label in corrupted_snippets:
            analysis = static_analyzer.analyze(snippet, "c")
            self.assertFalse(analysis["is_valid"], f"Failed to reject {label}")
            self.assertGreater(len(analysis["errors"]), 0, f"No error reported for {label}")
        print("Test E Passed: Corrupted operators and unbalanced delimiters detected.")

    # -------------------------------------------------------------------------
    # TEST F: Error Classification & Diagnostic Evidence
    # -------------------------------------------------------------------------
    def test_f_error_classification(self):
        print("\n--- Running Test F: Error Classification ---")
        # 1. Corrupted operator
        report_op = error_classifier.classify("c", errors=["Corrupted operator '/= NULL' detected."])
        self.assertEqual(report_op.category, VerificationStatus.SYNTAX_ERROR)
        self.assertIn("corrupted operator", report_op.summary.lower())

        # 2. Logic failure with failing test
        failed_t = TestResult(name="BST Search", passed=False, input_val="search 99", expected="not found", actual="found")
        report_logic = error_classifier.classify("c", errors=[], test_results=[failed_t])
        self.assertEqual(report_logic.category, VerificationStatus.LOGIC_ERROR)
        self.assertIn("logic defect", report_logic.summary)

        # 3. Diagnostic prompt generation
        prompt_text = report_logic.format_diagnostic_prompt("int search() { return 1; }", "c")
        self.assertIn("BST Search", prompt_text)
        self.assertIn("logic_error", prompt_text)
        print("Test F Passed: Diagnostic error classification and evidence generation verified.")

    # -------------------------------------------------------------------------
    # TEST G: Logic Failure Detection
    # -------------------------------------------------------------------------
    def test_g_logic_failure_detection(self):
        print("\n--- Running Test G: Logic Failure Detection ---")
        # Python script with intentional off-by-one algorithmic bug in Fibonacci
        buggy_fib = """
import sys
def fib(n):
    # Intentional logic error: returns n + 1 instead of fib
    return n + 1

val = int(sys.stdin.read().strip())
print(fib(val))
"""
        tests = [
            {"stdin": "5", "expected": "5", "name": "Fibonacci 5"},  # fib(5)=5, but buggy gives 6
        ]
        res = local_executor.execute_python(buggy_fib, test_inputs=tests)
        self.assertFalse(res.valid, "Buggy code should fail test assertion")
        self.assertEqual(res.status, VerificationStatus.TEST_FAILURE)
        self.assertEqual(res.tests[0].passed, False)
        self.assertEqual(res.tests[0].actual, "6")
        self.assertEqual(res.tests[0].expected, "5")
        print("Test G Passed: Logic defect caught and reported accurately.")

    # -------------------------------------------------------------------------
    # TEST H: Judge0 Client Configuration & Handling
    # -------------------------------------------------------------------------
    def test_h_judge0_configuration_and_mock(self):
        print("\n--- Running Test H: Judge0 Configuration & Resilience ---")
        client = Judge0Client(base_url="http://127.0.0.1:2358")
        self.assertEqual(client.get_language_id("c"), 50)
        self.assertEqual(client.get_language_id("python"), 71)
        self.assertEqual(client.get_language_id("java"), 62)

        # Cooldown check on unreachable local server
        client._last_failure_time = time.time()
        self.assertFalse(client.is_configured_and_enabled(), "Should be disabled under cooldown")

        success, resp = client.submit_and_execute("print(1)", "python")
        self.assertFalse(success, "Should fail cleanly during cooldown without network hang")
        self.assertIn("cooldown", resp["error"].lower())
        print("Test H Passed: Judge0 language resolution and circuit-breaker cooldown verified.")

    # -------------------------------------------------------------------------
    # TEST I: Documentation Cross-Check & STM32 Specification
    # -------------------------------------------------------------------------
    def test_i_documentation_verification(self):
        print("\n--- Running Test I: Documentation Cross-Check ---")
        # Code incorrectly using STM32F1 CRL register on STM32F4
        bad_stm32_code = """
        #include "stm32f4xx.h"
        void init_gpio() {
            GPIOA->CRL = 0x03; // Incorrect! CRL does not exist on STM32F4 (RM0090)
        }
        """
        is_ok, refs, findings = doc_verifier.cross_check(bad_stm32_code, "c")
        self.assertFalse(is_ok, "Should detect invalid CRL register on STM32F4")
        self.assertTrue(any("CRL" in f for f in findings))
        self.assertTrue(any("RM0090" in r["title"] for r in refs))

        # Valid STM32F4 code
        good_stm32_code = """
        #include "stm32f4xx.h"
        void init_gpio() {
            RCC->AHB1ENR |= RCC_AHB1ENR_GPIODEN;
            GPIOD->MODER |= (1 << 24); // PD12 output
        }
        """
        is_ok_good, refs_good, findings_good = doc_verifier.cross_check(good_stm32_code, "c")
        self.assertTrue(is_ok_good, f"Valid STM32 code should pass: {findings_good}")
        print("Test I Passed: Official RM0090 hardware documentation cross-check verified.")

    # -------------------------------------------------------------------------
    # TEST J: Static Analysis Rules & Delimiter Balancing
    # -------------------------------------------------------------------------
    def test_j_static_analysis_deep(self):
        print("\n--- Running Test J: Deep Static Analysis ---")
        # Unmatched brace
        unmatched = "int main() { if (1) { return 0; }"
        res_unmatched = static_analyzer.analyze(unmatched, "c")
        self.assertFalse(res_unmatched["is_valid"])
        self.assertTrue(any("Unclosed" in e for e in res_unmatched["errors"]))

        # Malloc without free warning
        malloc_code = "int main() { int* p = (int*)malloc(10 * sizeof(int)); return 0; }"
        res_malloc = static_analyzer.analyze(malloc_code, "c")
        self.assertTrue(res_malloc["is_valid"])
        self.assertTrue(any("malloc" in w.lower() for w in res_malloc["warnings"]))
        print("Test J Passed: Delimiter balancing and dynamic memory leak heuristics verified.")

    # -------------------------------------------------------------------------
    # TEST K: Security Sandbox Gate
    # -------------------------------------------------------------------------
    def test_k_security_sandbox(self):
        print("\n--- Running Test K: Security Sandbox Gate ---")
        sandbox = SecuritySandbox()

        # Network attempt
        safe, reason, req_perm = sandbox.inspect_safety("import socket\ns = socket.socket()", "python")
        self.assertFalse(safe)
        self.assertTrue(req_perm)
        self.assertIn("network", reason.lower())

        # Dangerous filesystem attempt
        safe_fs, reason_fs, _ = sandbox.inspect_safety("import os\nos.system('del /f /q C:\\\\Windows')", "python")
        self.assertFalse(safe_fs)
        self.assertIn("execution", reason_fs.lower())
        print("Test K Passed: Security gate blocks network and destructive system access.")

    # -------------------------------------------------------------------------
    # TEST L: Cryptographic Versioning & Hash Invalidation
    # -------------------------------------------------------------------------
    def test_l_artifact_store_and_invalidation(self):
        print("\n--- Running Test L: Artifact Cryptographic Versioning ---")
        code_v1 = "def add(a, b): return a + b"
        code_v2 = "def add(a, b): return a + b + 1"

        h1 = code_artifact_store.compute_hash(code_v1)
        h2 = code_artifact_store.compute_hash(code_v2)
        self.assertNotEqual(h1, h2, "Different code must produce different SHA-256 hashes")

        art = code_artifact_store.register_artifact(
            code=code_v1,
            language="python",
            final_status=VerificationStatus.VERIFIED,
        )
        self.assertEqual(art.source_hash, h1)
        self.assertEqual(code_artifact_store.get_by_hash(h1).final_status, VerificationStatus.VERIFIED)

        # Invalidate artifact
        code_artifact_store.invalidate(h1)
        self.assertEqual(code_artifact_store.get_by_hash(h1).final_status, VerificationStatus.UNVERIFIED)
        print("Test L Passed: SHA-256 content-addressing and cache invalidation verified.")

    # -------------------------------------------------------------------------
    # TEST M: Code Normalization & Formatting Preservation
    # -------------------------------------------------------------------------
    def test_m_code_normalization(self):
        print("\n--- Running Test M: Code Normalization ---")
        raw = "\ufeffint main() {\r\n    return 0;   \r\n}"
        norm = code_verification_engine.normalize_code(raw)
        self.assertFalse(norm.startswith("\ufeff"), "BOM must be stripped")
        self.assertNotIn("\r", norm, "Carriage returns must be normalized to \\n")
        self.assertEqual(norm, "int main() {\n    return 0;\n}")
        print("Test M Passed: Code normalization preserves formatting without corruption.")

    # -------------------------------------------------------------------------
    # TEST N: Badge Generation & Honest Presentation
    # -------------------------------------------------------------------------
    def test_n_badge_formatting(self):
        print("\n--- Running Test N: Honest Badge Formatting ---")
        # Missing toolchain badge
        v_missing = VerificationResult(
            valid=True,
            status=VerificationStatus.MISSING_TOOLCHAIN,
            language="c",
            toolchain_used="no host gcc/clang",
        )
        b_txt = v_missing.format_badge_text()
        self.assertIn("UNCOMPILED - NO HOST COMPILER", b_txt)
        self.assertNotIn("SYNTAX OK", b_txt)

        # Passed test badge
        t_pass = TestResult(name="Test 1", passed=True)
        v_passed = VerificationResult(
            valid=True,
            status=VerificationStatus.TESTS_PASSED,
            language="python",
            toolchain_version="3.12",
            tests=[t_pass],
            execution_provider="local_sandbox",
        )
        b_passed_txt = v_passed.format_badge_text()
        self.assertIn("[PASSED]", b_passed_txt)
        self.assertIn("local_sandbox", b_passed_txt)
        print("Test N Passed: Honest status badges generated correctly.")

    # -------------------------------------------------------------------------
    # TEST O: Full Orchestrator End-to-End Pipeline
    # -------------------------------------------------------------------------
    def test_o_orchestrator_pipeline_python(self):
        print("\n--- Running Test O: Orchestrator Full Pipeline ---")
        valid_py = """
def multiply(x, y):
    return x * y

if __name__ == '__main__':
    print(multiply(6, 7))
"""
        res, artifact = code_verification_engine.verify_code(
            code=valid_py,
            language="python",
            user_prompt="Write a Python multiply function",
            allow_repair=False,
            execute=True,
        )
        self.assertTrue(res.valid)
        self.assertEqual(res.status, VerificationStatus.EXECUTED_SUCCESS)
        self.assertIsNotNone(artifact)
        self.assertEqual(artifact.source_hash, res.source_hash)
        self.assertEqual(artifact.final_status, VerificationStatus.EXECUTED_SUCCESS)
        print("Test O Passed: Full orchestrator verification and artifact registration verified.")


if __name__ == "__main__":
    unittest.main()
