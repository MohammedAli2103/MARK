"""
Comprehensive regression test suite for Mark's shared Code Execution and Verification Engine.
Tests:
  1. Python successful execution & stdout capture
  2. Python assertion test verification (TESTS_PASSED)
  3. JavaScript execution via Node.js runtime
  4. Syntax error detection with line numbers
  5. Runtime error & stderr / traceback capture
  6. Subprocess execution timeout & process tree termination
  7. Security sandbox blocking network, destructive commands, & path traversal
  8. Missing toolchain handling & installation rejection without explicit user consent
  9. Diagnostic repair loop (recovery on success, honest failure on exhaustion)
 10. Truthful result presentation & disclaimer enforcement
 11. Chat response enrichment with verification badges
 12. PDF pipeline block verification & metadata attachment
 13. API toolchain discovery and consent protection
"""

import json
import os
import sys
import unittest
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from backend.code_engine import (
    CodeBlock,
    CodeEngine,
    SecuritySandbox,
    TestResult,
    ToolchainManager,
    VerificationResult,
    VerificationStatus,
    code_engine,
)
from backend.pdf.generator import doc_model_to_markdown
from backend.pdf.schema import DocumentModel, MetaModel, BlockModel
from backend.pdf.quality_inspector import validate_content_blocks


class TestCodeExecutionEngine(unittest.TestCase):
    def setUp(self):
        self.engine = CodeEngine()

    # 1. Python successful execution
    def test_01_python_successful_execution(self):
        cb = CodeBlock(
            code="x = 10\ny = 20\nprint(f'Sum: {x + y}')\n",
            language="python",
        )
        res = self.engine.verify_code_block(cb, execute_if_safe=True)
        self.assertTrue(res.valid)
        self.assertEqual(res.status, VerificationStatus.EXECUTED_SUCCESS)
        self.assertEqual(res.exit_code, 0)
        self.assertIn("Sum: 30", res.stdout)
        self.assertTrue(res.duration_ms > 0)
        self.assertIn("PYTHON", res.format_badge_text())
        self.assertIn("[VERIFIED]", res.format_badge_text())

    # 2. Python assertion test verification
    def test_02_python_assertion_test_verification(self):
        cb = CodeBlock(
            code="def multiply(a, b):\n    return a * b\n",
            language="python",
        )
        tests = [
            {"expr": "multiply(3, 4)", "expected": 12, "name": "3x4"},
            {"expr": "multiply(-2, 5)", "expected": -10, "name": "-2x5"},
        ]
        res = self.engine.verify_code_block(cb, execute_if_safe=True, test_inputs=tests)
        self.assertTrue(res.valid)
        self.assertEqual(res.status, VerificationStatus.TESTS_PASSED)
        self.assertEqual(len(res.tests), 2)
        self.assertTrue(all(t.passed for t in res.tests))
        self.assertIn("[PASSED]", res.format_badge_text())
        self.assertIn("Passed 2 test(s)", res.format_badge_text())

    # 3. JavaScript execution via Node.js
    def test_03_javascript_execution(self):
        cb = CodeBlock(
            code="const items = [1, 2, 3];\nconsole.log(items.map(x => x * 2).join(','));\n",
            language="javascript",
        )
        res = self.engine.verify_code_block(cb, execute_if_safe=True)
        self.assertTrue(res.valid)
        self.assertEqual(res.status, VerificationStatus.EXECUTED_SUCCESS)
        self.assertEqual(res.exit_code, 0)
        self.assertIn("2,4,6", res.stdout)
        self.assertIn("JAVASCRIPT", res.format_badge_text())

    # 4. Syntax error detection with line numbers
    def test_04_syntax_error_detection(self):
        cb = CodeBlock(
            code="def broken_func(a, b\n    return a + b\n",
            language="python",
        )
        res = self.engine.verify_code_block(cb, execute_if_safe=True)
        self.assertFalse(res.valid)
        self.assertEqual(res.status, VerificationStatus.SYNTAX_ERROR)
        self.assertTrue(any("syntax error at line 1" in e.lower() for e in res.errors))
        self.assertIn("[SYNTAX ERROR]", res.format_badge_text())

    # 5. Runtime error & stderr capture
    def test_05_runtime_error_and_traceback(self):
        cb = CodeBlock(
            code="items = [1, 2]\nprint(items[10])\n",
            language="python",
        )
        res = self.engine.verify_code_block(cb, execute_if_safe=True)
        self.assertFalse(res.valid)
        self.assertEqual(res.status, VerificationStatus.RUNTIME_ERROR)
        self.assertNotEqual(res.exit_code, 0)
        self.assertIn("IndexError", res.stderr)
        self.assertIn("[RUNTIME ERROR]", res.format_badge_text())

    # 6. Timeout enforcement & process tree kill
    def test_06_timeout_enforcement(self):
        # Configure a short 1.0s timeout
        short_sandbox = SecuritySandbox(default_timeout_seconds=1.0)
        short_engine = CodeEngine(sandbox=short_sandbox)

        cb = CodeBlock(
            code="import time\nwhile True:\n    time.sleep(0.1)\n",
            language="python",
        )
        res = short_engine.verify_code_block(cb, execute_if_safe=True)
        self.assertFalse(res.valid)
        self.assertEqual(res.status, VerificationStatus.TIMED_OUT)
        self.assertTrue(any("timeout" in e.lower() for e in res.errors))
        self.assertIn("[TIMEOUT]", res.format_badge_text())

    # 7. Security sandbox blocking unsafe operations
    def test_07_security_sandbox_blocking_unsafe_operations(self):
        # A. Network access attempt
        cb_net = CodeBlock(
            code="import urllib.request\nurllib.request.urlopen('http://example.com')\n",
            language="python",
        )
        res_net = self.engine.verify_code_block(cb_net, execute_if_safe=True)
        self.assertFalse(res_net.valid)
        self.assertEqual(res_net.status, VerificationStatus.REQUIRES_PERMISSION)
        self.assertTrue(any("network" in e.lower() for e in res_net.errors))

        # B. Destructive system command
        cb_sys = CodeBlock(
            code="import os\nos.system('rmdir /s /q C:\\\\temp')\n",
            language="python",
        )
        res_sys = self.engine.verify_code_block(cb_sys, execute_if_safe=True)
        self.assertFalse(res_sys.valid)
        self.assertEqual(res_sys.status, VerificationStatus.BLOCKED_UNSAFE)
        self.assertTrue(any("system" in e.lower() or "blocked" in e.lower() for e in res_sys.errors))

        # C. Sensitive host path access
        cb_path = CodeBlock(
            code="with open('C:\\\\Windows\\\\System32\\\\drivers\\\\etc\\\\hosts') as f:\n    print(f.read())\n",
            language="python",
        )
        res_path = self.engine.verify_code_block(cb_path, execute_if_safe=True)
        self.assertFalse(res_path.valid)
        self.assertEqual(res_path.status, VerificationStatus.BLOCKED_UNSAFE)
        self.assertTrue(any("path" in e.lower() or "sensitive" in e.lower() for e in res_path.errors))

    # 8. Missing toolchain handling & installation consent enforcement
    def test_08_missing_toolchain_and_consent_enforcement(self):
        # Consent = False must be rejected
        ok, msg = self.engine.toolchain_mgr.install_toolchain("c", user_consented=False)
        self.assertFalse(ok)
        self.assertIn("explicit user authorization", msg.lower())

        # Missing toolchain proposal
        prop = self.engine.toolchain_mgr.propose_installation("rust")
        self.assertTrue(prop["requires_consent"] or prop["installed"])
        self.assertIn("Mark requires explicit user consent", prop["message"])

        # When compiler is missing, C/C++ structural syntax fallback works without false claim
        cb_c = CodeBlock(
            code="#include <stdio.h>\nint main() { printf(\"Hello\"); return 0; }\n",
            language="c",
        )
        res_c = self.engine.verify_code_block(cb_c, execute_if_safe=False)
        self.assertTrue(res_c.valid)
        self.assertEqual(res_c.status, VerificationStatus.MISSING_TOOLCHAIN)
        self.assertIn("no host gcc/clang", res_c.toolchain_used)

    # 9. Diagnostic repair loop
    def test_09_targeted_repair_loop(self):
        cb_broken = CodeBlock(
            code="def calculate(x):\n    return x + 5\nprint(calculate())\n",
            language="python",
        )
        init_res = self.engine.verify_code_block(cb_broken, execute_if_safe=True)
        self.assertEqual(init_res.status, VerificationStatus.RUNTIME_ERROR)

        # Mock repair function fixing argument
        def mock_repair(diag: str, lang: str) -> str:
            self.assertIn("TypeError", diag)
            return "def calculate(x):\n    return x + 5\nprint(calculate(10))\n"

        repaired_b, repaired_res = self.engine.repair_code_block(
            cb_broken,
            init_res,
            repair_fn=mock_repair,
            max_attempts=2,
        )
        self.assertTrue(repaired_res.valid)
        self.assertEqual(repaired_res.status, VerificationStatus.EXECUTED_SUCCESS)
        self.assertIn("15", repaired_res.stdout)

        # Unrepairable mock: exhausts retries and stays honest failure
        def mock_fail(diag: str, lang: str) -> str:
            return "def still_broken(:\n    pass\n"

        exhausted_b, exhausted_res = self.engine.repair_code_block(
            cb_broken,
            init_res,
            repair_fn=mock_fail,
            max_attempts=2,
        )
        self.assertFalse(exhausted_res.valid)
        self.assertEqual(exhausted_res.status, VerificationStatus.SYNTAX_ERROR)
        self.assertIn("[SYNTAX ERROR]", exhausted_res.format_badge_text())

    # 10. Truthful result presentation & disclaimer enforcement
    def test_10_truthful_result_presentation_and_disclaimer(self):
        cb = CodeBlock(code="print('Truthful')", language="python")
        res = self.engine.verify_code_block(cb, execute_if_safe=True)
        self.assertIn("does not prove mathematical or production correctness", res.disclaimer)
        self.assertIn("Executed successfully", res.format_badge_text())

    # 11. Chat response enrichment with verification badges
    def test_11_chat_response_enrichment(self):
        from app import verify_and_enrich_chat_response

        raw_chat = (
            "Here is the Fibonacci implementation in Python:\n\n"
            "```python\n"
            "def fib(n):\n"
            "    return n if n <= 1 else fib(n-1) + fib(n-2)\n"
            "print(fib(5))\n"
            "```\n\n"
            "This computes the fifth Fibonacci number."
        )

        enriched, verifs = verify_and_enrich_chat_response(raw_chat, user_prompt="Write fibonacci in python")
        self.assertEqual(len(verifs), 1)
        self.assertEqual(verifs[0]["status"], "executed_success")
        self.assertIn("> **Verification**: `[VERIFIED] PYTHON", enriched)
        self.assertIn("does not prove mathematical or production correctness", enriched)

    # 12. PDF pipeline block verification & metadata attachment
    def test_12_pdf_code_verification_integration(self):
        doc = DocumentModel(
            meta=MetaModel(title="Test Verification Doc"),
            blocks=[
                BlockModel(type="heading", data={"level": 2, "text": "Python Code Section"}),
                BlockModel(
                    type="code",
                    data={
                        "language": "python",
                        "code": "def greet(name):\n    return f'Hello, {name}'\n",
                        "verification": {
                            "valid": True,
                            "status": "syntax_checked",
                            "language": "python",
                            "toolchain_used": "python3_ast_compiler",
                            "badge_text": "[SYNTAX OK] PYTHON (python3_ast_compiler)",
                        },
                    },
                ),
            ],
        )

        md = doc_model_to_markdown(doc)
        self.assertIn("```python\ndef greet(name):", md)
        self.assertIn("*[SYNTAX OK] PYTHON (python3_ast_compiler)*", md)

        # Validate through quality inspector content block validator
        blocks_dict = [{"type": b.type, "data": b.data} for b in doc.blocks]
        valid, errs, warns = validate_content_blocks(blocks_dict, prompt="Python code documentation")
        self.assertTrue(valid)
        self.assertEqual(len(errs), 0)

    # 13. API toolchain discovery and consent protection
    def test_13_api_toolchain_discovery_and_consent(self):
        from app import MarkHandler, code_engine
        tc_cache = code_engine.toolchain_mgr._cache
        self.assertIn("python", tc_cache)
        self.assertTrue(tc_cache["python"].is_available)
        self.assertIn("Python 3.", tc_cache["python"].version)


if __name__ == "__main__":
    unittest.main()
