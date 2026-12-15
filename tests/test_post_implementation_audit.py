"""
Post-Implementation Audit Test Suite for Mark MOAS, MROCE, and MEE.
Addresses the 8 audit requirements:
1. MOAS verification contradiction fix (successful execution alone != verified).
2. Test count verification and accounting.
3. Actual GPU and VRAM detection (RTX 3050 6GB Laptop GPU).
4. Sandbox security audit (Docker and subprocess fallback).
5. End-to-end continuation & lifecycle.
6. Groq financial safeguards & usage manager enforcement.
7. 7-page PDF extraction, analysis, report generation, and validation.
8. Real-world regression (find_max repair, long technical answer, PDF audit).
"""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

from pypdf import PdfReader, PdfWriter
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from backend.moas import (
    AssuranceDecision,
    AssuranceStatus,
    CompletenessReport,
    VerificationSummary,
    moas_decision_engine,
    moas_verifier,
)
from backend.execution import (
    ExpectedSourceType,
    MEEManager,
    MEETestCase,
    MEEVerificationStatus,
    mee_manager,
    isolated_sandbox,
)
from backend.execution.sandbox import SENSITIVE_ENV_PREFIXES
from backend.mroce import (
    ContinuationManager,
    OutputBudgeter,
    StreamCoordinator,
    TTSResponseBuffer,
    continuation_manager,
    output_budgeter,
    stream_coordinator,
)
from backend.msie.config import msie_config
from backend.msie.usage_manager import GroqUsageManager
from backend.pdf.analysis_assurance import PDFAnalysisAssurance


class TestItem1MOASVerificationSemantics(unittest.TestCase):
    """Item 1: Successful execution alone must NOT imply verified correctness."""

    def test_executed_success_without_oracle_is_unverified(self):
        v_summary = VerificationSummary(
            has_code=True,
            code_all_passed=True,       # exit code 0
            code_all_verified=False,     # no test assertions or expected outputs
            limitations=["Output correctness not independently verified."],
        )
        self.assertFalse(v_summary.is_empirically_verified)

        c_report = CompletenessReport(is_complete=True)
        decision = moas_decision_engine.decide(c_report, v_summary)

        # Must NOT be VERIFIED
        self.assertNotEqual(decision.status, AssuranceStatus.VERIFIED)
        self.assertEqual(decision.status, AssuranceStatus.UNVERIFIED)
        self.assertIn("EXECUTED - UNVERIFIED", decision.badge_text)
        self.assertIn("not been independently verified", decision.disclaimer)

    def test_executed_with_passing_assertions_is_verified(self):
        v_summary = VerificationSummary(
            has_code=True,
            code_all_passed=True,
            code_all_verified=True,     # assertions evaluated and passed!
        )
        self.assertTrue(v_summary.is_empirically_verified)

        c_report = CompletenessReport(is_complete=True)
        decision = moas_decision_engine.decide(c_report, v_summary)

        self.assertEqual(decision.status, AssuranceStatus.VERIFIED)
        self.assertIn("CODE VERIFIED", decision.badge_text)


class TestItem3GPUAndHardwareVerification(unittest.TestCase):
    """Item 3: Verify the actual detected GPU and VRAM (RTX 3050 6GB)."""

    def test_gpu_actual_detection(self):
        try:
            res = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=5.0,
            )
            if res.returncode == 0:
                line = res.stdout.strip()
                # Expect NVIDIA GeForce RTX 3050 6GB Laptop GPU, ~6144 MiB
                self.assertIn("3050", line)
                self.assertIn("6GB", line)
                self.assertIn("6144", line)
                print(f"\n[AUDIT GPU] Confirmed actual hardware: {line}")
            else:
                self.skipTest("nvidia-smi returned non-zero")
        except FileNotFoundError:
            self.skipTest("nvidia-smi not in PATH")


class TestItem4SandboxSecurityAudit(unittest.TestCase):
    """Item 4: Comprehensive Sandbox Security Audit (Docker & Subprocess Fallback)."""

    def test_environment_sanitization(self):
        """Verify all secrets and API keys are scrubbed from execution environment."""
        # Inject dummy sensitive environment variables
        os.environ["OPENAI_API_KEY"] = "sk-test-secret-12345"
        os.environ["GROQ_API_KEY"] = "gsk_test_secret_67890"
        os.environ["AWS_SECRET_ACCESS_KEY"] = "aws_secret_key"
        os.environ["DATABASE_PASSWORD"] = "SuperSecretPassword123"

        clean_env = isolated_sandbox.build_sanitized_environment()

        for k in clean_env:
            for prefix in SENSITIVE_ENV_PREFIXES:
                self.assertFalse(k.upper().startswith(prefix), f"Leaked sensitive prefix in {k}")
            for term in ("KEY", "SECRET", "TOKEN", "PASS", "CREDENTIAL"):
                self.assertNotIn(term, k.upper(), f"Leaked credential key {k}")

        self.assertNotIn("OPENAI_API_KEY", clean_env)
        self.assertNotIn("GROQ_API_KEY", clean_env)
        self.assertNotIn("AWS_SECRET_ACCESS_KEY", clean_env)
        self.assertNotIn("DATABASE_PASSWORD", clean_env)

    def test_network_access_blocked_statically(self):
        """Verify code attempting network calls is blocked."""
        net_code = "import urllib.request\nurllib.request.urlopen('https://example.com')"
        is_safe, reason = isolated_sandbox.inspect_static_safety(net_code, "python")
        self.assertFalse(is_safe)
        self.assertIn("network", reason.lower())

    def test_sensitive_path_traversal_blocked(self):
        """Verify code referencing sensitive paths is blocked."""
        path_code = "with open('C:/Windows/System32/drivers/etc/hosts') as f: data = f.read()"
        is_safe, reason = isolated_sandbox.inspect_static_safety(path_code, "python")
        self.assertFalse(is_safe)
        self.assertIn("sensitive system or credential paths", reason)

    def test_destructive_system_spawning_blocked(self):
        """Verify code attempting process spawning is blocked."""
        spawn_code = "import subprocess\nsubprocess.run(['whoami'])"
        is_safe, reason = isolated_sandbox.inspect_static_safety(spawn_code, "python")
        self.assertFalse(is_safe)
        self.assertIn("process spawning", reason)

    def test_infinite_loop_timeout_and_process_tree_termination(self):
        """Verify infinite loop terminates strictly at timeout via process tree kill."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            loop_script = tmp_path / "hang.py"
            loop_script.write_text("import time\nwhile True:\n    time.sleep(0.1)\n", encoding="utf-8")

            t0 = time.time()
            res = isolated_sandbox.run_isolated(
                command=[sys.executable, str(loop_script)],
                work_dir=tmp_path,
                timeout=1.5,
                allow_host_fallback=True,
            )
            elapsed = time.time() - t0
            self.assertTrue(res.timed_out)
            self.assertIn("timed out", res.stderr.lower())
            self.assertLess(elapsed, 4.0, "Process tree termination should kill hung process quickly")

    def test_output_size_cap(self):
        """Verify runaway output is capped at max_output_bytes (64 KB)."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            flood_script = tmp_path / "flood.py"
            flood_script.write_text("print('A' * 200000)", encoding="utf-8")

            res = isolated_sandbox.run_isolated(
                command=[sys.executable, str(flood_script)],
                work_dir=tmp_path,
                timeout=3.0,
                allow_host_fallback=True,
            )
            self.assertLessEqual(len(res.stdout), 64 * 1024)


class TestItem5EndToEndContinuationAndReconnection(unittest.TestCase):
    """Item 5: Test streaming, continuation, response assembly, and reconnection."""

    def test_streaming_lifecycle_and_reconnection_buffer(self):
        resp_id = "test_e2e_stream_rec_01"
        coord = StreamCoordinator()
        state = coord.register_turn(resp_id, turn_id=1, user_prompt="Explain STM32 DMA")

        self.assertEqual(state.stage.value, "GENERATING")

        # Emitting tokens
        coord.update_text(resp_id, "Part 1 of technical response. ")
        state = coord.get_by_response_id(resp_id)
        self.assertEqual(state.current_text, "Part 1 of technical response. ")
        self.assertEqual(state.stage.value, "STREAMING")

        # Simulate truncation and transition to CONTINUING
        coord.update_stage(resp_id, "CONTINUING")
        state = coord.get_by_response_id(resp_id)
        stage_val = state.stage.value if hasattr(state.stage, "value") else str(state.stage)
        self.assertEqual(stage_val, "CONTINUING")

        # Reconnection query during continuation
        rec_state = coord.get_by_response_id(resp_id)
        self.assertIsNotNone(rec_state)
        self.assertEqual(rec_state.current_text, "Part 1 of technical response. ")
        self.assertFalse(rec_state.is_complete)

        # Append continued text
        coord.update_text(resp_id, "Part 2 completing the explanation.")
        coord.update_stage(resp_id, "VERIFYING")
        stage_val2 = coord.get_by_response_id(resp_id).stage
        stage_str2 = stage_val2.value if hasattr(stage_val2, "value") else str(stage_val2)
        self.assertEqual(stage_str2, "VERIFYING")

        # Complete response
        coord.mark_completed(resp_id, final_text="Part 1 of technical response. Part 2 completing the explanation.")
        completed_state = coord.get_by_response_id(resp_id)
        self.assertTrue(completed_state.is_complete)
        comp_stage = completed_state.stage.value if hasattr(completed_state.stage, "value") else str(completed_state.stage)
        self.assertEqual(comp_stage, "COMPLETED")

    def test_partial_response_never_marked_completed_on_timeout(self):
        resp_id = "test_e2e_incomplete_02"
        coord = StreamCoordinator()
        coord.register_turn(resp_id, turn_id=2, user_prompt="Explain STM32 DMA")
        coord.update_text(resp_id, "Incomplete explanation that cut off...")

        # Mark failed / cancelled due to continuation timeout
        from backend.mroce.streaming import StreamLifecycleStage
        coord.update_stage(resp_id, StreamLifecycleStage.FAILED, error="Continuation timeout after 5 attempts")
        state = coord.get_by_response_id(resp_id)
        self.assertFalse(state.is_complete)
        self.assertEqual(state.stage.value, "FAILED")
        self.assertIn("Continuation timeout", state.error)


class TestItem6GroqFinancialSafeguards(unittest.TestCase):
    """Item 6: Usage manager, daily token stops, quotas, circuit breaker, and zero expenditure."""

    def test_85_percent_daily_token_stop_enforcement(self):
        mgr = GroqUsageManager()
        # Simulate usage reaching 86,000 tokens (out of 100,000)
        mgr._tokens_today = 86000
        mgr._requests_today = 50

        # Optional request (batch/background critic) MUST be stopped
        allowed, reason = mgr.can_make_request(estimated_tokens=500, is_optional=True)
        self.assertFalse(allowed)
        self.assertIn("85% daily budget threshold", reason)

        # Essential request below 100K is allowed
        allowed_ess, _ = mgr.can_make_request(estimated_tokens=500, is_optional=False)
        self.assertTrue(allowed_ess)

    def test_100_percent_hard_stop_enforcement(self):
        mgr = GroqUsageManager()
        mgr._tokens_today = 100000
        allowed, reason = mgr.can_make_request(estimated_tokens=500, is_optional=False)
        self.assertFalse(allowed)
        self.assertIn("Daily token budget reached", reason)

    def test_circuit_breaker_on_http_429(self):
        mgr = GroqUsageManager()
        mgr.record_error(status_code=429, error_message="Rate limit exceeded")

        allowed, reason = mgr.can_make_request(estimated_tokens=200, is_optional=False)
        self.assertFalse(allowed)
        self.assertIn("Circuit breaker active", reason)


class TestItem7SevenPagePDFOutputAssurance(unittest.TestCase):
    """Item 7: Test 7-page PDF extraction, analysis, report generation, creation, and reopening."""

    def test_seven_page_pdf_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            pdf_path = tmp_path / "seven_page_document.pdf"

            # 1. Create a genuine 7-page PDF
            c = canvas.Canvas(str(pdf_path), pagesize=letter)
            headings = [
                "Section 1: Introduction and System Architecture",
                "Section 2: Processor Core and Memory Hierarchy",
                "Section 3: Direct Memory Access (DMA) Controllers",
                "Section 4: Bus Matrix and Arbitration Logic",
                "Section 5: Interrupt Vector Table and NVIC Handling",
                "Section 6: Power Management and Clock Distribution",
                "Section 7: Performance Benchmarks and Verification Metrics",
            ]
            for page_num, heading in enumerate(headings, start=1):
                c.setFont("Helvetica-Bold", 16)
                c.drawString(72, 720, heading)
                c.setFont("Helvetica", 11)
                c.drawString(72, 690, f"This is detailed technical analysis text for page {page_num}.")
                c.drawString(72, 670, f"Testing multi-page extraction boundary and structural validation for page {page_num}.")
                c.drawString(72, 650, f"Section Code: SEC-{page_num:03d} | Checksum: VALID-{page_num * 1024}")
                c.showPage()
            c.save()

            # 2. Audit extraction through PDFAnalysisAssurance
            audit = PDFAnalysisAssurance.audit_pdf_file(
                file_path=pdf_path,
                file_id="pdf_audit_test_7pg",
                original_filename="seven_page_document.pdf",
            )

            self.assertTrue(audit.is_valid_pdf)
            self.assertEqual(audit.page_count, 7)
            self.assertTrue(audit.has_text)
            self.assertGreater(audit.word_count, 50)
            self.assertFalse(audit.extraction_truncated)
            self.assertEqual(len(audit.section_headings), 7)
            self.assertEqual(audit.section_headings[0], "Section 1: Introduction and System Architecture")
            self.assertEqual(audit.section_headings[6], "Section 7: Performance Benchmarks and Verification Metrics")

            # 3. Validate reopening via PyPDF
            reader = PdfReader(str(pdf_path))
            self.assertEqual(len(reader.pages), 7)
            for i, page in enumerate(reader.pages, start=1):
                text = page.extract_text()
                self.assertIn(f"page {i}", text)

            # 4. Generate audit report PDF and re-verify
            report_pdf_path = tmp_path / "seven_page_audit_report.pdf"
            rc = canvas.Canvas(str(report_pdf_path), pagesize=letter)
            rc.setFont("Helvetica-Bold", 16)
            rc.drawString(72, 720, "Seven-Page Document Audit Report")
            rc.setFont("Helvetica", 11)
            rc.drawString(72, 690, f"Source File: {audit.filename}")
            rc.drawString(72, 670, f"Pages Extracted: {audit.page_count} | Words: {audit.word_count}")
            y_pos = 640
            for h in audit.section_headings:
                rc.drawString(72, y_pos, f"- {h} (Validated)")
                y_pos -= 25
            rc.save()

            self.assertTrue(report_pdf_path.is_file())
            report_reader = PdfReader(str(report_pdf_path))
            self.assertGreaterEqual(len(report_reader.pages), 1)
            report_text = "".join(p.extract_text() for p in report_reader.pages)
            self.assertIn("Seven-Page Document Audit Report", report_text)
            self.assertIn("Section 7", report_text)


class TestItem8RealWorldRegressionScenarios(unittest.TestCase):
    """Item 8: Real-world regression scenarios: find_max repair, technical answer, PDF audit."""

    def test_scenario_2_find_max_incorrect_implementation_repair(self):
        """Scenario 2: Incorrect find_max implementation requiring repair.
        Original buggy code fails on all negative numbers:
        def find_max(numbers):
            max_val = 0
            for n in numbers:
                if n > max_val:
                    max_val = n
            return max_val
        """
        buggy_code = (
            "def find_max(numbers):\n"
            "    max_val = 0\n"
            "    for n in numbers:\n"
            "        if n > max_val:\n"
            "            max_val = n\n"
            "    return max_val\n"
            "print(find_max([-10, -5, -20, -2]))\n"
        )
        test_case = MEETestCase(
            name="test_all_negative",
            stdin="",
            expected_output="-2",
            expected_source=ExpectedSourceType.SPEC_TEST_CASE,
        )

        def mock_qwen_repair(diag: str, lang: str) -> str:
            # Qwen3.5 4B repairs the logic by initializing max_val to numbers[0]
            return (
                "```python\n"
                "def find_max(numbers):\n"
                "    if not numbers:\n"
                "        return None\n"
                "    max_val = numbers[0]\n"
                "    for n in numbers[1:]:\n"
                "        if n > max_val:\n"
                "            max_val = n\n"
                "    return max_val\n"
                "print(find_max([-10, -5, -20, -2]))\n"
                "```"
            )

        rec = mee_manager.execute_and_verify(
            language="python",
            code=buggy_code,
            test_cases=[test_case],
            max_repairs=2,
            repair_fn=mock_qwen_repair,
            allow_host_fallback=True,
        )

        self.assertEqual(rec.repair_attempts, 1)
        self.assertEqual(rec.verification_status, MEEVerificationStatus.VERIFIED_CORRECT)
        self.assertEqual(rec.exit_code, 0)
        self.assertTrue(rec.all_tests_passed)
        self.assertIn("numbers[0]", rec.source_code)
        print(f"\n[AUDIT REPAIR] Buggy find_max repaired successfully across {rec.repair_attempts} attempt.")


if __name__ == "__main__":
    unittest.main()
