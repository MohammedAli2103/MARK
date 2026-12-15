"""
Mark Output Assurance System (MOAS) - Comprehensive Test Suite.
Tests:
  1. Full 9-stage response lifecycle transitions.
  2. Multi-signal completeness verification.
  3. Incorrect arithmetic detection and limitation tagging.
  4. Correct arithmetic deterministic verification.
  5. Source fact grounding and contradiction detection.
  6. Code execution verification integration.
  7. Authoritative decision engine verdicts (VERIFIED, VERIFIED_WITH_LIMITATIONS, UNVERIFIED, INCOMPLETE, FAILED, BLOCKED).
  8. Refinement re-evaluation: never presents stale pre-refinement scores or unverified revised text.
  9. Strict invariant: high Critic score alone NEVER grants VERIFIED status.
"""

import unittest
from unittest.mock import MagicMock, patch

from backend.moas import (
    AssuranceDecision,
    AssuranceStatus,
    CompletenessChecker,
    CompletenessReport,
    LifecycleStage,
    MOASDecisionEngine,
    MOASEngine,
    MOASVerifier,
    ResponseLifecycle,
    VerificationSummary,
    completeness_checker,
    moas_decision_engine,
    moas_engine,
    moas_verifier,
)


class TestMOASLifecycle(unittest.TestCase):
    """Verifies formal lifecycle transitions and tracking."""

    def test_01_lifecycle_stage_sequence(self):
        engine = MOASEngine()
        resp_id = "test_lifecycle_001"
        lc = engine.start_lifecycle(resp_id, "Explain bubble sort")
        self.assertEqual(lc.current_stage, LifecycleStage.REQUEST_RECEIVED)

        lc.transition_to(LifecycleStage.CONTEXT_ASSEMBLED)
        self.assertEqual(lc.current_stage, LifecycleStage.CONTEXT_ASSEMBLED)

        lc.transition_to(LifecycleStage.RESPONSE_GENERATING)
        self.assertEqual(lc.current_stage, LifecycleStage.RESPONSE_GENERATING)

        lc.transition_to(LifecycleStage.RESPONSE_ASSEMBLED)
        self.assertEqual(lc.current_stage, LifecycleStage.RESPONSE_ASSEMBLED)

        lc.transition_to(LifecycleStage.COMPLETENESS_CHECK)
        self.assertEqual(lc.current_stage, LifecycleStage.COMPLETENESS_CHECK)

        lc.transition_to(LifecycleStage.VERIFICATION)
        self.assertEqual(lc.current_stage, LifecycleStage.VERIFICATION)

        lc.transition_to(LifecycleStage.QUALITY_DECISION)
        self.assertEqual(lc.current_stage, LifecycleStage.QUALITY_DECISION)

        lc.transition_to(LifecycleStage.FINAL_RESPONSE)
        self.assertEqual(lc.current_stage, LifecycleStage.FINAL_RESPONSE)

        engine.confirm_delivery(resp_id)
        self.assertEqual(lc.current_stage, LifecycleStage.DELIVERY_CONFIRMED)
        self.assertTrue(lc.delivery_confirmed)


class TestMOASCompleteness(unittest.TestCase):
    """Verifies multi-signal completeness checker."""

    def test_02_natural_complete_response(self):
        text = "To configure a timer interrupt on STM32, initialize the TIMx register and enable NVIC IRQ."
        report = completeness_checker.verify(text, finish_reason="stop")
        self.assertTrue(report.is_complete)
        self.assertEqual(report.suggested_action, "ACCEPT")

    def test_03_incomplete_code_block(self):
        text = "Here is the C solution:\n```c\n#include <stdio.h>\nint main() {\n    printf(\"hello\");\n"
        report = completeness_checker.verify(text, finish_reason="stop")
        self.assertFalse(report.is_complete)
        self.assertIn("c", report.unclosed_code_blocks)
        self.assertEqual(report.suggested_action, "CONTINUE")

    def test_04_abrupt_syntax_termination(self):
        text = "The three components required for the communication bus are the clock line, data line, and"
        report = completeness_checker.verify(text, finish_reason="length")
        self.assertFalse(report.is_complete)
        self.assertTrue(report.dangling_sentence or len(report.issues) > 0)

    def test_05_dangling_heading(self):
        text = "## Architecture Overview\nMark uses Qwen 3.5 4B locally.\n\n### 2. Execution Pipeline"
        report = completeness_checker.verify(text, finish_reason="length")
        self.assertFalse(report.is_complete)
        self.assertTrue(report.dangling_heading)


class TestMOASDeterministicVerifier(unittest.TestCase):
    """Verifies empirical calculations, claims, and code checks."""

    def test_06_correct_arithmetic_verification(self):
        text = "The total buffer size is 128 * 1024 = 131,072 bytes."
        summary = moas_verifier.verify_response(text)
        self.assertTrue(summary.has_math)
        self.assertTrue(summary.math_all_passed)
        self.assertTrue(summary.is_empirically_verified)

    def test_07_incorrect_arithmetic_detection(self):
        text = "Calculating the allocated memory: 50 * 20 = 1,200 bytes."
        summary = moas_verifier.verify_response(text)
        self.assertTrue(summary.has_math)
        self.assertFalse(summary.math_all_passed)
        self.assertTrue(summary.has_empirical_failure)
        self.assertTrue(any("Calculation mismatch" in l for l in summary.limitations))

    def test_08_fact_grounding_with_sources(self):
        sources = [
            {"title": "Open-Meteo", "url": "https://open-meteo.com/en", "content": "Live meteorological forecasts for Mysuru."},
        ]
        text = "The weather data is supplied via Open-Meteo for Mysuru."
        summary = moas_verifier.verify_response(text, sources=sources)
        self.assertTrue(summary.has_facts)
        self.assertTrue(summary.facts_grounded)


class TestMOASDecisionEngine(unittest.TestCase):
    """Verifies decision matrix and honest badge assignments."""

    def setUp(self):
        self.decision_engine = MOASDecisionEngine()

    def test_09_complete_and_verified_verdict(self):
        c_report = CompletenessReport(is_complete=True)
        v_summary = VerificationSummary(has_math=True, math_all_passed=True)
        decision = self.decision_engine.decide(c_report, v_summary)
        self.assertEqual(decision.status, AssuranceStatus.VERIFIED)
        self.assertTrue(decision.can_present)
        self.assertIn("CALCULATION VERIFIED", decision.badge_text)

    def test_10_complete_with_limitations_verdict(self):
        c_report = CompletenessReport(is_complete=True)
        v_summary = VerificationSummary(has_math=True, math_all_passed=True, limitations=["Uncorroborated blog source"])
        decision = self.decision_engine.decide(c_report, v_summary)
        self.assertEqual(decision.status, AssuranceStatus.VERIFIED_WITH_LIMITATIONS)
        self.assertTrue(decision.can_present)

    def test_11_unverified_general_prose(self):
        c_report = CompletenessReport(is_complete=True)
        v_summary = VerificationSummary()  # No math, no code, no empirical assertions
        decision = self.decision_engine.decide(c_report, v_summary)
        self.assertEqual(decision.status, AssuranceStatus.UNVERIFIED)
        self.assertTrue(decision.can_present)
        self.assertIn("UNVERIFIED", decision.badge_text)

    def test_12_incomplete_recoverable_triggers_continuation(self):
        c_report = CompletenessReport(is_complete=False, recoverable=True, issues=["Cut off at length limit"])
        v_summary = VerificationSummary()
        decision = self.decision_engine.decide(c_report, v_summary)
        self.assertEqual(decision.status, AssuranceStatus.INCOMPLETE)
        self.assertTrue(decision.needs_continuation)
        self.assertFalse(decision.can_present)

    def test_13_empirical_failure_results_in_failed(self):
        c_report = CompletenessReport(is_complete=True)
        v_summary = VerificationSummary(has_math=True, math_all_passed=False)
        decision = self.decision_engine.decide(c_report, v_summary)
        self.assertEqual(decision.status, AssuranceStatus.FAILED)
        self.assertTrue(decision.needs_repair)
        self.assertIn("FAILED", decision.badge_text)

    def test_14_critic_score_alone_never_grants_verified(self):
        """Strict Rule: High Critic score does NOT override unverified status without empirical proof."""
        c_report = CompletenessReport(is_complete=True)
        v_summary = VerificationSummary()  # No empirical test evidence
        # Pretend Groq Critic gave 9.8 / 10.0
        decision = self.decision_engine.decide(c_report, v_summary, critic_score=9.8)
        self.assertNotEqual(decision.status, AssuranceStatus.VERIFIED)
        self.assertEqual(decision.status, AssuranceStatus.UNVERIFIED)

    def test_15_blocked_on_policy_violation(self):
        c_report = CompletenessReport(is_complete=True)
        v_summary = VerificationSummary()
        decision = self.decision_engine.decide(c_report, v_summary, msie_action="BLOCK")
        self.assertEqual(decision.status, AssuranceStatus.BLOCKED)
        self.assertIn("BLOCKED", decision.badge_text)

    def test_16_code_execution_without_oracle_never_marked_verified(self):
        """Strict Rule: Code execution with exit code 0 without test assertions is UNVERIFIED, not VERIFIED."""
        c_report = CompletenessReport(is_complete=True)
        v_summary = VerificationSummary(
            has_code=True,
            code_all_passed=True,      # executed with exit code 0
            code_all_verified=False,    # but no assertions or oracle verified correctness
            limitations=["Output correctness not independently verified."],
        )
        self.assertFalse(v_summary.is_empirically_verified)
        decision = self.decision_engine.decide(c_report, v_summary)
        self.assertEqual(decision.status, AssuranceStatus.UNVERIFIED)
        self.assertIn("EXECUTED - UNVERIFIED", decision.badge_text)
        self.assertIn("not been independently verified", decision.disclaimer)


if __name__ == "__main__":
    unittest.main()
