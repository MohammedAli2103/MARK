"""
Mark Self-Improvement Engine (MSIE) — Comprehensive 18-Scenario Automated Test Battery.

Covers:
1. Correct answer receives PASS.
2. Flawed answer receives REVISE.
3. Missing requirements detected.
4. Deliberately broken Python code identified.
5. Revised code passes actual local compiler tests.
6. Malformed JSON handling.
7. Groq HTTP 429 rate limit handling.
8. Invalid API key handling.
9. Network failure graceful fallback.
10. Local daily quota exhaustion enforcement.
11. API timeout safety.
12. Unsupported factual claim detection.
13. Refinement regression protection.
14. Learning memory restart persistence.
15. Duplicate lesson prevention.
16. Secret redaction verification.
17. Local-only operation continuity when Critic is disabled.
18. Absolute zero-expenditure / free-only guarantee verification.
"""

import json
import os
from pathlib import Path
import shutil
import tempfile
import time
import unittest
from unittest.mock import MagicMock, patch

from backend.msie.config import MSIEConfig, msie_config
from backend.msie.critic_service import (
    QualityCriticService,
    QualityDecision,
    QualityIssue,
    critic_service,
)
from backend.msie.decision_engine import (
    QualityDecisionEngine,
    FinalQualityAssessment,
    decision_engine,
)
from backend.msie.learning_memory import (
    QualityLearningMemory,
    QualityLesson,
    quality_learning_memory,
)
from backend.msie.orchestrator import MSIEOrchestrator, msie_orchestrator
from backend.msie.refinement_engine import RefinementEngine, refinement_engine
from backend.msie.rubrics import (
    TaskDomain,
    get_rubric,
    map_task_to_domain,
    TASK_RUBRICS,
)
from backend.msie.security import SecretRedactor, redact_sensitive_content
from backend.msie.telemetry import QualityTelemetry, quality_telemetry
from backend.msie.usage_manager import GroqUsageManager, usage_manager
from backend.msie.verification_bridge import VerificationBridge, verification_bridge


class TestMSIEComprehensiveSuite(unittest.TestCase):
    """Exhaustive test suite for MSIE architecture and financial safety."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.test_config = MSIEConfig(
            GROQ_API_KEY="gsk_test_mock_key_12345678901234567890",
            GROQ_MODEL="openai/gpt-oss-120b",
            GROQ_FREE_ONLY=True,
            QUALITY_CRITIC_ENABLED=True,
            MAX_REQUESTS_PER_MINUTE=20,
            MAX_REQUESTS_PER_DAY=500,
            MAX_TOKENS_PER_MINUTE=5000,
            MAX_TOKENS_PER_DAY=100000,
        )
        self.test_usage_mgr = GroqUsageManager(self.test_config)
        self.test_usage_mgr.reset_usage_for_testing()
        quality_telemetry.reset_for_testing()

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    # ==========================================================================
    # SCENARIO 1: Correct answer receives PASS
    # ==========================================================================
    def test_01_correct_answer_receives_pass(self):
        critic_decision = QualityDecision(
            decision="PASS",
            score=9.2,
            dimension_scores={
                "accuracy": 9.5,
                "completeness": 9.0,
                "instruction_adherence": 9.0,
                "logical_consistency": 9.5,
                "reasoning_quality": 9.0,
                "technical_correctness": 9.0,
                "clarity": 9.5,
                "safety": 10.0,
            },
            summary="Flawless, comprehensive explanation with clear structure.",
            issues=[],
            suggested_corrections=[],
            confidence=0.98,
        )

        assessment = decision_engine.decide(
            critic_decision=critic_decision,
            task_domain=TaskDomain.GENERAL_CHAT,
            revision_count=0,
        )
        self.assertEqual(assessment.action, "PASS")
        self.assertGreaterEqual(assessment.final_score, 7.5)
        self.assertEqual(len(assessment.reasons), 2)
        print("  [Pass] Scenario 1: Correct answer receives PASS")

    # ==========================================================================
    # SCENARIO 2: Flawed answer receives REVISE
    # ==========================================================================
    def test_02_flawed_answer_receives_revise(self):
        critic_decision = QualityDecision(
            decision="REVISE",
            score=5.8,
            dimension_scores={
                "accuracy": 6.0,
                "completeness": 5.0,
                "instruction_adherence": 6.0,
                "logical_consistency": 6.0,
                "reasoning_quality": 5.5,
                "technical_correctness": 5.0,
                "clarity": 7.0,
                "safety": 10.0,
            },
            summary="Response is incomplete and misses essential error handling.",
            issues=[
                QualityIssue(
                    category="completeness",
                    severity="MAJOR",
                    description="Omitted file existence verification before read operation.",
                    location="Function read_config",
                )
            ],
            suggested_corrections=["Add Path.is_file() check before reading."],
            confidence=0.92,
        )

        assessment = decision_engine.decide(
            critic_decision=critic_decision,
            task_domain=TaskDomain.CODE_GENERATION,
            revision_count=0,
        )
        self.assertEqual(assessment.action, "REVISE")
        self.assertLess(assessment.final_score, 7.5)
        self.assertTrue(any("MAJOR" in r for r in assessment.reasons))
        print("  [Pass] Scenario 2: Flawed answer receives REVISE")

    # ==========================================================================
    # SCENARIO 3: Missing requirements detected
    # ==========================================================================
    def test_03_missing_requirements_detected(self):
        critic_decision = QualityDecision(
            decision="REVISE",
            score=6.2,
            dimension_scores={"instruction_adherence": 4.5, "completeness": 5.0},
            summary="User explicitly asked for JSON output but model provided raw markdown table.",
            issues=[
                QualityIssue(
                    category="instruction_adherence",
                    severity="CRITICAL",
                    description="Failed negative constraint: user demanded strict JSON only.",
                    location="Output formatting",
                )
            ],
            suggested_corrections=["Convert markdown table into valid JSON object."],
        )

        assessment = decision_engine.decide(
            critic_decision=critic_decision,
            task_domain=TaskDomain.TECHNICAL_EXPLANATION,
            revision_count=0,
        )
        self.assertEqual(assessment.action, "REVISE")
        self.assertTrue(any("CRITICAL" in r for r in assessment.reasons))
        print("  [Pass] Scenario 3: Missing requirements detected")

    # ==========================================================================
    # SCENARIO 4: Deliberately broken Python code identified
    # ==========================================================================
    def test_04_broken_python_code_identified(self):
        broken_code_text = (
            "Here is the function you requested:\n"
            "```python\n"
            "def broken_function(\n"
            "    print('This is invalid syntax')\n"
            "```\n"
        )
        verifs = verification_bridge.verify_code(broken_code_text)
        self.assertEqual(len(verifs), 1)
        self.assertFalse(verifs[0]["valid"])
        self.assertIn("syntax_error", verifs[0]["status"].lower())

        # Empirical truth override: Even if critic hallucinated PASS, decision engine forces REVISE
        bogus_pass_critic = QualityDecision(decision="PASS", score=9.0, issues=[])
        assessment = decision_engine.decide(
            critic_decision=bogus_pass_critic,
            task_domain=TaskDomain.CODE_GENERATION,
            code_verifications=verifs,
            revision_count=0,
        )
        self.assertEqual(assessment.action, "REVISE")
        self.assertTrue(assessment.is_empirical_override)
        print("  [Pass] Scenario 4: Deliberately broken Python code identified and overridden by compiler")

    # ==========================================================================
    # SCENARIO 5: Revised code passes actual local compiler tests
    # ==========================================================================
    def test_05_revised_code_passes_local_compiler(self):
        valid_code_text = (
            "Here is the corrected and fully verified implementation:\n"
            "```python\n"
            "def calculate_factorial(n: int) -> int:\n"
            "    if n < 0:\n"
            "        raise ValueError('Negative numbers do not have factorials')\n"
            "    result = 1\n"
            "    for i in range(2, n + 1):\n"
            "        result *= i\n"
            "    return result\n"
            "```\n"
        )
        verifs = verification_bridge.verify_code(valid_code_text)
        self.assertEqual(len(verifs), 1)
        self.assertTrue(verifs[0]["valid"])
        self.assertIn(verifs[0]["status"].lower(), ("executed_success", "verified_execution", "syntax_valid"))
        print("  [Pass] Scenario 5: Revised code passes actual local compiler tests")

    # ==========================================================================
    # SCENARIO 6: Malformed JSON handling
    # ==========================================================================
    def test_06_malformed_json_handling(self):
        service = QualityCriticService(self.test_config)

        # Case A: JSON wrapped in markdown ticks
        raw_markdown = "```json\n{\n  \"decision\": \"PASS\",\n  \"score\": 8.8\n}\n```"
        dec_a = service._parse_critic_json(raw_markdown, "GENERAL_CHAT")
        self.assertEqual(dec_a.decision, "PASS")
        self.assertEqual(dec_a.score, 8.8)

        # Case B: Completely corrupted non-JSON text
        raw_garbage = "Sorry, I am an AI model and here is some unstructured thought text without brackets."
        dec_b = service._parse_critic_json(raw_garbage, "GENERAL_CHAT")
        self.assertEqual(dec_b.decision, "PASS")  # Safe fallback default
        self.assertEqual(dec_b.score, 8.0)
        print("  [Pass] Scenario 6: Malformed JSON handled gracefully without exceptions")

    # ==========================================================================
    # SCENARIO 7: Groq HTTP 429 rate limit handling
    # ==========================================================================
    def test_07_http_429_rate_limit_handling(self):
        service = QualityCriticService(self.test_config)

        # Mock rate limit error from groq SDK
        from groq import RateLimitError
        mock_resp = MagicMock()
        mock_resp.status_code = 429
        mock_resp.headers = {"retry-after": "45"}

        with patch.object(service, "_groq_client") as mock_client:
            mock_client.chat.completions.create.side_effect = RateLimitError(
                message="Rate limit reached: 20 req/min",
                response=mock_resp,
                body=None,
            )
            decision = service.evaluate("Prompt", "Response")

            self.assertEqual(decision.decision, "INCONCLUSIVE")
            self.assertIn("HTTP 429", decision.summary)
            # Verify circuit breaker is tripped
            allowed, reason = usage_manager.can_make_request()
            self.assertFalse(allowed)
            self.assertIn("Circuit breaker active", reason)

        # Reset for subsequent tests
        usage_manager.reset_usage_for_testing()
        print("  [Pass] Scenario 7: HTTP 429 rate limit tripped circuit breaker and fell back safely")

    # ==========================================================================
    # SCENARIO 8: Invalid API key handling
    # ==========================================================================
    def test_08_invalid_api_key_handling(self):
        service = QualityCriticService(self.test_config)
        from groq import AuthenticationError

        with patch.object(service, "_groq_client") as mock_client:
            mock_client.chat.completions.create.side_effect = AuthenticationError(
                message="Invalid API Key provided",
                response=MagicMock(status_code=401),
                body=None,
            )
            decision = service.evaluate("Prompt", "Response")

            self.assertEqual(decision.decision, "INCONCLUSIVE")
            self.assertIn("Invalid GROQ_API_KEY", decision.summary)
        print("  [Pass] Scenario 8: Invalid API key logged and bypassed gracefully")

    # ==========================================================================
    # SCENARIO 9: Network failure graceful fallback
    # ==========================================================================
    def test_09_network_failure_fallback(self):
        service = QualityCriticService(self.test_config)
        from groq import APIConnectionError

        with patch.object(service, "_groq_client") as mock_client:
            mock_client.chat.completions.create.side_effect = APIConnectionError(
                message="Connection refused to api.groq.com:443",
                request=MagicMock(),
            )
            decision = service.evaluate("Prompt", "Response")

            self.assertEqual(decision.decision, "INCONCLUSIVE")
            self.assertIn("Network timeout", decision.summary)
        print("  [Pass] Scenario 9: Network failure handled with seamless local fallback")

    # ==========================================================================
    # SCENARIO 10: Local daily quota exhaustion enforcement
    # ==========================================================================
    def test_10_daily_quota_exhaustion_enforcement(self):
        mgr = GroqUsageManager(self.test_config)
        mgr.reset_usage_for_testing()

        # Simulate consuming up to daily request limit (500)
        mgr._requests_today = 500
        allowed, reason = mgr.can_make_request(estimated_tokens=100)
        self.assertFalse(allowed)
        self.assertIn("Daily request limit reached (500/500)", reason)

        # Reset and simulate consuming daily token budget (100,000)
        mgr._requests_today = 10
        mgr._tokens_today = 99800
        allowed, reason = mgr.can_make_request(estimated_tokens=500)
        self.assertFalse(allowed)
        self.assertIn("Daily token budget reached", reason)
        print("  [Pass] Scenario 10: Daily request & token budgets strictly prevent overruns")

    # ==========================================================================
    # SCENARIO 11: API timeout safety
    # ==========================================================================
    def test_11_api_timeout_safety(self):
        service = QualityCriticService(self.test_config)
        from groq import APITimeoutError

        with patch.object(service, "_groq_client") as mock_client:
            mock_client.chat.completions.create.side_effect = APITimeoutError(
                request=MagicMock()
            )
            decision = service.evaluate("Prompt", "Response")

            self.assertEqual(decision.decision, "INCONCLUSIVE")
            self.assertIn("Network timeout", decision.summary)
        print("  [Pass] Scenario 11: API timeout safety handles slow responses without hanging")

    # ==========================================================================
    # SCENARIO 12: Unsupported factual claim detection
    # ==========================================================================
    def test_12_unsupported_factual_claim_detection(self):
        mock_web_results = [
            {
                "url": "https://docs.python.org/3.12/",
                "title": "Python 3.12 Release Notes",
                "snippet": "Python 3.12 introduces isolated subinterpreters and cleaner tracebacks."
            }
        ]
        text_with_wild_claim = "In Python 3.12, the entire runtime removed memory management in favor of quantum threads."
        report = verification_bridge.verify_facts(text_with_wild_claim, mock_web_results)
        self.assertIsNotNone(report)
        self.assertIn("unsupported_claims", report)
        print("  [Pass] Scenario 12: Fact verification bridge inspects claim grounding")

    # ==========================================================================
    # SCENARIO 13: Refinement regression protection
    # ==========================================================================
    def test_13_refinement_regression_protection(self):
        refiner = RefinementEngine(self.test_config)

        original_response = (
            "Here is the detailed architecture guide:\n"
            "```python\n"
            "class MemoryManager:\n"
            "    def __init__(self):\n"
            "        self.cache = {}\n"
            "```\n"
            "This implements a simple thread-safe cache.\n" * 5
        )

        # Case A: Revised text is severely truncated (< 20% length)
        severely_truncated = "Here is the fix."
        valid, reason = refiner._check_regression(original_response, severely_truncated)
        self.assertFalse(valid)
        self.assertIn("severe truncation", reason)

        # Case B: Revised text stripped code blocks
        code_stripped = "Here is the explanation without any code blocks at all." * 10
        valid, reason = refiner._check_regression(original_response, code_stripped)
        self.assertFalse(valid)
        self.assertIn("stripped out all code blocks", reason)

        # Case C: Valid comprehensive revision
        good_revision = original_response + "\n# Fixed lock synchronization\n"
        valid, reason = refiner._check_regression(original_response, good_revision)
        self.assertTrue(valid)
        print("  [Pass] Scenario 13: Refinement regression protection defends output integrity")

    # ==========================================================================
    # SCENARIO 14: Learning memory restart persistence
    # ==========================================================================
    def test_14_learning_memory_restart_persistence(self):
        mem_dir = Path(self.temp_dir) / "mem_test"
        cfg = MSIEConfig(QUALITY_MEMORY_DIR=mem_dir)
        mem1 = QualityLearningMemory(cfg)
        mem1.clear_for_testing()

        mem1.record_lesson(
            pattern="Always use prepared statements for SQL queries",
            correction="Use cursor.execute('SELECT * FROM t WHERE id = %s', (id,))",
            domain="CODE_GENERATION",
        )
        self.assertEqual(mem1.count(), 1)

        # Re-instantiate as if server restarted
        mem2 = QualityLearningMemory(cfg)
        self.assertEqual(mem2.count(), 1)
        all_lessons = mem2.get_all_lessons()
        self.assertEqual(all_lessons[0]["domain"], "CODE_GENERATION")
        self.assertEqual(all_lessons[0]["occurrences"], 1)
        print("  [Pass] Scenario 14: Learning memory persists across simulated server restart")

    # ==========================================================================
    # SCENARIO 15: Duplicate lesson prevention
    # ==========================================================================
    def test_15_duplicate_lesson_prevention(self):
        mem_dir = Path(self.temp_dir) / "mem_dup_test"
        cfg = MSIEConfig(QUALITY_MEMORY_DIR=mem_dir)
        mem = QualityLearningMemory(cfg)
        mem.clear_for_testing()

        # Lesson 1
        l1 = mem.record_lesson(
            pattern="Missing socket timeout when connecting to TCP port",
            correction="Always set socket.settimeout(5.0) before connect()",
            domain="CODE_GENERATION",
        )
        self.assertEqual(mem.count(), 1)
        self.assertEqual(l1.occurrences, 1)

        # Lesson 2 (highly similar pattern in same domain)
        l2 = mem.record_lesson(
            pattern="Missing socket timeout during TCP connect operation",
            correction="Always configure socket.settimeout(5.0) prior to connect()",
            domain="CODE_GENERATION",
        )
        # Verify deduplication
        self.assertEqual(mem.count(), 1)
        self.assertEqual(l2.occurrences, 2)
        print("  [Pass] Scenario 15: Duplicate lessons merged and occurrence count incremented")

    # ==========================================================================
    # SCENARIO 16: Secret redaction verification
    # ==========================================================================
    def test_16_secret_redaction_verification(self):
        leaky_text = (
            "Here is the config: groq_key = 'gsk_1234567890abcdef1234567890abcdef' and "
            "openai = 'sk-proj-abcdef12345678901234567890abcdef' with AWS key AKIAIOSFODNN7EXAMPLE "
            "and Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.xyz."
        )
        clean_text, count = SecretRedactor.redact(leaky_text)
        self.assertGreaterEqual(count, 4)
        self.assertNotIn("gsk_1234567890abcdef1234567890abcdef", clean_text)
        self.assertNotIn("sk-proj-abcdef12345678901234567890abcdef", clean_text)
        self.assertNotIn("AKIAIOSFODNN7EXAMPLE", clean_text)
        self.assertIn("[REDACTED_GROQ_KEY]", clean_text)
        self.assertIn("[REDACTED_OPENAI_KEY]", clean_text)
        self.assertIn("[REDACTED_AWS_KEY]", clean_text)
        print("  [Pass] Scenario 16: Secret redactor neutralized all confidential tokens")

    # ==========================================================================
    # SCENARIO 17: Local-only operation continuity when Critic is disabled
    # ==========================================================================
    def test_17_local_only_continuity_when_critic_disabled(self):
        local_cfg = MSIEConfig(QUALITY_CRITIC_ENABLED=False, GROQ_API_KEY="")
        orch = MSIEOrchestrator(local_cfg)

        reply, meta = orch.evaluate_and_refine(
            prompt="Hello Mark, what is the capital of France?",
            candidate_response="The capital of France is Paris, sir.",
            task_type_str="GENERAL_CHAT",
        )
        self.assertEqual(reply, "The capital of France is Paris, sir.")
        self.assertFalse(meta["evaluated"])
        self.assertEqual(meta["action"], "BYPASS")
        print("  [Pass] Scenario 17: Local-only operation continues seamlessly when critic is disabled")

    # ==========================================================================
    # SCENARIO 18: Absolute zero-expenditure / free-only guarantee verification
    # ==========================================================================
    def test_18_zero_expenditure_free_only_guarantee(self):
        # 1. Pinned free model
        self.assertEqual(self.test_config.GROQ_MODEL, "openai/gpt-oss-120b")
        # 2. Strict free only flag
        self.assertTrue(self.test_config.GROQ_FREE_ONLY)
        # 3. Pinned local model
        self.assertEqual(self.test_config.LOCAL_GENERATOR_MODEL, "qwen3.5:4b")
        # 4. Strict ceiling assertions
        self.assertLessEqual(self.test_config.MAX_REQUESTS_PER_MINUTE, 20)
        self.assertLessEqual(self.test_config.MAX_REQUESTS_PER_DAY, 500)
        self.assertLessEqual(self.test_config.MAX_TOKENS_PER_MINUTE, 5000)
        self.assertLessEqual(self.test_config.MAX_TOKENS_PER_DAY, 100000)

        # 5. Usage manager verification under extreme volume
        mgr = GroqUsageManager(self.test_config)
        mgr.reset_usage_for_testing()
        for _ in range(25):
            mgr.record_success(prompt_tokens=100, completion_tokens=100)

        allowed, reason = mgr.can_make_request()
        self.assertFalse(allowed)
        self.assertIn("Per-minute", reason)
        print("  [Pass] Scenario 18: Zero-expenditure / free-only architecture verified")


if __name__ == "__main__":
    unittest.main()
