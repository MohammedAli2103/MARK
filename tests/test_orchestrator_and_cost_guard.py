"""Unit tests for Phase 1 Orchestrator & Phase 12 Zero-Cost Policy Guard."""

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.orchestrator.models import OrchestratorTaskClass, WorkflowRoute
from backend.orchestrator.orchestrator import MarkOrchestrator
from backend.providers.cost_guard import CostTier, ProviderCostGuard
from backend.providers.llm_clients import GeminiFlashClient, LLMCallResult, OllamaClient


class TestOrchestratorAndCostGuard(unittest.TestCase):
    def test_01_simple_questions_route_directly_without_search(self):
        orch = MarkOrchestrator()
        d1 = orch.classify_and_route("Explain the difference between RAM and SSD in simple terms.")
        self.assertEqual(d1.route, WorkflowRoute.DIRECT_RESPONSE)
        self.assertFalse(d1.needs_research)
        self.assertFalse(d1.needs_planning)

        d2 = orch.classify_and_route("Explain how DNS resolution works from the moment a user enters a website URL until the website loads.")
        self.assertEqual(d2.route, WorkflowRoute.DIRECT_RESPONSE)
        self.assertFalse(d2.needs_research)

    def test_02_research_planning_and_e2e_routing(self):
        orch = MarkOrchestrator()
        d_res = orch.classify_and_route("Research the current capabilities and limitations of local AI coding assistants.")
        self.assertEqual(d_res.route, WorkflowRoute.RESEARCH_RESPONSE)
        self.assertTrue(d_res.needs_research)

        d_plan = orch.classify_and_route("Create a complete implementation plan for a student management system.")
        self.assertEqual(d_plan.route, WorkflowRoute.PLAN_ONLY)
        self.assertTrue(d_plan.needs_planning)

        d_e2e = orch.classify_and_route(
            "Research the latest official documentation for a backend authentication solution and implement a basic interface in the existing workspace.",
            has_workspace=True,
        )
        self.assertEqual(d_e2e.route, WorkflowRoute.AGENTIC_WORKFLOW)
        self.assertTrue(d_e2e.needs_research)
        self.assertTrue(d_e2e.needs_planning)
        self.assertTrue(d_e2e.needs_execution)
        self.assertTrue(d_e2e.needs_verification)

    def test_03_zero_cost_guard_blocks_paid_tiers_and_trips_on_429(self):
        guard = ProviderCostGuard()
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test_key", "GEMINI_PAID_ALLOWED": "true"}, clear=False):
            ok, reason = guard.can_use("gemini", estimated_tokens=100)
            self.assertFalse(ok)
            self.assertIn("forbidden", reason.lower())

        with patch.dict(os.environ, {"XAI_API_KEY": "xai_test", "XAI_FREE_TIER_VERIFIED": "false"}, clear=False):
            ok, reason = guard.can_use("xai", estimated_tokens=100)
            self.assertFalse(ok)

        # Trip circuit breaker on 429 using isolated DB
        import tempfile
        from backend.persistence.database import MarkDatabase
        with tempfile.TemporaryDirectory() as tmp:
            tmp_db = MarkDatabase(Path(tmp) / "cg.db")
            with patch("backend.providers.cost_guard.mark_db", tmp_db):
                guard2 = ProviderCostGuard()
                guard2.record_quota_error("gemini", 429, "RESOURCE_EXHAUSTED")
                with patch.dict(os.environ, {"GEMINI_API_KEY": "test_key", "GEMINI_PAID_ALLOWED": "false", "GEMINI_FREE_ONLY": "true"}, clear=False):
                    ok, reason = guard2.can_use("gemini", estimated_tokens=100)
                    self.assertFalse(ok)
                    self.assertIn("Circuit breaker", reason)

    def test_04_gemini_fail_safe_never_mislabels_local_fallback_as_gemini(self):
        ollama = OllamaClient()
        gem = GeminiFlashClient(ollama=ollama)
        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}, clear=False), \
             patch.object(ollama, "chat", return_value=LLMCallResult(
                 text="local response",
                 model_used="ollama:qwen3.5:4b",
                 provider="ollama",
                 requested_model="qwen3.5:4b",
             )):
            res = gem.generate("Plan this task")
            self.assertTrue(res.used_fallback)
            self.assertTrue(res.reduced_capabilities)
            self.assertNotEqual(res.model_used, "gemini:gemini-2.5-flash")
            self.assertIn("local_fallback", res.model_used)


if __name__ == "__main__":
    unittest.main()
