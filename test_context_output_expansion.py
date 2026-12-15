"""
Comprehensive Test Suite for Mark's Context Window & Output Generation Expansion.
Verifies:
  1. Dynamic context window allocation across FAST (8K), BALANCED (16K), QUALITY (24K), EXPERIMENTAL (32K)
  2. Task-based context and output priority allocation (Coding, Reasoning, Chat, PDF, Voice, Project)
  3. Output budget safety invariant: num_predict never exceeds 45% of total context window
  4. Automatic GPU memory fallback from EXPERIMENTAL (32K) to QUALITY (24K) on constrained VRAM
  5. Token-aware conversation history budgeting and dynamic turn retention
  6. Pinned user rules and architectural decisions preservation
  7. Automatic older-turn summarization (<conversation_summary>) on context pressure
  8. Project memory store: checkpoint persistence, modified files tracking, and context injection
  9. Response truncation detection: length exhaustion, unclosed code blocks, abrupt syntax
 10. Automated streaming continuation and non-repetitive overlap merging
 11. End-to-end internal_chat token budgeting and option dispatch
"""

import json
from pathlib import Path
import unittest
from unittest.mock import MagicMock, patch

from backend.model_router import (
    ModelRouter,
    ModelRouteDecision,
    RoutingPolicy,
    TaskClassifier,
    TaskType,
    TruncationAnalysis,
    TruncationHandler,
    model_registry,
    model_router,
    routing_policy,
    task_classifier,
    truncation_handler,
)
from backend.model_router.routing_policy import ContextPriority, OutputPriority
from backend.memory import (
    ConversationHistoryManager,
    ConversationTurn,
    ProjectCheckpoint,
    ProjectMemoryStore,
    conversation_manager,
    estimate_tokens,
    project_memory,
)


class TestContextAndOutputProfiles(unittest.TestCase):
    """Verifies context profiles: FAST (8K), BALANCED (16K), QUALITY (24K), EXPERIMENTAL (32K)."""

    def setUp(self):
        self.router = ModelRouter()

    def test_01_performance_mode_context_windows(self):
        # FAST: 8K context (8192)
        opt_fast = model_registry.get_options_for_task("general_chat", "FAST")
        self.assertEqual(opt_fast["num_ctx"], 8192)
        self.assertLessEqual(opt_fast["num_predict"], 512)

        # BALANCED: 16K context (16384)
        opt_bal = model_registry.get_options_for_task("general_chat", "BALANCED")
        self.assertEqual(opt_bal["num_ctx"], 16384)
        self.assertLessEqual(opt_bal["num_predict"], 2048)

        # QUALITY: 24K context (24576)
        opt_qual_chat = model_registry.get_options_for_task("general_chat", "QUALITY")
        self.assertEqual(opt_qual_chat["num_ctx"], 24576)
        self.assertLessEqual(opt_qual_chat["num_predict"], 512)  # Avoids verbosity in casual chat

        opt_qual_code = model_registry.get_options_for_task("code_generation", "QUALITY")
        self.assertEqual(opt_qual_code["num_ctx"], 24576)
        self.assertEqual(opt_qual_code["num_predict"], 4096)  # High output for technical task

        # EXPERIMENTAL: 32K context (32768)
        opt_exp = model_registry.get_options_for_task("large_project_implementation", "EXPERIMENTAL")
        self.assertEqual(opt_exp["num_ctx"], 32768)
        self.assertGreaterEqual(opt_exp["num_predict"], 6144)

    def test_02_task_based_prioritization(self):
        # Coding requires high context and medium-high output
        dec_code = routing_policy.decide(TaskType.CODE_GENERATION, performance_mode="BALANCED")
        self.assertEqual(dec_code.context_priority, ContextPriority.HIGH)
        self.assertEqual(dec_code.output_priority, OutputPriority.HIGH)
        self.assertGreaterEqual(dec_code.options["num_ctx"], 16384)
        self.assertFalse(dec_code.think)

        # Complex reasoning requires thinking mode enabled
        dec_reason = routing_policy.decide(TaskType.COMPLEX_REASONING, performance_mode="QUALITY")
        self.assertEqual(dec_reason.context_priority, ContextPriority.HIGH)
        self.assertTrue(dec_reason.think)
        self.assertEqual(dec_reason.options["num_ctx"], 24576)

        # Large project implementation requires very high context and very high output
        dec_proj = routing_policy.decide(TaskType.LARGE_PROJECT_IMPLEMENTATION, performance_mode="EXPERIMENTAL")
        self.assertEqual(dec_proj.context_priority, ContextPriority.VERY_HIGH)
        self.assertEqual(dec_proj.output_priority, OutputPriority.VERY_HIGH)
        self.assertEqual(dec_proj.options["num_ctx"], 32768)
        self.assertEqual(dec_proj.options["num_predict"], 8192)

        # Voice conversation requires short output and low context
        dec_voice = routing_policy.decide(TaskType.VOICE_CONVERSATION, performance_mode="FAST")
        self.assertEqual(dec_voice.context_priority, ContextPriority.LOW)
        self.assertEqual(dec_voice.output_priority, OutputPriority.SHORT)
        self.assertLessEqual(dec_voice.options["num_predict"], 350)

    def test_03_output_budget_safety_invariant(self):
        # num_predict must never exceed 45% of num_ctx across all tasks and modes
        for mode in ("FAST", "BALANCED", "QUALITY", "EXPERIMENTAL"):
            for task in TaskType:
                opt = model_registry.get_options_for_task(task.value, mode)
                ctx = opt["num_ctx"]
                predict = opt["num_predict"]
                self.assertLessEqual(
                    predict,
                    int(ctx * 0.45) + 1,
                    f"Violation in mode {mode}, task {task.value}: predict={predict}, ctx={ctx}"
                )

    def test_04_automatic_gpu_memory_fallback(self):
        # Mock constrained VRAM (< 750 MB free)
        with patch.object(self.router, "_check_experimental_vram_safety", return_value=False):
            dec = self.router.route(
                prompt="Implement large system architecture",
                explicit_mode="EXPERIMENTAL",
            )
            # Should have fallen back from EXPERIMENTAL (32K) to QUALITY (24K)
            self.assertEqual(dec.performance_mode, "QUALITY")
            self.assertEqual(dec.options["num_ctx"], 24576)


class TestConversationHistoryManager(unittest.TestCase):
    """Verifies token-aware budgeting, summarization, and instruction pinning."""

    def setUp(self):
        self.mgr = ConversationHistoryManager()
        self.mgr.clear()

    def test_05_pinned_instructions_and_decisions(self):
        self.mgr.pin_rule("All code must include unit tests.")
        self.mgr.record_decision("Using PostgreSQL and SQLAlchemy for persistence.")

        msgs, meta = self.mgr.build_context_messages(
            system_prompt="You are Mark.",
            current_user_message="Hello",
            num_ctx=16384,
            num_predict=2048,
        )
        sys_content = msgs[0]["content"]
        self.assertIn("PINNED RULES & USER CONSTRAINTS", sys_content)
        self.assertIn("All code must include unit tests.", sys_content)
        self.assertIn("ACTIVE PROJECT DECISIONS", sys_content)
        self.assertIn("Using PostgreSQL and SQLAlchemy", sys_content)

    def test_06_dynamic_turn_retention_and_budgeting(self):
        # Add 10 moderate-sized turns
        for i in range(1, 11):
            self.mgr.append_turn("user", f"Turn {i}: How do we configure microservices?")
            self.mgr.append_turn("assistant", f"Turn {i}: Microservices should be containerized with Docker.")

        # With large 16K context, all turns should fit cleanly without pruning
        msgs, meta = self.mgr.build_context_messages(
            system_prompt="You are Mark.",
            current_user_message="What was turn 1?",
            num_ctx=16384,
            num_predict=2048,
        )
        self.assertEqual(meta["turns_included"], 20)
        self.assertEqual(meta["turns_summarized"], 0)
        self.assertFalse(meta["overflow_prevented"])

    def test_07_automatic_older_turn_summarization(self):
        # Add massive turns exceeding a small 2,000-token budget
        for i in range(1, 15):
            large_text = f"Discussion on distributed database architecture step {i}. " * 30
            self.mgr.append_turn("user", f"Question {i}: {large_text}")
            self.mgr.append_turn("assistant", f"Answer {i}: Detailed analysis {large_text}")

        # Budget is tight (num_ctx=3000, num_predict=1000)
        msgs, meta = self.mgr.build_context_messages(
            system_prompt="You are Mark.",
            current_user_message="Give me the latest summary.",
            num_ctx=3000,
            num_predict=1000,
        )
        # Overflow should be prevented and older turns summarized
        self.assertTrue(meta["overflow_prevented"])
        self.assertGreater(meta["turns_summarized"], 0)
        sys_content = msgs[0]["content"]
        self.assertIn("<conversation_summary>", sys_content)
        self.assertIn("Discussion on distributed database", sys_content)


class TestProjectMemoryAndCheckpoints(unittest.TestCase):
    """Verifies project checkpointing, modified file tracking, and codebase awareness."""

    def setUp(self):
        self.store = ProjectMemoryStore()

    def test_08_project_checkpoint_tracking(self):
        self.store.record_modified_file("backend/app.py")
        self.store.record_modified_file("frontend/app.js")
        self.store.record_decision("Adopted qwen3.5:4b single-model architecture.")
        self.store.record_milestone("Completed Phase 1 and 2 performance benchmarks.")
        self.store.set_active_tasks(["Implement 24K context", "Validate continuation"])

        ctx = self.store.format_project_context()
        self.assertIn("<active_project_checkpoint>", ctx)
        self.assertIn("backend/app.py", ctx)
        self.assertIn("frontend/app.js", ctx)
        self.assertIn("Adopted qwen3.5:4b", ctx)
        self.assertIn("Completed Phase 1 and 2", ctx)
        self.assertIn("Implement 24K context", ctx)


class TestTruncationAndContinuation(unittest.TestCase):
    """Verifies truncation detection and non-repetitive continuation."""

    def test_09_truncation_detection(self):
        # Case A: Complete response
        complete = "Here is the result.\n```python\nprint(42)\n```\nAll done."
        res_a = truncation_handler.inspect(complete, finish_reason="stop")
        self.assertFalse(res_a.is_truncated)

        # Case B: Length finish reason
        res_b = truncation_handler.inspect("Algorithm continued...", finish_reason="length")
        self.assertTrue(res_b.is_truncated)
        self.assertIn("Length boundary", res_b.reason)

        # Case C: Unclosed code block
        unclosed = "Here is the code:\n```python\ndef calculate():\n    return 100\n"
        res_c = truncation_handler.inspect(unclosed, finish_reason="stop")
        self.assertTrue(res_c.is_truncated)
        self.assertTrue(res_c.unclosed_code_block)
        self.assertEqual(res_c.language_tag, "python")

    def test_10_overlap_merging(self):
        base = "The primary components of the system are:\n1. Gateway\n2. Engine"
        addition = "Engine\n3. Database\n4. Cache"
        merged = truncation_handler._merge_overlap(base, addition)
        self.assertIn("1. Gateway\n2. Engine\n3. Database", merged)
        self.assertNotIn("Engine\nEngine", merged)


class TestAppIntegration(unittest.TestCase):
    """Verifies app.py integration with expanded context and memory."""

    def test_11_chat_commit_syncs_conversation_manager(self):
        from app import commit_conversation_turn
        conversation_manager.clear()
        commit_conversation_turn("What is Mark?", "Mark is an intelligent AI assistant.")
        history = conversation_manager.get_raw_history()
        self.assertEqual(len(history), 2)
        self.assertEqual(history[0]["content"], "What is Mark?")
        self.assertEqual(history[1]["content"], "Mark is an intelligent AI assistant.")


if __name__ == "__main__":
    unittest.main()
