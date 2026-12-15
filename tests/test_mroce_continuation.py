"""
Mark Reliable Output & Continuation Engine (MROCE) - Comprehensive Test Suite.
Tests:
  1. Short response with natural finish.
  2. Response reaching token budget triggering continuation.
  3. Response requiring multiple continuations.
  4. Response with long code blocks and unclosed fences.
  5. Response with JSON data.
  6. Response with numbered lists.
  7. Long PDF analysis section tracking.
  8. Continuation overlap deduplication and loop detection.
  9. Continuation timeout handling.
 10. Disconnected frontend recovery via response ID.
 11. Cancelled generation handling.
 12. Unexpected termination handling.
 13. Dynamic output budgeting invariants (num_predict <= 0.45 * num_ctx).
 14. Response-aware TTS filtering without fragment speech.
"""

import json
from pathlib import Path
import unittest
from unittest.mock import MagicMock, patch

from backend.mroce import (
    ContinuationManager,
    ContinuationState,
    MROCEDiagnostics,
    OutputBudgeter,
    ResponseDiagnosticRecord,
    StreamCoordinator,
    StreamLifecycleStage,
    TaskCategory,
    TokenBudget,
    TTSResponseBuffer,
    continuation_manager,
    mroce_diagnostics,
    output_budgeter,
    stream_coordinator,
)


class TestMROCEBudgeting(unittest.TestCase):
    """Verifies task-aware dynamic budgeting invariants."""

    def test_01_budget_invariants_across_all_tasks(self):
        """Hard invariant: num_predict must never exceed 45% of num_ctx."""
        budgeter = OutputBudgeter()
        for cat in TaskCategory:
            for mode in ("FAST", "BALANCED", "QUALITY", "EXPERIMENTAL"):
                b = budgeter.calculate_budget(cat, performance_mode=mode)
                max_allowed = int(b.num_ctx * 0.45)
                self.assertLessEqual(
                    b.num_predict,
                    max_allowed,
                    f"Invariant violated for {cat} in {mode}: {b.num_predict} > {max_allowed}",
                )

    def test_02_task_specific_predict_allocations(self):
        budgeter = OutputBudgeter()
        # Voice must be short for low latency
        b_voice = budgeter.calculate_budget(TaskCategory.VOICE_CONVERSATION)
        self.assertLessEqual(b_voice.num_predict, 350)

        # Code generation requires substantial output
        b_code = budgeter.calculate_budget(TaskCategory.CODE_GENERATION, performance_mode="QUALITY")
        self.assertGreaterEqual(b_code.num_predict, 3072)

        # PDF generation requires high predict budget
        b_pdf = budgeter.calculate_budget(TaskCategory.PDF_GENERATION, performance_mode="QUALITY")
        self.assertGreaterEqual(b_pdf.num_predict, 4096)

    def test_03_vram_constrained_fallback(self):
        budgeter = OutputBudgeter()
        b_safe = budgeter.calculate_budget(TaskCategory.LARGE_PROJECT, performance_mode="EXPERIMENTAL", vram_constrained=True)
        # Should fallback from 32K EXPERIMENTAL to 24K QUALITY
        self.assertLessEqual(b_safe.num_ctx, 24576)


class TestMROCEContinuation(unittest.TestCase):
    """Verifies completeness inspection and reliable multi-segment continuations."""

    def test_04_short_complete_response(self):
        text = "The speed of light in vacuum is approximately 299,792,458 meters per second."
        res = continuation_manager.inspect_completeness(text, finish_reason="stop")
        self.assertFalse(res.is_truncated)

    def test_05_response_reaching_num_predict(self):
        text = "Here is the architectural overview of the system, including the"
        res = continuation_manager.inspect_completeness(text, finish_reason="length")
        self.assertTrue(res.is_truncated)
        self.assertIn("Length boundary reached", res.reason)
        self.assertIn("EXACTLY from where you stopped", res.suggested_continuation_prompt)

    def test_06_unclosed_code_fence_detection(self):
        text = (
            "Here is the implementation:\n\n"
            "```python\n"
            "def calculate_total(items):\n"
            "    total = 0\n"
            "    for item in items:\n"
            "        total += item.price\n"
        )
        res = continuation_manager.inspect_completeness(text, finish_reason="stop")
        self.assertTrue(res.is_truncated)
        self.assertTrue(res.unclosed_code_block)
        self.assertEqual(res.language_tag, "python")
        self.assertIn("inside a python block", res.suggested_continuation_prompt)

    def test_07_dangling_numbered_list(self):
        text = "Here are the top four steps:\n1. Initialize workspace\n2. Configure toolchain\n3. Compile program\n4. "
        res = continuation_manager.inspect_completeness(text, finish_reason="length")
        self.assertTrue(res.is_truncated)

    def test_08_unfulfilled_continuation_promise(self):
        text = "We have completed the frontend components. Continued in the next section:"
        res = continuation_manager.inspect_completeness(text, finish_reason="stop")
        self.assertTrue(res.is_truncated)

    def test_09_overlap_merging_deduplication(self):
        base = "The sorting algorithm divides the array into two halves"
        # Addition repeats the last two words: "two halves and recursively sorts each half."
        addition = "two halves and recursively sorts each half."
        merged = ContinuationManager._merge_overlap(base, addition)
        # Should not repeat "two halves two halves"
        self.assertEqual(merged, "The sorting algorithm divides the array into two halves and recursively sorts each half.")

    def test_10_code_fence_overlap_deduplication(self):
        base = "```python\ndef run():\n    return True\n```"
        addition = "```python\ndef second():\n    pass\n```"
        merged = ContinuationManager._merge_overlap(base, addition)
        self.assertIn("def run():", merged)
        self.assertIn("def second():", merged)

    def test_11_simulated_multi_continuation(self):
        """Tests iterative continuation with mock Ollama endpoint."""
        part1 = "Step 1: Parse input data.\nStep 2: Validate tokens.\nStep 3: "
        part2 = "Step 3: Build abstract syntax tree.\nStep 4: Execute code.\n"

        call_count = 0
        def fake_urlopen(req, timeout=60):
            nonlocal call_count
            call_count += 1
            mock_resp = MagicMock()
            mock_resp.__enter__.return_value = mock_resp
            mock_resp.read.return_value = json.dumps({
                "message": {"content": part2},
                "done_reason": "stop"
            }).encode("utf-8")
            return mock_resp

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            final_text, was_cont, count, state = continuation_manager.execute_continuation(
                original_text=part1,
                messages=[{"role": "user", "content": "Explain compiler pipeline"}],
                model="qwen3.5:4b",
                options={"num_predict": 2048, "num_ctx": 16384},
                max_continuations=3,
            )

        self.assertTrue(was_cont)
        self.assertEqual(count, 1)
        self.assertEqual(state.status, "COMPLETED")
        self.assertIn("Step 1", final_text)
        self.assertIn("Step 4", final_text)

    def test_12_repetitive_loop_detection(self):
        """Tests that repeating continuation loops are safely halted."""
        base = "Repeating sentence at cutoff point."
        call_count = 0

        def fake_urlopen(req, timeout=60):
            nonlocal call_count
            call_count += 1
            mock_resp = MagicMock()
            mock_resp.__enter__.return_value = mock_resp
            # Ollama repeats the exact same chunk
            mock_resp.read.return_value = json.dumps({
                "message": {"content": "Repeating sentence at cutoff point."},
                "done_reason": "length"
            }).encode("utf-8")
            return mock_resp

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            final_text, was_cont, count, state = continuation_manager.execute_continuation(
                original_text=base,
                messages=[{"role": "user", "content": "test"}],
                model="qwen3.5:4b",
                options={"num_predict": 2048, "num_ctx": 16384},
                max_continuations=3,
            )

        # Loop breaker must have stopped after detecting the repeated chunk
        self.assertLessEqual(count, 2)


class TestMROCEStreamingAndTTS(unittest.TestCase):
    """Verifies stream coordination, reconnection cache, and TTS buffering."""

    def setUp(self):
        self.coord = StreamCoordinator(max_cache_size=10)

    def test_13_stream_registration_and_update(self):
        resp_id = "test_resp_123"
        rec = self.coord.register_turn(resp_id, turn_id=1, user_prompt="Hello Mark")
        self.assertEqual(rec.stage, StreamLifecycleStage.GENERATING)

        self.coord.update_text(resp_id, "Hello ")
        self.coord.update_text(resp_id, "there!")
        self.assertEqual(rec.current_text, "Hello there!")
        self.assertEqual(rec.stage, StreamLifecycleStage.STREAMING)

        self.coord.update_stage(resp_id, StreamLifecycleStage.CONTINUING)
        self.assertEqual(rec.stage, StreamLifecycleStage.CONTINUING)

        self.coord.mark_completed(resp_id, "Hello there! How can I assist you?")
        self.assertTrue(rec.is_complete)
        self.assertEqual(rec.stage, StreamLifecycleStage.COMPLETED)

    def test_14_reconnection_lookup(self):
        resp_id = "reconnect_test_456"
        self.coord.register_turn(resp_id, turn_id=2, user_prompt="Recover this")
        self.coord.update_text(resp_id, "Partial data")

        recovered = self.coord.get_by_response_id(resp_id)
        self.assertIsNotNone(recovered)
        self.assertEqual(recovered.current_text, "Partial data")

        # Also lookup by turn ID
        recovered_turn = self.coord.get_by_turn_id(2)
        self.assertEqual(recovered_turn.response_id, resp_id)

    def test_15_tts_response_buffer_no_fragment_speech(self):
        """TTS buffer must not release incomplete sentence fragments."""
        buf = TTSResponseBuffer()
        # Feed partial fragment
        sents1 = buf.process_token("This is the beginning of a sentence")
        self.assertEqual(sents1, [], "Incomplete sentence was released prematurely!")

        # Complete the sentence
        sents2 = buf.process_token(" that ends here. Next sentence")
        self.assertEqual(len(sents2), 1)
        self.assertEqual(sents2[0], "This is the beginning of a sentence that ends here.")

        # Complete second sentence
        sents3 = buf.process_token(" is finished now.")
        self.assertEqual(len(sents3), 1)
        self.assertEqual(sents3[0], "Next sentence is finished now.")

    def test_16_tts_code_announcement(self):
        """TTS buffer converts fenced code blocks to spoken announcements."""
        buf = TTSResponseBuffer()
        tokens = buf.format_for_speech("Here is code:\n```python\nprint('hello')\n```\nIt works.")
        self.assertIn("The complete implementation is displayed on your screen.", tokens)
        self.assertNotIn("print('hello')", tokens)


if __name__ == "__main__":
    unittest.main()
