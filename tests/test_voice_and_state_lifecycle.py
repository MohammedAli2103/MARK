"""
Comprehensive Automated Test Suite for Mark: Voice Pipeline, Conversation State & Backend Reliability.
Verifies Scenarios A through H specified in Master Directive:
- Scenario A: Normal Voice Conversation (Single utterance -> single turn, no duplicate)
- Scenario B: Immediate Wake Word + Command ("Hey Mark, create a PDF..." -> immediate command, no greeting delay)
- Scenario C: File Generation via Voice (Deterministic PDF creation, exactly 1 artifact, short audio confirmation)
- Scenario D: Voice-to-Text Switching (Voice interrupt -> text submit, no stale voice replay/duplication)
- Scenario E: Repeated Identical Commands (User says same command twice -> 2 distinct turns, no naive text drop)
- Scenario F: Rapid Consecutive Commands (Quick multi-turn conversation with strict monotonic turn IDs)
- Scenario G: Backend Disconnection & Recovery (Hysteresis on transient failure, clean reconnect)
- Scenario H: Normal Text Conversation (Keyboard/UI text chat without voice interference)
"""

import json
import os
import re
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

# Ensure root is in path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app
from app import (
    cancel_turn,
    get_next_turn_id,
    get_current_turn_id,
    is_turn_active,
    commit_conversation_turn,
    internal_chat,
    voice_chat_handler,
    _conversation_history,
    _conversation_lock,
)
from voice_service import VoiceService, VoiceState, VoiceTurn, TurnMetrics, WAKE_WORD_PATTERN, EXIT_PATTERNS
from backend.pdf.generator import detect_pdf_intent, CREATE_NEW_DOCUMENT, generation_state


class MockTTS:
    def __init__(self):
        self.spoken = []
        self._is_speaking = False

    def speak(self, text, **kwargs):
        self._is_speaking = True
        self.spoken.append(text)
        time.sleep(0.01)
        self._is_speaking = False

    def speak_stream(self, sentence_queue, **kwargs):
        self._is_speaking = True
        on_start = kwargs.get("on_playback_start")
        if on_start:
            on_start()
        while True:
            s = sentence_queue.get()
            if s is None:
                break
            self.spoken.append(s)
            time.sleep(0.005)
        self._is_speaking = False

    def is_speaking(self):
        return self._is_speaking

    def stop(self):
        self._is_speaking = False


class TestScenariosAThroughH(unittest.TestCase):
    def setUp(self):
        with _conversation_lock:
            _conversation_history.clear()
        self.tts = MockTTS()

    def test_scenario_a_normal_voice_conversation(self):
        """Scenario A: Normal voice conversation produces exactly one turn, one response, no duplicates."""
        mock_chat = MagicMock(return_value="It is currently 8:00 PM, sir.")
        vs = VoiceService(
            chat_fn=mock_chat,
            commit_history_fn=commit_conversation_turn,
            turn_id_fn=get_next_turn_id,
        )
        vs.tts_engine = self.tts
        vs.enabled = True
        vs.session_active = True
        vs.session_id = "test_scenario_a"

        tid = vs._next_turn_id()
        turn = VoiceTurn(vs.session_id, tid)
        turn.transcript = "What time is it?"
        with vs._turn_lock:
            vs.current_turn = turn

        vs._process_command(turn, vs._worker_generation)

        # Assertions
        self.assertEqual(turn.state, "COMPLETE")
        self.assertEqual(mock_chat.call_count, 1, "LLM must be invoked exactly once per utterance")
        self.assertEqual(vs.last_reply, "It is currently 8:00 PM, sir.")

        # Shared conversation history must contain exactly 1 user turn and 1 assistant turn
        with _conversation_lock:
            self.assertEqual(len(_conversation_history), 2)
            self.assertEqual(_conversation_history[0]["content"], "What time is it?")
            self.assertEqual(_conversation_history[1]["content"], "It is currently 8:00 PM, sir.")

    def test_scenario_b_immediate_wake_word_and_command(self):
        """Scenario B: Immediate wake word + command triggers command execution without greeting delay."""
        processed_turns = []

        def mock_chat(prompt, stream_callback=None):
            processed_turns.append(prompt)
            if stream_callback:
                stream_callback("Right away, sir. Creating the requested tables.")
            return "Right away, sir. Creating the requested tables."

        vs = VoiceService(
            chat_fn=mock_chat,
            commit_history_fn=commit_conversation_turn,
            turn_id_fn=get_next_turn_id,
            wake_transcribe_fn=lambda audio: "hey mark create a pdf of tables from 1 to 10",
        )
        vs.tts_engine = self.tts
        vs.enabled = True
        vs.session_id = "test_scenario_b"

        # Check wake word utterance extraction
        dummy_audio = np.zeros(16000 * 2, dtype=np.float32)
        detected, extra_command = vs._check_wake_word_utterance(dummy_audio, vs._worker_generation)

        self.assertTrue(detected, "Wake word must be detected")
        self.assertEqual(extra_command, "create a pdf of tables from 1 to 10")

        # Now simulate immediate inline execution
        turn = VoiceTurn(vs.session_id, vs._next_turn_id())
        turn.transcript = extra_command
        turn.metrics.t_speech_start = time.time() - 1.2
        turn.metrics.t_speech_endpoint = time.time() - 0.2
        turn.metrics.t_transcribe_start = time.time()
        turn.metrics.t_transcribe_end = time.time()

        vs._process_command(turn, vs._worker_generation)

        self.assertEqual(len(processed_turns), 1)
        self.assertEqual(processed_turns[0], "create a pdf of tables from 1 to 10")
        self.assertEqual(turn.state, "COMPLETE")

        # Verify TurnMetrics instrumentation
        metrics = turn.metrics.summary()
        self.assertIsNotNone(metrics.get("speech_duration_ms"))
        self.assertIsNotNone(metrics.get("llm_total_gen_ms"))
        self.assertFalse(metrics.get("cancelled"))

    def test_scenario_c_file_generation_through_voice(self):
        """Scenario C: PDF generation via voice produces exactly 1 PDF, sets artifact, returns short spoken reply."""
        prompt = "Create a PDF of tables from 1 to 10"
        intent, _ = detect_pdf_intent(prompt)
        self.assertEqual(intent, CREATE_NEW_DOCUMENT)

        with patch("app.generate_pdf_from_prompt") as mock_gen_pdf:
            mock_record = MagicMock()
            mock_record.display_name = "Tables_1_to_10.pdf"
            mock_record.to_dict.return_value = {
                "artifact_id": "test-uuid-1234",
                "display_name": "Tables_1_to_10.pdf",
                "status": "ready",
            }
            mock_gen_pdf.return_value = (mock_record, "Created PDF containing multiplication tables 1 to 10.")

            reply = voice_chat_handler(prompt)

            self.assertEqual(mock_gen_pdf.call_count, 1, "PDF generation must only be triggered once")
            self.assertIn("Tables_1_to_10.pdf", reply)
            # Spoken response must be concise confirmation, not raw document content
            self.assertTrue(len(reply) < 150)
            self.assertIsNotNone(app.voice_service.last_artifact)
            self.assertEqual(app.voice_service.last_artifact["artifact_id"], "test-uuid-1234")

    def test_scenario_d_voice_to_text_transition(self):
        """Scenario D: Voice-to-text switching cleanly cancels in-flight voice turn; no resurrection in history."""
        slow_event = threading.Event()

        def slow_chat(prompt, stream_callback=None):
            slow_event.wait(timeout=2.0)
            return "Late voice response."

        vs = VoiceService(
            chat_fn=slow_chat,
            commit_history_fn=commit_conversation_turn,
            turn_id_fn=get_next_turn_id,
        )
        vs.tts_engine = self.tts
        vs.enabled = True
        vs.session_active = True
        vs.session_id = "test_scenario_d"

        orig_vs = app.voice_service
        app.voice_service = vs
        try:
            tid = vs._next_turn_id()
            voice_turn = VoiceTurn(vs.session_id, tid)
            voice_turn.transcript = "Hey Mark create a complex report"
            with vs._turn_lock:
                vs.current_turn = voice_turn

            worker_thread = threading.Thread(target=vs._process_command, args=(voice_turn, vs._worker_generation))
            worker_thread.start()

            time.sleep(0.05)  # Let thinking begin

            # User interrupts / switches to text
            app.cancel_turn("mode_switch_to_text")
            slow_event.set()
            worker_thread.join(timeout=2.0)

            # Assert voice turn was cancelled
            self.assertTrue(voice_turn.is_cancelled(), "Voice turn must be cancelled")
            self.assertEqual(voice_turn.state, "CANCELLED")

            # Telemetry should NOT have the cancelled transcript as a valid completed turn
            st = vs.get_status()
            self.assertTrue(st["turn_cancelled"])
            self.assertEqual(st["last_transcript"], "")
            self.assertEqual(st["last_reply"], "")

            # Now user sends a normal text prompt
            with _conversation_lock:
                self.assertEqual(len(_conversation_history), 0, "No cancelled voice turn in history")

            # Submit text turn
            commit_conversation_turn("Hello from text", "Hello, how can I help you today?")
            with _conversation_lock:
                self.assertEqual(len(_conversation_history), 2)
                self.assertEqual(_conversation_history[0]["content"], "Hello from text")
                self.assertEqual(_conversation_history[1]["content"], "Hello, how can I help you today?")
        finally:
            app.voice_service = orig_vs

    def test_scenario_e_repeated_identical_commands(self):
        """Scenario E: User intentionally repeats the exact same command; both are executed with distinct turn IDs."""
        call_count = 0

        def counting_chat(prompt, stream_callback=None):
            nonlocal call_count
            call_count += 1
            return f"Answer #{call_count} to: {prompt}"

        vs = VoiceService(
            chat_fn=counting_chat,
            commit_history_fn=commit_conversation_turn,
            turn_id_fn=get_next_turn_id,
        )
        vs.tts_engine = self.tts
        vs.enabled = True
        vs.session_active = True
        vs.session_id = "test_scenario_e"

        # Turn 1
        t1 = vs._next_turn_id()
        turn1 = VoiceTurn(vs.session_id, t1)
        turn1.transcript = "What time is it?"
        with vs._turn_lock:
            vs.current_turn = turn1
        vs._process_command(turn1, vs._worker_generation)

        # Turn 2: Exact same utterance
        t2 = vs._next_turn_id()
        turn2 = VoiceTurn(vs.session_id, t2)
        turn2.transcript = "What time is it?"
        with vs._turn_lock:
            vs.current_turn = turn2
        vs._process_command(turn2, vs._worker_generation)

        # Assertions
        self.assertNotEqual(t1, t2, "Turn IDs must be strictly monotonic and unique")
        self.assertEqual(call_count, 2, "Both identical commands must be processed")
        self.assertEqual(turn1.state, "COMPLETE")
        self.assertEqual(turn2.state, "COMPLETE")

        with _conversation_lock:
            self.assertEqual(len(_conversation_history), 4, "Must have 4 items (2 user, 2 assistant)")
            self.assertEqual(_conversation_history[0]["content"], "What time is it?")
            self.assertEqual(_conversation_history[2]["content"], "What time is it?")

    def test_scenario_f_rapid_consecutive_commands(self):
        """Scenario F: Rapid consecutive commands in active session work smoothly."""
        vs = VoiceService(
            chat_fn=lambda p, stream_callback=None: f"Processed: {p}",
            commit_history_fn=commit_conversation_turn,
            turn_id_fn=get_next_turn_id,
        )
        vs.tts_engine = self.tts
        vs.enabled = True
        vs.session_active = True
        vs.session_id = "test_scenario_f"

        commands = ["Show status", "Check disk space", "List files"]
        turn_ids = []

        for cmd in commands:
            tid = vs._next_turn_id()
            turn_ids.append(tid)
            turn = VoiceTurn(vs.session_id, tid)
            turn.transcript = cmd
            with vs._turn_lock:
                vs.current_turn = turn
            vs._process_command(turn, vs._worker_generation)
            self.assertEqual(turn.state, "COMPLETE")
            self.assertEqual(vs.last_reply, f"Processed: {cmd}")

        self.assertEqual(turn_ids, sorted(turn_ids), "Turn IDs must increment strictly monotonically")
        with _conversation_lock:
            self.assertEqual(len(_conversation_history), 6)

    def test_scenario_g_backend_disconnection_and_hysteresis(self):
        """Scenario G: Frontend app.js contains 3-consecutive-failure hysteresis and backoff."""
        app_js_path = PROJECT_ROOT / "frontend" / "app.js"
        code = app_js_path.read_text(encoding="utf-8")

        # Hysteresis check
        self.assertIn("pollFailureCount >= 3", code, "Must require 3 consecutive failures before marking offline")
        self.assertIn("disconnectBackoffMs", code, "Must use exponential backoff during disconnection")
        self.assertIn("renderedVoiceTurnIds.has(data.turn_id)", code, "Must prevent duplicate turn rendering")

    def test_scenario_h_normal_text_conversation(self):
        """Scenario H: Normal text conversation commits correctly without voice interference."""
        user_msg = "Hello Mark, can you calculate 25 * 4?"
        answer = internal_chat(user_msg, commit=True)
        self.assertIn("100", answer)

        with _conversation_lock:
            self.assertEqual(len(_conversation_history), 2)
            self.assertEqual(_conversation_history[0]["content"], user_msg)
            self.assertEqual(_conversation_history[1]["content"], answer)


if __name__ == "__main__":
    unittest.main()
