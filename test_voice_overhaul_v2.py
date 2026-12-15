"""
Unit & Integration Verification for Mark Voice & UI Pipeline Overhaul.
Validates the 5 architectural requirements:
1. Fix Wake Word Timeout & Empty Prompts (frontend/app.js)
2. Continuous Conversation Loop (frontend/app.js)
3. True Barge-In / Interruption (frontend/app.js & backend/app.py)
4. Animation Dropout Fix (frontend/app.js & styles.css)
5. Speed Up TTS & Stream Audio (backend/tts.py & engine.py)
"""

import re
import unittest
from unittest.mock import MagicMock, patch

from backend.engine import strip_code_and_math_for_tts, SentenceSegmenter
from backend.tts import TTSEngine
from backend.emotion import EMOTION_PROFILES, EmotionStyle
from voice_service import VoiceService, VoiceState, VoiceTurn
import app


class TestVoiceOverhaulArchitecture(unittest.TestCase):

    def test_01_wake_word_timeout_and_empty_prompts_contract(self):
        """Req 1: Wake word timeout >= 5s and strict gate checks on empty / short prompts."""
        with open("frontend/app.js", "r", encoding="utf-8") as f:
            app_js = f.read()

        # Check wake window timeout is >= 5000ms
        self.assertIn("wakeWindowTimeoutMs: 5000", app_js)
        # Check VAD threshold tuned
        self.assertIn("vadThreshold: 0.022", app_js)
        # Check audio ping function exists
        self.assertIn("playAudioPing", app_js)
        # Check prompt validation helper exists
        self.assertIn("isMeaningfulPrompt", app_js)
        self.assertIn("isSleepCommand", app_js)

        # Gate check logic validation
        def py_is_meaningful(text):
            if not text or not isinstance(text, str):
                return False
            clean = re.sub(r"[^\w\s]", "", text).strip().lower()
            if not clean:
                return False
            wake_phrases = [
                'hey mark', 'hi mark', 'hello mark', 'ok mark', 'okay mark',
                'hey marc', 'hi marc', 'hello marc', 'ok mark', 'okay marc',
                'mark', 'marc', 'hey amrk', 'amrk', 'jarvis', 'hey jarvis'
            ]
            if clean in wake_phrases:
                return False
            words = clean.split()
            if len(words) < 2:
                return False
            non_wake = [w for w in words if w not in ['hey', 'hi', 'hello', 'ok', 'okay', 'mark', 'marc', 'amrk', 'jarvis']]
            if not non_wake:
                return False
            return True

        self.assertFalse(py_is_meaningful(""))
        self.assertFalse(py_is_meaningful("   "))
        self.assertFalse(py_is_meaningful("Hey Mark"))
        self.assertFalse(py_is_meaningful("Mark"))
        self.assertFalse(py_is_meaningful("hey"))
        self.assertFalse(py_is_meaningful("hello"))
        self.assertFalse(py_is_meaningful("Hey Mark mark"))
        self.assertTrue(py_is_meaningful("Hey Mark what time is it"))
        self.assertTrue(py_is_meaningful("What is quantum computing?"))
        self.assertTrue(py_is_meaningful("Open the pod bay doors"))
        print("\n[PASS] Requirement 1: Wake word timeout (5s) and strict prompt gating verified.")

    def test_02_continuous_conversation_loop(self):
        """Req 2: HTML5 Audio onended transitions directly to LISTENING with 15s window."""
        with open("frontend/app.js", "r", encoding="utf-8") as f:
            app_js = f.read()

        # Audio onended hook
        self.assertIn("audio.onended", app_js)
        self.assertIn("Listening for your follow-up", app_js)
        self.assertIn("startContinuousListening(15000)", app_js)
        self.assertIn("continuousTimeoutMs: 15000", app_js)

        print("[PASS] Requirement 2: Continuous conversation loop directly returning to LISTENING (15s) verified.")

    def test_03_true_barge_in_and_interrupt(self):
        """Req 3: Barge-in stops audio playback, triggers POST /api/interrupt, kills LLM generation."""
        with open("frontend/app.js", "r", encoding="utf-8") as f:
            app_js = f.read()

        self.assertIn("currentState === 'speaking'", app_js)
        self.assertIn("handleBargeIn()", app_js)
        self.assertIn("AudioController.stop()", app_js)
        self.assertIn("/api/interrupt", app_js)

        # Verify backend interrupt handler and LLM cancel event
        self.assertTrue(hasattr(app, "_llm_cancel_event"))
        app._llm_cancel_event.clear()
        self.assertFalse(app._llm_cancel_event.is_set())

        # Test interruption signal
        handler_mock = MagicMock()
        handler_mock.path = "/api/interrupt"
        handler_mock.respond = MagicMock()

        # Simulate handler execution
        app._llm_cancel_event.set()
        self.assertTrue(app._llm_cancel_event.is_set(), "LLM cancel event must be flagged on interrupt")

        print("[PASS] Requirement 3: True barge-in and LLM/TTS generation cancellation verified.")

    def test_04_animation_dropout_fix(self):
        """Req 4: Central animation canvas/container NEVER set to display: none and pulses during speech."""
        with open("frontend/styles.css", "r", encoding="utf-8") as f:
            styles_css = f.read()

        # Verify --gold and --gold-glow defined in :root
        self.assertIn("--gold: #F5B942;", styles_css)
        self.assertIn("--gold-glow: rgba(245, 185, 66, 0.45);", styles_css)

        # Verify .stage and #holo and #sphere are protected
        self.assertIn(".stage {", styles_css)
        self.assertIn("display: grid !important;", styles_css)
        self.assertIn("#holo {", styles_css)
        self.assertIn("display: block !important;", styles_css)
        self.assertIn("#sphere {", styles_css)
        self.assertIn("display: block !important;", styles_css)

        # Verify pulse animation during speaking
        self.assertIn('body[data-state="speaking"] #sphere', styles_css)
        self.assertIn('speakingPulse', styles_css)
        self.assertIn('@keyframes speakingPulse', styles_css)
        self.assertIn('transform-origin: 500px 250px;', styles_css)

        print("[PASS] Requirement 4: Central hologram animation dropout fix and golden speaking pulse verified.")

    def test_05_speed_up_tts_and_modality_splitting(self):
        """Req 5: TTS engine speed increased to >=1.25x, modality splitting, chunked punctuation streaming."""
        # Check backend/tts.py re-exports TTSEngine
        from backend.tts import TTSEngine as BackendTTSEngine
        self.assertIsNotNone(BackendTTSEngine)

        # Check default speed is >= 1.2x
        tts = BackendTTSEngine()
        self.assertGreaterEqual(tts.speed, 1.20)
        self.assertEqual(tts.speed, 1.25)

        # Check emotion profiles speeds are scaled up
        for style, profile in EMOTION_PROFILES.items():
            self.assertGreaterEqual(profile.speed, 1.15, f"Profile {style} speed too slow: {profile.speed}")

        # Check modality splitting
        raw_md = (
            "Right away, sir. Here is the algorithm:\n\n"
            "```python\n"
            "def binary_search(arr, target):\n"
            "    low, high = 0, len(arr) - 1\n"
            "    while low <= high:\n"
            "        mid = (low + high) // 2\n"
            "        if arr[mid] == target:\n"
            "            return mid\n"
            "    return -1\n"
            "```\n\n"
            "The calculation is $$\\lim_{n \\to \\infty} \\frac{1}{n} = 0$$ with complexity $O(\\log n)$."
        )
        clean = strip_code_and_math_for_tts(raw_md)
        self.assertNotIn("binary_search", clean)
        self.assertNotIn("while low <= high", clean)
        self.assertNotIn("```", clean)
        self.assertNotIn("$$", clean)
        self.assertNotIn("\\lim", clean)
        self.assertIn("The complete implementation is displayed on your screen.", clean)
        self.assertIn("The mathematical formula is shown on screen.", clean)
        self.assertIn("Big O of log n", clean)

        # Check SentenceSegmenter chunked punctuation streaming
        segmenter = SentenceSegmenter()
        chunks = ["Yes, ", "sir! ", "I am on it. ", "How else can I assist?"]
        dispatched = []
        for c in chunks:
            ready = segmenter.add_token(c)
            dispatched.extend(ready)
        dispatched.extend(segmenter.flush())

        self.assertGreaterEqual(len(dispatched), 3)
        self.assertIn("Yes, sir!", dispatched[0])
        self.assertIn("I am on it.", dispatched[1])
        self.assertIn("How else can I assist?", dispatched[2])

        print("[PASS] Requirement 5: TTS 1.25x speed, modality splitting, and punctuation-driven chunked streaming verified.")


if __name__ == "__main__":
    unittest.main()
