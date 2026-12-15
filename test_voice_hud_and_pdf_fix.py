"""
Unit and integration test verifying:
1. Barge-in state transition to LISTENING in frontend/app.js.
2. Voice transcript HUD synchronization for user and assistant streams in frontend/app.js.
3. GenerationState.notify and GenerationState.emit existence and functionality in backend/pdf/generator.py.
"""

import unittest
from pathlib import Path
from backend.pdf.generator import GenerationState, generate_pdf_from_prompt


class TestVoiceHUDAndPDFFix(unittest.TestCase):
    def test_01_generation_state_has_notify_and_emit(self):
        """Verify GenerationState has notify and emit methods and they update progress correctly."""
        gen_state = GenerationState()
        self.assertTrue(hasattr(gen_state, "notify"), "GenerationState must have a notify method")
        self.assertTrue(hasattr(gen_state, "emit"), "GenerationState must have an emit method")

        # Test start generation
        gen_state.start_generation("test_art_123", "Test Document", prompt="Create a PDF report")
        self.assertTrue(gen_state.is_generating)

        # Call notify as passed in app.py: progress_callback=generation_state.notify
        gen_state.notify("drafting", "Drafting section 1 of 3...", current_sec=1, total_secs=3)
        self.assertEqual(gen_state.stage, "drafting")
        self.assertEqual(gen_state.message, "Drafting section 1 of 3...")
        self.assertEqual(gen_state.current_section, 1)
        self.assertEqual(gen_state.total_sections, 3)

        # Call emit
        gen_state.emit("validating", "Validating PDF layout and structure...")
        self.assertEqual(gen_state.stage, "validating")
        self.assertEqual(gen_state.message, "Validating PDF layout and structure...")

    def test_02_app_py_progress_callback_wiring(self):
        """Verify app.py references generation_state.notify without raising AttributeError."""
        import app
        self.assertTrue(hasattr(app.generation_state, "notify"))
        self.assertTrue(hasattr(app.generation_state, "emit"))

    def test_03_frontend_barge_in_and_hud_sync_verification(self):
        """Verify frontend/app.js contains correct barge-in transition and chat HUD sync logic."""
        app_js_path = Path("frontend/app.js")
        self.assertTrue(app_js_path.exists(), "frontend/app.js must exist")
        content = app_js_path.read_text(encoding="utf-8")

        # 1. Barge-in must immediately set state to listening and start listening window
        self.assertIn("lastInterruptTimestamp = Date.now();", content)
        self.assertIn("setState('listening', 'Microphone active · Listening to you');", content)
        self.assertIn("this.startListeningWindow(this.wakeWindowTimeoutMs);", content)

        # 2. Telemetry polling must respect recent interrupt to prevent snapping back to speaking
        self.assertIn("isRecentlyInterrupted", content)
        self.assertIn("!isRecentlyInterrupted && currentState !== 'speaking'", content)

        # 3. Chat HUD sync for voice turns
        self.assertIn("appendUserTurn(turnId, transcript, 'VOICE');", content)
        self.assertIn("appendAssistantTurn(turnId, reply, 'VOICE', artifact);", content)

        # 4. stopMediaRecorder must ensure asynchronous stop completion
        self.assertIn("async stopMediaRecorder()", content)
        self.assertIn("await this.stopMediaRecorder();", content)


if __name__ == "__main__":
    unittest.main()
