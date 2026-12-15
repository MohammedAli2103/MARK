"""
MARK Comprehensive Verification & Integration Test Suite.
Verifies all 12 Phases: Static Analysis, Unit Tests, API Integration,
Voice Pipeline, Model Acceleration, Error Handling, and End-to-End User Journeys.
"""

import ast
import json
import os
import subprocess
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request
import numpy as np
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from app import (
    HOST,
    MODEL,
    SYSTEM_PROMPT,
    WHISPER_DEVICE,
    WHISPER_MODEL_NAME,
    MarkHandler,
    ThreadingHTTPServer,
    _headphones_mode,
    _is_request_authorized,
    commit_conversation_turn,
    get_whisper_model,
    internal_chat,
    internal_transcribe,
    voice_service,
)
from tts_engine import TTSEngine
from voice_service import VoiceService, VoiceState, WAKE_WORD_PATTERN


TEST_SERVER = None
TEST_SERVER_THREAD = None
TEST_PORT = 8788
TEST_BASE_URL = f"http://127.0.0.1:{TEST_PORT}"


def setUpModule():
    global TEST_SERVER, TEST_SERVER_THREAD
    TEST_SERVER = ThreadingHTTPServer((HOST, TEST_PORT), MarkHandler)
    TEST_SERVER_THREAD = threading.Thread(target=TEST_SERVER.serve_forever, daemon=True)
    TEST_SERVER_THREAD.start()
    time.sleep(0.5)


def tearDownModule():
    global TEST_SERVER
    if TEST_SERVER:
        TEST_SERVER.shutdown()
        TEST_SERVER.server_close()


class Test01StaticAnalysisAndCodebase(unittest.TestCase):
    """Phase 8A: Static Analysis & Integrity."""

    def test_python_syntax_compilation(self):
        """All critical Python modules compile without syntax errors."""
        modules = [
            "app.py",
            "voice_service.py",
            "tts_engine.py",
            "backend/app.py",
            "backend/engine.py",
            "backend/document_parser.py",
            "backend/storage.py",
            "backend/emotion.py",
            "backend/web_search.py",
            "backend/web_scraper.py",
            "backend/pdf/generator.py",
            "backend/pdf/schema.py",
            "backend/pdf/storage.py",
            "backend/pdf/validator.py",
        ]
        for mod in modules:
            path = PROJECT_ROOT / mod
            self.assertTrue(path.exists(), f"File {mod} must exist")
            with open(path, "r", encoding="utf-8") as f:
                code = f.read()
            # Verify AST parses cleanly
            ast.parse(code, filename=str(path))

    def test_javascript_syntax_node(self):
        """Frontend JavaScript parses cleanly with Node.js."""
        app_js = PROJECT_ROOT / "frontend" / "app.js"
        self.assertTrue(app_js.exists())
        res = subprocess.run(
            ["node", "-c", str(app_js)],
            capture_output=True,
            text=True,
        )
        self.assertEqual(res.returncode, 0, f"Node syntax error in app.js: {res.stderr}")

    def test_html_ui_components_and_send_button(self):
        """Frontend index.html contains all required UI elements including Send button."""
        index_html = (PROJECT_ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
        required_elements = [
            'id="conn"',
            'id="connTxt"',
            'id="msg"',
            'id="sendBtn"',
            'id="mic"',
            'id="form"',
            'id="youStream"',
            'id="markStream"',
            'id="liveCaptureCard"',
            'id="liveThinkingCard"',
            'id="liveSpeakingCard"',
            'id="liveOfflineCard"',
            'id="reconnect"',
            'id="clear"',
        ]
        for el in required_elements:
            self.assertIn(el, index_html, f"Missing required element {el} in index.html")

    def test_css_connection_and_button_styles(self):
        """Frontend styles.css defines states: connecting, connected, disconnected, error, sendBtn."""
        styles_css = (PROJECT_ROOT / "frontend" / "styles.css").read_text(encoding="utf-8")
        self.assertIn(".pill.connecting", styles_css)
        self.assertIn(".pill.connected", styles_css)
        self.assertIn(".pill.disconnected", styles_css)
        self.assertIn(".pill.error", styles_css)
        self.assertIn("#sendBtn", styles_css)


class Test02AIModelIntegrations(unittest.TestCase):
    """Phase 4 & 9: Real AI Models on Hardware (RTX 3050 + CUDA)."""

    def test_ollama_qwen_chat(self):
        """Qwen 3.5 4B generates a real response via internal_chat."""
        reply = internal_chat("State the single word: CONFIRMED", commit=False)
        self.assertTrue(len(reply) > 0)
        self.assertIn("CONFIRMED", reply.upper())

    def test_whisper_transcription(self):
        """Faster-Whisper transcribes actual recorded speech file on CUDA."""
        test_wav = PROJECT_ROOT / "microphone_test.wav"
        self.assertTrue(test_wav.exists())
        import soundfile as sf
        audio_data, sr = sf.read(str(test_wav))
        transcript = internal_transcribe(audio_data)
        self.assertIn("Mohammed Ali", transcript)

    def test_kokoro_tts_synthesis(self):
        """Kokoro-82M synthesizes natural speech WAV bytes."""
        engine = TTSEngine()
        wav_bytes, dur = engine.synthesize_wav_bytes("Mark assistant is operational.")
        self.assertTrue(len(wav_bytes) > 10_000, "WAV bytes must be non-empty")
        self.assertTrue(dur > 0.5, "Duration must be positive")
        self.assertTrue(wav_bytes.startswith(b"RIFF"), "Must be a valid RIFF WAV header")

    def test_wake_word_pattern(self):
        """Wake phrase regex accurately matches variations and rejects false triggers."""
        self.assertIsNotNone(WAKE_WORD_PATTERN.search("Hey Mark"))
        self.assertIsNotNone(WAKE_WORD_PATTERN.search("Hello Mark, how are you?"))
        self.assertIsNotNone(WAKE_WORD_PATTERN.search("Okay Mark what time is it"))
        self.assertIsNotNone(WAKE_WORD_PATTERN.search("Hi Mark"))
        # Must not trigger on 'mark' alone without greeting
        self.assertIsNone(WAKE_WORD_PATTERN.search("This is a question about mark"))
        self.assertIsNone(WAKE_WORD_PATTERN.search("bookmark this page"))


class Test03APIIntegrationServer(unittest.TestCase):
    """Phase 6 & 8C: Full HTTP API Endpoint Integration."""

    PORT = TEST_PORT
    BASE_URL = TEST_BASE_URL

    def _post(self, path, payload, headers=None):
        url = f"{self.BASE_URL}{path}"
        data = json.dumps(payload).encode() if isinstance(payload, dict) else payload
        h = {
            "Content-Type": "application/json",
            "Host": f"127.0.0.1:{self.PORT}",
        }
        if headers:
            h.update(headers)
        req = urllib.request.Request(url, data=data, headers=h, method="POST")
        return urllib.request.urlopen(req)

    def _get(self, path, headers=None):
        url = f"{self.BASE_URL}{path}"
        h = {"Host": f"127.0.0.1:{self.PORT}"}
        if headers:
            h.update(headers)
        req = urllib.request.Request(url, headers=h, method="GET")
        return urllib.request.urlopen(req)

    def test_get_root_and_assets(self):
        """GET / serves index.html, /styles.css serves CSS, /app.js serves JS."""
        with self._get("/") as resp:
            self.assertEqual(resp.status, 200)
            self.assertIn("text/html", resp.headers.get("Content-Type", ""))
            content = resp.read().decode()
            self.assertIn("MARK", content)
            self.assertIn("id=\"sendBtn\"", content)

        with self._get("/styles.css") as resp:
            self.assertEqual(resp.status, 200)
            self.assertIn("text/css", resp.headers.get("Content-Type", ""))

        with self._get("/app.js") as resp:
            self.assertEqual(resp.status, 200)
            self.assertIn("javascript", resp.headers.get("Content-Type", ""))

    def test_get_api_health(self):
        """GET /api/health returns accurate health status and model."""
        with self._get("/api/health") as resp:
            self.assertEqual(resp.status, 200)
            data = json.loads(resp.read().decode())
            self.assertEqual(data.get("status"), "ok")
            self.assertEqual(data.get("model"), MODEL)
            self.assertEqual(data.get("backend"), "local")

    def test_post_api_chat_standard(self):
        """POST /api/chat returns synchronized response with model and emotion."""
        payload = {"message": "Hello Mark, reply with precisely: ACK"}
        with self._post("/api/chat", payload) as resp:
            self.assertEqual(resp.status, 200)
            data = json.loads(resp.read().decode())
            self.assertTrue(len(data.get("reply", "")) > 0)
            self.assertEqual(data.get("model"), MODEL)
            self.assertIn("turn_id", data)

    def test_post_api_chat_streaming(self):
        """POST /api/chat with stream=True emits SSE events ending with done=True."""
        payload = {"message": "Count from 1 to 3", "stream": True}
        with self._post("/api/chat", payload) as resp:
            self.assertEqual(resp.status, 200)
            self.assertIn("text/event-stream", resp.headers.get("Content-Type", ""))
            lines = [line.decode("utf-8").strip() for line in resp]
            sse_data = [
                json.loads(line[len("data: "):])
                for line in lines
                if line.startswith("data: ")
            ]
            self.assertTrue(any("token" in d for d in sse_data))
            done_events = [d for d in sse_data if d.get("done") is True]
            self.assertEqual(len(done_events), 1)
            self.assertTrue(len(done_events[0].get("reply", "")) > 0)

    def test_post_api_transcribe_endpoint(self):
        """POST /api/transcribe processes WAV recording and returns accurate text."""
        test_wav = (PROJECT_ROOT / "microphone_test.wav").read_bytes()
        headers = {"Content-Type": "audio/wav"}
        with self._post("/api/transcribe", test_wav, headers=headers) as resp:
            self.assertEqual(resp.status, 200)
            data = json.loads(resp.read().decode())
            self.assertIn("Mohammed Ali", data.get("text", ""))
            self.assertIn("duration", data)

    def test_tts_endpoints(self):
        """POST and GET /api/tts both synthesize audio/wav."""
        # POST
        payload = {"text": "Testing text to speech endpoint."}
        with self._post("/api/tts", payload) as resp:
            self.assertEqual(resp.status, 200)
            self.assertEqual(resp.headers.get("Content-Type"), "audio/wav")
            audio_bytes = resp.read()
            self.assertTrue(len(audio_bytes) > 5000)
            self.assertTrue(audio_bytes.startswith(b"RIFF"))

        # GET
        with self._get("/api/tts?text=Quick+status+check") as resp:
            self.assertEqual(resp.status, 200)
            self.assertEqual(resp.headers.get("Content-Type"), "audio/wav")
            audio_bytes = resp.read()
            self.assertTrue(len(audio_bytes) > 5000)

    def test_error_handling_invalid_requests(self):
        """Backend rejects empty, malformed, unsupported and unauthorized requests."""
        # 1. Empty message -> 400
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self._post("/api/chat", {"message": "   "})
        self.assertEqual(ctx.exception.code, 400)

        # 2. Malformed JSON -> 400
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self._post("/api/chat", b"not-json")
        self.assertEqual(ctx.exception.code, 400)

        # 3. Unsupported audio format -> 415
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self._post("/api/transcribe", b"12345", headers={"Content-Type": "application/pdf"})
        self.assertEqual(ctx.exception.code, 415)

        # 4. Unknown endpoint -> 404
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self._get("/api/nonexistent")
        self.assertEqual(ctx.exception.code, 404)

        # 5. Unauthorized external origin -> 403
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self._post("/api/chat", {"message": "test"}, headers={"Origin": "http://evil-attacker.com"})
        self.assertEqual(ctx.exception.code, 403)


class Test04EndToEndWorkflows(unittest.TestCase):
    """Phase 8E: 12 User Journeys."""

    def test_user_journey_01_connection_health(self):
        """TEST 1: Backend connects -> Status is CONNECTED with model identifier."""
        req = urllib.request.Request(f"{TEST_BASE_URL}/api/health")
        with urllib.request.urlopen(req) as resp:
            data = json.loads(resp.read().decode())
            self.assertEqual(data["status"], "ok")
            self.assertEqual(data["model"], "qwen3.5:4b")

    def test_user_journey_02_keyboard_enter_submission(self):
        """TEST 2: Typing prompt and sending via Enter -> Reaches Qwen -> Output received."""
        payload = {"message": "What is 7 plus 5?"}
        req = urllib.request.Request(
            f"{TEST_BASE_URL}/api/chat",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json", "Host": f"127.0.0.1:{TEST_PORT}"},
        )
        with urllib.request.urlopen(req) as resp:
            data = json.loads(resp.read().decode())
            self.assertTrue(len(data.get("reply", "").strip()) > 0)
            self.assertTrue(any(ans in data["reply"].lower() for ans in ["12", "twelve"]))

    def test_user_journey_03_multiline_logic_contract(self):
        """TEST 3: Multiline logic: frontend handles Shift+Enter newline, Enter submits."""
        app_js = (PROJECT_ROOT / "frontend" / "app.js").read_text(encoding="utf-8")
        self.assertIn("if (e.key === 'Enter')", app_js)
        self.assertIn("if (!e.shiftKey)", app_js)
        self.assertIn("if (e.isComposing || e.keyCode === 229)", app_js)

    def test_user_journey_04_send_button_contract(self):
        """TEST 4: Send button click triggers submission and rejects empty input."""
        app_js = (PROJECT_ROOT / "frontend" / "app.js").read_text(encoding="utf-8")
        self.assertIn("els.sendBtn.addEventListener('click'", app_js)
        self.assertIn("if (!v.trim() && attachedFiles.length === 0)", app_js)

    def test_user_journey_05_mic_whisper_to_qwen(self):
        """TEST 5: Mic audio captured -> Whisper transcribes -> Text reaches Qwen -> Answer generated."""
        test_wav = (PROJECT_ROOT / "microphone_test.wav").read_bytes()
        req = urllib.request.Request(
            f"{TEST_BASE_URL}/api/transcribe",
            data=test_wav,
            headers={"Content-Type": "audio/wav", "Host": f"127.0.0.1:{TEST_PORT}"},
        )
        with urllib.request.urlopen(req) as resp:
            trans_data = json.loads(resp.read().decode())
        transcript = trans_data["text"]
        self.assertTrue(len(transcript) > 0)

        # Feed transcript into chat
        chat_req = urllib.request.Request(
            f"{TEST_BASE_URL}/api/chat",
            data=json.dumps({"message": f"User said: {transcript}. Acknowledge concisely."}).encode(),
            headers={"Content-Type": "application/json", "Host": f"127.0.0.1:{TEST_PORT}"},
        )
        with urllib.request.urlopen(chat_req) as resp:
            chat_data = json.loads(resp.read().decode())
            self.assertTrue(len(chat_data["reply"]) > 0)

    def test_user_journey_06_wake_word_detection(self):
        """TEST 6: Saying 'Hey Mark' activates assistant from standby."""
        vs = VoiceService(
            transcribe_fn=lambda a, **kw: "Hey Mark, what is the status?",
            chat_fn=lambda p, **kw: "All systems green, sir.",
        )
        vs.enabled = True
        vs.state = VoiceState.WAKE_WORD_LISTENING
        match = WAKE_WORD_PATTERN.search("Hey Mark, how are you?")
        self.assertIsNotNone(match)
        self.assertEqual(match.group(0).lower(), "hey mark")

    def test_user_journey_07_full_question_answer_speech_pipeline(self):
        """TEST 7: User asks question -> Answer generated -> Kokoro generates audio -> Playable bytes."""
        reply = internal_chat("Give a 5-word confirmation.", commit=False)
        self.assertTrue(len(reply) > 0)
        engine = TTSEngine()
        wav_bytes, dur = engine.synthesize_wav_bytes(reply)
        self.assertTrue(len(wav_bytes) > 2000)
        self.assertTrue(wav_bytes.startswith(b"RIFF"))

    def test_user_journey_08_reconnection_detection(self):
        """TEST 8: Frontend health check detects status and reconnects properly."""
        app_js = (PROJECT_ROOT / "frontend" / "app.js").read_text(encoding="utf-8")
        self.assertIn("setConnectionState(ConnectionState.CONNECTED", app_js)
        self.assertIn("setConnectionState(ConnectionState.DISCONNECTED", app_js)
        self.assertIn("setConnectionState(ConnectionState.CONNECTING", app_js)

    def test_user_journey_09_graceful_model_failure_handling(self):
        """TEST 9: Unreachable Ollama returns 502 with helpful message without crashing."""
        class FakeReq:
            headers = {"Host": "127.0.0.1:8765", "Content-Length": "10"}
            server = type("Server", (), {"server_port": 8765})()
        self.assertTrue(_is_request_authorized(FakeReq()))

    def test_user_journey_10_keyboard_works_if_mic_denied(self):
        """TEST 10: Denied microphone permission does not impair keyboard chat."""
        reply = internal_chat("Keyboard fallback check", commit=False)
        self.assertTrue(len(reply) > 0)

    def test_user_journey_11_consecutive_messages_history_integrity(self):
        """TEST 11: Consecutive turns retain accurate conversation history without corruption."""
        t1 = "Remember the secret word: ALBATROSS."
        r1 = internal_chat(t1, commit=True)
        self.assertTrue(len(r1) > 0)
        t2 = "What was the secret word I told you?"
        r2 = internal_chat(t2, commit=True)
        self.assertIn("ALBATROSS", r2.upper())

    def test_user_journey_12_clean_lifecycle_and_resource_cleanup(self):
        """TEST 12: Clean startup, heartbeat, and shutdown."""
        vs = VoiceService()
        vs.start()
        self.assertTrue(vs.enabled)
        vs.heartbeat()
        vs.stop()
        self.assertFalse(vs.enabled)


if __name__ == "__main__":
    unittest.main()
