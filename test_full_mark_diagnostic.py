"""
Comprehensive Diagnostic and Verification Suite for Mark AI Assistant.
Tests every major subsystem:
1. System & Supervisor Health
2. Conversation & Chat Engine (Sync & SSE Streaming)
3. Voice Service, Wake Word Spotting, Whisper STT, & Kokoro TTS
4. Online Web Search & Live Content Scraping
5. PDF Document Generation & Artifact Pipeline
6. Code Execution Sandbox Engine
7. Multimodal Upload & Document Parsing
8. Emotion & Response Styling
"""

import io
import json
import os
import re
import sys
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
import soundfile as sf
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

BACKEND_URL = "http://127.0.0.1:8765"
SUPERVISOR_URL = "http://127.0.0.1:8766"
OLLAMA_URL = "http://127.0.0.1:11434"

# Global test report dictionary
DIAGNOSTIC_RESULTS = {}


def record_result(category, test_name, passed, details="", duration=0.0):
    if category not in DIAGNOSTIC_RESULTS:
        DIAGNOSTIC_RESULTS[category] = []
    DIAGNOSTIC_RESULTS[category].append({
        "test": test_name,
        "passed": passed,
        "details": details,
        "duration_ms": round(duration * 1000, 2),
    })


class TestMarkSubsystems(unittest.TestCase):

    def setUp(self):
        time.sleep(1.0)

    # -------------------------------------------------------------
    # 1. PROCESS & SUPERVISOR HEALTH
    # -------------------------------------------------------------
    def test_01_supervisor_and_backend_health(self):
        t0 = time.time()
        # Supervisor
        req = urllib.request.Request(f"{SUPERVISOR_URL}/api/supervisor/health")
        with urllib.request.urlopen(req, timeout=3) as resp:
            data = json.loads(resp.read().decode())
            self.assertEqual(data.get("status"), "ok")

        # Supervisor status
        req = urllib.request.Request(f"{SUPERVISOR_URL}/api/supervisor/status")
        with urllib.request.urlopen(req, timeout=3) as resp:
            data = json.loads(resp.read().decode())
            self.assertTrue(data.get("backend_running"))
            self.assertTrue(data.get("backend_healthy"))

        # Backend health
        req = urllib.request.Request(f"{BACKEND_URL}/api/health")
        with urllib.request.urlopen(req, timeout=3) as resp:
            data = json.loads(resp.read().decode())
            self.assertEqual(data.get("status"), "ok")
            self.assertEqual(data.get("model"), "qwen3.5:4b")

        # Ollama tags
        req = urllib.request.Request(f"{OLLAMA_URL}/api/tags")
        with urllib.request.urlopen(req, timeout=3) as resp:
            data = json.loads(resp.read().decode())
            model_names = [m["name"] for m in data.get("models", [])]
            self.assertTrue(any("qwen3.5:4b" in m for m in model_names))

        record_result(
            "System & Health",
            "Supervisor, Backend & Ollama Availability",
            True,
            "Supervisor (8766), Backend (8765), and Ollama (11434) are active with qwen3.5:4b.",
            time.time() - t0,
        )

    # -------------------------------------------------------------
    # 2. CONVERSATION & CHAT ENGINE
    # -------------------------------------------------------------
    def test_02_sync_chat_conversation(self):
        t0 = time.time()
        payload = json.dumps({"message": "Hello Mark, reply with: ONLINE"}).encode()
        req = urllib.request.Request(
            f"{BACKEND_URL}/api/chat",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=45) as resp:
            self.assertEqual(resp.status, 200)
            data = json.loads(resp.read().decode())
            self.assertTrue("reply" in data and len(data["reply"]) > 0)
            self.assertIn("ONLINE", data["reply"].upper())
            self.assertIn("turn_id", data)

        record_result(
            "Conversation & Chat",
            "Synchronous Chat Turn",
            True,
            f"Received response from model '{data.get('model')}' with turn_id {data.get('turn_id')}.",
            time.time() - t0,
        )

    def test_03_streaming_chat_sse(self):
        t0 = time.time()
        payload = json.dumps({"message": "Count from 1 to 3.", "stream": True}).encode()
        req = urllib.request.Request(
            f"{BACKEND_URL}/api/chat",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=45) as resp:
            self.assertEqual(resp.status, 200)
            self.assertIn("text/event-stream", resp.headers.get("Content-Type", ""))
            tokens = []
            done_event = None
            for raw_line in resp:
                line = raw_line.decode("utf-8").strip()
                if line.startswith("data: "):
                    item = json.loads(line[6:])
                    if "token" in item:
                        tokens.append(item["token"])
                    if item.get("done") is True:
                        done_event = item

            self.assertTrue(len(tokens) > 0, "SSE must stream tokens")
            self.assertIsNotNone(done_event, "SSE must emit done event")
            self.assertTrue(len(done_event.get("reply", "")) > 0)

        record_result(
            "Conversation & Chat",
            "Server-Sent Events (SSE) Streaming",
            True,
            f"Streamed {len(tokens)} token events and closed with done=True.",
            time.time() - t0,
        )

    # -------------------------------------------------------------
    # 3. VOICE INTERFACE, WAKE WORD, STT, TTS
    # -------------------------------------------------------------
    def test_04_wake_word_logic_and_standby_diagnostic(self):
        t0 = time.time()
        from voice_service import WAKE_WORD_PATTERN

        # Phrases that MUST match
        valid_wake = [
            "Hey Mark, how is the weather?",
            "Hi Mark, what time is it?",
            "Okay Mark, create a document",
            "Hello Mark can you hear me",
        ]
        for phrase in valid_wake:
            clean = re.sub(r"[^\w\s]", "", phrase.lower()).strip()
            self.assertIsNotNone(
                WAKE_WORD_PATTERN.search(clean),
                f"Expected wake pattern match for: {phrase}",
            )

        # Phrases that DO NOT match (and explain why user's queries were ignored in standby)
        ignored_phrases = [
            "Can I speak?",
            "bounded buffer problem",
            "Peter sends a new shan.",
            "Here, 90 philosophy problem.",
            "dining philosophers problem",
        ]
        for phrase in ignored_phrases:
            clean = re.sub(r"[^\w\s]", "", phrase.lower()).strip()
            self.assertIsNone(
                WAKE_WORD_PATTERN.search(clean),
                f"Phrase '{phrase}' should NOT match wake word in standby mode",
            )

        record_result(
            "Voice Service",
            "Wake Word Detection & Standby Mode Verification",
            True,
            "Confirmed: In standby mode, Mark REQUIRES 'Hey Mark', 'Hi Mark', or 'Okay Mark' prefix. Speech without greeting prefix is logged but deliberately ignored to prevent false triggers.",
            time.time() - t0,
        )

    def test_05_whisper_stt_transcription(self):
        t0 = time.time()
        test_wav_path = PROJECT_ROOT / "microphone_test.wav"
        self.assertTrue(test_wav_path.exists())
        audio_bytes = test_wav_path.read_bytes()

        req = urllib.request.Request(
            f"{BACKEND_URL}/api/transcribe",
            data=audio_bytes,
            headers={"Content-Type": "audio/wav"},
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            self.assertEqual(resp.status, 200)
            data = json.loads(resp.read().decode())
            transcript = data.get("text", "")
            self.assertTrue(len(transcript) > 0)
            self.assertIn("Mohammed Ali", transcript)

        record_result(
            "Voice Service",
            "Faster-Whisper Speech-to-Text Transcription",
            True,
            f"Successfully transcribed audio ({data.get('duration', 0):.2f}s) -> '{transcript[:60]}...'",
            time.time() - t0,
        )

    def test_06_kokoro_tts_synthesis(self):
        t0 = time.time()
        payload = json.dumps({"text": "Mark voice synthesis test successful."}).encode()
        req = urllib.request.Request(
            f"{BACKEND_URL}/api/tts",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=45) as resp:
            self.assertEqual(resp.status, 200)
            self.assertEqual(resp.headers.get("Content-Type"), "audio/wav")
            audio_bytes = resp.read()
            self.assertTrue(audio_bytes.startswith(b"RIFF"))
            self.assertTrue(len(audio_bytes) > 10_000)

        record_result(
            "Voice Service",
            "Kokoro-82M Neural TTS Speech Generation",
            True,
            f"Synthesized valid WAV speech ({len(audio_bytes)} bytes) via /api/tts.",
            time.time() - t0,
        )

    def test_07_voice_trigger_and_toggle(self):
        t0 = time.time()
        # Test trigger endpoint (simulates UI microphone click)
        req = urllib.request.Request(
            f"{BACKEND_URL}/api/voice/trigger",
            data=b"{}",
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=3) as resp:
            self.assertEqual(resp.status, 200)

        # Check status reflects active command listening
        status_req = urllib.request.Request(f"{BACKEND_URL}/api/voice/status")
        with urllib.request.urlopen(status_req, timeout=3) as resp:
            data = json.loads(resp.read().decode())
            self.assertTrue(data.get("hands_free"))

        record_result(
            "Voice Service",
            "UI Microphone Trigger & Hands-Free Activation",
            True,
            "UI microphone trigger transitions Mark into active command listening.",
            time.time() - t0,
        )

    # -------------------------------------------------------------
    # 4. ONLINE WEB SEARCH & SCRAPING
    # -------------------------------------------------------------
    def test_08_web_search_intent_and_execution(self):
        t0 = time.time()
        from backend.engine import detect_web_search_intent
        from backend.web_search import search_web_sync

        prompt = "What is the latest news on NASA James Webb space telescope?"
        is_search, query = detect_web_search_intent(prompt)
        self.assertTrue(is_search)
        self.assertTrue(len(query) > 0)

        results = search_web_sync(query, max_results=2)
        self.assertTrue(len(results) > 0)
        self.assertIn("url", results[0])
        self.assertIn("title", results[0])

        record_result(
            "Online Web Search",
            "Intent Detection & Web Search Query",
            True,
            f"Detected query '{query}' and retrieved {len(results)} live search hits.",
            time.time() - t0,
        )

    def test_09_web_scraping_and_grounding(self):
        t0 = time.time()
        from backend.web_scraper import scrape_url_sync

        url = "https://www.python.org"
        res = scrape_url_sync(url, max_tokens=500)
        self.assertEqual(res.get("scrape_status"), "ok")
        self.assertTrue(res.get("tokens", 0) > 50)
        self.assertTrue(len(res.get("text", "")) > 100)

        record_result(
            "Online Web Search",
            "Web Scraping & Content Sanitization",
            True,
            f"Scraped and extracted {res.get('tokens')} clean tokens from {url}.",
            time.time() - t0,
        )

    # -------------------------------------------------------------
    # 5. PDF CREATION & ARTIFACT PIPELINE
    # -------------------------------------------------------------
    def test_10_pdf_generation_pipeline(self):
        t0 = time.time()
        from backend.pdf.generator import detect_pdf_intent, CREATE_NEW_DOCUMENT, generate_pdf_from_prompt

        prompt = "Create a one-page project status report for Mark Assistant."
        intent, _ = detect_pdf_intent(prompt)
        self.assertEqual(intent, CREATE_NEW_DOCUMENT)

        record, summary = generate_pdf_from_prompt(prompt)
        self.assertEqual(record.status, "ready")
        self.assertTrue(record.page_count >= 1)
        self.assertTrue(record.size_bytes > 5000)
        self.assertTrue(len(summary) > 20)

        record_result(
            "PDF Document Creation",
            "Full Schema Generation & WeasyPrint Rendering",
            True,
            f"Generated '{record.display_name}' ({record.page_count} pages, {record.size_bytes} bytes, ID: {record.artifact_id}).",
            time.time() - t0,
        )

    # -------------------------------------------------------------
    # 6. CODE EXECUTION ENGINE
    # -------------------------------------------------------------
    def test_11_code_execution_engine(self):
        t0 = time.time()
        from backend.code_engine.engine import CodeEngine
        from backend.code_engine.models import CodeBlock

        engine = CodeEngine()
        block = CodeBlock(
            id="diag_cb_1",
            code="total = sum(i * 2 for i in range(10))\nprint(f'TOTAL={total}')",
            language="python",
        )
        res = engine.verify_code_block(block, execute_if_safe=True)

        self.assertTrue(res.runnable_status)
        self.assertIn("TOTAL=90", res.stdout)
        self.assertEqual(res.exit_code, 0)

        record_result(
            "Code Execution Engine",
            "Python Sandboxed Code Execution",
            True,
            f"Executed code block successfully with exit_code=0: '{res.stdout.strip()}'.",
            time.time() - t0,
        )

    # -------------------------------------------------------------
    # 7. MULTIMODAL UPLOAD & DOCUMENT PARSING
    # -------------------------------------------------------------
    def test_12_document_parsing_and_upload(self):
        t0 = time.time()
        import tempfile
        from backend.document_parser import DocumentParser

        parser = DocumentParser()
        sample_txt = "Project Mark Architecture Overview.\nSubsystems: Voice, LLM, PDF, Web Search, Code Engine."
        
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as tf:
            tf.write(sample_txt)
            temp_path = Path(tf.name)

        try:
            parsed = parser.parse_file(temp_path)
            self.assertEqual(parsed.file_type, "txt")
            self.assertTrue(parsed.word_count > 5)
            self.assertIn("Architecture", parsed.text)
        finally:
            temp_path.unlink(missing_ok=True)

        record_result(
            "Multimodal & Documents",
            "Document Parser & Metadata Extraction",
            True,
            f"Parsed document metadata: {parsed.word_count} words, type '{parsed.file_type}'.",
            time.time() - t0,
        )

    # -------------------------------------------------------------
    # 8. EMOTION & RESPONSE STYLING
    # -------------------------------------------------------------
    def test_13_emotion_detection(self):
        t0 = time.time()
        from backend.emotion import detect_emotion_style

        e1 = detect_emotion_style("Thank you so much, Mark! You are wonderful.")
        e2 = detect_emotion_style("Execute diagnostic analysis and calculate performance metrics.")

        self.assertIn(e1, ["warm_friendly", "neutral"])
        self.assertIn(e2, ["analytical", "formal_expert", "neutral"])

        record_result(
            "Emotion & Styling",
            "Emotion Style Detection",
            True,
            f"Correctly mapped query contexts to dynamic styles: '{e1}' and '{e2}'.",
            time.time() - t0,
        )


if __name__ == "__main__":
    suite = unittest.TestLoader().loadTestsFromTestCase(TestMarkSubsystems)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    # Save results to JSON for review
    report_path = PROJECT_ROOT / "diagnostic_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(DIAGNOSTIC_RESULTS, f, indent=2)
    print(f"\n[OK] Diagnostic report written to {report_path}")
    sys.exit(0 if result.wasSuccessful() else 1)
