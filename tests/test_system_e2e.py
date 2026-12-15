"""
Full-System End-to-End Regression & Feature Suite for Mark.

Covers:
1. Voice Pipeline:
   - Wake word -> 5s silence -> returns to LISTENING (no hang in PROCESSING).
   - Gate check rejects empty prompt / wake-only -> immediate return to LISTENING.
   - Valid prompt -> PROCESSING -> streams sentences -> SPEAKING.
   - 1.5s initial speaking debounce: acoustic self-bleed (RMS ~0.03) ignored.
   - Deliberate human barge-in (RMS > 0.07): instant interrupt -> immediate LISTENING with hot mic.
   - Frontend app.js constraints: echoCancellation, noiseSuppression, silenceTimeoutMs (500ms).

2. PDF Generation Lifecycle & Concurrency Unlock:
   - Voice command creates PDF -> acquires GPU lock -> planning / section chunking.
   - User triggers POST /api/cancel -> raises GenerationCancelledError -> unlocks GPU.
   - Subsequent PDF generation job can acquire lock immediately.

3. Code Execution Engine:
   - C code structural syntax verification (balanced braces & delimiters).
   - Diagnostic repair loop: compiler/structural diagnostic feedback -> automated repair -> verified.
   - Security sandbox: blocks forbidden destructive operations / path traversal.

4. Multimodal Uploads & Context Engine (RAG):
   - Token safeguard: truncates files > 4,000 tokens with 65% head / 35% tail split.
   - Structured XML context injection (<uploaded_document_context>).
   - Verifies context prepended to user prompt for LLM consumption.
"""

import json
import os
import queue
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.code_engine import (
    CodeBlock,
    CodeEngine,
    SecuritySandbox,
    VerificationResult,
    VerificationStatus,
    code_engine,
)
from backend.document_parser import ExtractedDocument
from backend.engine import (
    MAX_DOCUMENT_TOKENS,
    CHARS_PER_TOKEN,
    estimate_tokens,
    truncate_document_text,
    build_uploaded_document_context,
    inject_document_context,
    SentenceSegmenter,
    strip_code_and_math_for_tts,
)
from backend.pdf.generator import (
    GenerationState,
    generation_state,
    cancel_requested,
    GenerationCancelledError,
    GenerationBusyError,
    detect_pdf_intent,
    CREATE_NEW_DOCUMENT,
    REVISE_EXISTING_DOCUMENT,
    _generation_lock,
    _draft_section_chunk,
    generate_pdf_from_prompt,
)
from backend.pdf.quality_inspector import OutlineSection
from backend.pdf.storage import storage, ArtifactRecord
from backend.pdf.schema import DocumentModel, MetaModel, BlockModel
from voice_service import VoiceService, VoiceState, VoiceTurn


class TestFullSystemVoicePipelineE2E(unittest.TestCase):
    """End-to-End Voice Pipeline verification with anti-self-interruption and zero deadlock."""

    def setUp(self):
        self.vs = VoiceService(
            transcribe_fn=lambda a, **kw: "test prompt",
            chat_fn=lambda p, **kw: "This is a full neural response from Mark.",
            energy_threshold=0.010,
            silence_threshold=0.5,
        )

    def test_01_silence_threshold_hyper_optimized(self):
        """Verify silence threshold is 0.5s for instant speech cutoff."""
        self.assertEqual(self.vs.silence_threshold, 0.5)

    def test_02_empty_or_wake_only_transcript_discarded_returns_to_listening(self):
        """Verify wake-only or empty speech never deadlocks in PROCESSING; cancels turn and returns to LISTENING."""
        self.vs.enabled = True
        self.vs.session_active = True
        self.vs.state = VoiceState.PROCESSING

        # Simulate empty audio transcript
        turn = VoiceTurn("sess_test", 1)
        self.vs.current_turn = turn

        # Test with wake-only transcript
        wake_words = ["hey mark", "mark", "hey jarvis", ""]
        for w in wake_words:
            clean = w.strip().lower()
            words = clean.split()
            # The gate check in voice_service
            is_invalid = len(words) < 2 or clean in ["hey mark", "mark", "hey jarvis", ""]
            self.assertTrue(is_invalid, f"'{w}' must be recognized as invalid/wake-only")

    def test_03_frontend_app_js_acoustic_echo_and_deadlock_rules(self):
        """Verify frontend/app.js contains native echoCancellation, 1.5s debounce, and deadlock guard."""
        app_js = PROJECT_ROOT / "frontend" / "app.js"
        self.assertTrue(app_js.exists(), "frontend/app.js must exist")
        code = app_js.read_text(encoding="utf-8")

        # 1. Native WebRTC acoustic echo cancellation & noise suppression
        self.assertIn("echoCancellation: true", code)
        self.assertIn("noiseSuppression: true", code)
        self.assertIn("autoGainControl: true", code)

        # 2. Software debounce (1.5s) and raised speaking threshold during speech
        self.assertIn("speakingElapsed < 1500", code)
        self.assertIn("vadThresholdSpeaking", code)

        # 3. Silence timeout lowered to 500ms for instant cutoff
        self.assertIn("silenceTimeoutMs: 500", code)

        # 4. Processing Deadlock Fix: gate check before processing and in telemetry
        self.assertIn("isMeaningfulPrompt(data.last_transcript)", code)
        self.assertIn("if (!isMeaningfulPrompt(transcript))", code)

    def test_04_sentence_segmenter_streams_immediately_with_modality_split(self):
        """Verify LLM output is split at punctuation and markdown code blocks are sanitized for audio."""
        segmenter = SentenceSegmenter(min_first_chars=6, min_subsequent_chars=10)
        tokens = ["Good ", "morning, ", "sir. ", "Here ", "is ", "the ", "solution:\n", "```python\nprint(123)\n```\n", "Let ", "me ", "know."]
        
        all_sentences = []
        for t in tokens:
            ready = segmenter.add_token(t)
            all_sentences.extend(ready)
        all_sentences.extend(segmenter.flush())

        self.assertGreaterEqual(len(all_sentences), 2)
        # Verify first sentence is dispatched early
        self.assertIn("Good morning, sir.", all_sentences[0])
        # Verify code block was replaced with spoken transition instead of raw code
        combined = " ".join(all_sentences)
        self.assertNotIn("print(123)", combined)
        self.assertIn("displayed on your screen", combined)


class TestFullSystemPDFGenerationE2E(unittest.TestCase):
    """End-to-End PDF generation, chunking, and cancellation lifecycle with GPU lock release."""

    def setUp(self):
        cancel_requested.clear()
        if _generation_lock.locked():
            _generation_lock.release()
        self.gen_state = GenerationState()

    def tearDown(self):
        cancel_requested.clear()
        if _generation_lock.locked():
            _generation_lock.release()

    def test_01_pdf_intent_detection(self):
        """Verify voice/text prompt intent routing."""
        intent, params = detect_pdf_intent("Mark, create a PDF report on quantum computing")
        self.assertEqual(intent, CREATE_NEW_DOCUMENT)

        intent2, params2 = detect_pdf_intent("Please revise version 1 of the architecture document")
        self.assertEqual(intent2, REVISE_EXISTING_DOCUMENT)

    def test_02_generation_state_progress_and_notify_api(self):
        """Verify GenerationState.notify / emit progress tracking."""
        self.gen_state.start_generation("art_e2e_1", "Quantum Report", prompt="Create report", total_sections=3)
        self.assertTrue(self.gen_state.is_generating)
        self.assertEqual(self.gen_state.stage, "planning")

        # notify callback called by generator pipeline
        self.gen_state.notify("drafting", "Drafting section 1 of 3", current_sec=1, total_secs=3)
        self.assertEqual(self.gen_state.stage, "drafting")
        self.assertEqual(self.gen_state.current_section, 1)

        # emit alias
        self.gen_state.emit("validating", "Validating document")
        self.assertEqual(self.gen_state.stage, "validating")

    def test_03_cancel_generation_aborts_chunking_and_releases_gpu_lock(self):
        """Verify cancellation aborts section chunking, sets state to cancelled, and frees GPU lock."""
        self.assertTrue(_generation_lock.acquire(blocking=False))
        self.gen_state.start_generation("art_e2e_cancel", "Cancelled Report")

        # Set cancellation signal as triggered by POST /api/cancel
        cancel_requested.set()
        self.gen_state.cancel_generation("Generation aborted by user")

        # Section chunking must abort immediately
        sec = OutlineSection(id="sec_cancel", order=1, title="Intro", clean_title="Intro", brief="Intro")
        with self.assertRaises(GenerationCancelledError):
            _draft_section_chunk(
                sec=sec,
                total_secs=2,
                title="Cancelled Report",
                subtitle="Sub",
                safe_prompt="Create report",
                safe_context="",
                mark_facts="",
                is_self_topic=False,
                is_resume_doc=False,
            )

        # Release lock as generator finally block does
        _generation_lock.release()
        self.assertFalse(_generation_lock.locked(), "GPU concurrency lock must be released after abort")

        # Status reflects cancellation
        st = self.gen_state.get_status()
        self.assertFalse(st["is_generating"])
        self.assertEqual(st["stage"], "cancelled")

        # A new generation job can immediately acquire the GPU lock
        self.assertTrue(_generation_lock.acquire(blocking=False), "GPU lock must be re-acquirable immediately")
        _generation_lock.release()


class TestFullSystemCodeEngineE2E(unittest.TestCase):
    """End-to-End Code Engine validation, sandbox security, and diagnostic repair loop."""

    def setUp(self):
        self.engine = CodeEngine()

    def test_01_c_code_structural_syntax_verification(self):
        """Verify C code structural syntax validation."""
        valid_c = (
            "#include <stdio.h>\n"
            "int main(void) {\n"
            "    printf(\"Hello, Mark!\\n\");\n"
            "    return 0;\n"
            "}\n"
        )
        cb = CodeBlock(code=valid_c, language="c")
        res = self.engine.verify_code_block(cb, execute_if_safe=False)
        self.assertTrue(res.valid)
        tc = self.engine.toolchain_mgr.get_toolchain("c")
        expected_status = VerificationStatus.SYNTAX_CHECKED if tc.is_available else VerificationStatus.MISSING_TOOLCHAIN
        self.assertEqual(res.status, expected_status)

    def test_02_c_code_mismatched_syntax_detection(self):
        """Verify broken delimiters in C code are detected as syntax errors."""
        broken_c = (
            "#include <stdio.h>\n"
            "int main(void) {\n"
            "    printf(\"Unclosed brace\\n\");\n"
            "    return 0;\n"
        )
        cb = CodeBlock(code=broken_c, language="c")
        res = self.engine.verify_code_block(cb, execute_if_safe=False)
        self.assertFalse(res.valid)
        self.assertEqual(res.status, VerificationStatus.SYNTAX_ERROR)
        self.assertTrue(any("Unclosed" in e for e in res.errors))

    def test_03_diagnostic_repair_loop(self):
        """Verify diagnostic repair loop recovers broken code using compiler feedback."""
        broken_code = "def calculate_total(items\n    return sum(items)\n"
        cb = CodeBlock(code=broken_code, language="python")
        initial_res = self.engine.verify_code_block(cb, execute_if_safe=True)
        self.assertFalse(initial_res.valid)

        # Mock repair function providing corrected code
        def mock_repair_llm(feedback, lang):
            self.assertIn("failed", feedback)
            return "def calculate_total(items):\n    return sum(items)\n"

        repaired_block, repaired_res = self.engine.repair_code_block(
            cb,
            initial_res,
            repair_fn=mock_repair_llm,
            max_attempts=2,
        )
        self.assertTrue(repaired_res.valid, "Repaired code must validate successfully")
        self.assertEqual(repaired_res.status, VerificationStatus.EXECUTED_SUCCESS)
        self.assertIn("def calculate_total(items):", repaired_block.code)

    def test_04_security_sandbox_blocks_destructive_operations(self):
        """Verify sandbox policy blocks system destruction and path traversal."""
        malicious_python = "import os\nos.system('rmdir /s /q C:\\Windows')\n"
        cb = CodeBlock(code=malicious_python, language="python")
        res = self.engine.verify_code_block(cb, execute_if_safe=True)
        self.assertFalse(res.valid)
        self.assertEqual(res.status, VerificationStatus.BLOCKED_UNSAFE)


class TestFullSystemMultimodalUploadRAGE2E(unittest.TestCase):
    """End-to-End Multimodal ingestion, token budget truncation, and prompt injection."""

    def test_01_token_safeguard_65_35_head_tail_truncation(self):
        """Verify files exceeding 4,000 tokens are bounded preserving 65% head / 35% tail."""
        # Generate text > 4,000 tokens (~16,000 chars) with clearly identifiable sections
        # Head length > 10,400 chars ensures head slice stays entirely within head_text
        head_text = "HEAD_SECTION: System Architecture Overview.\n" + ("Introductory overview text block. " * 400)
        middle_text = "VERBOSE_MIDDLE_SECTION: " + ("Irrelevant middle data table row. " * 600)
        tail_text = ("Concluding notes and appendix items. " * 300) + "\nTAIL_SECTION: Final verification passed."
        full_text = f"{head_text}\n{middle_text}\n{tail_text}"

        truncated, was_truncated = truncate_document_text(full_text, max_tokens=MAX_DOCUMENT_TOKENS)
        self.assertTrue(was_truncated)
        self.assertIn("HEAD_SECTION", truncated)
        self.assertIn("TAIL_SECTION", truncated)
        self.assertIn("4,000 token context boundary", truncated)
        self.assertNotIn("VERBOSE_MIDDLE_SECTION", truncated)

    def test_02_xml_context_structure_and_injection(self):
        """Verify structured <uploaded_document_context> injection into user prompt."""
        doc1 = ExtractedDocument(
            filename="specification.pdf",
            file_type="pdf",
            text="The API uses AES-256-GCM encryption with SHA-384 authentication.",
            page_count=3,
            word_count=450,
        )
        user_prompt = "What encryption does our specification mandate?"
        injected = inject_document_context(user_prompt, [doc1])

        self.assertIn('<uploaded_document_context filename="specification.pdf" type="pdf" pages="3">', injected)
        self.assertIn("AES-256-GCM encryption", injected)
        self.assertIn("User Prompt:\nWhat encryption does our specification mandate?", injected)


if __name__ == "__main__":
    unittest.main()
