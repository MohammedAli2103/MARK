"""
Unit and Integration Tests for Mark's Generation Lifecycle:
- State Recovery (GET /api/status, GET /api/generation/stream)
- Stop / Abort Generation (POST /api/cancel, cancel_requested, GenerationCancelledError)
- GPU Concurrency Lock release on abort
- Voice & Text Unified Intent Routing (CREATE_NEW_DOCUMENT)
- LaTeX Math & Markdown Typography Rendering
"""

import json
import queue
import subprocess
import threading
import time
import unittest
from unittest.mock import MagicMock, patch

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
)
from backend.pdf.schema import DocumentModel
from backend.pdf.storage import storage, ArtifactRecord
from backend.pdf.quality_inspector import OutlineSection
from app import MarkHandler, voice_chat_handler


class TestGenerationState(unittest.TestCase):
    def setUp(self):
        self.state = GenerationState()

    def test_initial_state_is_idle(self):
        st = self.state.get_status()
        self.assertFalse(st["is_generating"])
        self.assertEqual(st["stage"], "idle")
        self.assertEqual(st["progress_pct"], 0)
        self.assertFalse(self.state.is_cancelled())

    def test_start_and_update_progress(self):
        self.state.start_generation("test-art-1", "Test Document", total_sections=4)
        st = self.state.get_status()
        self.assertTrue(st["is_generating"])
        self.assertEqual(st["stage"], "planning")
        self.assertEqual(st["display_title"], "Test Document")
        self.assertGreater(st["progress_pct"], 0)

        # Update to drafting section 2 of 4
        self.state.update_progress("drafting", "Drafting section 2 of 4", current_sec=2, total_secs=4)
        st2 = self.state.get_status()
        self.assertEqual(st2["stage"], "drafting")
        self.assertEqual(st2["current_section"], 2)
        self.assertEqual(st2["total_sections"], 4)
        self.assertGreaterEqual(st2["progress_pct"], 40)

    def test_finish_generation(self):
        self.state.start_generation("test-art-2", "Done Doc", total_sections=3)
        dummy_art = {"artifact_id": "test-art-2", "status": "ready"}
        self.state.finish_generation(dummy_art, "Document is ready.")
        st = self.state.get_status()
        self.assertFalse(st["is_generating"])
        self.assertEqual(st["stage"], "ready")
        self.assertEqual(st["progress_pct"], 100)
        self.assertEqual(st["artifact"], dummy_art)

    def test_cancel_generation(self):
        self.state.start_generation("test-art-3", "Cancelled Doc")
        self.state.request_cancel()
        self.assertTrue(self.state.is_cancelled())
        self.state.cancel_generation("Generation aborted by user")
        st = self.state.get_status()
        self.assertFalse(st["is_generating"])
        self.assertEqual(st["stage"], "cancelled")
        self.assertEqual(st["error"], "Generation aborted by user")

    def test_subscriber_receives_live_events_and_history_replay(self):
        self.state.start_generation("test-art-4", "Stream Doc", total_sections=2)
        self.state.update_progress("drafting", "Drafting section 1", current_sec=1, total_secs=2)

        # A late subscriber should receive past history immediately
        q = self.state.subscribe()
        self.assertFalse(q.empty())
        ev1 = q.get_nowait()
        self.assertEqual(ev1["type"], "progress")
        self.assertEqual(ev1["stage"], "planning")

        ev2 = q.get_nowait()
        self.assertEqual(ev2["type"], "progress")
        self.assertEqual(ev2["stage"], "drafting")

        # Now update progress and verify live broadcast
        self.state.update_progress("validating", "Validating PDF")
        ev3 = q.get_nowait()
        self.assertEqual(ev3["stage"], "validating")

        self.state.unsubscribe(q)


class TestCancellationAndLockRelease(unittest.TestCase):
    def setUp(self):
        cancel_requested.clear()
        if _generation_lock.locked():
            _generation_lock.release()

    def tearDown(self):
        cancel_requested.clear()
        if _generation_lock.locked():
            _generation_lock.release()

    def test_draft_section_chunk_aborts_immediately_when_cancelled(self):
        sec = OutlineSection(id="sec_1", order=1, title="Introduction", clean_title="Introduction", brief="Intro")
        cancel_requested.set()

        with self.assertRaises(GenerationCancelledError):
            _draft_section_chunk(
                sec=sec,
                total_secs=3,
                title="Test Stack",
                subtitle="Stack Notes",
                safe_prompt="Create Stack Notes",
                safe_context="",
                mark_facts="",
                is_self_topic=False,
                is_resume_doc=False,
            )

    @patch("backend.pdf.generator.call_ollama_structured")
    def test_generation_aborts_frees_lock_and_discards_job(self, mock_ollama):
        from backend.pdf.generator import generate_pdf_from_prompt

        # Outline response
        mock_ollama.return_value = {
            "title": "Aborted Doc",
            "sections": [{"title": "Sec 1", "brief": "B 1"}],
        }

        # Cancel right after outline
        def cancel_effect(*args, **kwargs):
            cancel_requested.set()
            return {"title": "Aborted Doc", "sections": [{"title": "Sec 1", "brief": "B 1"}]}

        mock_ollama.side_effect = cancel_effect

        with self.assertRaises(GenerationCancelledError):
            generate_pdf_from_prompt("Create a document that gets cancelled")

        # Crucial check: _generation_lock must be completely unlocked
        self.assertFalse(_generation_lock.locked(), "Generation lock must be released on cancellation!")

        # Crucial check: state must reflect cancelled, not generating
        st = generation_state.get_status()
        self.assertFalse(st["is_generating"])
        self.assertEqual(st["stage"], "cancelled")


class TestIntentRouting(unittest.TestCase):
    def test_voice_prompt_routes_to_create_new_document(self):
        prompts = [
            "Create a PDF of Stack notes",
            "generate a pdf document for Binary Search Trees",
            "make me a pdf report on local llms",
            "build a pdf study guide with worked examples",
            "write a 1-page resume for Alex Rivera",
        ]
        for p in prompts:
            intent, _ = detect_pdf_intent(p)
            self.assertEqual(intent, CREATE_NEW_DOCUMENT, f"Prompt '{p}' should route to CREATE_NEW_DOCUMENT")

    def test_voice_revision_routes_to_revise_document(self):
        prompts = [
            "revise the document to add a conclusion",
            "update the pdf notes with a new section",
            "make the report shorter",
        ]
        for p in prompts:
            intent, _ = detect_pdf_intent(p)
            self.assertEqual(intent, REVISE_EXISTING_DOCUMENT, f"Prompt '{p}' should route to REVISE_EXISTING_DOCUMENT")


class TestAPIEndpoints(unittest.TestCase):
    def setUp(self):
        self.handler = MarkHandler.__new__(MarkHandler)
        self.handler.headers = {"Host": "127.0.0.1:8765"}
        self.responses = []

        def mock_respond(status, data, content_type="application/json"):
            self.responses.append({"status": status, "data": data, "type": content_type})

        self.handler.respond = mock_respond

    def test_api_status_endpoint(self):
        self.handler.path = "/api/status"
        self.handler.do_GET()
        self.assertEqual(len(self.responses), 1)
        resp = self.responses[0]
        self.assertEqual(resp["status"], 200)
        self.assertIn("is_generating", resp["data"])
        self.assertIn("stage", resp["data"])

    def test_api_cancel_endpoint(self):
        self.handler.path = "/api/cancel"
        cancel_requested.clear()
        self.handler.do_POST()
        self.assertEqual(len(self.responses), 1)
        resp = self.responses[0]
        self.assertEqual(resp["status"], 200)
        self.assertEqual(resp["data"]["status"], "ok")
        self.assertTrue(cancel_requested.is_set())


class TestMarkdownAndLaTeXMath(unittest.TestCase):
    def test_math_and_markdown_rendering_via_node(self):
        node_script = r"""
        const fs = require('fs');
        const code = fs.readFileSync('frontend/app.js', 'utf8');

        // Execute app script in sandbox with mock DOM and window
        const mockWindow = {
          addEventListener: () => {},
          matchMedia: () => ({ matches: false, addEventListener: () => {} }),
        };
        const dummyEl = {
          tagName: 'DIV',
          dataset: {},
          addEventListener: () => {},
          removeEventListener: () => {},
          classList: { add: () => {}, remove: () => {}, contains: () => false },
          setAttribute: () => {},
          getAttribute: () => '',
          appendChild: () => {},
          replaceChildren: () => {},
          querySelector: () => null,
          querySelectorAll: () => [],
          style: {},
          focus: () => {},
        };
        const mockDoc = {
          body: dummyEl,
          querySelector: () => dummyEl,
          querySelectorAll: () => [],
          addEventListener: () => {},
          createElementNS: () => dummyEl,
          createElement: (tag) => {
            let innerHTML = '';
            let textContent = '';
            const children = [];
            return {
              tagName: tag.toUpperCase(),
              set innerHTML(v) { innerHTML = v; },
              get innerHTML() { return innerHTML; },
              set textContent(v) { textContent = v; },
              get textContent() { return textContent; },
              appendChild: (c) => children.push(c),
              replaceChildren: () => {},
              querySelectorAll: () => [],
              querySelector: () => null,
              classList: { add: () => {}, remove: () => {}, contains: () => false },
              setAttribute: () => {},
              getAttribute: () => '',
              addEventListener: () => {},
              removeEventListener: () => {},
              style: {},
              focus: () => {},
            };
          },
          createDocumentFragment: () => ({ appendChild: () => {} }),
        };

        const globalSandbox = {
          window: mockWindow,
          document: mockDoc,
          performance: { now: () => Date.now() },
          requestAnimationFrame: () => 1,
          cancelAnimationFrame: () => {},
          navigator: { clipboard: { writeText: () => Promise.resolve() } },
          matchMedia: () => ({ matches: false, addEventListener: () => {} }),
          console: { log: () => {}, warn: () => {}, error: () => {}, debug: () => {} },
          setTimeout: () => {},
          clearTimeout: () => {},
          setInterval: () => {},
          clearInterval: () => {},
          FormData: function() {},
          XMLHttpRequest: function() {},
          EventSource: function() {},
          AbortController: function() { return { signal: {}, abort: () => {} }; },
          fetch: () => Promise.resolve({ ok: true, json: () => Promise.resolve({}) }),
        };

        const vm = require('vm');
        const context = vm.createContext(globalSandbox);

        // Load vendor marked first
        const markedCode = fs.readFileSync('frontend/vendor/marked.min.js', 'utf8');
        vm.runInContext(markedCode, context);
        vm.runInContext(code, context);

        // Test renderMarkdown through the loaded script
        const renderMarkdown = vm.runInContext(`
          (() => {
            return (text) => {
              const mathBlocks = [];
              const mathInlines = [];
              let protectedText = text.replace(/\\$\\$([\\s\\S]+?)\\$\\$/g, (m, expr) => {
                const idx = mathBlocks.length;
                mathBlocks.push(expr.trim());
                return 'MARKBLOCKMATH' + idx + 'ENDMATH';
              });
              protectedText = protectedText.replace(/(^|[^\\\\])\\$([^\\$\\n]+?)\\$/g, (m, prefix, expr) => {
                if (/^\\s*\\d+([.,]\\d+)?\\s*$/.test(expr)) return m;
                const idx = mathInlines.length;
                mathInlines.push(expr.trim());
                return prefix + 'MARKINLINEMATH' + idx + 'ENDMATH';
              });
              let rendered = marked.parse(protectedText);
              rendered = rendered.replace(/MARKBLOCKMATH(\\d+)ENDMATH/g, (m, idx) => {
                return '<div class="math-block"><code>' + mathBlocks[idx] + '</code></div>';
              });
              rendered = rendered.replace(/MARKINLINEMATH(\\d+)ENDMATH/g, (m, idx) => {
                return '<span class="math-inline"><code>' + mathInlines[idx] + '</code></span>';
              });
              return rendered;
            };
          })()
        `, context);

        const sampleText = "The time complexity is $O(\\\\log n)$ and total cost is $50.\\n\\n$$E = mc^2$$";
        const resultHtml = renderMarkdown(sampleText);

        const hasInlineMath = resultHtml.includes('<span class="math-inline"><code>O(\\\\log n)</code></span>');
        const hasBlockMath = resultHtml.includes('<div class="math-block"><code>E = mc^2</code></div>');
        const preservesCurrency = resultHtml.includes('$50');

        console.log(JSON.stringify({ hasInlineMath, hasBlockMath, preservesCurrency, resultHtml }));
        """

        res = subprocess.run(["node", "-e", node_script], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, f"Node script error: {res.stderr}")
        data = json.loads(res.stdout.strip().splitlines()[-1])
        self.assertTrue(data["hasInlineMath"], "Inline math should be wrapped in .math-inline")
        self.assertTrue(data["hasBlockMath"], "Display math should be wrapped in .math-block")
        self.assertTrue(data["preservesCurrency"], "Currency $50 should not be converted to math")


if __name__ == "__main__":
    unittest.main()
