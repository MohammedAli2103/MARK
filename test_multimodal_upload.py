"""
Comprehensive integration and unit tests for Mark's Multimodal Document Ingestion & RAG System.
Tests:
  1. UploadManager: storage sandbox in /temp_uploads, filename sanitization, UUID generation, deletion, and cleanup.
  2. Multipart Parser: extraction of binary payloads and filenames from multipart/form-data.
  3. DocumentParser:
     - PDF extraction (PyMuPDF) with pages, text, and metadata.
     - PPTX extraction (python-pptx) with slide titles, shapes, tables, and speaker notes.
     - Image extraction (PIL metadata, OCR / vision fallback).
     - Code & Plain text extraction with UTF-8 decoding and Latin-1 fallback.
  4. Engine & Context Injection:
     - Token length safeguard: truncates files > 4,000 tokens with 65% head / 35% tail preservation.
     - Document context formatting (<uploaded_document_context> tags).
     - Full prompt injection prepending document context to user prompt.
     - Multi-file attachment resolution via process_attached_files.
  5. Backend Ingestion API:
     - POST /api/upload endpoint handling multipart payloads.
     - POST /api/chat endpoint injecting document context and returning document metadata.
     - POST /api/chat/clear endpoint purging temporary uploads.
"""

import io
import json
import os
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

# Ensure project root is in path
sys.path.insert(0, str(Path(__file__).parent))

import pymupdf
import pptx
from PIL import Image

from backend.storage import (
    UploadManager,
    UploadedFileRecord,
    parse_multipart_upload,
    sanitize_filename,
    upload_manager,
)
from backend.document_parser import (
    DocumentParser,
    ExtractedDocument,
    document_parser,
)
from backend.engine import (
    MAX_DOCUMENT_TOKENS,
    CHARS_PER_TOKEN,
    estimate_tokens,
    truncate_document_text,
    build_uploaded_document_context,
    inject_document_context,
    process_attached_files,
)
from backend.app import MarkHandler, upload_manager as app_upload_manager


class TestStorageAndIngestion(unittest.TestCase):
    def setUp(self):
        self.test_dir = Path(tempfile.mkdtemp(prefix="mark_test_uploads_"))
        self.mgr = UploadManager(upload_dir=self.test_dir)

    def tearDown(self):
        if self.test_dir.exists():
            shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_01_sanitize_filename(self):
        self.assertEqual(sanitize_filename("clean.pdf"), "clean.pdf")
        # Path traversal stripped
        self.assertEqual(sanitize_filename("../../etc/passwd.txt"), "passwd.txt")
        self.assertEqual(sanitize_filename("..\\..\\windows\\system32\\cmd.exe"), "cmd.exe")
        # Forbidden characters replaced (consecutive forbidden characters collapsed to single underscore)
        self.assertEqual(sanitize_filename("doc*?<name>.pdf"), "doc_name_.pdf")
        # Empty fallback
        self.assertTrue(sanitize_filename("").startswith("unnamed_"))

    def test_02_save_and_retrieve_upload(self):
        content = b"Sample document content for test"
        record = self.mgr.save_upload(content, "sample.txt")

        self.assertIsNotNone(record.file_id)
        self.assertEqual(record.original_filename, "sample.txt")
        self.assertEqual(record.clean_filename, "sample.txt")
        self.assertEqual(record.file_type, "txt")
        self.assertEqual(record.size_bytes, len(content))
        self.assertTrue(record.saved_path.exists())
        self.assertEqual(record.saved_path.read_bytes(), content)

        # Retrieve
        fetched = self.mgr.get_upload(record.file_id)
        self.assertIsNotNone(fetched)
        self.assertEqual(fetched.file_id, record.file_id)

        # Delete
        self.assertTrue(self.mgr.delete_upload(record.file_id))
        self.assertIsNone(self.mgr.get_upload(record.file_id))
        self.assertFalse(record.saved_path.exists())

    def test_03_cleanup_all(self):
        self.mgr.save_upload(b"File 1", "file1.txt")
        self.mgr.save_upload(b"File 2", "file2.pdf")
        self.assertEqual(len(list(self.test_dir.glob("*"))), 2)

        self.mgr.cleanup_all()
        self.assertEqual(len(list(self.test_dir.glob("*"))), 0)
        self.assertEqual(len(self.mgr.list_uploads()), 0)

    def test_04_parse_multipart_upload(self):
        boundary = "----WebKitFormBoundary7MA4YWxkTrZu0gW"
        ctype = f"multipart/form-data; boundary={boundary}"
        payload = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="test_doc.pdf"\r\n'
            f"Content-Type: application/pdf\r\n\r\n"
            f"%PDF-1.4 test binary data\r\n"
            f"--{boundary}--\r\n"
        ).encode("utf-8")

        file_bytes, filename = parse_multipart_upload(ctype, payload)
        self.assertEqual(filename, "test_doc.pdf")
        self.assertEqual(file_bytes, b"%PDF-1.4 test binary data")

    def test_05_parse_multipart_invalid(self):
        # Empty or non-multipart header
        bytes_out, name_out = parse_multipart_upload("application/json", b"{}")
        self.assertIsNone(bytes_out)
        self.assertIsNone(name_out)

        # Malformed body
        bytes_out, name_out = parse_multipart_upload("multipart/form-data; boundary=xyz", b"no delimiters here")
        self.assertIsNone(bytes_out)
        self.assertIsNone(name_out)


class TestDocumentParser(unittest.TestCase):
    def setUp(self):
        self.parser = DocumentParser()
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="mark_parser_test_"))

    def tearDown(self):
        if self.tmp_dir.exists():
            shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_06_parse_pdf_pymupdf(self):
        pdf_path = self.tmp_dir / "test.pdf"
        doc = pymupdf.open()
        p1 = doc.new_page()
        p1.insert_text((50, 72), "Mark Multimodal Architecture:\nSection 1: Ingestion Engine.")
        p2 = doc.new_page()
        p2.insert_text((50, 72), "Section 2: Context Injection and RAG Foundation.")
        doc.save(str(pdf_path))
        doc.close()

        extracted = self.parser.parse_file(pdf_path, original_filename="architecture.pdf")
        self.assertEqual(extracted.filename, "architecture.pdf")
        self.assertEqual(extracted.file_type, "pdf")
        self.assertEqual(extracted.page_count, 2)
        self.assertIn("Mark Multimodal Architecture", extracted.text)
        self.assertIn("Section 2: Context Injection", extracted.text)
        self.assertIn("--- [Page 1] ---", extracted.text)
        self.assertIn("--- [Page 2] ---", extracted.text)

    def test_07_parse_pptx_with_tables_and_notes(self):
        pptx_path = self.tmp_dir / "deck.pptx"
        prs = pptx.Presentation()
        slide = prs.slides.add_slide(prs.slide_layouts[0])
        slide.shapes.title.text = "Q3 Engineering Roadmap"
        slide.placeholders[1].text = "Deploying local Ollama multimodal models."

        # Add notes
        notes_slide = slide.notes_slide
        notes_text_frame = notes_slide.notes_text_frame
        notes_text_frame.text = "Point out GPU VRAM benchmarks here."

        prs.save(str(pptx_path))

        extracted = self.parser.parse_file(pptx_path, original_filename="deck.pptx")
        self.assertEqual(extracted.filename, "deck.pptx")
        self.assertEqual(extracted.file_type, "pptx")
        self.assertEqual(extracted.page_count, 1)
        self.assertIn("Title: Q3 Engineering Roadmap", extracted.text)
        self.assertIn("Deploying local Ollama", extracted.text)
        self.assertIn("Speaker Notes: Point out GPU VRAM benchmarks here.", extracted.text)

    def test_08_parse_image_metadata_and_fallback(self):
        img_path = self.tmp_dir / "test_diagram.png"
        img = Image.new("RGB", (640, 480), color=(10, 20, 30))
        img.save(img_path)

        extracted = self.parser.parse_file(img_path, original_filename="test_diagram.png")
        self.assertEqual(extracted.filename, "test_diagram.png")
        self.assertEqual(extracted.file_type, "image")
        self.assertEqual(extracted.metadata.get("width"), 640)
        self.assertEqual(extracted.metadata.get("height"), 480)
        self.assertEqual(extracted.metadata.get("format"), "PNG")
        self.assertIn("Image File: test_diagram.png", extracted.text)

    def test_09_parse_code_file_utf8(self):
        code_path = self.tmp_dir / "algorithm.py"
        code_text = (
            "def binary_search(arr, target):\n"
            "    low, high = 0, len(arr) - 1\n"
            "    while low <= high:\n"
            "        mid = (low + high) // 2\n"
            "        if arr[mid] == target:\n"
            "            return mid\n"
            "        elif arr[mid] < target:\n"
            "            low = mid + 1\n"
            "        else:\n"
            "            high = mid - 1\n"
            "    return -1\n"
        )
        code_path.write_text(code_text, encoding="utf-8")

        extracted = self.parser.parse_file(code_path, original_filename="algorithm.py")
        self.assertEqual(extracted.filename, "algorithm.py")
        self.assertEqual(extracted.file_type, "py")
        self.assertIn("def binary_search(arr, target):", extracted.text)
        self.assertEqual(extracted.metadata.get("lines"), 11)


class TestContextInjectionAndRAG(unittest.TestCase):
    def test_10_token_estimation_and_safeguard(self):
        # Text within limit: untouched
        short_text = "Hello world! This is a short prompt."
        truncated, was_trunc = truncate_document_text(short_text, max_tokens=100)
        self.assertFalse(was_trunc)
        self.assertEqual(truncated, short_text)

        # Huge text: > 4,000 tokens (approx > 16,000 chars)
        head_marker = "=== HEAD SECTION: Critical system architecture details ==="
        tail_marker = "=== TAIL SECTION: Concluding remarks and summary ==="
        huge_text = (
            head_marker
            + "\n"
            + ("Repeated line with data values for testing context bounds.\n" * 600)
            + tail_marker
        )
        self.assertGreater(estimate_tokens(huge_text), 4000)

        safe_text, was_trunc = truncate_document_text(huge_text, max_tokens=4000)
        self.assertTrue(was_trunc)
        # Head and tail preserved
        self.assertIn(head_marker, safe_text)
        self.assertIn(tail_marker, safe_text)
        self.assertIn("characters omitted to preserve 4,000 token context boundary", safe_text)
        # Verify total safe text fits within token budget
        self.assertLessEqual(estimate_tokens(safe_text), 4100)

    def test_11_build_uploaded_document_context(self):
        doc = ExtractedDocument(
            filename="notes.pdf",
            file_type="pdf",
            text="Distributed systems notes.",
            page_count=3,
        )
        xml_block = build_uploaded_document_context([doc])
        self.assertIn('<uploaded_document_context filename="notes.pdf" type="pdf" pages="3">', xml_block)
        self.assertIn("Distributed systems notes.", xml_block)
        self.assertIn("</uploaded_document_context>", xml_block)

    def test_12_inject_document_context(self):
        doc = ExtractedDocument(
            filename="main.py",
            file_type="py",
            text="print('hello')",
            page_count=1,
        )
        user_prompt = "What does this program do?"
        injected = inject_document_context(user_prompt, [doc])

        self.assertIn("<uploaded_document_context filename=\"main.py\"", injected)
        self.assertIn("print('hello')", injected)
        self.assertIn("User Prompt:\nWhat does this program do?", injected)

    def test_13_process_attached_files(self):
        tmp_dir = Path(tempfile.mkdtemp(prefix="mark_proc_test_"))
        try:
            custom_mgr = UploadManager(upload_dir=tmp_dir)
            rec = custom_mgr.save_upload(b"int x = 42;", "main.c")

            with patch("backend.engine.upload_manager", custom_mgr):
                docs, warnings = process_attached_files([rec.file_id, "non_existent_id"])
                self.assertEqual(len(docs), 1)
                self.assertEqual(docs[0].filename, "main.c")
                self.assertEqual(docs[0].file_type, "c")
                self.assertIn("int x = 42;", docs[0].text)

                self.assertEqual(len(warnings), 1)
                self.assertIn("non_existent_id", warnings[0])
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)


class TestBackendUploadAPI(unittest.TestCase):
    def setUp(self):
        # Clear uploads and history before tests
        upload_manager.cleanup_all()

    def tearDown(self):
        upload_manager.cleanup_all()

    def _create_mock_handler(self, path, method="POST", headers=None, body=b""):
        handler = MagicMock()
        handler.path = path
        handler.command = method
        handler.headers = headers or {}
        handler.rfile = io.BytesIO(body)
        handler.wfile = io.BytesIO()

        # Capture respond calls
        handler.responses = []
        def mock_respond(code, data):
            handler.responses.append((code, data))
        handler.respond = mock_respond

        return handler

    def test_14_api_upload_endpoint_success(self):
        boundary = "----WebKitFormBoundaryUploadTest123"
        ctype = f"multipart/form-data; boundary={boundary}"
        content = b"# Python Script\ndef hello():\n    return 'hi'\n"
        body = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="script.py"\r\n'
            f"Content-Type: text/x-python\r\n\r\n"
        ).encode("utf-8") + content + f"\r\n--{boundary}--\r\n".encode("utf-8")

        handler = self._create_mock_handler(
            path="/api/upload",
            headers={
                "Host": "127.0.0.1:8765",
                "Content-Type": ctype,
                "Content-Length": str(len(body)),
            },
            body=body,
        )

        MarkHandler.do_POST(handler)

        self.assertEqual(len(handler.responses), 1)
        code, data = handler.responses[0]
        self.assertEqual(code, 200)
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["filename"], "script.py")
        self.assertEqual(data["file_type"], "py")
        self.assertEqual(data["size_bytes"], len(content))
        self.assertIn("def hello():", data["preview"])

        # Check file exists in temp_uploads
        file_id = data["file_id"]
        rec = upload_manager.get_upload(file_id)
        self.assertIsNotNone(rec)
        self.assertTrue(rec.saved_path.exists())

    def test_15_api_upload_rejects_empty(self):
        handler = self._create_mock_handler(
            path="/api/upload",
            headers={
                "Host": "127.0.0.1:8765",
                "Content-Type": "multipart/form-data; boundary=abc",
                "Content-Length": "0",
            },
            body=b"",
        )
        MarkHandler.do_POST(handler)
        self.assertEqual(len(handler.responses), 1)
        code, data = handler.responses[0]
        self.assertEqual(code, 400)
        self.assertIn("error", data)

    def test_16_api_chat_with_attached_file(self):
        # 1. First upload a document
        rec = upload_manager.save_upload(
            b"The secret database key is XYZ-998811.",
            "secret.txt"
        )

        # 2. Call /api/chat with file_ids
        chat_payload = json.dumps({
            "message": "What is the secret database key?",
            "file_ids": [rec.file_id],
            "stream": False,
        }).encode("utf-8")

        handler = self._create_mock_handler(
            path="/api/chat",
            headers={
                "Host": "127.0.0.1:8765",
                "Content-Type": "application/json",
                "Content-Length": str(len(chat_payload)),
            },
            body=chat_payload,
        )

        # Mock internal_chat to inspect effective prompt received
        with patch("app.internal_chat") as mock_internal_chat:
            mock_internal_chat.return_value = "The secret database key is XYZ-998811."

            MarkHandler.do_POST(handler)

            self.assertTrue(mock_internal_chat.called)
            args, kwargs = mock_internal_chat.call_args
            effective_prompt = args[0]

            # Verify prompt contains both uploaded document context and user message
            self.assertIn("<uploaded_document_context filename=\"secret.txt\" type=\"txt\">", effective_prompt)
            self.assertIn("The secret database key is XYZ-998811.", effective_prompt)
            self.assertIn("User Prompt:\nWhat is the secret database key?", effective_prompt)

            self.assertEqual(len(handler.responses), 1)
            code, data = handler.responses[0]
            self.assertEqual(code, 200)
            self.assertIn("reply", data)
            self.assertIn("documents", data)
            self.assertEqual(len(data["documents"]), 1)
            self.assertEqual(data["documents"][0]["filename"], "secret.txt")

    def test_17_api_chat_clear_purges_temp_uploads(self):
        # Upload a file
        rec = upload_manager.save_upload(b"Temporary file", "temp.txt")
        self.assertTrue(rec.saved_path.exists())

        handler = self._create_mock_handler(
            path="/api/chat/clear",
            headers={
                "Host": "127.0.0.1:8765",
            },
            body=b"",
        )

        MarkHandler.do_POST(handler)

        self.assertEqual(len(handler.responses), 1)
        code, data = handler.responses[0]
        self.assertEqual(code, 200)
        self.assertEqual(data["status"], "ok")

        # Verify temp uploads directory is completely cleaned
        self.assertIsNone(upload_manager.get_upload(rec.file_id))
        self.assertFalse(rec.saved_path.exists())

    def test_18_static_vendor_marked_serving(self):
        handler = MagicMock()
        handler.path = "/vendor/marked.min.js"
        handler.command = "GET"
        handler.headers = {"Host": "127.0.0.1:8765"}
        handler.responses = []
        def mock_respond(code, data, content_type="application/json"):
            handler.responses.append((code, data, content_type))
        handler.respond = mock_respond

        MarkHandler.do_GET(handler)

        self.assertEqual(len(handler.responses), 1)
        code, data, ctype = handler.responses[0]
        self.assertEqual(code, 200)
        self.assertIn("javascript", ctype)
        self.assertTrue(len(data) > 1000)
        self.assertIn(b"marked", data)

    def test_19_index_html_contains_marked_script_and_fonts(self):
        index_html = (Path(__file__).parent / "frontend" / "index.html").read_text(encoding="utf-8")
        self.assertIn("/vendor/marked.min.js", index_html)
        self.assertIn("cdn.jsdelivr.net/npm/marked", index_html)
        self.assertIn("Fira+Code", index_html)

    def test_20_markdown_rendering_contract(self):
        import subprocess
        script = """
        const fs = require('fs');
        const code = fs.readFileSync('frontend/vendor/marked.min.js', 'utf8');
        const vm = require('vm');
        const ctx = { console, window: {} };
        vm.createContext(ctx);
        vm.runInContext(code, ctx);
        const marked = ctx.marked;
        marked.use({ gfm: true, breaks: true });

        const md = '### Array Operations\\n\\nArrays store elements in contiguous memory.\\n\\n* Constant-time indexing\\n* Dynamic resizing\\n\\n```python\\ndef get_first(arr):\\n    return arr[0]\\n```';
        const parsed = marked.parse(md);
        console.log(JSON.stringify({
            hasH3: parsed.includes('<h3>Array Operations</h3>'),
            hasP: parsed.includes('<p>Arrays store elements in contiguous memory.</p>'),
            hasList: parsed.includes('<ul>') && parsed.includes('<li>Constant-time indexing</li>'),
            hasCode: parsed.includes('<pre><code class="language-python">')
        }));
        """
        proc = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True)
        res = json.loads(proc.stdout.strip())
        self.assertTrue(res["hasH3"])
        self.assertTrue(res["hasP"])
        self.assertTrue(res["hasList"])
        self.assertTrue(res["hasCode"])


if __name__ == "__main__":
    unittest.main()
