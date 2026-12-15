"""
Comprehensive Verification Test Suite for the Mark ChatGPT-Style Upgrade.
Verifies:
1. System Prompt & LLM Parameters (Agent 1)
2. Frontend Rendering & Vendor Assets (Agent 2)
3. Image Search Backend & Integration (Agent 3)
4. PDF Cancellation Bug Fix (Agent 4)
5. Static Analysis & Syntax Integrity across all project files
"""

import ast
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))


class TestChatGPTUpgradeIntegrity(unittest.TestCase):

    def test_01_all_python_syntax(self):
        """All critical Python modules compile cleanly without syntax errors."""
        modules = [
            "app.py",
            "voice_service.py",
            "tts_engine.py",
            "backend/image_search.py",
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
            fpath = PROJECT_ROOT / mod
            self.assertTrue(fpath.exists(), f"File {mod} must exist")
            code = fpath.read_text(encoding="utf-8")
            ast.parse(code, filename=str(fpath))

    def test_02_frontend_javascript_syntax(self):
        """Frontend app.js parses with zero syntax errors via Node.js."""
        app_js = PROJECT_ROOT / "frontend" / "app.js"
        self.assertTrue(app_js.exists())
        res = subprocess.run(["node", "-c", str(app_js)], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, f"Node syntax error in app.js: {res.stderr}")

    def test_03_system_prompt_and_llm_parameters(self):
        """app.py has the new conversational prompt and tuned parameters."""
        app_text = (PROJECT_ROOT / "app.py").read_text(encoding="utf-8")
        
        # Verify personality instructions
        self.assertIn("Core Personality", app_text)
        self.assertIn("Response Formatting (Markdown)", app_text)
        self.assertIn("Contextual Adaptation", app_text)
        self.assertIn("Image Search", app_text)
        self.assertIn("[IMAGE_SEARCH:", app_text)
        
        # Verify LLM parameter tuning
        self.assertIn('"num_ctx": 8192', app_text)
        self.assertIn('"num_predict": 2048', app_text)
        self.assertIn('"temperature": 0.7', app_text)
        self.assertIn('current_history[-30:]', app_text)

    def test_04_frontend_vendor_assets_exist(self):
        """All vendor files for syntax highlighting and KaTeX exist on disk."""
        vendor_dir = PROJECT_ROOT / "frontend" / "vendor"
        required_files = [
            "highlight.min.js",
            "highlight-github-dark.min.css",
            "katex.min.js",
            "katex.min.css",
            "marked.min.js",
        ]
        for fname in required_files:
            fpath = vendor_dir / fname
            self.assertTrue(fpath.exists(), f"Vendor asset {fname} must exist")
            self.assertGreater(fpath.stat().st_size, 1000, f"{fname} must be non-empty")

    def test_05_frontend_index_html_wiring(self):
        """index.html includes stylesheets and scripts for highlight.js and KaTeX."""
        index_html = (PROJECT_ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
        self.assertIn('href="/vendor/highlight-github-dark.min.css"', index_html)
        self.assertIn('href="/vendor/katex.min.css"', index_html)
        self.assertIn('src="/vendor/highlight.min.js"', index_html)
        self.assertIn('src="/vendor/katex.min.js"', index_html)
        self.assertIn('src="/vendor/marked.min.js"', index_html)

    def test_06_frontend_css_rules(self):
        """styles.css includes rules for KaTeX, highlight.js, and image grids."""
        styles = (PROJECT_ROOT / "frontend" / "styles.css").read_text(encoding="utf-8")
        self.assertIn(".math-block .katex", styles)
        self.assertIn(".math-inline .katex", styles)
        self.assertIn(".turn-content pre code.hljs", styles)
        self.assertIn(".image-result", styles)
        self.assertIn(".image-grid", styles)

    def test_07_frontend_app_js_rendering_and_abort_fixes(self):
        """app.js includes KaTeX math restoration, hljs highlighting, and PDF abort protection."""
        app_js = (PROJECT_ROOT / "frontend" / "app.js").read_text(encoding="utf-8")
        
        # KaTeX rendering in renderMarkdown
        self.assertIn("katex.renderToString(expr, { displayMode: true", app_js)
        self.assertIn("katex.renderToString(expr, { displayMode: false", app_js)
        
        # Syntax highlighting in formatContent
        self.assertIn("hljs.highlightElement(clonedCode)", app_js)
        
        # PDF abort protection
        self.assertIn("let isPdfGenerating = false;", app_js)
        self.assertIn("if (activeTextAbort && !isPdfGenerating) activeTextAbort.abort();", app_js)
        self.assertIn("if (!isPdfGenerating) isPdfGenerating = true;", app_js)
        self.assertIn("isPdfGenerating = false;", app_js)

    def test_08_image_search_backend_logic(self):
        """backend/image_search.py detects markers and formats galleries."""
        from unittest.mock import patch
        from backend.image_search import (
            detect_and_replace_image_markers,
            _is_valid_image_url,
            _extract_ddg_image_url,
        )
        
        # URL validation
        self.assertTrue(_is_valid_image_url("https://example.com/photo.jpg"))
        self.assertFalse(_is_valid_image_url("http://localhost:8080/bad.png"))
        self.assertFalse(_is_valid_image_url("ftp://foo/bar"))
        
        # DDG URL extraction
        raw = "https://duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Freal.jpg&rut=1"
        self.assertEqual(_extract_ddg_image_url(raw), "https://example.com/real.jpg")
        
        # Marker pattern replacement with mock images
        mock_results = [{
            "image_url": "https://example.com/stm32.png",
            "thumbnail_url": "https://example.com/stm32_thumb.png",
            "source_url": "https://example.com/page",
            "title": "STM32 Pinout",
            "source_name": "example.com",
            "width": 800,
            "height": 600,
        }]
        with patch("backend.image_search.search_images_sync", return_value=mock_results):
            text_with_marker = "Here is an illustration: [IMAGE_SEARCH: STM32 microcontroller pinout]"
            cleaned, images = detect_and_replace_image_markers(text_with_marker)
            self.assertNotIn("[IMAGE_SEARCH:", cleaned)
            self.assertIn('class="image-grid"', cleaned)
            self.assertIn('https://example.com/stm32.png', cleaned)
            self.assertEqual(len(images), 1)

        # Fallback when no images found removes marker cleanly
        with patch("backend.image_search.search_images_sync", return_value=[]):
            text_empty = "Check this: [IMG: Nonexistent item]"
            cleaned_empty, images_empty = detect_and_replace_image_markers(text_empty)
            self.assertNotIn("[IMG:", cleaned_empty)
            self.assertEqual(len(images_empty), 0)

    def test_09_app_py_cancel_turn_logic(self):
        """cancel_turn only requests PDF cancellation if reason == 'user_cancel'."""
        app_text = (PROJECT_ROOT / "app.py").read_text(encoding="utf-8")
        self.assertIn('if reason == "user_cancel":', app_text)
        self.assertIn("generation_state.request_cancel()", app_text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
