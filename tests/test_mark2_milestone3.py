"""
Milestone 3 Test Suite for Mark 2.0:
- Module D: Playwright Browser Automation (navigate, multi-tab, extract, form fill, download, multi-step workflow + failure reporting)
- Module E: AI Collaboration (honest unavailable reporting when credentials missing, multi-model comparison)
"""

from http.server import BaseHTTPRequestHandler, HTTPServer
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.browser.controller import BrowserController
from backend.collaboration.ai_collaborator import AICollaborator, ModelResponse


class _PortalHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/":
            html = (
                "<html><head><title>College Notice Portal</title></head><body>"
                "<h1>Latest Notices</h1>"
                "<p id='notice1'>Exam schedule released for Friday.</p>"
                "<a id='dl_link' href='/notice.txt' download='notice.txt'>Download Notice</a>"
                "<form action='/submit' method='get'>"
                "<input id='name_inp' name='student' type='text'/>"
                "<button id='sub_btn' type='submit'>Submit</button>"
                "</form></body></html>"
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
        elif self.path == "/notice.txt":
            data = b"Official Notice: DSA Exam on Friday at 10:00 AM."
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Disposition", 'attachment; filename="notice.txt"')
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif self.path.startswith("/submit"):
            html = b"<html><head><title>Submitted</title></head><body><p>Form received.</p></body></html>"
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, format, *args):
        pass


class TestMark2Milestone3(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = HTTPServer(("127.0.0.1", 0), _PortalHandler)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_01_browser_automation_portal_workflow_and_failure_reporting(self):
        ctrl = BrowserController(profile_dir=self.tmp_dir / "pw_profile", headless=True)
        base_url = f"http://127.0.0.1:{self.port}/"
        try:
            nav = ctrl.navigate(base_url, headless=True)
            self.assertTrue(nav["success"], f"Navigate failed: {nav}")
            self.assertEqual(nav["title"], "College Notice Portal")

            ext = ctrl.extract(selector="#notice1")
            self.assertTrue(ext["success"])
            self.assertIn("Exam schedule released", ext["text"])
            self.assertTrue(any("notice.txt" in l["href"] for l in ext["links"]))

            dl = ctrl.download(click_selector="#dl_link", dest_dir=str(self.tmp_dir / "downloads"))
            self.assertTrue(dl["success"], f"Download failed: {dl}")
            self.assertTrue(dl["verified"])
            self.assertIn("DSA Exam", Path(dl["output_path"]).read_text(encoding="utf-8"))

            fill = ctrl.fill_form({"#name_inp": "Test Synthetic Student"}, submit_selector="#sub_btn")
            self.assertTrue(fill["success"])
            self.assertIn("/submit", fill["url"])

            # Verify multi-step workflow reports partial failures accurately
            bad_wf = ctrl.run_workflow([
                {"action": "navigate", "url": base_url},
                {"action": "click", "selector": "#nonexistent_element_xyz"},
            ], headless=True)
            self.assertFalse(bad_wf["success"])
            self.assertEqual(bad_wf["completed_steps"], 1)
            self.assertEqual(bad_wf["total_steps"], 2)
        finally:
            ctrl.close()

    def test_02_ai_collaborator_honest_failure_and_comparison(self):
        collab = AICollaborator()

        # 1. With no OPENAI_API_KEY, ChatGPT must report unavailable honestly (never fabricate!)
        with patch.dict(os.environ, {"OPENAI_API_KEY": "", "GEMINI_API_KEY": ""}, clear=False):
            res = collab.collaborate("Compare Redis vs Memcached", models=["chatgpt", "gemini"])
            self.assertFalse(res["success"])
            self.assertEqual(res["succeeded_models"], [])
            self.assertEqual(len(res["failed_models"]), 2)
            self.assertIn("OPENAI_API_KEY", res["responses"]["chatgpt"]["error"])
            self.assertIn("GEMINI_API_KEY", res["responses"]["gemini"]["error"])

        # 2. Multi-model comparison when both return real answers
        fake_gpt = ModelResponse("chatgpt", "gpt-4o-mini", True, True, "Use Redis if you need persistence and data structures.", latency_sec=0.5)
        fake_gem = ModelResponse("gemini", "gemini-2.5-flash", True, True, "Redis supports persistence; Memcached is simple in-memory caching.", latency_sec=0.4)
        with patch.object(collab, "_query_chatgpt", return_value=fake_gpt), \
             patch.object(collab, "_query_gemini", return_value=fake_gem), \
             patch.object(collab, "_synthesize_comparison", return_value="Both agree Redis adds persistence and rich data structures."):
            res2 = collab.collaborate("Compare Redis vs Memcached", models=["chatgpt", "gemini"])
            self.assertTrue(res2["success"])
            self.assertEqual(set(res2["succeeded_models"]), {"chatgpt", "gemini"})
            self.assertIn("Redis", res2["comparison_markdown"])
            self.assertIn("Consolidated Comparison", res2["comparison_markdown"])


if __name__ == "__main__":
    unittest.main()
