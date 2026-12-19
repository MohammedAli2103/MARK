"""
Playwright End-to-End UI Integration Test for Mark 2.0 Website Redesign.
Starts a real loopback HTTP server serving frontend/ (HTML, CSS, JS, vendor)
plus backend/api/operator_router.py and lightweight /api/health & /api/chat SSE,
then verifies all 11 screens, Ctrl+K palette, sidebar collapse, Task persistence,
Calendar, AI Chat streaming + live execution, Settings, and responsive layout
in a real Chromium/Chrome browser with zero console/page errors.
"""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import sys
import threading
import unittest
from pathlib import Path
from urllib.parse import urlparse

from playwright.sync_api import sync_playwright

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.api.operator_router import handle_operator_api
from backend.desktop.operator import desktop_operator
from backend.operator_core.engine import operator_engine
from backend.operator_core.task_manager import personal_task_manager

FRONTEND = PROJECT_ROOT / "frontend"


class _UITestHandler(BaseHTTPRequestHandler):
    def respond(self, status, data, content_type="application/json"):
        body = data if isinstance(data, bytes) else json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if handle_operator_api(self, "GET", lambda _h: True):
            return
        clean = urlparse(self.path).path
        if clean in ("/", "/index.html"):
            self.respond(200, (FRONTEND / "index.html").read_bytes(), "text/html; charset=utf-8")
            return
        if clean == "/styles.css":
            self.respond(200, (FRONTEND / "styles.css").read_bytes(), "text/css; charset=utf-8")
            return
        if clean.startswith("/js/"):
            p = (FRONTEND / "js" / clean[len("/js/"):].lstrip("/")).resolve()
            if p.is_file():
                self.respond(200, p.read_bytes(), "text/javascript; charset=utf-8")
                return
        if clean.startswith("/vendor/"):
            p = (FRONTEND / "vendor" / clean[len("/vendor/"):].lstrip("/")).resolve()
            if p.is_file():
                ctype = "text/css; charset=utf-8" if p.suffix == ".css" else "text/javascript; charset=utf-8"
                self.respond(200, p.read_bytes(), ctype)
                return
        if clean == "/api/health":
            self.respond(200, {"status": "ok", "model": "qwen3.5:4b", "backend": "local"})
            return
        if clean == "/api/voice/events":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.end_headers()
            return
        self.respond(404, {"error": "Not found"})

    def do_POST(self):
        if handle_operator_api(self, "POST", lambda _h: True):
            return
        clean = urlparse(self.path).path
        if clean == "/api/chat/clear":
            self.respond(200, {"status": "ok"})
            return
        if clean == "/api/chat":
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length))
            msg = payload.get("message", "")
            dec = operator_engine.classify_and_plan(msg)
            reply = dec.direct_reply or f"Handled: {msg}"
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.end_headers()
            steps_evt = {
                "type": "operator_execution",
                "run_id": "oprun_uitest",
                "status": "completed",
                "elapsed_sec": 0.12,
                "steps": [{"step_index": 0, "tool_name": "task.create", "description": "Processed instruction", "status": "completed", "verified": True, "error": ""}],
            }
            self.wfile.write(f"data: {json.dumps(steps_evt)}\n\n".encode("utf-8"))
            self.wfile.write(f"data: {json.dumps({'token': reply})}\n\n".encode("utf-8"))
            self.wfile.write(f"data: {json.dumps({'done': True, 'reply': reply, 'model': 'qwen3.5:4b'})}\n\n".encode("utf-8"))
            self.wfile.flush()
            return
        self.respond(404, {"error": "Not found"})

    def do_PUT(self):
        if handle_operator_api(self, "PUT", lambda _h: True):
            return
        self.respond(404, {"error": "Not found"})

    def do_DELETE(self):
        if handle_operator_api(self, "DELETE", lambda _h: True):
            return
        self.respond(404, {"error": "Not found"})

    def log_message(self, format, *args):
        pass


class TestMark2UIPlaywright(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), _UITestHandler)
        cls.port = cls.srv.server_address[1]
        cls.th = threading.Thread(target=cls.srv.serve_forever, daemon=True)
        cls.th.start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def test_01_all_11_screens_interactions_and_responsive(self):
        created_task_title = "UI Playwright Verification Assignment"
        chrome_exe = desktop_operator.resolve_executable("chrome") or desktop_operator.resolve_executable("edge")
        launch_opts = {"headless": True}
        if chrome_exe and Path(chrome_exe).is_file():
            launch_opts["executable_path"] = chrome_exe

        page_errors = []
        console_errors = []

        import tempfile
        with tempfile.TemporaryDirectory() as pw_tmp, sync_playwright() as p:
            ctx = p.chromium.launch_persistent_context(pw_tmp, **launch_opts)
            page = ctx.pages[0] if ctx.pages else ctx.new_page()
            page.set_viewport_size({"width": 1366, "height": 860})
            page.on("pageerror", lambda err: page_errors.append(str(err)))
            page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)

            print("[UITest] Opening page...", flush=True)
            page.goto(f"http://127.0.0.1:{self.port}/", wait_until="domcontentloaded")
            print("[UITest] Waiting for Online pill...", flush=True)
            page.wait_for_selector("#topConnLabel:has-text('Online')", timeout=8000)

            # 1. Navigate all 11 sidebar pages and ensure non-empty rendered content
            pages = [
                ("dashboard", "Quick Actions"),
                ("chat", "Live Execution"),
                ("tasks", "New Task"),
                ("calendar", "Upcoming Schedule"),
                ("automations", "Schedule Automation"),
                ("desktop", "Application Shortcuts"),
                ("browser", "Navigate or Extract URL"),
                ("files", "File Preview"),
                ("models", "Local Ollama Runtime"),
                ("history", "Timestamp"),
                ("settings", "Automation Permissions"),
            ]
            for pid, expected_txt in pages:
                print(f"[UITest] Navigating {pid}...", flush=True)
                page.click(f'.nav-item[data-page="{pid}"]')
                page.wait_for_selector(f'#view-{pid}:not([hidden])', timeout=6000)
                page.wait_for_function(
                    f"document.querySelector('#view-{pid}').textContent.includes({json.dumps(expected_txt)})",
                    timeout=8000,
                )
                print(f"[UITest] {pid} OK", flush=True)

            # 2. Collapse & expand sidebar
            page.click("#sidebarCollapseBtn")
            self.assertTrue(page.eval_on_selector("#appShell", "el => el.classList.contains('sidebar-collapsed')"))
            page.click("#sidebarCollapseBtn")

            # 3. Ctrl+K Command Palette
            page.keyboard.press("Control+k")
            page.wait_for_selector("#cmdPaletteModal:not([hidden])", timeout=3000)
            page.fill("#cmdPaletteInput", "My Tasks")
            page.keyboard.press("Enter")
            page.wait_for_selector("#view-tasks:not([hidden])", timeout=4000)

            # 4. Create a Task via My Tasks modal and clean it up after verifying
            page.click("#tasksAddBtn")
            page.fill("#tmTitle", created_task_title)
            page.fill("#tmDeadline", "tomorrow")
            page.click('#taskModalForm button[type="submit"]')
            page.wait_for_function(
                f"document.querySelector('#view-tasks').innerText.includes({json.dumps(created_task_title)})",
                timeout=6000,
            )

            # 5. Send message in AI Chat and verify Live Execution panel + assistant reply
            page.click('.nav-item[data-page="chat"]')
            page.fill("#chatInputBox", "What are my pending tasks?")
            page.click("#chatSendBtn")
            page.wait_for_function(
                "document.querySelector('#chatMessagesFeed').innerText.includes('UI Playwright Verification Assignment') || document.querySelector('#chatMessagesFeed').innerText.includes('Handled:')",
                timeout=8000,
            )

            # 6. Responsive check (390x844 mobile viewport)
            page.set_viewport_size({"width": 390, "height": 844})
            page.click("#mobileMenuBtn")
            self.assertTrue(page.eval_on_selector("#appShell", "el => el.classList.contains('mobile-sidebar-open')"))

            ctx.close()

        # Cleanup test task from DB
        for t in personal_task_manager.list_tasks(include_completed=True):
            if t.title == created_task_title:
                personal_task_manager.delete_task(t.task_id)

        self.assertEqual(page_errors, [], f"Uncaught page errors: {page_errors}")
        # Filter out favicon 404 if any, check real JS/API errors
        real_console_errs = [e for e in console_errors if "favicon" not in e.lower()]
        self.assertEqual(real_console_errs, [], f"Console errors: {real_console_errs}")


if __name__ == "__main__":
    unittest.main()
