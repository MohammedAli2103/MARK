"""
HTTP API Integration Test for Mark 2.0 Operator Router (loopback HTTP server).
Verifies REST endpoints without importing VoiceService/Whisper startup overhead.
"""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import sys
import threading
import unittest
from pathlib import Path
from urllib.request import Request, urlopen

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.api.operator_router import handle_operator_api


class _MiniHandler(BaseHTTPRequestHandler):
    def respond(self, status, data, content_type="application/json"):
        body = data if isinstance(data, bytes) else json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if not handle_operator_api(self, "GET", lambda _h: True):
            self.respond(404, {"error": "Not found"})

    def do_POST(self):
        if not handle_operator_api(self, "POST", lambda _h: True):
            self.respond(404, {"error": "Not found"})

    def do_PUT(self):
        if not handle_operator_api(self, "PUT", lambda _h: True):
            self.respond(404, {"error": "Not found"})

    def do_DELETE(self):
        if not handle_operator_api(self, "DELETE", lambda _h: True):
            self.respond(404, {"error": "Not found"})

    def log_message(self, format, *args):
        pass


class TestMark2HttpApi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), _MiniHandler)
        cls.port = cls.srv.server_address[1]
        cls.th = threading.Thread(target=cls.srv.serve_forever, daemon=True)
        cls.th.start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def _req(self, path, method="GET", body=None):
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Content-Type": "application/json"} if body is not None else {}
        req = Request(f"http://127.0.0.1:{self.port}{path}", data=data, headers=headers, method=method)
        with urlopen(req, timeout=5.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))

    def test_01_operator_status_tools_briefing_and_history(self):
        st, data = self._req("/api/operator/status")
        self.assertEqual(st, 200)
        self.assertGreaterEqual(data["registered_tools"], 30)

        st2, tools = self._req("/api/operator/tools")
        self.assertEqual(st2, 200)
        self.assertTrue(any(t["name"] == "desktop.open_app" for t in tools["tools"]))

        st3, br = self._req("/api/briefing")
        self.assertEqual(st3, 200)
        self.assertTrue(br["success"])

        st4, hist = self._req("/api/history")
        self.assertEqual(st4, 200)
        self.assertIn("turns", hist)

    def test_02_task_crud_and_emergency_stop_roundtrip(self):
        st, created = self._req("/api/tasks", method="POST", body={
            "title": "HTTP API Test Task",
            "deadline": "tomorrow",
            "priority": "high",
        })
        self.assertEqual(st, 201)
        tid = created["task"]["task_id"]

        st_u, upd = self._req(f"/api/tasks/{tid}", method="PUT", body={"status": "completed"})
        self.assertEqual(st_u, 200)
        self.assertEqual(upd["task"]["status"], "completed")

        st_d, deleted = self._req(f"/api/tasks/{tid}", method="DELETE")
        self.assertEqual(st_d, 200)
        self.assertTrue(deleted["deleted"])

        # Pause & emergency stop toggle
        st_es, es = self._req("/api/operator/emergency-stop", method="POST", body={"reason": "test"})
        self.assertEqual(st_es, 200)
        self.assertTrue(es["emergency_stop"])
        st_cl, cl = self._req("/api/operator/emergency-clear", method="POST", body={})
        self.assertEqual(st_cl, 200)
        self.assertFalse(cl["emergency_stop"])


if __name__ == "__main__":
    unittest.main()
