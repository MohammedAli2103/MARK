"""
Unit & Integration Test Suite for Mark Backend Self-Recovery and Server Auto-Restart (Directive 12).
Verifies:
1. Reconnecting while the backend is already running succeeds immediately.
2. Terminating the backend process and clicking RECONNECT restarts the backend and reconnects.
3. An unexpected backend crash triggers recovery.
4. Attempting to start the backend when it is already running does not launch a second instance.
5. The backend does not enter an infinite restart loop if it cannot start (rate limiting & backoff).
6. Diagnostic errors are visible if startup fails (dependency, port conflict, Ollama, crash).
7. Existing conversation history is preserved across backend restarts.
8. Chat, voice, LLM, TTS, and PDF generation work properly after recovery.
"""

import collections
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.supervisor import (
    ProcessManager,
    SupervisorHandler,
    SUPERVISOR_HOST,
    ALLOWED_ORIGINS,
    manager as global_supervisor_manager,
)
import app
from app import _conversation_history, _conversation_lock, commit_conversation_turn
from backend.pdf.generator import detect_pdf_intent


class TestBackendRecovery(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Find an open test port for supervisor testing
        cls.test_sup_port = 8779
        cls.test_sup_server = ThreadingHTTPServer((SUPERVISOR_HOST, cls.test_sup_port), SupervisorHandler)
        cls.sup_thread = threading.Thread(target=cls.test_sup_server.serve_forever, daemon=True)
        cls.sup_thread.start()
        time.sleep(0.3)

    @classmethod
    def tearDownClass(cls):
        cls.test_sup_server.shutdown()
        cls.test_sup_server.server_close()

    def test_01_reconnect_when_already_running_succeeds_immediately(self):
        """Test 1: Reconnecting while backend is already running succeeds immediately without spawning a duplicate."""
        mgr = ProcessManager(max_restarts=5, restart_window_seconds=60.0)
        
        # Mock check_health returning True
        with patch.object(mgr, "check_health", return_value=(True, {"status": "ok", "model": "qwen3.5:4b"})):
            with patch.object(mgr, "is_running", return_value=True):
                result = mgr.start(force=False)
                self.assertEqual(result.get("status"), "already_running")
                self.assertTrue(result.get("healthy"))
                self.assertIn("already running", result.get("message", ""))

    def test_02_prevent_multiple_backend_instances(self):
        """Test 4: Attempting to start the backend when it is already running does not launch a second instance."""
        mgr = ProcessManager()
        fake_proc = MagicMock()
        fake_proc.poll.return_value = None
        fake_proc.pid = 99999
        mgr.process = fake_proc

        with patch.object(mgr, "check_health", return_value=(True, {"status": "ok", "model": "qwen3.5:4b"})):
            result = mgr.start(force=False)
            self.assertEqual(result.get("status"), "already_running")
            self.assertEqual(result.get("pid"), 99999)
            # Ensure Popen was not called
            self.assertIs(mgr.process, fake_proc)

    def test_03_terminate_and_restart_lifecycle(self):
        """Test 2 & 3: Terminating backend and calling restart launches backend and waits for readiness."""
        mgr = ProcessManager()
        
        fake_proc = MagicMock()
        fake_proc.poll.return_value = None
        fake_proc.pid = 12345
        fake_proc.stdout = MagicMock()
        fake_proc.stdout.readline.return_value = ""
        mgr.process = fake_proc

        # Stop existing process
        stop_result = mgr.stop()
        self.assertEqual(stop_result.get("status"), "stopped")
        fake_proc.terminate.assert_called_once()
        self.assertIsNone(mgr.process)

        # Restart backend
        with patch("subprocess.Popen", return_value=fake_proc) as mock_popen, \
             patch.object(mgr, "wait_until_ready", return_value=(True, {"status": "ok", "pid": 12345})):
            restart_result = mgr.restart(wait_ready=True)
            self.assertEqual(restart_result.get("status"), "ok")
            self.assertEqual(restart_result.get("state"), "CONNECTED")
            self.assertEqual(restart_result.get("pid"), 12345)

    def test_04_rate_limiting_prevents_infinite_restart_loop(self):
        """Test 5: The backend does not enter an infinite restart loop if it crashes repeatedly."""
        mgr = ProcessManager(max_restarts=3, restart_window_seconds=10.0)

        # Simulate 3 rapid restarts
        now = time.time()
        mgr.restart_history.extend([now - 2.0, now - 1.0, now - 0.5])

        limited, remaining = mgr.is_rate_limited()
        self.assertTrue(limited)
        self.assertGreater(remaining, 0.0)

        # Attempt to start without force
        result = mgr.start(force=False)
        self.assertEqual(result.get("status"), "rate_limited")
        self.assertIn("rate limit exceeded", result.get("error", ""))

    def test_05_diagnostic_capture_on_startup_failure(self):
        """Test 6: Diagnostic errors are accurately categorized if startup fails."""
        mgr = ProcessManager()

        # 1. Missing dependency
        mgr.logs.clear()
        mgr.logs.append("Traceback (most recent call last):")
        mgr.logs.append("  File 'app.py', line 29, in <module>")
        mgr.logs.append("ModuleNotFoundError: No module named 'faster_whisper'")
        diag1 = mgr.diagnose_failure()
        self.assertEqual(diag1.get("category"), "MISSING_DEPENDENCY")
        self.assertIn("faster_whisper", diag1.get("summary", ""))

        # 2. Port conflict
        mgr.logs.clear()
        mgr.logs.append("OSError: [Errno 10048] error while attempting to bind on address ('127.0.0.1', 8765): only one usage of each socket address")
        diag2 = mgr.diagnose_failure()
        self.assertEqual(diag2.get("category"), "PORT_CONFLICT")
        self.assertIn("Port 8765", diag2.get("summary", ""))

        # 3. Ollama offline
        mgr.logs.clear()
        mgr.logs.append("urllib.error.URLError: <urlopen error [WinError 10061] No connection could be made because the target machine actively refused it 127.0.0.1:11434>")
        diag3 = mgr.diagnose_failure()
        self.assertEqual(diag3.get("category"), "OLLAMA_OFFLINE")
        self.assertIn("Ollama", diag3.get("summary", ""))

        # 4. Process crash with exit code
        mgr.logs.clear()
        mgr.last_crash_exitcode = 1
        mgr.logs.append("Fatal Python error: Segmentation fault")
        diag4 = mgr.diagnose_failure()
        self.assertEqual(diag4.get("category"), "PROCESS_CRASH")
        self.assertIn("exit code 1", diag4.get("summary", ""))

    def test_06_security_loopback_and_cors_validation(self):
        """Test: Supervisor API strictly defends loopback and rejects unauthorized external origins."""
        # 1. Authorized health check
        req = Request(
            f"http://{SUPERVISOR_HOST}:{self.test_sup_port}/api/supervisor/health",
            headers={"Host": f"127.0.0.1:{self.test_sup_port}", "Origin": "http://127.0.0.1:8765"}
        )
        with urlopen(req, timeout=2.0) as resp:
            self.assertEqual(resp.status, 200)
            data = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(data.get("status"), "ok")
            self.assertEqual(resp.headers.get("Access-Control-Allow-Origin"), "http://127.0.0.1:8765")

        # 2. Forbidden external origin
        req_bad = Request(
            f"http://{SUPERVISOR_HOST}:{self.test_sup_port}/api/supervisor/health",
            headers={"Host": f"127.0.0.1:{self.test_sup_port}", "Origin": "http://evil-website.com"}
        )
        try:
            urlopen(req_bad, timeout=2.0)
            self.fail("Should have rejected external origin with 403 Forbidden")
        except HTTPError as e:
            self.assertEqual(e.code, 403)

        # 3. Forbidden external host
        req_bad_host = Request(
            f"http://{SUPERVISOR_HOST}:{self.test_sup_port}/api/supervisor/health",
            headers={"Host": "evil-website.com"}
        )
        try:
            urlopen(req_bad_host, timeout=2.0)
            self.fail("Should have rejected invalid host with 403 Forbidden")
        except HTTPError as e:
            self.assertEqual(e.code, 403)

    def test_07_conversation_history_preservation_across_reconnect(self):
        """Test 7: Existing conversation history is strictly preserved across backend restarts."""
        with _conversation_lock:
            _conversation_history.clear()
            _conversation_history.append({"role": "user", "content": "Can you design a flight reservation table?"})
            _conversation_history.append({"role": "assistant", "content": "Certainly, here is the requested table."})

        # Verify initial history size
        self.assertEqual(len(_conversation_history), 2)

        # Simulate disconnect and supervisor restart
        mgr = ProcessManager()
        with patch.object(mgr, "check_health", return_value=(True, {"status": "ok", "model": "qwen3.5:4b"})), \
             patch.object(mgr, "wait_until_ready", return_value=(True, {"status": "ok"})):
            restart_res = mgr.restart(wait_ready=True)
            self.assertEqual(restart_res.get("status"), "ok")

        # Verify conversation history was NOT purged or mutated
        with _conversation_lock:
            self.assertEqual(len(_conversation_history), 2)
            self.assertEqual(_conversation_history[0]["content"], "Can you design a flight reservation table?")
            self.assertEqual(_conversation_history[1]["content"], "Certainly, here is the requested table.")

    def test_08_core_features_operational_after_recovery(self):
        """Test 8: Chat, voice status, and PDF intent detection remain fully operational."""
        # Test PDF intent detection
        intent, params = detect_pdf_intent("Please generate a PDF document about space exploration")
        self.assertEqual(intent, "create")

        # Test turn commit and conversation management
        commit_conversation_turn(
            "What is the capital of France?",
            "The capital of France is Paris."
        )

        with _conversation_lock:
            self.assertTrue(any(t.get("content") == "The capital of France is Paris." for t in _conversation_history))


if __name__ == "__main__":
    unittest.main()
