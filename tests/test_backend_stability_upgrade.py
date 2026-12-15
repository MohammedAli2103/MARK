"""
Part 7 — Reproducible Backend Stability, Fault Isolation & No-Auto-Restart Test Suite (15 Scenarios).
Verifies that single task failures (PDF, network timeout, research, Gemini, Ollama, Kokoro, Whisper,
worker crash, subprocess timeout, context exhaustion, concurrent tasks, frontend disconnect,
cancellation, resource exhaustion, repeated failures) NEVER crash or shut down Mark's main HTTP server.
"""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app
from backend.controller.tools import WorkspaceTools
from backend.memory.conversation_manager import ConversationHistoryManager
from backend.providers.llm_clients import GeminiFlashClient, OllamaClient
from backend.stability import (
    TaskLifecycleState,
    ResourceMonitor,
    context_exhaustion_handler,
    runtime_task_tracker,
)
from backend.supervisor import ProcessManager


class TestBackendStabilityUpgrade(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = app.ResilientThreadingHTTPServer(("127.0.0.1", 0), app.MarkHandler)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        time.sleep(0.15)

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def _get(self, path: str, timeout: float = 5.0):
        req = Request(
            f"http://127.0.0.1:{self.port}{path}",
            headers={"Host": f"127.0.0.1:{self.port}"},
        )
        with urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))

    def _post(self, path: str, payload: dict, timeout: float = 10.0):
        data = json.dumps(payload).encode("utf-8")
        req = Request(
            f"http://127.0.0.1:{self.port}{path}",
            data=data,
            headers={
                "Host": f"127.0.0.1:{self.port}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urlopen(req, timeout=timeout) as resp:
                return resp.status, resp.read().decode("utf-8")
        except HTTPError as he:
            return he.code, he.read().decode("utf-8", errors="replace")

    def _assert_healthy(self):
        status, body = self._get("/api/health")
        self.assertEqual(status, 200)
        self.assertEqual(body.get("status"), "ok")

    def test_01_pdf_generation_failure_keeps_server_alive(self):
        """Backend 1: PDF failure reports clean error without terminating server."""
        with patch("app.detect_pdf_intent", return_value=("create", {"brief": "test"})), \
             patch("app.generate_pdf_from_prompt", side_effect=RuntimeError("Simulated ReportLab crash")):
            code, body = self._post("/api/chat", {"message": "Create a PDF report", "stream": True})
            self.assertEqual(code, 200)
            self.assertIn("PDF", body)
        self._assert_healthy()

    def test_02_network_timeout_keeps_server_alive(self):
        """Backend 2: Network timeout in SSE /api/chat returns Part 6 error without crashing."""
        with patch("app.internal_chat", side_effect=TimeoutError("Simulated upstream timeout")):
            code, body = self._post("/api/chat", {"message": "Explain TCP handshake", "stream": True})
            self.assertEqual(code, 200)
            self.assertIn("timed out", body)
        self._assert_healthy()

    def test_03_research_provider_failure_keeps_server_alive(self):
        """Backend 3: Research workflow exception fails cleanly and leaves server up."""
        with patch("app.mark_orchestrator.run_workflow", side_effect=RuntimeError("Search provider down")):
            code, body = self._post("/api/chat", {"message": "Research latest GPU news", "stream": True})
            self.assertEqual(code, 200)
            self.assertIn("research", body.lower())
        self._assert_healthy()

    def test_04_gemini_api_unavailable_falls_back_zero_cost(self):
        """Backend 4: Missing/blocked Gemini falls back cleanly to local Ollama with reduced_capabilities=True."""
        oll = OllamaClient()
        gem = GeminiFlashClient(ollama=oll)
        with patch("backend.providers.cost_guard.cost_guard.can_use", return_value=(False, "No API key")), \
             patch.object(oll, "chat") as mock_chat:
            from backend.providers.llm_clients import LLMCallResult
            mock_chat.return_value = LLMCallResult(
                text="fallback plan", model_used="ollama:qwen3.5:4b", provider="ollama", requested_model="qwen3.5:4b"
            )
            res = gem.generate("Plan module")
            self.assertTrue(res.used_fallback)
            self.assertTrue(res.reduced_capabilities)
        self._assert_healthy()

    def test_05_ollama_unavailable_reports_cleanly(self):
        """Backend 5: Ollama URLError returns structured error and backend stays alive."""
        with patch("app.internal_chat", side_effect=URLError("Connection refused 11434")):
            code, body = self._post("/api/chat", {"message": "Hello Mark", "stream": False})
            self.assertEqual(code, 502)
            self.assertIn("Ollama", body)
        self._assert_healthy()

    def test_06_kokoro_failure_isolated_on_tts_and_voice(self):
        """Backend 6: Kokoro synthesis failure returns error without affecting HTTP server."""
        with patch.object(app.voice_service.tts_engine, "synthesize_wav_bytes", side_effect=RuntimeError("ONNX fault")):
            code, _ = self._post("/api/tts", {"text": "Hello test"})
            self.assertEqual(code, 500)
        self._assert_healthy()

    def test_07_whisper_failure_isolated_and_recorded(self):
        """Backend 7: Whisper failure during worker cycle or /api/transcribe does not exit backend."""
        with patch("app.internal_transcribe", side_effect=RuntimeError("CUDA alloc failed")):
            # Direct call to get_whisper_model / transcribe fails cleanly in endpoint
            code, _ = self._post("/api/transcribe", {})
            self.assertIn(code, (400, 415, 500))
        self._assert_healthy()

    def test_08_worker_crash_and_subprocess_timeout_isolated(self):
        """Backend 8 & 9: Subprocess failure/timeout kills only worker and leaves server operational."""
        with tempfile.TemporaryDirectory() as tmp:
            tools = WorkspaceTools(Path(tmp))
            # 8: Non-zero exit worker crash
            res_crash = tools.run_command([sys.executable, "-c", "import sys; sys.exit(3)"])
            self.assertNotEqual(res_crash["exit_code"], 0)
            # 9: Timeout
            res_to = tools.run_command([sys.executable, "-c", "import time; time.sleep(5)"], timeout=0.3)
            self.assertTrue(res_to["timed_out"])
            self.assertEqual(res_to["exit_code"], -1)
        self._assert_healthy()

    def test_09_context_window_exhaustion_compacts_checkpoint_and_recovers(self):
        """Backend 10: Context limit triggers checkpointing, history compaction, and clean recovery."""
        orig_cm = app.conversation_manager
        cm = ConversationHistoryManager()
        for i in range(10):
            cm.append_turn("user", f"Long prompt turn {i} " * 40)
            cm.append_turn("assistant", f"Long reply turn {i} " * 40)

        call_count = 0

        class FakeHTTPError(HTTPError):
            def __init__(self):
                super().__init__(app.OLLAMA_URL, 400, "context length exceeded", {}, None)
            def read(self):
                return b"maximum context length exceeded"

        def fake_urlopen(req, timeout=120):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise FakeHTTPError()
            class FakeResp:
                def __enter__(self): return self
                def __exit__(self, *a): pass
                def read(self):
                    return json.dumps({
                        "message": {"content": "Recovered after compacting context."},
                        "done_reason": "stop",
                        "prompt_eval_count": 120,
                        "eval_count": 12,
                    }).encode("utf-8")
            return FakeResp()

        with patch("app.conversation_manager", cm), patch("app.urlopen", side_effect=fake_urlopen):
            ans = app.internal_chat("Summarize progress", commit=False)
            self.assertEqual(ans, "Recovered after compacting context.")
            self.assertLessEqual(len(cm.get_raw_history()), 4)
        self._assert_healthy()

    def test_10_concurrent_tasks_and_health_checks_stay_responsive(self):
        """Backend 11: Multiple concurrent requests keep /api/health responsive with zero crashes."""
        def work(idx):
            tid = f"conc_{idx}"
            runtime_task_tracker.start_task("concurrent_unit", task_id=tid)
            time.sleep(0.05)
            runtime_task_tracker.complete_task(tid)
            return self._get("/api/health")[0]

        with ThreadPoolExecutor(max_workers=6) as pool:
            statuses = list(pool.map(work, range(12)))
        self.assertTrue(all(s == 200 for s in statuses))

    def test_11_frontend_disconnect_mid_stream_leaves_backend_healthy(self):
        """Backend 12: Client abruptly closing SSE socket never affects backend server."""
        import socket
        s = socket.create_connection(("127.0.0.1", self.port), timeout=3.0)
        s.sendall(
            b"GET /api/voice/events HTTP/1.1\r\n"
            + f"Host: 127.0.0.1:{self.port}\r\n\r\n".encode("utf-8")
        )
        time.sleep(0.05)
        s.close()  # Abrupt mid-stream disconnect
        time.sleep(0.05)
        self._assert_healthy()

    def test_12_cancellation_during_execution(self):
        """Backend 13: Explicit cancel sets generation cancel flag while preserving backend availability."""
        code, raw = self._post("/api/cancel", {})
        self.assertEqual(code, 200)
        self._assert_healthy()

    def test_13_resource_exhaustion_guard_blocks_oversized_load_cleanly(self):
        """Backend 14: ResourceMonitor blocks new heavy tasks gracefully when memory is below threshold."""
        rm = ResourceMonitor(max_concurrent_heavy=2, min_free_ram_mb=9999999.0)
        ok, reason = rm.check_capacity()
        self.assertFalse(ok)
        self.assertIn("RAM", reason)
        self._assert_healthy()

    def test_14_repeated_failures_and_shutdown_policy_enforcement(self):
        """Backend 15 & Part 5E: Repeated failures never crash; non-explicit restarts blocked; shutdown requires explicit confirm."""
        for i in range(4):
            with patch("app.internal_chat", side_effect=RuntimeError(f"Transient failure #{i}")):
                code, _ = self._post("/api/chat", {"message": "Trigger repeated failure", "stream": True})
                self.assertEqual(code, 200)

        code_tasks, snap_raw = self._get("/api/tasks/status")
        self.assertEqual(code_tasks, 200)
        self.assertGreaterEqual(snap_raw["counts"][TaskLifecycleState.FAILED.value], 1)

        # Shutdown without confirm_shutdown=true must be rejected
        code_sd, _ = self._post("/api/system/shutdown", {})
        self.assertEqual(code_sd, 400)

        # Supervisor refuses automated restart when backend is healthy unless explicit_user_action=True
        mgr = ProcessManager()
        with patch.object(mgr, "is_running", return_value=True), \
             patch.object(mgr, "check_health", return_value=(True, {"status": "ok"})):
            res = mgr.restart(explicit_user_action=False, reason="test_auto_block")
            self.assertEqual(res["status"], "already_running")

        # Frontend must not auto-invoke attemptBackendRecovery(false)
        js_code = (PROJECT_ROOT / "frontend" / "app.js").read_text(encoding="utf-8")
        self.assertNotIn("attemptBackendRecovery(false)", js_code)
        self._assert_healthy()


if __name__ == "__main__":
    unittest.main()
