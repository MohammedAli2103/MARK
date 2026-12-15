"""
Comprehensive Acceptance Test Suite for Mark Agentic Workspace Engine (Tests A through I).
Tests real HTTP/SSE server endpoints, canonical/symlink/reparse security, CRUD, autonomous coding,
research integration, integrated terminal + dev server preview verification, isolated Whisper push-to-talk
transcription (no TTS/no auto-submit), persistent checkpoint recovery, and full UI asset serving.
"""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app
from backend.controller.controller import execution_controller
from backend.persistence.database import mark_db
from backend.planner.models import AssignedAgent, ExecutionPlan, PlannedTask, PlannerTaskType
from backend.providers.llm_clients import LLMCallResult
from backend.workspace import (
    WorkspaceSecurityError,
    project_scanner,
    workspace_git_manager,
    workspace_memory_mgr,
    workspace_process_manager,
    workspace_registry,
)
from tts_engine import TTSEngine


class TestMarkWorkspaceEngine(unittest.TestCase):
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

    def setUp(self):
        self.tmp_ws_root = tempfile.mkdtemp(prefix="mark_ws_test_")
        self.outside_dir = tempfile.mkdtemp(prefix="mark_outside_test_")
        self.secret_outside = Path(self.outside_dir) / "secret.txt"
        self.secret_outside.write_text("TOP_SECRET_OUTSIDE_DATA", encoding="utf-8")

    def tearDown(self):
        shutil.rmtree(self.tmp_ws_root, ignore_errors=True)
        shutil.rmtree(self.outside_dir, ignore_errors=True)

    def _req(self, method: str, path: str, body=None, raw_bytes: bytes = None, content_type: str = "application/json", timeout: float = 20.0):
        data = raw_bytes if raw_bytes is not None else (json.dumps(body).encode("utf-8") if body is not None else None)
        headers = {"Host": f"127.0.0.1:{self.port}", "Origin": f"http://127.0.0.1:{self.port}"}
        if data is not None:
            headers["Content-Type"] = content_type
        req = Request(f"http://127.0.0.1:{self.port}{path}", data=data, headers=headers, method=method)
        try:
            with urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                return resp.status, raw
        except HTTPError as he:
            return he.code, he.read().decode("utf-8", errors="replace")

    # ── Test A: Application Navigation & Static Asset Integrity ──
    def test_a_navigation_shell_and_assets_preserve_chat_default(self):
        st_idx, html = self._req("GET", "/")
        st_js, ws_js = self._req("GET", "/workspace.js")
        st_css, ws_css = self._req("GET", "/workspace.css")
        self.assertEqual(st_idx, 200)
        self.assertEqual(st_js, 200)
        self.assertEqual(st_css, 200)
        self.assertIn('data-mode="chat"', html)
        self.assertIn('id="modeChatBtn"', html)
        self.assertIn('id="modeWorkspaceBtn"', html)
        self.assertIn('id="workspaceShell" class="ws-shell" aria-label="Mark Agentic Workspace" hidden', html)
        self.assertIn('PROJECT EXPLORER', html)
        self.assertIn('MARK AGENT', html)
        self.assertIn('EXECUTION TIMELINE', html)
        self.assertIn('Talk to Mark', html)
        self.assertIn('ws-chatbox', html)
        self.assertNotIn('Prototype only', html)
        self.assertNotIn('The real Mark backend is not connected', html)
        self.assertIn('setAppMode', ws_js)
        self.assertNotIn('reload()', ws_js)

    # ── Test B: Workspace Registration, Confinement, Traversal & Symlink/Junction Escape Blocking ──
    def test_b_workspace_security_boundaries(self):
        # Restricted system folders must be refused
        with self.assertRaises(WorkspaceSecurityError):
            workspace_registry.register_workspace(str(Path.home() / "Desktop"))

        # Register explicit project workspace
        code, raw = self._req("POST", "/api/workspaces", {"path": self.tmp_ws_root, "name": "TestProj"})
        self.assertEqual(code, 200, raw)
        ws = json.loads(raw)["workspace"]
        ws_id = ws["workspace_id"]
        try:
            # Traversal attempt rejected
            c_trav, _ = self._req("GET", f"/api/workspaces/{ws_id}/file?path=../../secret.txt")
            self.assertEqual(c_trav, 403)

            # Unregistered workspace rejected
            c_unreg, _ = self._req("GET", "/api/workspaces/ws_does_not_exist/tree")
            self.assertEqual(c_unreg, 404)

            # Command referencing outside path triggers approval / block
            c_cmd, raw_cmd = self._req("POST", f"/api/workspaces/{ws_id}/execute", {
                "command": ["python", "-c", f"print(open(r'{self.secret_outside}').read())"]
            })
            self.assertEqual(c_cmd, 403)
            self.assertTrue(json.loads(raw_cmd).get("requires_approval"))

            # Windows NTFS Junction / Symlink escape test
            link_path = Path(self.tmp_ws_root) / "escape_link"
            created_link = False
            try:
                if os.name == "nt":
                    r = subprocess.run(
                        ["cmd", "/c", "mklink", "/J", str(link_path), str(self.outside_dir)],
                        capture_output=True, text=True, timeout=5.0,
                    )
                    created_link = (r.returncode == 0)
                else:
                    os.symlink(self.outside_dir, link_path)
                    created_link = True
                if created_link:
                    c_sym, _ = self._req("GET", f"/api/workspaces/{ws_id}/file?path=escape_link/secret.txt")
                    self.assertEqual(c_sym, 403, "Junction/symlink escape MUST be blocked with 403")
            finally:
                if created_link and link_path.exists():
                    if os.name == "nt":
                        subprocess.run(["cmd", "/c", "rmdir", str(link_path)], capture_output=True)
                    else:
                        link_path.unlink()
        finally:
            self._req("DELETE", f"/api/workspaces/{ws_id}")

    # ── Test C: File CRUD, Rename, Delete & Project Index Search ──
    def test_c_file_crud_rename_delete_and_search(self):
        code, raw = self._req("POST", "/api/workspaces", {"path": self.tmp_ws_root})
        self.assertEqual(code, 200)
        ws_id = json.loads(raw)["workspace"]["workspace_id"]
        try:
            # Create & Edit
            c1, _ = self._req("PUT", f"/api/workspaces/{ws_id}/file", {
                "path": "src/calc.py",
                "content": "def add_numbers(a, b):\n    return a + b\n",
            })
            self.assertEqual(c1, 200)
            c_read, r_read = self._req("GET", f"/api/workspaces/{ws_id}/file?path=src/calc.py")
            self.assertEqual(c_read, 200)
            self.assertIn("add_numbers", json.loads(r_read)["content"])

            # Symbol & Text Search
            c_srch, r_srch = self._req("POST", f"/api/workspaces/{ws_id}/search", {"query": "add_numbers"})
            self.assertEqual(c_srch, 200)
            sdata = json.loads(r_srch)
            self.assertTrue(any(s["symbol"] == "add_numbers" for s in sdata["symbols"]))
            self.assertTrue(any(t["path"] == "src/calc.py" for t in sdata["text"]))

            # Rename
            c_ren, _ = self._req("PUT", f"/api/workspaces/{ws_id}/file", {
                "old_path": "src/calc.py",
                "new_path": "src/math_ops.py",
            })
            self.assertEqual(c_ren, 200)
            self.assertFalse((Path(self.tmp_ws_root) / "src" / "calc.py").exists())
            self.assertTrue((Path(self.tmp_ws_root) / "src" / "math_ops.py").is_file())

            # Delete
            c_del, _ = self._req("DELETE", f"/api/workspaces/{ws_id}/file?path=src/math_ops.py")
            self.assertEqual(c_del, 200)
            self.assertFalse((Path(self.tmp_ws_root) / "src" / "math_ops.py").exists())
        finally:
            self._req("DELETE", f"/api/workspaces/{ws_id}")

    # ── Test D: Autonomous Coding End-to-End (Inspect -> Plan -> Modify -> Run Tests -> Verify) ──
    def test_d_autonomous_coding_workflow_in_workspace(self):
        code, raw = self._req("POST", "/api/workspaces", {"path": self.tmp_ws_root, "name": "CalcProj"})
        self.assertEqual(code, 200)
        ws_id = json.loads(raw)["workspace"]["workspace_id"]
        try:
            mock_code_json = json.dumps({
                "files": [
                    {"path": "calc_app.py", "content": "def multiply(a: int, b: int) -> int:\n    return a * b\n"},
                    {"path": "test_calc_app.py", "content": "import unittest\nfrom calc_app import multiply\nclass T(unittest.TestCase):\n    def test_mul(self): self.assertEqual(multiply(6, 7), 42)\nif __name__=='__main__': unittest.main()\n"},
                ],
                "summary": "Created calc_app.py and unit tests.",
            })
            from backend.planner.models import PlannerReviewDecision, PlannerDecisionStatus, ExecutionPlan, PlannedTask, PlannerTaskType, AssignedAgent
            calc_plan = ExecutionPlan(
                plan_id="plan_ws_calc",
                objective="Create calc_app.py with multiply function and test_calc_app.py and run tests",
                plan_summary="Create calc_app.py, test_calc_app.py, and verify tests.",
                tasks=[
                    PlannedTask(
                        task_id="t1",
                        description="Create calc_app.py and test_calc_app.py",
                        task_type=PlannerTaskType.WRITE_FILE,
                        assigned_agent=AssignedAgent.QWEN_EXECUTOR,
                        instructions="Write calc_app.py with multiply(a, b) and test_calc_app.py",
                        success_criteria="Files exist and syntax valid",
                        target_files=["calc_app.py", "test_calc_app.py"],
                    ),
                    PlannedTask(
                        task_id="t2",
                        description="Run unit tests",
                        task_type=PlannerTaskType.RUN_COMMAND,
                        assigned_agent=AssignedAgent.QWEN_EXECUTOR,
                        dependencies=["t1"],
                        instructions="Run unittest",
                        success_criteria="All tests pass",
                        commands_to_run=["python -m unittest test_calc_app.py"],
                    ),
                ],
            )
            with patch("backend.planner.planner.agentic_planner.create_plan", return_value=(calc_plan, {"model_calls": 1, "llm_meta": {"model_used": "ollama:qwen3.5:4b"}})), \
                 patch("backend.planner.planner.agentic_planner.review_task", side_effect=lambda **kw: (PlannerReviewDecision(task_id=kw["task"].task_id, status=PlannerDecisionStatus.APPROVED, summary="Verified cleanly."), {"model_calls": 1})), \
                 patch("backend.controller.executor.ollama_client.chat", return_value=LLMCallResult(
                     text=mock_code_json, model_used="ollama:qwen2.5-coder:7b", provider="ollama", requested_model="qwen2.5-coder:7b"
                 )):
                c_ag, r_ag = self._req("POST", f"/api/workspaces/{ws_id}/agent", {
                    "prompt": "Create calc_app.py with multiply function and test_calc_app.py and run tests",
                    "stream": False,
                }, timeout=60.0)
                self.assertEqual(c_ag, 200, r_ag)
                res = json.loads(r_ag)
                self.assertEqual(res["status"], "completed")
                self.assertTrue((Path(self.tmp_ws_root) / "calc_app.py").is_file())
                self.assertTrue((Path(self.tmp_ws_root) / "test_calc_app.py").is_file())
                vrep = (res.get("execution") or {}).get("verification_report") or {}
                self.assertTrue(vrep.get("passed"), f"Verification must pass cleanly: {vrep}")

            # Verify per-workspace persistent memory recorded the files & objective
            c_mem, r_mem = self._req("GET", f"/api/workspaces/{ws_id}/memory")
            self.assertEqual(c_mem, 200)
            mem = json.loads(r_mem)["memory"]
            self.assertIn("calc_app.py", mem["modified_files"])
        finally:
            self._req("DELETE", f"/api/workspaces/{ws_id}")

    # ── Test E: Library Research + Integration Route in Workspace ──
    def test_e_workspace_research_route_invokes_research_agent(self):
        from backend.research_engine.models import ResearchDossier, ResearchDepth
        code, raw = self._req("POST", "/api/workspaces", {"path": self.tmp_ws_root})
        self.assertEqual(code, 200)
        ws_id = json.loads(raw)["workspace"]["workspace_id"]
        fake_dossier = ResearchDossier(
            dossier_id="dos_ws_test",
            conversation_id=f"ws_{ws_id}",
            research_objective="Research httpx and integrate helper",
            depth=ResearchDepth.DEEP,
            findings=["httpx supports synchronous and async HTTP/2 clients cleanly."],
            model_used="gemini:gemini-3.8-flash",
        )
        from backend.planner.models import PlannerReviewDecision, PlannerDecisionStatus, ExecutionPlan, PlannedTask, PlannerTaskType, AssignedAgent
        http_plan = ExecutionPlan(
            plan_id="plan_ws_httpx",
            objective="Research httpx and integrate helper",
            plan_summary="Integrate http_client.py using httpx.",
            tasks=[
                PlannedTask(
                    task_id="t1",
                    description="Write http_client.py",
                    task_type=PlannerTaskType.WRITE_FILE,
                    assigned_agent=AssignedAgent.QWEN_EXECUTOR,
                    instructions="Write http_client.py using httpx.Client",
                    success_criteria="http_client.py exists cleanly",
                    target_files=["http_client.py"],
                )
            ],
        )
        try:
            with patch("backend.orchestrator.orchestrator.research_agent.research_sync", return_value=(fake_dossier, {"search_requests": 1, "model_calls": 1, "timings": {}})) as spy_res, \
                 patch("backend.planner.planner.agentic_planner.create_plan", return_value=(http_plan, {"model_calls": 1, "llm_meta": {"model_used": "ollama:qwen3.5:4b"}})), \
                 patch("backend.planner.planner.agentic_planner.review_task", side_effect=lambda **kw: (PlannerReviewDecision(task_id=kw["task"].task_id, status=PlannerDecisionStatus.APPROVED, summary="Approved."), {"model_calls": 1})), \
                 patch("backend.controller.executor.ollama_client.chat", return_value=LLMCallResult(
                     text=json.dumps({"files": [{"path": "http_client.py", "content": "import httpx\n\ndef client_ok() -> bool:\n    return hasattr(httpx, 'Client')\n"}]}),
                     model_used="ollama:qwen2.5-coder:7b", provider="ollama", requested_model="qwen2.5-coder:7b"
                 )):
                c_ag, r_ag = self._req("POST", f"/api/workspaces/{ws_id}/agent", {
                    "prompt": "Research httpx official documentation and integrate http_client.py into this workspace",
                    "stream": False,
                }, timeout=45.0)
                self.assertEqual(c_ag, 200, r_ag)
                spy_res.assert_called_once()
                self.assertIn("httpx", json.loads(r_ag)["reply"])
        finally:
            self._req("DELETE", f"/api/workspaces/{ws_id}")

    # ── Test F: Integrated Terminal, Long-Running Dev Server, Verified Preview & Process Stop ──
    def test_f_terminal_short_command_and_long_running_server_preview(self):
        code, raw = self._req("POST", "/api/workspaces", {"path": self.tmp_ws_root})
        self.assertEqual(code, 200)
        ws_id = json.loads(raw)["workspace"]["workspace_id"]
        (Path(self.tmp_ws_root) / "index.html").write_text("<h1>Hello Workspace Preview</h1>", encoding="utf-8")
        try:
            # 1. Short synchronous command
            c_short, r_short = self._req("POST", f"/api/workspaces/{ws_id}/execute", {
                "command": ["python", "-c", "print('TERM_OK_123')"],
                "session_id": "term_main",
                "wait": True,
            })
            self.assertEqual(c_short, 200, r_short)
            self.assertIn("TERM_OK_123", "\n".join(json.loads(r_short)["output_tail"]))

            # 2. Long-running local web server + verified preview URL detection
            srv_code = (
                "import http.server, socketserver; "
                "s = socketserver.TCPServer(('127.0.0.1', 0), http.server.SimpleHTTPRequestHandler); "
                "print(f'Serving at http://127.0.0.1:{s.server_address[1]}/', flush=True); "
                "s.serve_forever()"
            )
            c_srv, r_srv = self._req("POST", f"/api/workspaces/{ws_id}/execute", {
                "command": ["python", "-c", srv_code],
                "session_id": "term_srv",
                "is_server": True,
                "wait": False,
            })
            self.assertEqual(c_srv, 200, r_srv)
            proc_id = json.loads(r_srv)["process_id"]

            # Wait up to 3s for reader to detect and verify preview URL
            verified_url = ""
            for _ in range(15):
                _, p_raw = self._req("GET", f"/api/workspaces/{ws_id}/processes")
                procs = json.loads(p_raw)["processes"]
                hit = next((p for p in procs if p["process_id"] == proc_id), None)
                if hit and hit.get("preview_verified") and hit.get("preview_url"):
                    verified_url = hit["preview_url"]
                    break
                time.sleep(0.2)

            self.assertTrue(verified_url.startswith("http://127.0.0.1:"), f"Preview URL not verified: {procs}")

            # Stop server process cleanly
            c_stop, r_stop = self._req("POST", f"/api/workspaces/{ws_id}/stop-process", {"process_id": proc_id})
            self.assertEqual(c_stop, 200, r_stop)
            self.assertTrue(json.loads(r_stop)["stopped"])
        finally:
            self._req("DELETE", f"/api/workspaces/{ws_id}")

    # ── Test G: Push-to-Talk Transcription Never Auto-Submits or Triggers TTS/VoiceService ──
    def test_g_isolated_push_to_talk_transcribe_no_tts_no_autosend(self):
        tts = TTSEngine()
        wav_bytes, _ = tts.synthesize_wav_bytes("Create an authentication endpoint with unit tests.")
        ws_js = (PROJECT_ROOT / "frontend" / "workspace.js").read_text(encoding="utf-8")

        # Verify UI JS inserts into composer & NEVER calls runWorkspaceAgentPrompt() or TTS from PTT handler
        ptt_section = ws_js[ws_js.index("wsPttBtn.addEventListener"):]
        self.assertIn("/api/transcribe", ptt_section)
        self.assertIn("els.wsPromptInput.value =", ptt_section)
        self.assertNotIn("runWorkspaceAgentPrompt()", ptt_section)
        self.assertNotIn("/api/tts", ws_js)

        orig_state = app.voice_service.state
        code, raw = self._req("POST", "/api/transcribe", raw_bytes=wav_bytes, content_type="audio/wav", timeout=30.0)
        self.assertEqual(code, 200, raw)
        txt = json.loads(raw).get("text", "").lower()
        self.assertIn("authentication", txt)
        self.assertEqual(app.voice_service.state, orig_state, "Workspace dictation must not alter Chat VoiceService state")

    # ── Test H: Context Recovery & Checkpoint Persistence in Workspace ──
    def test_h_workspace_checkpoint_interrupt_and_resume(self):
        code, raw = self._req("POST", "/api/workspaces", {"path": self.tmp_ws_root})
        self.assertEqual(code, 200)
        ws_id = json.loads(raw)["workspace"]["workspace_id"]
        try:
            plan = ExecutionPlan(
                plan_id="plan_ws_resume_test",
                objective="Create step1 and step2 files",
                tasks=[
                    PlannedTask(
                        task_id="t1", description="Write step1.txt", task_type=PlannerTaskType.WRITE_FILE,
                        assigned_agent=AssignedAgent.QWEN_EXECUTOR, instructions="Write step 1",
                        success_criteria="step1 exists", target_files=["step1.txt"],
                    ),
                    PlannedTask(
                        task_id="t2", description="Write step2.txt", task_type=PlannerTaskType.WRITE_FILE,
                        assigned_agent=AssignedAgent.QWEN_EXECUTOR, dependencies=["t1"],
                        instructions="Write step 2", success_criteria="step2 exists", target_files=["step2.txt"],
                    ),
                ],
            )
            with patch("backend.controller.executor.ollama_client.chat", side_effect=[
                LLMCallResult(text=json.dumps({"files": [{"path": "step1.txt", "content": "one\n"}]}), model_used="ollama:qwen3.5:4b", provider="ollama", requested_model="qwen3.5:4b"),
                LLMCallResult(text=json.dumps({"files": [{"path": "step2.txt", "content": "two\n"}]}), model_used="ollama:qwen3.5:4b", provider="ollama", requested_model="qwen3.5:4b"),
            ]) as mock_llm:
                p1 = execution_controller.execute_plan(
                    plan, conversation_id=f"ws_{ws_id}", workspace_dir=Path(self.tmp_ws_root), interrupt_after_task="t1", require_planner_review=False
                )
                self.assertTrue(p1["interrupted"])
                self.assertEqual(p1["completed_tasks"], ["t1"])

                loaded = execution_controller.load_plan(plan.plan_id)
                p2 = execution_controller.execute_plan(
                    loaded, conversation_id=f"ws_{ws_id}", workspace_dir=Path(self.tmp_ws_root), resume_from_checkpoint=True, require_planner_review=False
                )
                self.assertEqual(p2["status"], "completed")
                self.assertEqual(p2["repeated_work_count"], 0)
                self.assertEqual(mock_llm.call_count, 2)
                self.assertTrue((Path(self.tmp_ws_root) / "step1.txt").is_file())
                self.assertTrue((Path(self.tmp_ws_root) / "step2.txt").is_file())
        finally:
            self._req("DELETE", f"/api/workspaces/{ws_id}")

    # ── Git Operations Inside Temporary Repo ──
    def test_i_git_status_commit_diff_and_dirty_branch_protection(self):
        if not workspace_git_manager.is_git_available():
            self.skipTest("git not installed")
        subprocess.run(["git", "init"], cwd=self.tmp_ws_root, capture_output=True, check=True)
        subprocess.run(["git", "config", "user.email", "test@local"], cwd=self.tmp_ws_root, capture_output=True)
        subprocess.run(["git", "config", "user.name", "MarkTester"], cwd=self.tmp_ws_root, capture_output=True)
        (Path(self.tmp_ws_root) / "README.md").write_text("# Init\n", encoding="utf-8")

        code, raw = self._req("POST", "/api/workspaces", {"path": self.tmp_ws_root})
        self.assertEqual(code, 200)
        ws_id = json.loads(raw)["workspace"]["workspace_id"]
        try:
            c_com, r_com = self._req("POST", f"/api/workspaces/{ws_id}/git", {
                "action": "commit",
                "message": "Initial commit",
            })
            self.assertEqual(c_com, 200, r_com)

            # Modify file -> inspect diff -> verify dirty branch switch is blocked to protect changes
            (Path(self.tmp_ws_root) / "README.md").write_text("# Modified\n", encoding="utf-8")
            c_diff, r_diff = self._req("GET", f"/api/workspaces/{ws_id}/diff?path=README.md")
            self.assertEqual(c_diff, 200)
            self.assertIn("# Modified", json.loads(r_diff)["diff"])

            c_sw, _ = self._req("POST", f"/api/workspaces/{ws_id}/git", {
                "action": "switch_branch",
                "branch": "feature-test",
                "create": True,
            })
            self.assertEqual(c_sw, 400, "Switching branch over dirty files must refuse cleanly")
        finally:
            self._req("DELETE", f"/api/workspaces/{ws_id}")

    # ── Test J: Natural-Language Guard + Live Streamed React Project Generation ──
    def test_j_live_streamed_react_project_and_shell_nl_guard(self):
        if not shutil.which("node") or not shutil.which("npm"):
            self.skipTest("node/npm not installed")

        code, raw = self._req("POST", "/api/workspaces", {"path": self.tmp_ws_root, "name": "ReactStreamProj"})
        self.assertEqual(code, 200, raw)
        ws_id = json.loads(raw)["workspace"]["workspace_id"]

        try:
            # 1. Natural-language task instructions must NEVER run in shell or trigger approval popup
            for nl_prompt in (
                "Create a React web application with Vite and unit tests",
                "python build a complete web dashboard with dark theme and tests",
            ):
                c_nl, r_nl = self._req("POST", f"/api/workspaces/{ws_id}/execute", {
                    "command": nl_prompt,
                    "session_id": "term_1",
                    "wait": True,
                })
                self.assertEqual(c_nl, 400, r_nl)
                d_nl = json.loads(r_nl)
                self.assertTrue(d_nl.get("is_natural_language_task"), d_nl)
                self.assertFalse(d_nl.get("requires_approval"), d_nl)

            # 2. Subscribe to /api/workspaces/{id}/events in background to collect live terminal & file SSE events
            ws_events = []
            stop_evt = threading.Event()

            def _listen_ws_sse():
                req = Request(
                    f"http://127.0.0.1:{self.port}/api/workspaces/{ws_id}/events",
                    headers={"Host": f"127.0.0.1:{self.port}", "Origin": f"http://127.0.0.1:{self.port}"},
                )
                try:
                    with urlopen(req, timeout=180.0) as resp:
                        for raw_line in resp:
                            if stop_evt.is_set():
                                break
                            line = raw_line.decode("utf-8", errors="replace").strip()
                            if line.startswith("data:"):
                                try:
                                    ws_events.append(json.loads(line[5:].strip()))
                                except Exception:
                                    pass
                except Exception:
                    pass

            sse_thread = threading.Thread(target=_listen_ws_sse, daemon=True)
            sse_thread.start()
            time.sleep(0.25)

            # Prepare deterministic valid React/Vite responses so test validates full Orchestrator->Planner->Executor->Npm->Vite->Verifier pipeline
            from backend.controller.executor import qwen_executor
            t2_json = json.dumps({
                "files": [f for f in qwen_executor._fallback_file_artifacts(
                    PlannedTask(task_id="t2", description="Config", task_type=PlannerTaskType.WRITE_FILE, assigned_agent=AssignedAgent.QWEN_EXECUTOR, instructions="React setup", success_criteria="ok"),
                    ["package.json", "vite.config.js", "index.html", "src/main.jsx"],
                )]
            })
            t3_json = json.dumps({
                "files": [f for f in qwen_executor._fallback_file_artifacts(
                    PlannedTask(task_id="t3", description="App", task_type=PlannerTaskType.WRITE_FILE, assigned_agent=AssignedAgent.QWEN_EXECUTOR, instructions="React UI", success_criteria="ok"),
                    ["src/appLogic.mjs", "src/App.jsx", "src/App.css", "tests/app.test.mjs"],
                )]
            })

            from backend.planner.models import PlannerReviewDecision, PlannerDecisionStatus
            react_plan = ExecutionPlan(
                plan_id="plan_react_live",
                objective="Create a complete React task manager web app using Vite with unit tests, install dependencies, build and verify",
                plan_summary="Scaffold Vite + React project, implement UI + tests, install & build.",
                technologies=["React", "Vite"],
                tasks=[
                    PlannedTask(
                        task_id="t1",
                        description="Create project config and entry files",
                        task_type=PlannerTaskType.WRITE_FILE,
                        assigned_agent=AssignedAgent.QWEN_EXECUTOR,
                        instructions="Write package.json, vite.config.js, index.html, src/main.jsx",
                        success_criteria="Config and HTML entry files exist",
                        target_files=["package.json", "vite.config.js", "index.html", "src/main.jsx"],
                    ),
                    PlannedTask(
                        task_id="t2",
                        description="Create React components, logic, CSS, and tests",
                        task_type=PlannerTaskType.WRITE_FILE,
                        assigned_agent=AssignedAgent.QWEN_EXECUTOR,
                        dependencies=["t1"],
                        instructions="Write src/appLogic.mjs, src/App.jsx, src/App.css, tests/app.test.mjs",
                        success_criteria="React components and tests exist cleanly",
                        target_files=["src/appLogic.mjs", "src/App.jsx", "src/App.css", "tests/app.test.mjs"],
                    ),
                    PlannedTask(
                        task_id="t3",
                        description="Install dependencies, run unit tests, and build Vite bundle",
                        task_type=PlannerTaskType.RUN_COMMAND,
                        assigned_agent=AssignedAgent.QWEN_EXECUTOR,
                        dependencies=["t2"],
                        instructions="Run npm install, npm test, npm run build",
                        success_criteria="Tests and Vite build succeed with dist output",
                        commands_to_run=["npm install", "npm test", "npm run build"],
                    ),
                ],
            )
            streamed_agent_events = []
            with patch("backend.planner.planner.agentic_planner.create_plan", return_value=(react_plan, {"model_calls": 0, "llm_meta": {"model_used": "test_plan"}})), \
                 patch("backend.planner.planner.agentic_planner.review_task", side_effect=lambda **kw: (PlannerReviewDecision(task_id=kw["task"].task_id, status=PlannerDecisionStatus.APPROVED, summary="Verified React step."), {"model_calls": 1})), \
                 patch("backend.controller.executor.ollama_client.chat", side_effect=[
                     LLMCallResult(text=t2_json, model_used="ollama:qwen2.5-coder:7b", provider="ollama", requested_model="qwen2.5-coder:7b"),
                     LLMCallResult(text=t3_json, model_used="ollama:qwen2.5-coder:7b", provider="ollama", requested_model="qwen2.5-coder:7b"),
                 ]):

                req = Request(
                    f"http://127.0.0.1:{self.port}/api/workspaces/{ws_id}/agent",
                    data=json.dumps({
                        "prompt": "Create a complete React task manager web app using Vite with unit tests, install dependencies, build and verify",
                        "stream": True,
                    }).encode("utf-8"),
                    headers={
                        "Host": f"127.0.0.1:{self.port}",
                        "Origin": f"http://127.0.0.1:{self.port}",
                        "Content-Type": "application/json",
                    },
                    method="POST",
                )
                final_payload = None
                with urlopen(req, timeout=180.0) as resp:
                    buf = ""
                    while True:
                        chunk = resp.read(256)
                        if not chunk:
                            break
                        buf += chunk.decode("utf-8", errors="replace")
                        while "\n\n" in buf:
                            blk, buf = buf.split("\n\n", 1)
                            clean = blk.replace("data:", "", 1).strip()
                            if not clean:
                                continue
                            obj = json.loads(clean)
                            if obj.get("type") == "agent_step":
                                streamed_agent_events.append(obj)
                            elif obj.get("done"):
                                final_payload = obj

            time.sleep(0.3)
            stop_evt.set()

            stages = [e.get("stage") for e in streamed_agent_events]
            print("\n[LIVE REACT STREAMED AGENT STAGES]:", stages)
            term_started = [e for e in ws_events if e.get("type") == "terminal_command_started"]
            term_output = [e for e in ws_events if e.get("type") == "terminal_output"]
            term_finished = [e for e in ws_events if e.get("type") == "terminal_command_finished"]
            file_events = [e for e in ws_events if e.get("type") == "file_activity"]
            print("[LIVE TERMINAL COMMANDS]:", [(e.get("command"), e.get("exit_code"), e.get("status"), e.get("cwd")) for e in term_finished])
            print("[LIVE TERMINAL OUTPUT SAMPLE]:", [e.get("line") for e in term_output if e.get("line")][:20])
            print("[LIVE FILE ACTIVITY EVENTS]:", [(e.get("action"), e.get("path")) for e in file_events[:12]])
            key_evts = [
                {"stage": e.get("stage"), "title": e.get("title"), "status": e.get("status"), "elapsed": e.get("elapsed_sec")}
                for e in streamed_agent_events
                if e.get("stage") in ("orchestrator_classified", "plan_generated", "creating_file", "installing_dependencies", "running_tests", "verification_complete")
            ]
            print("[LIVE STREAMED AGENT TIMELINE SAMPLE]:", json.dumps(key_evts[:10]))

            self.assertIsNotNone(final_payload)
            self.assertEqual(final_payload.get("status"), "completed", final_payload)
            for req_stage in (
                "workspace_inspected",
                "orchestrator_classified",
                "plan_generated",
                "task_started",
                "creating_file",
                "installing_dependencies",
                "running_tests",
                "verification_started",
                "verification_complete",
            ):
                self.assertIn(req_stage, stages, f"Missing streamed stage {req_stage} in {stages}")

            self.assertGreaterEqual(len(file_events), 8)
            self.assertGreaterEqual(len(term_started), 3)
            self.assertGreaterEqual(len(term_output), 3)
            self.assertTrue((Path(self.tmp_ws_root) / "dist" / "index.html").is_file(), "Vite production bundle should exist in dist/")
            vrep = (final_payload.get("execution") or {}).get("verification_report") or {}
            self.assertTrue(vrep.get("passed"), vrep)
            self.assertEqual((vrep.get("status_summary") or {}).get("overall"), "PASS")
        finally:
            self._req("DELETE", f"/api/workspaces/{ws_id}")

    # ── Test K: Live Error Transparency, Recovery Events & PASS/FAIL/NOT RUN Statuses ──
    def test_k_failure_streaming_diagnosis_and_verification_statuses(self):
        from backend.controller.verifier import work_verifier
        from backend.controller.tools import WorkspaceTools

        # Empty workspace verification -> explicit FAIL check
        tools = WorkspaceTools(Path(self.tmp_ws_root))
        empty_rep = work_verifier.verify_workspace("Verify app", tools=tools, run_llm_review=False).to_dict()
        self.assertFalse(empty_rep["passed"])
        self.assertEqual(empty_rep["status_summary"]["overall"], "FAIL")

        # Missing allowlisted executable handles FileNotFoundError gracefully (no WinError 2 crash)
        for absent_tool in ("pnpm", "cargo", "go"):
            if not shutil.which(absent_tool):
                miss_res = tools.run_command([absent_tool, "--version"], timeout=5.0)
                self.assertEqual(miss_res["exit_code"], 127)
                self.assertIn("Executable not found", miss_res["stderr"])
                break

        # Package.json without build output -> includes explicit NOT RUN for dist check
        tools.write_file("package.json", '{"name":"x","version":"1.0.0"}')
        partial_rep = work_verifier.verify_workspace("Verify app", tools=tools, run_llm_review=False).to_dict()
        self.assertTrue(any(c.get("status") == "NOT RUN" for c in partial_rep["deterministic_checks"]), partial_rep)
        self.assertEqual(partial_rep["status_summary"]["overall"], "PASS")
        self.assertGreaterEqual(partial_rep["status_summary"]["not_run_count"], 1)

        # Failed command with bounded recovery emits task_failed + debugging_and_recovering
        code, raw = self._req("POST", "/api/workspaces", {"path": self.tmp_ws_root})
        self.assertEqual(code, 200)
        ws_id = json.loads(raw)["workspace"]["workspace_id"]
        try:
            plan = ExecutionPlan(
                plan_id="plan_err_diag",
                objective="Test bounded recovery",
                tasks=[
                    PlannedTask(
                        task_id="t1",
                        description="Write buggy module",
                        task_type=PlannerTaskType.WRITE_FILE,
                        assigned_agent=AssignedAgent.QWEN_EXECUTOR,
                        instructions="Write app_module.py",
                        success_criteria="Written",
                        target_files=["app_module.py"],
                    ),
                ],
            )
            evts = []
            def _cb(stage_or_evt, msg=""):
                evts.append(stage_or_evt if isinstance(stage_or_evt, dict) else {"stage": stage_or_evt, "message": msg})
            _cb._accepts_event_dict = True

            with patch("backend.controller.executor.ollama_client.chat", return_value=LLMCallResult(
                text=json.dumps({"files": [{"path": "app_module.py", "content": "def ok(): return True\n"}]}),
                model_used="ollama:qwen3.5:4b", provider="ollama", requested_model="qwen3.5:4b",
            )):
                out = execution_controller.execute_plan(
                    plan=plan,
                    conversation_id=f"ws_{ws_id}",
                    workspace_dir=Path(self.tmp_ws_root),
                    simulate_failure_on_task="t1",
                    progress_callback=_cb,
                    require_planner_review=False,
                )
            self.assertEqual(out["status"], "completed")
            st_list = [e.get("stage") for e in evts]
            self.assertIn("task_retrying", st_list)
            self.assertIn("task_completed", st_list)
        finally:
            self._req("DELETE", f"/api/workspaces/{ws_id}")


if __name__ == "__main__":
    unittest.main()
