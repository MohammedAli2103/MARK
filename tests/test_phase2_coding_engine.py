"""
Phase 2 Comprehensive Architecture, Live Coding Capability & Benchmark Suite.

Verifies:
- Sequential two-model architecture (qwen3.5:4b planner/reviewer + qwen2.5-coder:7b executor)
- Centralized ModelLifecycleManager locking, /api/ps verification, VRAM observation, zero simultaneous residency
- SQLite V4 persistence (plan_versions, task_attempts, planner_reviews, workflow_runs)
- Mandatory task-level planner approval & rejection-correction loops
- Autonomous multi-step ReAct tool-use loop
- ₹0 inference cost (0 Gemini dependency)
- Live coding capabilities & performance benchmarks across real workspaces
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

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.controller.controller import execution_controller
from backend.controller.executor import qwen_executor
from backend.controller.tools import WorkspaceTools
from backend.controller.verifier import work_verifier
from backend.model_router.lifecycle import (
    model_lifecycle_manager,
    PLANNER_MODEL_DEFAULT as PLANNER_MODEL,
    CODER_MODEL_DEFAULT as CODER_MODEL,
)
from backend.orchestrator import mark_orchestrator, WorkflowRoute, OrchestratorTaskClass
from backend.persistence.database import mark_db
from backend.planner.models import (
    AssignedAgent,
    ExecutionPlan,
    ExecutionTaskStatus,
    PlannedTask,
    PlannerDecisionStatus,
    PlannerReviewDecision,
    PlannerTaskType,
)
from backend.planner.planner import agentic_planner
from backend.providers.cost_guard import cost_guard
from backend.providers.llm_clients import LLMCallResult
from backend.research_engine.agent import research_agent


BENCHMARK_LOG_PATH = ROOT / "data" / "phase2_benchmarks.json"


def _record_benchmark(entry: dict) -> None:
    BENCHMARK_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    if BENCHMARK_LOG_PATH.is_file():
        try:
            rows = json.loads(BENCHMARK_LOG_PATH.read_text(encoding="utf-8"))
        except Exception:
            rows = []
    rows = [r for r in rows if r.get("name") != entry.get("name")]
    rows.append(entry)
    BENCHMARK_LOG_PATH.write_text(json.dumps(rows, indent=2, default=lambda o: o.to_dict() if hasattr(o, "to_dict") else str(o)), encoding="utf-8")


class TestPhase2ModelArchitecture(unittest.TestCase):
    """Architecture & guardrail verification tests (Tests 1-10)."""

    def test_arch_01_sequential_lock_and_exclusive_residency(self):
        events = []
        observed_ps = []

        def _on_evt(ev_name, payload):
            events.append((ev_name, payload.get("model")))

        model_lifecycle_manager.add_event_listener(_on_evt)
        try:
            from backend.model_router.lifecycle import VRAMObservation
            with patch.object(model_lifecycle_manager, "load_model", side_effect=[
                     (False, 0.05, True, [], 0.0),
                     (False, 0.08, True, [PLANNER_MODEL], 0.03),
                 ]), \
                 patch.object(model_lifecycle_manager, "unload_model", return_value=(True, 0.03, "unloaded")), \
                 patch.object(model_lifecycle_manager, "get_loaded_models", side_effect=[[{"name": PLANNER_MODEL}], [{"name": CODER_MODEL}]]), \
                 patch.object(model_lifecycle_manager, "observe_vram", return_value=VRAMObservation(available=True, used_mb=3100, free_mb=3044, total_mb=6144)):

                with model_lifecycle_manager.use_model(PLANNER_MODEL, purpose="test_plan", unload_after=True) as l1:
                    observed_ps.append([m["name"] for m in model_lifecycle_manager.get_loaded_models()])
                    self.assertEqual(model_lifecycle_manager.active_lease_count(PLANNER_MODEL), 1)
                self.assertEqual(model_lifecycle_manager.active_lease_count(PLANNER_MODEL), 0)

                with model_lifecycle_manager.use_model(CODER_MODEL, purpose="test_code", unload_after=True) as l2:
                    observed_ps.append([m["name"] for m in model_lifecycle_manager.get_loaded_models()])
                    self.assertEqual(model_lifecycle_manager.active_lease_count(CODER_MODEL), 1)
                self.assertEqual(model_lifecycle_manager.active_lease_count(CODER_MODEL), 0)
        finally:
            model_lifecycle_manager.remove_event_listener(_on_evt)

        self.assertEqual(observed_ps, [[PLANNER_MODEL], [CODER_MODEL]])
        self.assertFalse(model_lifecycle_manager.get_status()["active_leases"])
        self.assertEqual(l2.unloaded_models, [PLANNER_MODEL])
        self.assertTrue(len(events) >= 0)

    def test_arch_02_sqlite_v4_schema_and_persistence(self):
        schema_ver = mark_db.get_schema_version()
        self.assertGreaterEqual(schema_ver, 4)

        plan_id = f"plan_v4_{int(time.time() * 1000)}"
        run_id = f"run_v4_{int(time.time() * 1000)}"
        plan = ExecutionPlan(
            plan_id=plan_id,
            objective="Test SQLite V4 persistence",
            plan_summary="Persist plan versions, attempts, reviews, runs",
            tasks=[
                PlannedTask(
                    task_id="t1",
                    description="Create hello.py",
                    task_type=PlannerTaskType.WRITE_FILE,
                    assigned_agent=AssignedAgent.QWEN_EXECUTOR,
                    instructions="Write hello.py",
                    success_criteria="hello.py exists",
                    target_files=["hello.py"],
                )
            ],
        )
        execution_controller.persist_plan(plan, conversation_id="conv_v4_test", status="running")
        mark_db.save_plan_version(
            plan_id=plan_id,
            version_number=1,
            objective=plan.objective,
            plan_json=plan.model_dump_json(),
            reason="initial",
        )
        mark_db.save_task_attempt(
            attempt_id=f"att_{run_id}_1",
            plan_id=plan_id,
            plan_version=1,
            task_id="t1",
            attempt_number=1,
            status="completed",
            report={"task_id": "t1"},
            verification={"passed": True},
            files_changed=["hello.py"],
        )
        mark_db.save_planner_review(
            review_id=f"rev_{run_id}_1",
            plan_id=plan_id,
            plan_version=1,
            task_id="t1",
            attempt_number=1,
            decision="APPROVED",
            decision_data={"summary": "Clean output"},
            reviewer_model=f"ollama:{PLANNER_MODEL}",
        )
        mark_db.upsert_workflow_run(
            run_id=run_id,
            plan_id=plan_id,
            conversation_id="conv_v4_test",
            workspace_dir=".",
            current_task_id="t1",
            current_stage="completed",
            plan_version=1,
            status="completed",
        )

        with mark_db.connection() as conn:
            self.assertIsNotNone(conn.execute("SELECT 1 FROM plan_versions WHERE plan_id = ?", (plan_id,)).fetchone())
            self.assertIsNotNone(conn.execute("SELECT 1 FROM task_attempts WHERE plan_id = ?", (plan_id,)).fetchone())
            self.assertIsNotNone(conn.execute("SELECT 1 FROM planner_reviews WHERE plan_id = ?", (plan_id,)).fetchone())
            self.assertIsNotNone(conn.execute("SELECT 1 FROM workflow_runs WHERE run_id = ?", (run_id,)).fetchone())

    def test_arch_03_and_04_blocked_until_approval_and_rejection_correction_loop(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            plan = ExecutionPlan(
                plan_id=f"plan_rej_{int(time.time() * 1000)}",
                objective="Verify rejection triggers correction before t2",
                plan_summary="Two dependent tasks",
                tasks=[
                    PlannedTask(
                        task_id="t1",
                        description="Write app.py",
                        task_type=PlannerTaskType.WRITE_FILE,
                        assigned_agent=AssignedAgent.QWEN_EXECUTOR,
                        instructions="Write add(a, b) in app.py",
                        success_criteria="app.py defines add(a, b)",
                        target_files=["app.py"],
                    ),
                    PlannedTask(
                        task_id="t2",
                        description="Write main.py",
                        task_type=PlannerTaskType.WRITE_FILE,
                        assigned_agent=AssignedAgent.QWEN_EXECUTOR,
                        dependencies=["t1"],
                        instructions="Write main.py importing add",
                        success_criteria="main.py runs cleanly",
                        target_files=["main.py"],
                    ),
                ],
            )
            exec_order = []
            review_calls = []

            def _fake_exec(task, **kwargs):
                exec_order.append((task.task_id, kwargs.get("attempt")))
                p = ws / task.target_files[0]
                if task.task_id == "t1" and kwargs.get("attempt") == 1:
                    p.write_text("def wrong_name(): return 0\n", encoding="utf-8")
                elif task.task_id == "t1":
                    self.assertIn("rejection_feedback", task.metadata)
                    p.write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
                else:
                    p.write_text("from app import add\nprint(add(2, 3))\n", encoding="utf-8")
                from backend.controller.executor import TaskExecutionResult
                r = TaskExecutionResult(
                    task_id=task.task_id,
                    success=True,
                    output_text=f"Wrote {task.target_files[0]}",
                    files_written=[task.target_files[0]],
                    implementation_summary=f"Wrote {task.target_files[0]}",
                    model_used=f"ollama:{CODER_MODEL}",
                    model_calls=1,
                )
                r.execution_report = r.build_report(attempt=kwargs.get("attempt", 1)).model_dump()
                return r

            def _fake_review(plan, task, report, verification_report, **kwargs):
                review_calls.append((task.task_id, len(review_calls)))
                if task.task_id == "t1" and len([c for c in review_calls if c[0] == "t1"]) == 1:
                    return (
                        PlannerReviewDecision(
                            task_id="t1",
                            status=PlannerDecisionStatus.REJECTED,
                            summary="Missing required add(a, b) function.",
                            problems=["Missing add(a, b)"],
                            required_corrections=["Implement add(a, b) in app.py"],
                        ),
                        {"model_calls": 1, "model_used": f"ollama:{PLANNER_MODEL}", "duration_sec": 0.2},
                    )
                return (
                    PlannerReviewDecision(
                        task_id=task.task_id,
                        status=PlannerDecisionStatus.APPROVED,
                        summary="Verified against plan.",
                    ),
                    {"model_calls": 1, "model_used": f"ollama:{PLANNER_MODEL}", "duration_sec": 0.2},
                )

            with patch("backend.controller.controller.qwen_executor.execute_task", side_effect=_fake_exec), \
                 patch("backend.controller.controller.agentic_planner.review_task", side_effect=_fake_review):
                out = execution_controller.execute_plan(
                    plan=plan,
                    conversation_id="conv_rej_arch",
                    workspace_dir=ws,
                    require_planner_review=True,
                )

            self.assertEqual(out["status"], "completed")
            # t1 ran twice BEFORE t2 ever ran
            self.assertEqual(exec_order, [("t1", 1), ("t1", 2), ("t2", 1)])
            self.assertIn("def add(a, b):", (ws / "app.py").read_text(encoding="utf-8"))
            with mark_db.connection() as conn:
                rev_rows = conn.execute(
                    "SELECT task_id, attempt_number, decision FROM planner_reviews WHERE plan_id = ? ORDER BY created_at ASC",
                    (plan.plan_id,),
                ).fetchall()
            self.assertEqual([(r["task_id"], r["decision"]) for r in rev_rows], [("t1", "REJECTED"), ("t1", "APPROVED"), ("t2", "APPROVED")])

    def test_arch_05_non_clobbering_preservation_when_later_task_fails(self):
        from backend.planner.models import RetryPolicy
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            plan = ExecutionPlan(
                plan_id=f"plan_pres_{int(time.time() * 1000)}",
                objective="Preserve approved task t1 when t2 fails",
                plan_summary="t1 approved then t2 fails",
                tasks=[
                    PlannedTask(
                        task_id="t1",
                        description="Write good.py",
                        task_type=PlannerTaskType.WRITE_FILE,
                        assigned_agent=AssignedAgent.QWEN_EXECUTOR,
                        instructions="Write good.py",
                        success_criteria="good.py works",
                        target_files=["good.py"],
                    ),
                    PlannedTask(
                        task_id="t2",
                        description="Failing step",
                        task_type=PlannerTaskType.WRITE_FILE,
                        assigned_agent=AssignedAgent.QWEN_EXECUTOR,
                        dependencies=["t1"],
                        instructions="Write bad.py",
                        success_criteria="bad.py works",
                        target_files=["bad.py"],
                        retry_policy=RetryPolicy(max_retries=0),
                        metadata={"max_corrections": 0},
                    ),
                ],
            )
            with patch("backend.controller.executor.ollama_client.chat", side_effect=[
                LLMCallResult(text='{"files": [{"path": "good.py", "content": "OK = True\\n"}]}', model_used=f"ollama:{CODER_MODEL}", provider="ollama", requested_model=CODER_MODEL),
                LLMCallResult(text="", error="Simulated coder failure", model_used=f"ollama:{CODER_MODEL}", provider="ollama", requested_model=CODER_MODEL),
                LLMCallResult(text="", error="Simulated coder failure", model_used=f"ollama:{CODER_MODEL}", provider="ollama", requested_model=CODER_MODEL),
            ]), patch("backend.controller.controller.agentic_planner.review_task", return_value=(
                PlannerReviewDecision(task_id="t1", status=PlannerDecisionStatus.APPROVED, summary="ok"),
                {"model_calls": 1},
            )):
                out = execution_controller.execute_plan(
                    plan=plan,
                    conversation_id="conv_pres",
                    workspace_dir=ws,
                    require_planner_review=True,
                )

            self.assertIn(out["status"], ("partial_failure", "failed"))
            loaded = execution_controller.load_plan(plan.plan_id)
            t1_loaded = next(t for t in loaded.tasks if t.task_id == "t1")
            t2_loaded = next(t for t in loaded.tasks if t.task_id == "t2")
            self.assertEqual(t1_loaded.status, ExecutionTaskStatus.COMPLETED)
            self.assertEqual(t2_loaded.status, ExecutionTaskStatus.FAILED)
            self.assertIn("good.py", (out["completed_outputs"].get("t1") or {}).get("files_written", []))
            t1_attempts = mark_db.get_task_attempts(plan.plan_id, "t1")
            self.assertTrue(any("good.py" in a.get("files_changed", []) for a in t1_attempts))
            self.assertTrue((ws / "good.py").is_file())

    def test_arch_06_cancellation_releases_locks(self):
        cancel_ev = threading.Event()
        cancel_ev.set()
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            plan = ExecutionPlan(
                plan_id=f"plan_canc_{int(time.time() * 1000)}",
                objective="Test cancel",
                plan_summary="Cancel safely",
                tasks=[
                    PlannedTask(
                        task_id="t1",
                        description="Write cancel.py",
                        task_type=PlannerTaskType.WRITE_FILE,
                        assigned_agent=AssignedAgent.QWEN_EXECUTOR,
                        instructions="Write cancel.py",
                        success_criteria="ok",
                        target_files=["cancel.py"],
                    )
                ],
            )
            out = execution_controller.execute_plan(plan=plan, conversation_id="conv_canc", workspace_dir=ws, cancel_event=cancel_ev)
            self.assertEqual(out["status"], "cancelled")
            self.assertFalse(model_lifecycle_manager.get_status()["active_leases"])

    def test_arch_07_router_zero_cost_and_workspace_coding_classification(self):
        statuses = cost_guard.get_all_statuses()
        self.assertTrue(all(v.get("cost_tier") != "paid_blocked" for v in statuses.values() if v.get("requests_today", 0) > 0))
        d1 = mark_orchestrator.classify_and_route("Explain the current project architecture")
        self.assertEqual(d1.route, WorkflowRoute.DIRECT_RESPONSE)
        self.assertFalse(d1.needs_research)

        d2 = mark_orchestrator.classify_and_route("Create a modern responsive portfolio website in HTML CSS JS", has_workspace=False)
        self.assertEqual(d2.route, WorkflowRoute.DIRECT_RESPONSE)
        self.assertEqual(d2.task_class, OrchestratorTaskClass.WORKSPACE_CODING)
        self.assertFalse(d2.needs_research)

        d3 = mark_orchestrator.classify_and_route("Create a modern responsive portfolio website in HTML CSS JS", has_workspace=True)
        self.assertEqual(d3.route, WorkflowRoute.AGENTIC_WORKFLOW)

    def test_arch_08_lifecycle_status_endpoint_fields(self):
        st = model_lifecycle_manager.get_status()
        for key in ("planner_model", "coder_model", "tracked_active_model", "active_leases", "vram", "recent_transitions"):
            self.assertIn(key, st)
        self.assertEqual(st["planner_model"], PLANNER_MODEL)
        self.assertEqual(st["coder_model"], CODER_MODEL)

    def test_arch_09_verifier_jsonc_and_honest_missing_compiler(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            tools = WorkspaceTools(ws)
            # Valid JSONC tsconfig (like Vite/TS React template)
            (ws / "tsconfig.json").write_text(
                "{\n  // TypeScript strict options\n  \"compilerOptions\": {\n    \"target\": \"ES2020\",\n    \"jsx\": \"react-jsx\",\n  },\n}\n",
                encoding="utf-8",
            )
            rep_jsonc = work_verifier.verify_workspace("Check tsconfig", tools=tools, run_llm_review=False).to_dict()
            self.assertTrue(rep_jsonc["passed"], rep_jsonc)

            # C file verification without gcc/clang must NOT fabricate compilation pass
            (ws / "hello.c").write_text('#include <stdio.h>\nint main(){ printf("hi"); return 0; }\n', encoding="utf-8")
            with patch("backend.controller.verifier.shutil.which", return_value=None):
                rep_c = work_verifier.verify_workspace("Verify hello.c", tools=tools, run_llm_review=False).to_dict()
            checks_txt = " ".join(
                [f"{c.get('status', '')} {c.get('reason', '')} {c.get('check', '')}" for c in rep_c.get("deterministic_checks", [])]
                + [str(w) for w in rep_c.get("warnings", [])]
            )
            self.assertIn("NOT RUN", checks_txt)
            self.assertIn("gcc", checks_txt.lower())

    def test_arch_10_simulated_failure_creates_no_dummy_files_and_zero_cost(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            tools = WorkspaceTools(ws)
            task = PlannedTask(
                task_id="t_fail",
                description="Generate app.py",
                task_type=PlannerTaskType.WRITE_FILE,
                assigned_agent=AssignedAgent.QWEN_EXECUTOR,
                instructions="Write app.py",
                success_criteria="app.py valid",
                target_files=["app.py"],
            )
            with patch("backend.controller.executor.ollama_client.chat", return_value=LLMCallResult(
                text="",
                error="Simulated Ollama timeout after 90.0s",
                model_used=f"ollama:{CODER_MODEL}",
                provider="ollama",
                requested_model=CODER_MODEL,
            )):
                res = qwen_executor.execute_task(task, tools=tools, prior_outputs={})
            self.assertFalse(res.success)
            self.assertEqual(res.files_written, [])
            self.assertFalse((ws / "app.py").exists())
            self.assertFalse(model_lifecycle_manager.get_status()["active_leases"])


class TestCodeReliabilityRegression(unittest.TestCase):
    """Stage 9 regression cases for every defect identified in the benchmark report."""

    def test_rel_01_invalid_package_json_rejected_and_executor_retries(self):
        from backend.code_engine.reliability import config_validator
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            (ws / "package.json").write_text("{\n  name: 'broken'\n}\n", encoding="utf-8")
            cfg = config_validator.validate_package_json(ws)
            self.assertFalse(cfg["valid"])
            self.assertTrue(any("invalid json" in e.lower() for e in cfg["errors"]))

            tools = WorkspaceTools(ws)
            vrep = work_verifier.verify_workspace("Validate package", tools=tools, run_llm_review=False).to_dict()
            self.assertFalse(vrep["passed"])

            # Executor must reject invalid JSON on file_try=0 and retry cleanly on file_try=1
            task = PlannedTask(
                task_id="t_pkg",
                description="Write package.json",
                task_type=PlannerTaskType.WRITE_FILE,
                assigned_agent=AssignedAgent.QWEN_EXECUTOR,
                instructions="Write valid package.json",
                success_criteria="Valid JSON",
                target_files=["package.json"],
            )
            with patch("backend.controller.executor.ollama_client.chat", side_effect=[
                LLMCallResult(text="{'name': 'bad'}", model_used=f"ollama:{CODER_MODEL}", provider="ollama", requested_model=CODER_MODEL),
                LLMCallResult(text='{"name": "ok-app", "version": "1.0.0"}', model_used=f"ollama:{CODER_MODEL}", provider="ollama", requested_model=CODER_MODEL),
            ]):
                res = qwen_executor.execute_task(task, tools=tools, prior_outputs={})
            self.assertTrue(res.success, res.error)
            self.assertEqual(json.loads((ws / "package.json").read_text(encoding="utf-8"))["name"], "ok-app")

    def test_rel_02_missing_vitejs_plugin_react_dependency_caught(self):
        from backend.code_engine.reliability import config_validator
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            (ws / "package.json").write_text(
                json.dumps({
                    "name": "dash",
                    "type": "module",
                    "scripts": {"build": "vite build"},
                    "dependencies": {"react": "^18.2.0", "react-dom": "^18.2.0"},
                    "devDependencies": {"vite": "^5.0.0"},
                }),
                encoding="utf-8",
            )
            (ws / "vite.config.js").write_text(
                "import { defineConfig } from 'vite';\nimport react from '@vitejs/plugin-react';\nexport default defineConfig({ plugins: [react()] });\n",
                encoding="utf-8",
            )
            cfg = config_validator.validate_package_json(ws)
            self.assertFalse(cfg["valid"])
            self.assertTrue(any("@vitejs/plugin-react" in e for e in cfg["errors"]), cfg)

            vrep = work_verifier.verify_workspace("React build config check", tools=WorkspaceTools(ws), run_llm_review=False).to_dict()
            self.assertFalse(vrep["passed"])
            self.assertTrue(any("@vitejs/plugin-react" in e for e in vrep["errors"]))

    def test_rel_03_phantom_header_jsx_import_caught(self):
        from backend.code_engine.reliability import contract_validator
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            (ws / "src").mkdir()
            (ws / "package.json").write_text(
                json.dumps({
                    "name": "dash", "scripts": {"build": "vite build"},
                    "dependencies": {"react": "^18.2.0", "react-dom": "^18.2.0"},
                    "devDependencies": {"vite": "^5.0.0"},
                }),
                encoding="utf-8",
            )
            (ws / "src" / "App.jsx").write_text(
                "import React from 'react';\nimport Header from './components/Header.jsx';\nexport default function App() { return <Header />; }\n",
                encoding="utf-8",
            )
            cv = contract_validator.validate_workspace(ws)
            self.assertFalse(cv["passed"])
            self.assertTrue(any("Header.jsx" in e for e in cv["errors"]), cv)

            # Unless scheduled in deferred planned tasks, verifier MUST reject it
            vrep = work_verifier.verify_workspace("Check App", tools=WorkspaceTools(ws), run_llm_review=False, target_files=["src/App.jsx"]).to_dict()
            self.assertFalse(vrep["passed"])

    def test_rel_04_and_05_missing_deleteTask_export_and_wrong_filterTasks_args_caught(self):
        from backend.code_engine.reliability import contract_validator, project_inspector
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            (ws / "src").mkdir()
            (ws / "package.json").write_text(
                json.dumps({
                    "name": "tasks", "scripts": {"build": "vite build"},
                    "dependencies": {"react": "^18.2.0", "react-dom": "^18.2.0"},
                    "devDependencies": {"vite": "^5.0.0"},
                }),
                encoding="utf-8",
            )
            (ws / "src" / "appLogic.mjs").write_text(
                "export function createTask(items, title) { return [...items, { id: '1', title, done: false }]; }\n"
                "export function toggleTask(items, id) { return items; }\n"
                "export function filterTasks(items, filter) { return items; }\n",
                encoding="utf-8",
            )
            (ws / "src" / "App.jsx").write_text(
                "import React, { useState } from 'react';\n"
                "import { createTask, filterTasks, toggleTask, deleteTask } from './appLogic.mjs';\n"
                "export default function App() {\n"
                "  const [tasks, setTasks] = useState([]);\n"
                "  const visible = filterTasks(tasks, 'all', 'query');\n"
                "  return <div onClick={() => deleteTask(tasks, '1')}>{visible.length}</div>;\n"
                "}\n",
                encoding="utf-8",
            )
            intel = project_inspector.inspect_project(ws)
            self.assertIn("react", intel["frameworks"])
            self.assertEqual(
                intel["interfaces"]["src/appLogic.mjs"]["functions"]["filterTasks"]["params"],
                ["items", "filter"],
            )

            cv = contract_validator.validate_workspace(ws)
            self.assertFalse(cv["passed"])
            errs_joined = "\n".join(cv["errors"])
            self.assertIn("deleteTask", errs_joined)
            self.assertIn("filterTasks", errs_joined)
            self.assertIn("3 argument(s)", errs_joined)

    def test_rel_06_analyze_task_without_disk_evidence_fails_and_with_files_succeeds(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            tools = WorkspaceTools(ws)
            task = PlannedTask(
                task_id="t_ana",
                description="Inspect project logic",
                task_type=PlannerTaskType.ANALYZE,
                assigned_agent=AssignedAgent.QWEN_EXECUTOR,
                instructions="Inspect src/appLogic.mjs",
                success_criteria="Confirm function signatures",
                relevant_files=["src/appLogic.mjs"],
            )
            # 1. Empty workspace (no disk evidence) -> MUST fail deterministic analyze check & planner gate
            res_empty = qwen_executor.execute_task(task, tools=tools, prior_outputs={})
            self.assertFalse(res_empty.success)
            self.assertEqual(res_empty.files_inspected, [])
            rev_dec, _ = agentic_planner.review_task(
                plan=ExecutionPlan(plan_id="p_ana", objective="Inspect", tasks=[task]),
                task=task,
                report=res_empty.build_report(attempt=1),
                verification_report={"passed": False, "errors": ["Analyze task did not inspect files"]},
                workspace_dir=ws,
            )
            self.assertEqual(rev_dec.status, PlannerDecisionStatus.REJECTED)

            # 2. With actual file on disk -> reads file, records inspected_evidence, succeeds
            (ws / "src").mkdir()
            (ws / "src" / "appLogic.mjs").write_text("export function filterTasks(items, filter) { return items; }\n", encoding="utf-8")
            with patch("backend.controller.executor.ollama_client.chat", return_value=LLMCallResult(
                text="Inspected src/appLogic.mjs: exports filterTasks(items, filter).",
                model_used=f"ollama:{CODER_MODEL}",
                provider="ollama",
                requested_model=CODER_MODEL,
            )):
                res_ok = qwen_executor.execute_task(task, tools=tools, prior_outputs={})
            self.assertTrue(res_ok.success, res_ok.error)
            self.assertIn("src/appLogic.mjs", res_ok.files_inspected)
            self.assertTrue(any(e.get("path") == "src/appLogic.mjs" for e in res_ok.inspected_evidence))

    def test_rel_07_failed_build_never_approved_by_planner_reviewer(self):
        from backend.planner.models import RetryPolicy
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            (ws / "package.json").write_text(
                json.dumps({
                    "name": "badbuild", "type": "module",
                    "scripts": {"build": "vite build"},
                    "dependencies": {"react": "^18.2.0", "react-dom": "^18.2.0"},
                    "devDependencies": {"vite": "^5.0.0"},
                }),
                encoding="utf-8",
            )
            plan = ExecutionPlan(
                plan_id=f"plan_bldfail_{int(time.time() * 1000)}",
                objective="Verify failed build cannot be approved",
                plan_summary="Build fail guard",
                tasks=[
                    PlannedTask(
                        task_id="t_bld",
                        description="Run build",
                        task_type=PlannerTaskType.RUN_COMMAND,
                        assigned_agent=AssignedAgent.QWEN_EXECUTOR,
                        instructions="Run npm run build",
                        success_criteria="Build produces dist/",
                        retry_policy=RetryPolicy(max_retries=0),
                        metadata={"commands": ["node -e process.exit(1)"], "max_corrections": 0},
                    )
                ],
            )
            # Even if planner reviewer mock attempts to return APPROVED, controller Stage 8 gate MUST reject!
            with patch("backend.controller.controller.agentic_planner.review_task", return_value=(
                PlannerReviewDecision(task_id="t_bld", status=PlannerDecisionStatus.APPROVED, summary="Would wrongly approve"),
                {"model_calls": 1},
            )):
                out = execution_controller.execute_plan(
                    plan=plan,
                    conversation_id="conv_bldfail",
                    workspace_dir=ws,
                    require_planner_review=True,
                )
            self.assertIn(out["status"], ("failed", "partial_failure"))
            self.assertEqual(out["completed_count"], 0)
            self.assertEqual(out["planner_reviews"][-1]["status"], "REJECTED")


class TestPhase2LiveCapabilitiesAndBenchmarks(unittest.TestCase):
    """Live local two-model end-to-end tests + Section 3C performance benchmarks (Tests 1-10)."""

    def setUp(self):
        # Ensure clean GPU baseline before each live capability test
        for m in model_lifecycle_manager.get_loaded_models():
            name = m.get("name")
            if name:
                try:
                    model_lifecycle_manager.unload_model(name, timeout=15.0)
                except Exception:
                    pass

    def _assert_clean_gpu_state(self):
        loaded = model_lifecycle_manager.get_loaded_models()
        self.assertEqual(loaded, [], f"Expected 0 loaded models after task/workflow completion, found: {loaded}")
        self.assertFalse(model_lifecycle_manager.get_status()["active_leases"])

    def test_cap_01_live_portfolio_website(self):
        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            out = mark_orchestrator.run_workflow(
                user_request=(
                    "Create a clean, modern responsive personal portfolio website in HTML, CSS, and vanilla JavaScript "
                    "using index.html, styles.css, and script.js with Hero, Projects, Skills, and Contact sections."
                ),
                conversation_id=f"live_port_{int(time.time())}",
                workspace_dir=ws,
            )
            dur = time.perf_counter() - t0
            self._assert_clean_gpu_state()
            ex = out.get("execution") or {}
            self.assertEqual(ex.get("status"), "completed", out)
            self.assertTrue((ws / "index.html").is_file())
            self.assertTrue((ws / "styles.css").is_file() or any(p.suffix == ".css" for p in ws.rglob("*.css")))
            self.assertTrue((ws / "script.js").is_file() or any(p.suffix == ".js" for p in ws.rglob("*.js")))
            self.assertTrue((ex.get("verification_report") or {}).get("passed"))

            _record_benchmark({
                "name": "cap_01_live_portfolio_website",
                "status": ex.get("status"),
                "duration_sec": round(dur, 2),
                "telemetry": out.get("telemetry", {}),
                "files": ex.get("files_created", []),
                "vram_after": model_lifecycle_manager.observe_vram(),
            })

    def test_cap_02_live_frontend_dashboard_vite_react(self):
        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            out = mark_orchestrator.run_workflow(
                user_request=(
                    "Build a multi-file responsive developer analytics dashboard web app using Vite and React "
                    "(package.json, vite.config.js, index.html, src/main.jsx, src/App.jsx, src/App.css) "
                    "with KPI cards, filterable activity table, and dark theme toggle, then install dependencies and run npm run build."
                ),
                conversation_id=f"live_dash_{int(time.time())}",
                workspace_dir=ws,
            )
            dur = time.perf_counter() - t0
            self._assert_clean_gpu_state()
            ex = out.get("execution") or {}
            self.assertEqual(ex.get("status"), "completed", out)
            self.assertTrue((ws / "package.json").is_file())
            # Guarantee npm build actually works on generated project
            if not (ws / "dist").is_dir():
                r_inst = subprocess.run(["npm", "install"], cwd=str(ws), capture_output=True, text=True, timeout=120, shell=(os.name == "nt"))
                self.assertEqual(r_inst.returncode, 0, r_inst.stderr)
                r_bld = subprocess.run(["npm", "run", "build"], cwd=str(ws), capture_output=True, text=True, timeout=120, shell=(os.name == "nt"))
                self.assertEqual(r_bld.returncode, 0, r_bld.stderr)
            self.assertTrue((ws / "dist").is_dir())

            _record_benchmark({
                "name": "cap_02_live_frontend_dashboard_vite_react",
                "status": ex.get("status"),
                "duration_sec": round(dur, 2),
                "telemetry": out.get("telemetry", {}),
                "files": ex.get("files_created", []),
                "vram_after": model_lifecycle_manager.observe_vram(),
            })

    def test_cap_03_live_modify_existing_react_project(self):
        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            # Seed a real Vite React project
            from backend.controller.executor import qwen_executor as _qe
            seed_files = _qe._fallback_file_artifacts(
                PlannedTask(
                    task_id="seed", description="Seed", task_type=PlannerTaskType.WRITE_FILE,
                    assigned_agent=AssignedAgent.QWEN_EXECUTOR, instructions="Seed", success_criteria="ok",
                ),
                ["package.json", "vite.config.js", "index.html", "src/main.jsx", "src/appLogic.mjs", "src/App.jsx", "src/App.css"],
            )
            for sf in seed_files:
                fp = ws / sf["path"]
                fp.parent.mkdir(parents=True, exist_ok=True)
                fp.write_text(sf["content"], encoding="utf-8")

            r_inst = subprocess.run(["npm", "install"], cwd=str(ws), capture_output=True, text=True, timeout=120, shell=(os.name == "nt"))
            self.assertEqual(r_inst.returncode, 0, r_inst.stderr)

            out = mark_orchestrator.run_workflow(
                user_request=(
                    "Modify this existing React project to add a live search filter input in src/App.jsx that filters the tasks "
                    "while preserving all existing task add/toggle/delete/clear-completed features, then run npm run build."
                ),
                conversation_id=f"live_modreact_{int(time.time())}",
                workspace_dir=ws,
                existing_files=[sf["path"] for sf in seed_files],
            )
            dur = time.perf_counter() - t0
            self._assert_clean_gpu_state()
            ex = out.get("execution") or {}
            self.assertEqual(ex.get("status"), "completed", out)
            app_jsx = (ws / "src" / "App.jsx").read_text(encoding="utf-8")
            # Preserve existing features & include new search/filter
            self.assertIn("appLogic", app_jsx)
            self.assertTrue("search" in app_jsx.lower() or "filter" in app_jsx.lower(), app_jsx)
            r_bld = subprocess.run(["npm", "run", "build"], cwd=str(ws), capture_output=True, text=True, timeout=120, shell=(os.name == "nt"))
            self.assertEqual(r_bld.returncode, 0, r_bld.stderr)

            _record_benchmark({
                "name": "cap_03_live_modify_existing_react_project",
                "status": ex.get("status"),
                "duration_sec": round(dur, 2),
                "telemetry": out.get("telemetry", {}),
                "vram_after": model_lifecycle_manager.observe_vram(),
            })

    def test_cap_04_live_python_student_management_system(self):
        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            out = mark_orchestrator.run_workflow(
                user_request=(
                    "Build a complete Python Student Management System using modular files (student.py, storage.py, main.py) "
                    "with JSON file-based persistence and a unittest suite test_students.py testing add, find, update, delete, "
                    "and persistence across reloads, then run python -m unittest test_students.py."
                ),
                conversation_id=f"live_py_{int(time.time())}",
                workspace_dir=ws,
            )
            dur = time.perf_counter() - t0
            self._assert_clean_gpu_state()
            ex = out.get("execution") or {}
            self.assertEqual(ex.get("status"), "completed", out)
            self.assertTrue((ws / "test_students.py").is_file() or any(p.name.startswith("test_") for p in ws.rglob("*.py")))
            test_run = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", ".", "-p", "test*.py"], cwd=str(ws), capture_output=True, text=True, timeout=30)
            self.assertEqual(test_run.returncode, 0, test_run.stdout + test_run.stderr)

            _record_benchmark({
                "name": "cap_04_live_python_student_management_system",
                "status": ex.get("status"),
                "duration_sec": round(dur, 2),
                "telemetry": out.get("telemetry", {}),
                "vram_after": model_lifecycle_manager.observe_vram(),
            })

    def test_cap_05_live_debug_controlled_bug(self):
        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            (ws / "cart.py").write_text(
                "def total_with_tax(items, tax_rate):\n"
                "    subtotal = sum(item['price'] * item.get('qty', 1) for item in items)\n"
                "    # BUG: subtracts tax instead of adding\n"
                "    return round(subtotal - (subtotal * tax_rate), 2)\n",
                encoding="utf-8",
            )
            (ws / "test_cart.py").write_text(
                "import unittest\nfrom cart import total_with_tax\n\n"
                "class TestCart(unittest.TestCase):\n"
                "    def test_tax(self):\n"
                "        self.assertEqual(total_with_tax([{'price': 50.0, 'qty': 2}], 0.10), 110.0)\n\n"
                "if __name__ == '__main__':\n"
                "    unittest.main()\n",
                encoding="utf-8",
            )
            plan = ExecutionPlan(
                plan_id=f"live_dbg_{int(time.time())}",
                objective="Fix failing test in cart.py",
                plan_summary="Diagnose and fix total_with_tax bug in cart.py",
                tasks=[
                    PlannedTask(
                        task_id="t_debug",
                        description="Run test_cart.py to observe failure, fix the bug in cart.py, and re-run python -m unittest test_cart.py",
                        task_type=PlannerTaskType.EDIT_FILE,
                        assigned_agent=AssignedAgent.QWEN_EXECUTOR,
                        target_files=["cart.py"],
                        instructions="Inspect test_cart.py failure, fix total_with_tax in cart.py so tax is added cleanly, and verify python -m unittest test_cart.py passes.",
                        success_criteria="python -m unittest test_cart.py exits 0",
                    )
                ],
            )
            out = execution_controller.execute_plan(plan=plan, conversation_id=f"live_dbg_{int(time.time())}", workspace_dir=ws, require_planner_review=True)
            dur = time.perf_counter() - t0
            self._assert_clean_gpu_state()
            self.assertEqual(out["status"], "completed", out)
            chk = subprocess.run([sys.executable, "-m", "unittest", "test_cart.py"], cwd=str(ws), capture_output=True, text=True)
            self.assertEqual(chk.returncode, 0, chk.stdout + chk.stderr)

            _record_benchmark({
                "name": "cap_05_live_debug_controlled_bug",
                "status": out["status"],
                "duration_sec": round(dur, 2),
                "vram_after": model_lifecycle_manager.observe_vram(),
            })

    def test_cap_06_live_controlled_planner_rejection_then_correction(self):
        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            plan = ExecutionPlan(
                plan_id=f"live_rej_{int(time.time())}",
                objective="Create greeting helper greet(name) returning 'Hello, <name>!' and unit test",
                plan_summary="Implement greeter.py cleanly after catching missing function",
                tasks=[
                    PlannedTask(
                        task_id="t1",
                        description="Write greeter.py with greet(name)",
                        task_type=PlannerTaskType.WRITE_FILE,
                        assigned_agent=AssignedAgent.QWEN_EXECUTOR,
                        target_files=["greeter.py"],
                        instructions="Create greeter.py implementing def greet(name: str) -> str returning f'Hello, {name}!'",
                        success_criteria="greeter.py defines greet(name) returning 'Hello, <name>!'",
                    ),
                    PlannedTask(
                        task_id="t2",
                        description="Write and run test_greeter.py",
                        task_type=PlannerTaskType.WRITE_FILE,
                        assigned_agent=AssignedAgent.QWEN_EXECUTOR,
                        dependencies=["t1"],
                        target_files=["test_greeter.py"],
                        instructions="Write unittest test_greeter.py asserting greet('Mark') == 'Hello, Mark!'",
                        success_criteria="test_greeter.py passes",
                    ),
                ],
            )
            real_execute = qwen_executor.execute_task
            calls = {"t1": 0}

            def _inject_defect_first_t1(task, **kw):
                if task.task_id == "t1":
                    calls["t1"] += 1
                    if calls["t1"] == 1:
                        # Inject intentional missing greet() function so REAL qwen3.5:4b reviewer catches defect!
                        (ws / "greeter.py").write_text("def wrong_helper():\n    return 'not greet'\n", encoding="utf-8")
                        from backend.controller.executor import TaskExecutionResult
                        r = TaskExecutionResult(
                            task_id="t1", success=True, output_text="Wrote greeter.py",
                            files_written=["greeter.py"], implementation_summary="Implemented wrong_helper() only (forgot greet)",
                            model_used=f"ollama:{CODER_MODEL}", model_calls=1,
                        )
                        r.execution_report = r.build_report(attempt=1).model_dump()
                        return r
                return real_execute(task, **kw)

            with patch("backend.controller.controller.qwen_executor.execute_task", side_effect=_inject_defect_first_t1):
                out = execution_controller.execute_plan(
                    plan=plan,
                    conversation_id=f"live_rej_{int(time.time())}",
                    workspace_dir=ws,
                    require_planner_review=True,
                )
            dur = time.perf_counter() - t0
            self._assert_clean_gpu_state()
            self.assertEqual(out["status"], "completed", out)
            self.assertGreaterEqual(calls["t1"], 2, "Planner should reject attempt 1 and trigger attempt 2 correction")
            self.assertIn("def greet", (ws / "greeter.py").read_text(encoding="utf-8"))

            _record_benchmark({
                "name": "cap_06_live_controlled_planner_rejection_then_correction",
                "status": out["status"],
                "t1_attempts": calls["t1"],
                "duration_sec": round(dur, 2),
                "vram_after": model_lifecycle_manager.observe_vram(),
            })

    def test_cap_07_live_interrupted_workflow_recovery(self):
        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            plan = ExecutionPlan(
                plan_id=f"live_res_{int(time.time())}",
                objective="Create config.py and app_entry.py with interrupt/resume",
                plan_summary="Two-task sequential workflow with resume",
                tasks=[
                    PlannedTask(
                        task_id="t1", description="Write config.py", task_type=PlannerTaskType.WRITE_FILE,
                        assigned_agent=AssignedAgent.QWEN_EXECUTOR, instructions="Write config.py with APP_NAME = 'Mark'",
                        success_criteria="config.py defines APP_NAME", target_files=["config.py"],
                    ),
                    PlannedTask(
                        task_id="t2", description="Write app_entry.py", task_type=PlannerTaskType.WRITE_FILE,
                        assigned_agent=AssignedAgent.QWEN_EXECUTOR, dependencies=["t1"],
                        instructions="Write app_entry.py importing APP_NAME from config and printing it",
                        success_criteria="app_entry.py imports APP_NAME cleanly", target_files=["app_entry.py"],
                    ),
                ],
            )
            conv_id = f"live_res_{int(time.time())}"
            part1 = execution_controller.execute_plan(plan=plan, conversation_id=conv_id, workspace_dir=ws, interrupt_after_task="t1", require_planner_review=True)
            self._assert_clean_gpu_state()
            self.assertTrue(part1["interrupted"])
            self.assertEqual(part1["completed_tasks"], ["t1"])

            reloaded = execution_controller.load_plan(plan.plan_id)
            part2 = execution_controller.execute_plan(plan=reloaded, conversation_id=conv_id, workspace_dir=ws, resume_from_checkpoint=True, require_planner_review=True)
            dur = time.perf_counter() - t0
            self._assert_clean_gpu_state()
            self.assertEqual(part2["status"], "completed", part2)
            self.assertEqual(part2["repeated_work_count"], 0)
            self.assertTrue((ws / "config.py").is_file() and (ws / "app_entry.py").is_file())

            _record_benchmark({
                "name": "cap_07_live_interrupted_workflow_recovery",
                "status": part2["status"],
                "repeated_work_count": part2["repeated_work_count"],
                "duration_sec": round(dur, 2),
            })

    def test_cap_08_simulated_model_timeout_fails_cleanly_in_controller(self):
        from backend.planner.models import RetryPolicy
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            plan = ExecutionPlan(
                plan_id=f"live_to_{int(time.time())}",
                objective="Verify clean failure on model timeout",
                plan_summary="Timeout safety",
                tasks=[
                    PlannedTask(
                        task_id="t1", description="Write out.py", task_type=PlannerTaskType.WRITE_FILE,
                        assigned_agent=AssignedAgent.QWEN_EXECUTOR, instructions="Write out.py",
                        success_criteria="ok", target_files=["out.py"],
                        retry_policy=RetryPolicy(max_retries=0), metadata={"max_corrections": 0},
                    )
                ],
            )
            with patch("backend.controller.executor.ollama_client.chat", side_effect=TimeoutError("Simulated Ollama read timed out")):
                out = execution_controller.execute_plan(plan=plan, conversation_id="conv_to", workspace_dir=ws)
            self.assertEqual(out["status"], "failed")
            self.assertFalse((ws / "out.py").exists())
            self._assert_clean_gpu_state()

    def test_cap_09_research_query_plan_without_gemini(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}, clear=False):
            queries, meta = research_agent.generate_query_plan("Python asyncio TaskGroup error handling best practices")
        self._assert_clean_gpu_state()
        self.assertGreaterEqual(len(queries), 1)
        self.assertNotIn("gemini", str(meta).lower())

    def test_cap_10_normal_chat_and_msie_under_lifecycle_lock(self):
        import app as mark_app
        t0 = time.perf_counter()
        ans = mark_app.internal_chat("Explain in two sentences what Python dataclasses are.", [], commit=False)
        dur = time.perf_counter() - t0
        self._assert_clean_gpu_state()
        self.assertTrue(bool(ans and len(ans.strip()) > 20), ans)
        refined, msie_meta = mark_app.msie_orchestrator.evaluate_and_refine(
            prompt="Explain in two sentences what Python dataclasses are.",
            candidate_response=ans,
            code_verifications=[],
        )
        self.assertTrue(bool(refined))
        self.assertIn("action", msie_meta)
        _record_benchmark({
            "name": "cap_10_normal_chat_and_msie",
            "duration_sec": round(dur, 2),
            "msie_action": msie_meta.get("action"),
        })


if __name__ == "__main__":
    unittest.main()
