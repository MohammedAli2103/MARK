"""
Workspace Agent Integration Layer (Phases 4, 6, 7 & 11).
Connects Mark's Orchestrator, Research Engine, Agentic Planner, Execution Controller,
Work Verifier, Context Exhaustion Recovery, and Per-Workspace Project Memory to a
selected workspace directory with live SSE telemetry.
"""

import json
from pathlib import Path
import threading
import time
from typing import Any, Callable, Dict, List, Optional
import uuid

from backend.controller.controller import execution_controller
from backend.model_router.lifecycle import model_lifecycle_manager
from backend.orchestrator import mark_orchestrator, WorkflowRoute
from backend.persistence.database import mark_db
from backend.providers.llm_clients import ollama_client
from backend.stability import (
    context_exhaustion_handler,
    resource_monitor,
    runtime_task_tracker,
)
from backend.stability.runtime_manager import build_user_facing_error
from backend.workspace.registry import workspace_registry
from backend.workspace.scanner import project_scanner, workspace_memory_mgr
from backend.workspace.terminal import workspace_process_manager


class WorkspaceAgentRunner:
    """Runs autonomous and conversational tasks scoped to an authorized workspace."""

    def __init__(self):
        self._lock = threading.RLock()
        self._active_runs: Dict[str, Dict[str, Any]] = {}
        self._cancel_events: Dict[str, threading.Event] = {}

    def cancel_run(self, workspace_id: str, run_id: Optional[str] = None) -> Dict[str, Any]:
        cancelled_ids: List[str] = []
        with self._lock:
            for rid, rstate in self._active_runs.items():
                if rstate.get("workspace_id") != workspace_id:
                    continue
                if run_id and rid != run_id:
                    continue
                if rstate.get("status") in ("running", "awaiting_review"):
                    ev = self._cancel_events.get(rid)
                    if ev is not None:
                        ev.set()
                    rstate["status"] = "cancelling"
                    cancelled_ids.append(rid)
        return {"cancelled": bool(cancelled_ids), "run_ids": cancelled_ids}

    def resume_run(
        self,
        workspace_id: str,
        plan_id: Optional[str] = None,
        emit_fn: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        ws = workspace_registry.get_workspace(workspace_id)
        if not ws:
            raise ValueError(f"Workspace '{workspace_id}' not found.")
        ws_root = Path(ws["root_path"])
        conv_id = f"ws_{workspace_id}"
        target_plan_id = plan_id
        if not target_plan_id:
            unfinished = mark_db.get_latest_unfinished_workflow_run(conv_id)
            if unfinished:
                target_plan_id = unfinished.get("plan_id")
        if not target_plan_id:
            raise ValueError("No interrupted or unfinished workspace plan found to resume.")
        loaded_plan = execution_controller.load_plan(target_plan_id)
        if not loaded_plan:
            raise ValueError(f"Saved plan '{target_plan_id}' could not be loaded.")

        run_id = f"wsresume_{uuid.uuid4().hex[:8]}"
        cancel_ev = threading.Event()
        with self._lock:
            self._cancel_events[run_id] = cancel_ev
            self._active_runs[run_id] = {
                "run_id": run_id,
                "workspace_id": workspace_id,
                "prompt": loaded_plan.objective,
                "status": "running",
                "steps": [],
                "created_at": time.time(),
                "updated_at": time.time(),
            }
        try:
            def _on_prog(stage_or_evt: Any, msg_txt: str = "") -> None:
                if callable(emit_fn):
                    if isinstance(stage_or_evt, dict):
                        emit_fn(stage_or_evt)
                    else:
                        emit_fn({"type": "agent_step", "stage": str(stage_or_evt), "message": msg_txt})

            setattr(_on_prog, "_accepts_event_dict", True)
            exec_out = execution_controller.execute_plan(
                plan=loaded_plan,
                conversation_id=conv_id,
                workspace_dir=ws_root,
                resume_from_checkpoint=True,
                progress_callback=_on_prog,
                cancel_event=cancel_ev,
                require_planner_review=True,
                run_id=run_id,
            )
            st = exec_out.get("status", "failed")
            with self._lock:
                self._active_runs[run_id]["status"] = st
                self._active_runs[run_id]["updated_at"] = time.time()
            return {"run_id": run_id, "status": st, "plan": loaded_plan.model_dump(), "execution": exec_out}
        finally:
            with self._lock:
                self._cancel_events.pop(run_id, None)

    def get_workspace_runs(self, workspace_id: str) -> List[Dict[str, Any]]:
        with self._lock:
            mem_runs = [dict(v) for v in self._active_runs.values() if v.get("workspace_id") == workspace_id]
        mem_ids = {r["run_id"] for r in mem_runs}
        try:
            with mark_db.connection() as conn:
                rows = conn.execute(
                    "SELECT plan_id, conversation_id, user_request, status, created_at, updated_at "
                    "FROM execution_plans WHERE conversation_id = ? ORDER BY updated_at DESC LIMIT 12",
                    (f"ws_{workspace_id}",),
                ).fetchall()
            for r in rows:
                if r["plan_id"] not in mem_ids:
                    mem_runs.append({
                        "run_id": r["plan_id"],
                        "workspace_id": workspace_id,
                        "prompt": r["user_request"],
                        "status": r["status"],
                        "plan_id": r["plan_id"],
                        "created_at": r["created_at"],
                        "updated_at": r["updated_at"],
                        "persisted": True,
                    })
        except Exception:
            pass
        mem_runs.sort(key=lambda x: x.get("updated_at", 0.0), reverse=True)
        return mem_runs

    def execute_prompt(
        self,
        workspace_id: str,
        prompt: str,
        history: Optional[List[Dict[str, str]]] = None,
        always_search: bool = False,
        benchmark_mode: str = "",
        emit_fn: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        ws = workspace_registry.get_workspace(workspace_id)
        if not ws:
            raise ValueError(f"Workspace '{workspace_id}' not found.")

        ws_root = Path(ws["root_path"])
        if not ws_root.is_dir():
            raise ValueError(f"Workspace directory missing on disk: {ws_root}")

        run_id = f"wsrun_{uuid.uuid4().hex[:10]}"
        conv_id = f"ws_{workspace_id}"
        t0 = time.perf_counter()

        run_state: Dict[str, Any] = {
            "run_id": run_id,
            "workspace_id": workspace_id,
            "prompt": prompt,
            "status": "running",
            "steps": [],
            "files_inspected": [],
            "files_modified": [],
            "commands": [],
            "created_at": time.time(),
            "updated_at": time.time(),
        }
        cancel_ev = threading.Event()
        with self._lock:
            self._active_runs[run_id] = run_state
            self._cancel_events[run_id] = cancel_ev

        task_rec = runtime_task_tracker.start_task("workspace_agent", task_id=run_id, metadata={"workspace_id": workspace_id})

        def _push(stage: str, message: str, extra: Optional[Dict[str, Any]] = None) -> None:
            payload = dict(extra or {})
            evt = {
                "event_id": payload.pop("event_id", f"evt_{uuid.uuid4().hex[:10]}"),
                "type": "agent_step",
                "run_id": run_id,
                "stage": stage,
                "category": payload.pop("category", "agent"),
                "title": payload.pop("title", stage.replace("_", " ").title()),
                "status": payload.pop("status", "running"),
                "message": message,
                "elapsed_sec": round(time.perf_counter() - t0, 3),
                **payload,
            }
            if evt.get("file_path") and evt.get("file_action"):
                fa = evt["file_action"]
                fp = evt["file_path"]
                if fa == "inspected" and fp not in run_state["files_inspected"]:
                    run_state["files_inspected"].append(fp)
                elif fa in ("created", "modified") and fp not in run_state["files_modified"]:
                    run_state["files_modified"].append(fp)
                workspace_process_manager.emit_event(workspace_id, "file_activity", {
                    "run_id": run_id,
                    "path": fp,
                    "action": fa,
                })
                evt["files_inspected_count"] = len(run_state["files_inspected"])
                evt["files_modified_count"] = len(run_state["files_modified"])

            run_state["steps"].append({
                "event_id": evt["event_id"],
                "event": evt.get("event") or stage,
                "stage": stage,
                "category": evt["category"],
                "title": evt["title"],
                "status": evt["status"],
                "message": message,
                "elapsed_sec": evt["elapsed_sec"],
            })
            run_state["updated_at"] = time.time()
            if callable(emit_fn):
                emit_fn(evt)
            else:
                workspace_process_manager.emit_event(workspace_id, "agent_step", evt)

        cap_ok, cap_reason = resource_monitor.check_capacity(auto_reclaim=True)
        if not cap_ok:
            msg = build_user_facing_error("RESOURCE_EXHAUSTION", cap_reason)
            runtime_task_tracker.fail_task(run_id, "RESOURCE_EXHAUSTION", cap_reason)
            run_state["status"] = "failed"
            run_state["error"] = msg
            return {"run_id": run_id, "status": "failed", "reply": msg, "error": cap_reason}

        if not resource_monitor.try_acquire_slot(timeout=2.0):
            msg = build_user_facing_error("RESOURCE_EXHAUSTION", "Concurrent workspace tasks reached limit")
            runtime_task_tracker.fail_task(run_id, "RESOURCE_EXHAUSTION", "Concurrency limit")
            run_state["status"] = "failed"
            run_state["error"] = msg
            return {"run_id": run_id, "status": "failed", "reply": msg, "error": "Concurrency limit"}

        def _on_lifecycle_evt(ev_name: str, payload: Dict[str, Any]) -> None:
            try:
                m_name = str(payload.get("model") or "")
                purpose = str(payload.get("purpose") or "")
                is_active = ev_name.endswith("ing")
                _push(
                    ev_name.replace(".", "_"),
                    f"{ev_name}: {m_name}" + (f" ({purpose})" if purpose else ""),
                    {
                        "event": ev_name,
                        "category": "model",
                        "title": ev_name.replace(".", " ").title(),
                        "status": "running" if is_active else "completed",
                        "details": dict(payload),
                    },
                )
            except Exception:
                pass

        model_lifecycle_manager.add_event_listener(_on_lifecycle_evt)
        try:
            _push(
                "understanding_request",
                f"Understanding request and analyzing objective…",
                {"category": "agent", "title": "Understanding Request", "status": "completed", "details": {"prompt": prompt[:300]}},
            )
            _push(
                "inspecting_workspace",
                f"Inspecting workspace '{ws['name']}' and verifying project memory…",
                {"category": "workspace", "title": "Inspecting Project", "status": "running"},
            )
            mem = workspace_memory_mgr.get_memory(workspace_id, ws_root)
            targeted_ctx = project_scanner.get_targeted_context(workspace_id, ws_root, prompt, max_chars=5500)
            tools = workspace_registry.get_tools(workspace_id)
            existing_files = tools.list_files()
            run_state["files_inspected"] = existing_files[:25]
            _push(
                "workspace_inspected",
                f"Indexed {len(existing_files)} existing file(s) in '{ws['name']}'.",
                {
                    "category": "workspace",
                    "title": "Workspace Indexed",
                    "status": "completed",
                    "files_inspected": run_state["files_inspected"],
                    "details": {"file_count": len(existing_files), "files": run_state["files_inspected"][:12]},
                },
            )

            mem_ctx = (
                f"Workspace Name: {ws['name']}\n"
                f"Workspace Memory Decisions: {', '.join(mem.get('decisions', [])[-6:]) or 'None'}\n"
                f"Previously Modified Files: {', '.join(mem.get('modified_files', [])[-12:]) or 'None'}\n"
                f"Pending Tasks: {', '.join(mem.get('pending_tasks', [])[:6]) or 'None'}\n\n"
                f"{targeted_ctx}"
            )

            decision = mark_orchestrator.classify_and_route(
                user_request=prompt,
                has_workspace=True,
                always_search=always_search,
                is_voice=False,
                benchmark_mode=benchmark_mode,
            )

            if decision.route == WorkflowRoute.DIRECT_RESPONSE:
                _push("analyzing", "Answering workspace question using targeted project index…")
                eff_model = ollama_client.resolve_model(mark_orchestrator.executor_model, ["qwen3.5:4b"])
                msgs = [
                    {
                        "role": "system",
                        "content": (
                            "You are Mark, a senior AI software architect inspecting the user's project workspace. "
                            "Answer accurately from the inspected files below without inventing unseen files or code."
                        ),
                    },
                    {"role": "user", "content": f"{mem_ctx[:5000]}\n\nQuestion: {prompt}"},
                ]
                res = ollama_client.chat(
                    model=eff_model,
                    messages=msgs,
                    options={"temperature": 0.2, "num_ctx": 8192, "num_predict": 1400},
                    think=False,
                    timeout=60.0,
                    unload_after=True,
                    cancel_event=cancel_ev,
                )
                if res.error and context_exhaustion_handler.is_context_error(res.error):
                    _push("context_recovery", "Context limit approached; compacting workspace prompt context…")
                    msgs[1]["content"] = f"{targeted_ctx[:2200]}\n\nQuestion: {prompt}"
                    res = ollama_client.chat(
                        model=eff_model,
                        messages=msgs,
                        options={"temperature": 0.2, "num_ctx": 4096, "num_predict": 1000},
                        think=False,
                        timeout=60.0,
                        unload_after=True,
                        cancel_event=cancel_ev,
                    )
                reply_txt = res.text or res.error or "No response returned."
                run_state["status"] = "completed"
                runtime_task_tracker.complete_task(run_id)
                _push("completed", "Completed project analysis.", {"reply": reply_txt})
                return {
                    "run_id": run_id,
                    "status": "completed",
                    "route": decision.route.value,
                    "decision": decision.model_dump(),
                    "reply": reply_txt,
                    "files_inspected": run_state["files_inspected"],
                    "files_modified": [],
                    "memory": mem,
                }

            def _on_wf_progress(stage_or_evt: Any, msg_txt: str = "") -> None:
                if isinstance(stage_or_evt, dict):
                    evt_copy = dict(stage_or_evt)
                    st = str(evt_copy.pop("stage", "step"))
                    ms = str(evt_copy.pop("message", ""))
                    evt_copy.pop("type", None)
                    _push(st, ms, evt_copy)
                else:
                    _push(str(stage_or_evt), msg_txt)

            setattr(_on_wf_progress, "_accepts_event_dict", True)

            def _stream_cmd_fn(
                cmd_args: List[str],
                display_command: str = "",
                timeout: float = 30.0,
                task_id: str = "",
                approved: bool = False,
            ) -> Dict[str, Any]:
                return workspace_process_manager.run_sync(
                    workspace_id=workspace_id,
                    workspace_root=ws_root,
                    command=cmd_args,
                    session_id="agent_exec",
                    timeout=timeout,
                    approved=approved,
                    display_command=display_command or " ".join(str(x) for x in cmd_args),
                )

            def _on_token(tok: str) -> None:
                if callable(emit_fn):
                    emit_fn({"type": "token", "run_id": run_id, "token": tok})

            wf_out = mark_orchestrator.run_workflow(
                user_request=prompt,
                conversation_id=conv_id,
                workspace_dir=ws_root,
                project_context=mem_ctx,
                existing_files=existing_files,
                always_search=always_search,
                benchmark_mode=benchmark_mode,
                stream_callback=_on_token,
                progress_callback=_on_wf_progress,
                stream_command_fn=_stream_cmd_fn,
                cancel_event=cancel_ev,
            )

            exec_out = wf_out.get("execution") or {}
            files_after = exec_out.get("files_created") or []
            changed_now: List[str] = []
            cmd_logs: List[Dict[str, Any]] = []
            for tid, tout in (exec_out.get("completed_outputs") or {}).items():
                changed_now.extend(tout.get("files_written") or [])
                changed_now.extend(tout.get("files_modified") or [])
                cmd_logs.extend(tout.get("command_results") or [])

            changed_now = list(dict.fromkeys(changed_now))
            run_state["files_modified"] = changed_now
            run_state["commands"] = cmd_logs
            run_state["plan"] = wf_out.get("plan")
            run_state["execution"] = exec_out

            exec_status = str(exec_out.get("status", "failed" if wf_out.get("error") else "completed"))
            # Re-index workspace & update per-workspace persistent memory
            workspace_memory_mgr.record_workflow_outcome(
                workspace_id=workspace_id,
                workspace_root=ws_root,
                objective=prompt,
                files_touched=changed_now or files_after[:10],
                decisions=exec_out.get("decisions_preserved") or [],
                pending_tasks=[],
            )
            workspace_registry.record_audit(
                workspace_id,
                "agent_workflow",
                prompt[:200],
                "ok" if exec_status == "completed" else exec_status,
                {"files_modified": changed_now, "run_id": run_id},
            )

            vrep = exec_out.get("verification_report") or {}
            is_ok = (exec_status == "completed")
            run_state["status"] = exec_status
            run_state["verification"] = vrep
            run_state["reply"] = wf_out.get("reply", "")
            if is_ok:
                runtime_task_tracker.complete_task(run_id)
            else:
                runtime_task_tracker.fail_task(run_id, "WORKFLOW_INCOMPLETE", exec_out.get("error") or wf_out.get("error") or exec_status)
            _push(
                "completed" if is_ok else "completed_with_errors",
                "Workspace workflow completed cleanly." if is_ok else f"Workspace workflow finished with status '{exec_status}'.",
                {
                    "category": "summary",
                    "title": "Completed" if is_ok else f"Status: {exec_status.upper()}",
                    "status": "completed" if is_ok else "failed",
                    "files_modified": changed_now,
                    "verification": vrep,
                },
            )
            return {
                "run_id": run_id,
                "status": exec_status,
                **wf_out,
                "files_inspected": run_state["files_inspected"],
                "files_modified": changed_now,
                "commands": cmd_logs,
            }
        except Exception as exc:
            runtime_task_tracker.fail_task(run_id, "WORKER_CRASH", exc)
            run_state["status"] = "failed"
            run_state["error"] = str(exc)
            err_msg = build_user_facing_error("WORKER_CRASH", str(exc))
            _push("failed", err_msg, {"error": str(exc)})
            return {"run_id": run_id, "status": "failed", "reply": err_msg, "error": str(exc)}
        finally:
            model_lifecycle_manager.remove_event_listener(_on_lifecycle_evt)
            with self._lock:
                self._cancel_events.pop(run_id, None)
            resource_monitor.release_slot()


workspace_agent_runner = WorkspaceAgentRunner()
