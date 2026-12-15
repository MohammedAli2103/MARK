"""
Central Execution Controller & Sequential Planner-Approval Engine (Phase 2).
Executes validated DAG ExecutionPlans one task at a time with strict sequential GPU lifecycle:
  PLAN (qwen3.5:4b) -> UNLOAD -> EXECUTE 1 TASK (qwen2.5-coder:7b) -> UNLOAD
  -> INDEPENDENT VERIFICATION (deterministic) -> PLANNER REVIEW (qwen3.5:4b) -> UNLOAD
  -> APPROVED (advance) | REJECTED (correct same task, bounded) | PLAN_REVISION_REQUIRED (versioned replan)

Persists plan versions, task attempts, planner reviews, checkpoints, and resumable workflow runs
in SQLite so progress survives model unloading, context exhaustion, and backend restarts.
"""

import json
import logging
from pathlib import Path
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Set, Tuple
import uuid

from backend.code_engine.reliability import project_inspector
from backend.controller.executor import TaskExecutionResult, qwen_executor
from backend.controller.tools import WorkspaceTools
from backend.controller.verifier import work_verifier
from backend.model_router.lifecycle import model_lifecycle_manager
from backend.persistence.database import mark_db
from backend.planner.models import (
    AssignedAgent,
    ExecutionPlan,
    ExecutionTaskStatus,
    PlannedTask,
    PlannerDecisionStatus,
    PlannerReviewDecision,
    PlannerTaskType,
    TaskExecutionReport,
)
from backend.planner.planner import PlannerError, agentic_planner
from backend.research_engine.agent import research_agent
from backend.workspace.events import emit_structured_event

logger = logging.getLogger("Mark.Controller")


class ExecutionController:
    """Orchestrates sequential task execution, deterministic verification, and mandatory planner review."""

    def __init__(self, max_correction_attempts: int = 3):
        self.max_correction_attempts = max_correction_attempts

    def persist_plan(self, plan: ExecutionPlan, conversation_id: str, status: str, reason: str = "") -> None:
        now = time.time()
        with mark_db.connection() as conn:
            conn.execute(
                """
                INSERT INTO execution_plans
                (plan_id, conversation_id, user_request, plan_json, status, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(plan_id) DO UPDATE SET
                    plan_json = excluded.plan_json,
                    status = excluded.status,
                    updated_at = excluded.updated_at
                """,
                (plan.plan_id, conversation_id, plan.objective, plan.model_dump_json(), status, now, now),
            )
            for idx, t in enumerate(plan.tasks):
                # Preserve existing completed task outputs & status when updating/revising plan
                existing = conn.execute(
                    "SELECT status, outputs_json, retries, error FROM execution_tasks WHERE plan_id = ? AND task_id = ?",
                    (plan.plan_id, t.task_id),
                ).fetchone()
                if existing and existing["status"] == ExecutionTaskStatus.COMPLETED.value:
                    conn.execute(
                        "UPDATE execution_tasks SET task_order = ?, updated_at = ? WHERE plan_id = ? AND task_id = ?",
                        (idx, now, plan.plan_id, t.task_id),
                    )
                else:
                    conn.execute(
                        """
                        INSERT INTO execution_tasks
                        (task_id, plan_id, task_order, task_type, assigned_agent, status, retries,
                         dependencies_json, inputs_json, outputs_json, error, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?, 0, ?, ?, '{}', '', ?)
                        ON CONFLICT(plan_id, task_id) DO UPDATE SET
                            task_order = excluded.task_order,
                            task_type = excluded.task_type,
                            assigned_agent = excluded.assigned_agent,
                            dependencies_json = excluded.dependencies_json,
                            inputs_json = excluded.inputs_json,
                            updated_at = excluded.updated_at
                        """,
                        (
                            t.task_id,
                            plan.plan_id,
                            idx,
                            t.task_type.value,
                            t.assigned_agent.value,
                            t.status.value,
                            json.dumps(t.dependencies),
                            json.dumps({"instructions": t.instructions, "target_files": t.target_files}),
                            now,
                        ),
                    )
        mark_db.save_plan_version(
            plan_id=plan.plan_id,
            version_number=plan.plan_version,
            objective=plan.objective,
            plan_json=plan.model_dump_json(),
            reason=reason or status,
        )

    def save_checkpoint(
        self,
        plan_id: str,
        conversation_id: str,
        completed_outputs: Dict[str, Any],
        completed_ids: Set[str],
        decisions: List[str],
        workspace_dir: Optional[str] = None,
        plan_version: int = 1,
        current_task_id: str = "",
    ) -> str:
        cp_id = f"cp_{uuid.uuid4().hex[:10]}"
        state = {
            "plan_id": plan_id,
            "plan_version": plan_version,
            "current_task_id": current_task_id,
            "completed_ids": sorted(completed_ids),
            "completed_outputs": completed_outputs,
            "decisions": decisions,
            "workspace_dir": workspace_dir,
        }
        with mark_db.connection() as conn:
            conn.execute(
                """
                INSERT INTO task_checkpoints (checkpoint_id, plan_id, conversation_id, state_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (cp_id, plan_id, conversation_id, json.dumps(state), time.time()),
            )
        return cp_id

    def load_latest_checkpoint(self, plan_id: str) -> Optional[Dict[str, Any]]:
        with mark_db.connection() as conn:
            row = conn.execute(
                "SELECT checkpoint_id, state_json, created_at FROM task_checkpoints WHERE plan_id = ? ORDER BY created_at DESC LIMIT 1",
                (plan_id,),
            ).fetchone()
            if not row:
                return None
            data = json.loads(row["state_json"])
            data["checkpoint_id"] = row["checkpoint_id"]
            return data

    def load_plan(self, plan_id: str) -> Optional[ExecutionPlan]:
        with mark_db.connection() as conn:
            row = conn.execute("SELECT plan_json FROM execution_plans WHERE plan_id = ?", (plan_id,)).fetchone()
            if not row:
                return None
            return ExecutionPlan.model_validate_json(row["plan_json"])

    def _update_task_db(self, plan_id: str, task_id: str, status: str, retries: int, outputs: Dict[str, Any], error: str) -> None:
        with mark_db.connection() as conn:
            conn.execute(
                """
                UPDATE execution_tasks
                SET status = ?, retries = ?, outputs_json = ?, error = ?, updated_at = ?
                WHERE plan_id = ? AND task_id = ?
                """,
                (status, retries, json.dumps(outputs), error, time.time(), plan_id, task_id),
            )

    def execute_plan(
        self,
        plan: ExecutionPlan,
        conversation_id: str = "default",
        workspace_dir: Optional[Path] = None,
        research_context: str = "",
        simulate_failure_on_task: Optional[str] = None,
        interrupt_after_task: Optional[str] = None,
        resume_from_checkpoint: bool = False,
        progress_callback: Optional[Callable[..., None]] = None,
        stream_command_fn: Optional[Callable[..., Dict[str, Any]]] = None,
        require_planner_review: bool = True,
        cancel_event: Optional[threading.Event] = None,
        token_callback: Optional[Callable[[str], None]] = None,
        run_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Executes a validated ExecutionPlan strictly ONE task at a time:
          Execute (Coder) -> Verify (Deterministic) -> Review (Planner) -> Approve/Reject/Revise.
        """
        t0 = time.perf_counter()
        wf_run_id = run_id or f"wfr_{uuid.uuid4().hex[:10]}"

        def _tool_event_cb(evt: Dict[str, Any]) -> None:
            emit_structured_event(
                progress_callback,
                evt.get("stage", "tool_event"),
                evt.get("message", ""),
                category=evt.get("category", "file"),
                title=evt.get("title"),
                status=evt.get("status", "completed"),
                task_id=evt.get("task_id", ""),
                file_path=evt.get("file_path", ""),
                file_action=evt.get("file_action", ""),
                command=evt.get("command", ""),
                cwd=evt.get("cwd", ""),
                exit_code=evt.get("exit_code"),
                error=evt.get("error", ""),
                details=evt.get("details") or {},
            )

        tools = (
            WorkspaceTools(
                workspace_dir,
                simulate_failure_on_task=simulate_failure_on_task,
                event_callback=_tool_event_cb if progress_callback else None,
                stream_command_fn=stream_command_fn,
            )
            if workspace_dir
            else None
        )

        completed_ids: Set[str] = set()
        completed_outputs: Dict[str, Any] = {}
        decisions: List[str] = list(plan.assumptions)
        planner_reviews: List[Dict[str, Any]] = []
        retries_total = 0
        corrections_total = 0
        replan_count = 0
        replan_duration_sec = 0.0
        repeated_work_count = 0
        checkpoints_saved: List[str] = []
        total_model_calls = 0
        interrupted = False
        cancelled = False
        verification_report: Optional[Dict[str, Any]] = None
        last_error = ""

        if resume_from_checkpoint:
            cp = self.load_latest_checkpoint(plan.plan_id)
            if cp:
                completed_ids = set(cp.get("completed_ids", []))
                completed_outputs = dict(cp.get("completed_outputs", {}))
                decisions = list(cp.get("decisions", decisions))
                for t in plan.tasks:
                    if t.task_id in completed_ids:
                        t.status = ExecutionTaskStatus.COMPLETED
        else:
            self.persist_plan(plan, conversation_id, "running", reason="initial_plan")

        current_plan = plan
        task_map: Dict[str, PlannedTask] = {t.task_id: t for t in current_plan.tasks}
        mark_db.upsert_workflow_run(
            run_id=wf_run_id,
            plan_id=current_plan.plan_id,
            conversation_id=conversation_id,
            workspace_dir=str(workspace_dir or ""),
            current_task_id="",
            current_stage="starting",
            plan_version=current_plan.plan_version,
            status="running",
        )

        while len(completed_ids) < len(task_map):
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                interrupted = True
                break

            ready_tasks = [
                t for t in current_plan.tasks
                if t.task_id not in completed_ids
                and t.status != ExecutionTaskStatus.FAILED
                and all(dep in completed_ids for dep in t.dependencies)
            ]
            if not ready_tasks:
                break

            # Execute STRICTLY ONE task at a time
            task = ready_tasks[0]
            if task.task_id in completed_ids:
                repeated_work_count += 1
                continue

            mark_db.upsert_workflow_run(
                run_id=wf_run_id,
                plan_id=current_plan.plan_id,
                conversation_id=conversation_id,
                workspace_dir=str(workspace_dir or ""),
                current_task_id=task.task_id,
                current_stage="executing_task",
                plan_version=current_plan.plan_version,
                status="running",
            )

            max_corrections = int(task.metadata.get("max_corrections", self.max_correction_attempts))
            task_approved = False
            task_revised_plan = False
            attempt_num = 0

            while not task_approved and attempt_num <= max_corrections:
                if cancel_event is not None and cancel_event.is_set():
                    cancelled = True
                    interrupted = True
                    break

                attempt_num += 1
                task.status = ExecutionTaskStatus.RUNNING
                emit_structured_event(
                    progress_callback,
                    "task_started",
                    f"{task.description} (attempt {attempt_num})",
                    category="execution",
                    title=f"[{task.task_id}] {task.description}",
                    status="running",
                    task_id=task.task_id,
                    task_type=task.task_type.value,
                    target_files=task.target_files,
                    attempt=attempt_num,
                    details={
                        "task_id": task.task_id,
                        "task_type": task.task_type.value,
                        "assigned_agent": task.assigned_agent.value,
                        "target_files": task.target_files,
                        "attempt": attempt_num,
                    },
                )

                # Step 1: Execute single task (with bounded transient retry inside task)
                max_transient = 1 + (task.retry_policy.max_retries if not task.retry_policy.irreversible else 0)
                last_res = TaskExecutionResult(task_id=task.task_id, success=False, error="Not executed")
                for t_try in range(max_transient):
                    if task.task_type == PlannerTaskType.RESEARCH or task.assigned_agent == AssignedAgent.RESEARCH_AGENT:
                        dossier, r_meta = research_agent.research_sync(
                            objective=task.instructions or current_plan.objective,
                            conversation_id=conversation_id,
                            task_id=task.task_id,
                        )
                        last_res = TaskExecutionResult(
                            task_id=task.task_id,
                            success=True,
                            output_text=dossier.to_compact_context(max_chars=4000),
                            implementation_summary="Research dossier collected",
                            model_used=dossier.model_used,
                            model_calls=r_meta.get("model_calls", 0),
                        )
                        break
                    elif task.task_type == PlannerTaskType.VERIFY or task.assigned_agent == AssignedAgent.VERIFIER:
                        if tools is not None and (attempt_num > 1 or (isinstance(task.metadata, dict) and task.metadata.get("rejection_feedback"))):
                            # Stage 7 Targeted Repair: a rejected VERIFY task delegates to Qwen 2.5 Coder tool loop to repair mismatched files
                            eff_coder = qwen_executor.model
                            last_res = qwen_executor._execute_agentic_tool_task(
                                task=task,
                                tools=tools,
                                prior_outputs=completed_outputs,
                                research_context=research_context,
                                eff_model=eff_coder,
                                t0=time.perf_counter(),
                                plan=current_plan,
                                attempt=attempt_num,
                                cancel_event=cancel_event,
                                token_callback=token_callback,
                                max_steps=10,
                            )
                        else:
                            v_rep_full = work_verifier.verify_workspace(
                                user_request=current_plan.objective,
                                tools=tools,
                                candidate_summary="\n".join(
                                    str(v.get("output_text", ""))[:400] for v in completed_outputs.values()
                                ),
                                run_llm_review=True,
                                run_build_checks=True,
                            )
                            v_dict_full = v_rep_full.to_dict()
                            verification_report = v_dict_full
                            last_res = TaskExecutionResult(
                                task_id=task.task_id,
                                success=v_rep_full.passed,
                                output_text=json.dumps(v_dict_full, indent=2),
                                implementation_summary=f"Verification {'PASS' if v_rep_full.passed else 'FAIL'}",
                                error="; ".join(v_rep_full.errors),
                                model_used=v_rep_full.verifier_model_used,
                                model_calls=v_rep_full.model_calls,
                            )
                        break
                    else:
                        last_res = qwen_executor.execute_task(
                            task=task,
                            tools=tools,
                            prior_outputs=completed_outputs,
                            research_context=research_context,
                            plan=current_plan,
                            attempt=attempt_num,
                            cancel_event=cancel_event,
                            token_callback=token_callback,
                        )
                        if last_res.success:
                            break
                        if t_try + 1 < max_transient and (last_res.transient_error or task.retry_policy.retry_on_transient):
                            retries_total += 1
                            emit_structured_event(
                                progress_callback,
                                "task_retrying",
                                f"Step {task.task_id} failed ({last_res.error[:180]}); retrying…",
                                category="recovery",
                                title=f"[{task.task_id}] Retrying",
                                status="retrying",
                                task_id=task.task_id,
                                error=last_res.error,
                            )
                            time.sleep(0.1)
                            continue
                        break

                total_model_calls += last_res.model_calls

                # Step 2: Independent deterministic verification (no LLM loaded)
                task_vrep: Optional[Dict[str, Any]] = None
                if task.task_type == PlannerTaskType.ANALYZE:
                    has_ev = bool(last_res.files_inspected or last_res.inspected_evidence)
                    task_vrep = {
                        "passed": has_ev and last_res.success,
                        "deterministic_checks": [{
                            "check": "analyze_disk_evidence",
                            "status": "PASS" if has_ev else "FAIL",
                            "passed": has_ev,
                            "files_inspected": last_res.files_inspected,
                        }],
                        "errors": [] if has_ev else ["Analyze task did not inspect or record any files on disk."],
                        "warnings": [],
                        "status_summary": {"overall": "PASS" if (has_ev and last_res.success) else "FAIL"},
                    }
                    verification_report = task_vrep
                elif tools is not None and task.task_type in (
                    PlannerTaskType.WRITE_FILE,
                    PlannerTaskType.EDIT_FILE,
                    PlannerTaskType.RUN_COMMAND,
                    PlannerTaskType.VERIFY,
                ):
                    emit_structured_event(
                        progress_callback,
                        "verification_started",
                        f"Running deterministic verification for {task.task_id}…",
                        category="verification",
                        title=f"[{task.task_id}] Deterministic Verification",
                        status="running",
                        task_id=task.task_id,
                    )
                    if task.task_type == PlannerTaskType.VERIFY and verification_report is not None:
                        task_vrep = verification_report
                    else:
                        scoped_targets = (
                            list(dict.fromkeys((last_res.files_written or []) + (last_res.files_modified or []) + (task.target_files or [])))
                            if task.task_type in (PlannerTaskType.WRITE_FILE, PlannerTaskType.EDIT_FILE)
                            else None
                        )
                        remaining_targets = [
                            ft
                            for rem_t in current_plan.tasks
                            if rem_t.task_id != task.task_id and rem_t.task_id not in completed_ids and rem_t.task_type in (PlannerTaskType.WRITE_FILE, PlannerTaskType.EDIT_FILE)
                            for ft in (rem_t.target_files or [])
                        ]
                        v_rep = work_verifier.verify_workspace(
                            user_request=current_plan.objective,
                            tools=tools,
                            candidate_summary=last_res.implementation_summary or last_res.output_text[:500],
                            run_llm_review=False,
                            target_files=scoped_targets,
                            run_build_checks=(task.task_type in (PlannerTaskType.RUN_COMMAND, PlannerTaskType.VERIFY)),
                            deferred_files=remaining_targets if task.task_type in (PlannerTaskType.WRITE_FILE, PlannerTaskType.EDIT_FILE) else None,
                        )
                        task_vrep = v_rep.to_dict()
                        verification_report = task_vrep

                    emit_structured_event(
                        progress_callback,
                        "verification_complete",
                        f"Verification {task_vrep.get('status_summary', {}).get('overall', 'PASS' if task_vrep.get('passed') else 'FAIL')}",
                        category="verification",
                        title=f"[{task.task_id}] Verification {'PASS' if task_vrep.get('passed') else 'FAIL'}",
                        status="completed" if task_vrep.get("passed") else "failed",
                        task_id=task.task_id,
                        verification=task_vrep,
                        error="; ".join(task_vrep.get("errors", [])),
                        details=task_vrep,
                    )

                # Persist attempt evidence in SQLite regardless of outcome
                rep_obj = last_res.build_report(attempt=attempt_num)
                if task_vrep:
                    rep_obj.config_validation = task_vrep.get("config_validation") or None
                    rep_obj.contract_validation = task_vrep.get("contract_validation") or None
                    rep_obj.build_verification = task_vrep.get("build_verification") or None
                rep_dict = rep_obj.model_dump()
                changed_files = list(dict.fromkeys((last_res.files_written or []) + (last_res.files_modified or [])))
                mark_db.save_task_attempt(
                    attempt_id=f"{current_plan.plan_id}_{task.task_id}_a{attempt_num}_{uuid.uuid4().hex[:6]}",
                    plan_id=current_plan.plan_id,
                    plan_version=current_plan.plan_version,
                    task_id=task.task_id,
                    attempt_number=attempt_num,
                    status="executed" if last_res.success else "failed",
                    report=rep_dict,
                    verification=task_vrep,
                    files_changed=changed_files,
                    error=last_res.error,
                )

                # Step 3: Mandatory Planner Review (Qwen 3.5 4B loads -> evaluates -> unloads)
                if require_planner_review:
                    mark_db.upsert_workflow_run(
                        run_id=wf_run_id,
                        plan_id=current_plan.plan_id,
                        conversation_id=conversation_id,
                        workspace_dir=str(workspace_dir or ""),
                        current_task_id=task.task_id,
                        current_stage="planner_review",
                        plan_version=current_plan.plan_version,
                        status="awaiting_review",
                    )
                    emit_structured_event(
                        progress_callback,
                        "planner_review_started",
                        f"Planner (Qwen 3.5 4B) reviewing {task.task_id} against acceptance criteria…",
                        category="planner",
                        title=f"[{task.task_id}] Planner Review",
                        status="running",
                        task_id=task.task_id,
                    )
                    try:
                        review_dec, rev_meta = agentic_planner.review_task(
                            plan=current_plan,
                            task=task,
                            report=TaskExecutionReport(**rep_dict),
                            verification_report=task_vrep,
                            workspace_dir=workspace_dir,
                            cancel_event=cancel_event,
                        )
                        total_model_calls += rev_meta.get("model_calls", 0)
                    except PlannerError as pe:
                        if pe.category == "CANCELLED":
                            cancelled = True
                            interrupted = True
                            break
                        review_dec = PlannerReviewDecision(
                            status=PlannerDecisionStatus.REJECTED,
                            task_id=task.task_id,
                            plan_version=current_plan.plan_version,
                            summary=str(pe),
                            problems=[str(pe)],
                            required_corrections=["Resolve planner review error and retry task."],
                        )
                    det_failed = task_vrep is not None and not bool(task_vrep.get("passed", True))
                    if ((not last_res.success) or det_failed) and review_dec.status == PlannerDecisionStatus.APPROVED:
                        review_dec = PlannerReviewDecision(
                            status=PlannerDecisionStatus.REJECTED,
                            task_id=task.task_id,
                            plan_version=current_plan.plan_version,
                            summary=last_res.error or "; ".join((task_vrep or {}).get("errors", [])) or "Deterministic failure; cannot approve.",
                            problems=[last_res.error] if last_res.error else (task_vrep or {}).get("errors", ["Deterministic verification failed"]),
                            required_corrections=["Fix the execution/verification failure and produce valid output."],
                            reviewer_model=review_dec.reviewer_model,
                        )
                else:
                    # Explicit unit-test bypass mode when require_planner_review=False
                    det_ok = True if task_vrep is None else bool(task_vrep.get("passed", True))
                    ok_auto = last_res.success and det_ok
                    review_dec = PlannerReviewDecision(
                        status=PlannerDecisionStatus.APPROVED if ok_auto else PlannerDecisionStatus.REJECTED,
                        task_id=task.task_id,
                        plan_version=current_plan.plan_version,
                        summary="Deterministic execution & check passed" if ok_auto else (last_res.error or "Verification failed"),
                        problems=[] if ok_auto else ([last_res.error] if last_res.error else (task_vrep or {}).get("errors", [])),
                        required_corrections=[] if ok_auto else ["Fix execution/verification errors."],
                        reviewer_model="deterministic_bypass",
                    )

                rev_dict = review_dec.model_dump()
                planner_reviews.append(rev_dict)
                mark_db.save_planner_review(
                    review_id=f"rev_{uuid.uuid4().hex[:10]}",
                    plan_id=current_plan.plan_id,
                    plan_version=current_plan.plan_version,
                    task_id=task.task_id,
                    attempt_number=attempt_num,
                    decision=review_dec.status.value,
                    decision_data=rev_dict,
                    reviewer_model=review_dec.reviewer_model,
                )

                if review_dec.status == PlannerDecisionStatus.APPROVED:
                    task_approved = True
                    task.status = ExecutionTaskStatus.COMPLETED
                    completed_ids.add(task.task_id)
                    out_dict = last_res.to_dict()
                    out_dict["planner_review"] = rev_dict
                    completed_outputs[task.task_id] = out_dict

                    emit_structured_event(
                        progress_callback,
                        "task_completed",
                        f"Approved & completed {task.task_id}: {task.description}",
                        category="execution",
                        title=f"[{task.task_id}] Approved ({round(last_res.duration_sec, 2)}s)",
                        status="completed",
                        task_id=task.task_id,
                        duration_sec=round(last_res.duration_sec, 3),
                        files_written=last_res.files_written,
                        files_modified=last_res.files_modified,
                        details={
                            "task_id": task.task_id,
                            "review": rev_dict,
                            "files_written": last_res.files_written,
                            "files_modified": last_res.files_modified,
                            "commands": [c.get("command") for c in last_res.command_results],
                        },
                    )
                    self._update_task_db(current_plan.plan_id, task.task_id, "completed", attempt_num - 1, out_dict, "")
                    cp_id = self.save_checkpoint(
                        current_plan.plan_id,
                        conversation_id,
                        completed_outputs,
                        completed_ids,
                        decisions,
                        str(workspace_dir) if workspace_dir else None,
                        plan_version=current_plan.plan_version,
                        current_task_id=task.task_id,
                    )
                    checkpoints_saved.append(cp_id)
                    if interrupt_after_task and task.task_id == interrupt_after_task:
                        interrupted = True
                    break

                if review_dec.status == PlannerDecisionStatus.PLAN_REVISION_REQUIRED and replan_count < 1:
                    t_rep = time.perf_counter()
                    replan_count += 1
                    try:
                        current_plan = agentic_planner.apply_plan_revision(
                            current_plan, review_dec, sorted(completed_ids), cancel_event=cancel_event
                        )[0]
                        replan_duration_sec += time.perf_counter() - t_rep
                        task_map = {t.task_id: t for t in current_plan.tasks}
                        self.persist_plan(current_plan, conversation_id, "replanned", reason=review_dec.revision_reason or review_dec.summary)
                        emit_structured_event(
                            progress_callback,
                            "plan_revised",
                            f"Plan revised to v{current_plan.plan_version}: {review_dec.revision_reason or review_dec.summary}",
                            category="planner",
                            title=f"Plan Revised (v{current_plan.plan_version})",
                            status="running",
                            plan=current_plan.model_dump(),
                        )
                        task_revised_plan = True
                        break
                    except Exception as rev_exc:
                        last_error = str(rev_exc)

                # REJECTED -> send back to coder for the SAME task if attempts remain
                corrections_total += 1
                last_error = "; ".join(review_dec.problems) or last_res.error or review_dec.summary
                task.status = ExecutionTaskStatus.REJECTED
                task.metadata["rejection_feedback"] = {
                    "attempt": attempt_num,
                    "summary": review_dec.summary,
                    "problems": review_dec.problems,
                    "required_corrections": review_dec.required_corrections,
                    "relevant_files": review_dec.relevant_files,
                    "additional_tests_required": review_dec.additional_tests_required,
                }
                emit_structured_event(
                    progress_callback,
                    "task_rejected",
                    f"Planner rejected {task.task_id} (attempt {attempt_num}): {last_error[:240]}",
                    category="recovery",
                    title=f"[{task.task_id}] Rejected — Correction Required",
                    status="retrying" if attempt_num <= max_corrections else "failed",
                    task_id=task.task_id,
                    error=last_error,
                    details=rev_dict,
                )

            if interrupted:
                break
            if task_revised_plan:
                continue

            if not task_approved:
                # Exhausted correction attempts without planner approval -> fail task cleanly, do NOT advance
                task.status = ExecutionTaskStatus.FAILED
                self._update_task_db(
                    current_plan.plan_id,
                    task.task_id,
                    "failed",
                    attempt_num,
                    last_res.to_dict(),
                    last_error,
                )
                emit_structured_event(
                    progress_callback,
                    "task_failed",
                    f"Step {task.task_id} failed after {attempt_num} attempt(s): {last_error}",
                    category="error",
                    title=f"[{task.task_id}] Failed",
                    status="failed",
                    task_id=task.task_id,
                    error=last_error,
                )
                # Legacy bounded recovery hook ONLY if caller explicitly opted out of planner review & task allows replan
                if (not require_planner_review) and task.retry_policy.allow_replan and replan_count < 1:
                    t_rep = time.perf_counter()
                    replan_count += 1
                    current_plan = agentic_planner.replan_on_failure(current_plan, task, last_error, completed_outputs)
                    replan_duration_sec += time.perf_counter() - t_rep
                    task_map = {t.task_id: t for t in current_plan.tasks}
                    self.persist_plan(current_plan, conversation_id, "replanned", reason=last_error[:120])
                    continue
                break

        if cancelled:
            final_status = "cancelled"
        elif interrupted:
            final_status = "interrupted"
        elif len(completed_ids) == len(task_map):
            final_status = "completed"
        else:
            final_status = "partial_failure" if completed_ids else "failed"

        self.persist_plan(current_plan, conversation_id, final_status, reason=final_status)
        mark_db.upsert_workflow_run(
            run_id=wf_run_id,
            plan_id=current_plan.plan_id,
            conversation_id=conversation_id,
            workspace_dir=str(workspace_dir or ""),
            current_task_id="",
            current_stage=final_status,
            plan_version=current_plan.plan_version,
            status=final_status,
            error=last_error if final_status in ("failed", "partial_failure") else "",
        )

        # Ensure GPU is left clean after workflow ends
        try:
            model_lifecycle_manager.recover_stale_state()
        except Exception:
            pass

        files_created = tools.list_files() if tools else []
        return {
            "run_id": wf_run_id,
            "plan_id": current_plan.plan_id,
            "plan_version": current_plan.plan_version,
            "status": final_status,
            "interrupted": interrupted,
            "cancelled": cancelled,
            "completed_tasks": sorted(completed_ids),
            "completed_count": len(completed_ids),
            "total_tasks": len(task_map),
            "completed_outputs": completed_outputs,
            "planner_reviews": planner_reviews,
            "verification_report": verification_report,
            "files_created": files_created,
            "checkpoints_saved": checkpoints_saved,
            "decisions_preserved": decisions,
            "retries": retries_total,
            "corrections": corrections_total,
            "replan_count": replan_count,
            "replan_duration_sec": round(replan_duration_sec, 4),
            "repeated_work_count": repeated_work_count,
            "model_calls": total_model_calls,
            "error": last_error if final_status not in ("completed", "interrupted") else "",
            "elapsed_sec": round(time.perf_counter() - t0, 4),
        }


execution_controller = ExecutionController()
