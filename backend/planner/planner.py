"""
Agentic Planner & Task-Level Reviewer Implementation (Phase 2).
Uses local Ollama Qwen 3.5 4B sequentially via ModelLifecycleManager (zero inference cost,
no Gemini dependency). Inspects the workspace before planning, validates structured DAG plans,
and reviews every executed task against the original plan and deterministic evidence.
"""

import json
import logging
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
import uuid

from backend.code_engine.reliability import project_inspector
from backend.model_router.lifecycle import ModelLifecycleError, model_lifecycle_manager
from backend.planner.models import (
    AssignedAgent,
    ExecutionPlan,
    ExecutionTaskStatus,
    PlannedTask,
    PlannerDecisionStatus,
    PlannerReviewDecision,
    PlannerTaskType,
    RetryPolicy,
    TaskExecutionReport,
)
from backend.providers.llm_clients import ollama_client
from backend.research_engine.models import ResearchDossier
from backend.workspace.git_ops import workspace_git_manager
from backend.workspace.scanner import project_scanner

logger = logging.getLogger("Mark.Planner")


class PlannerError(RuntimeError):
    """Raised when Qwen 3.5 4B planning or review fails and cannot be recovered."""

    def __init__(self, message: str, category: str = "PLANNER_ERROR"):
        super().__init__(message)
        self.category = category


class AgenticPlanner:
    """Qwen 3.5 4B planner & task-level reviewer with strict DAG validation."""

    def __init__(self):
        self.model = os.environ.get("PLANNER_MODEL", model_lifecycle_manager.planner_model).strip() or "qwen3.5:4b"

    def _inspect_workspace_snapshot(
        self,
        workspace_dir: Optional[str],
        user_request: str,
        existing_files: Optional[List[str]] = None,
    ) -> Tuple[str, List[str]]:
        """Inspects existing project architecture, manifests, and relevant files before planning."""
        if not workspace_dir:
            return "No local workspace attached (advisory/plan-only context).", list(existing_files or [])

        ws_path = Path(workspace_dir)
        if not ws_path.is_dir():
            return f"Workspace directory does not exist yet: {workspace_dir}", list(existing_files or [])

        skip_dirs = {".git", "node_modules", ".venv", "venv", "__pycache__", ".pytest_cache", "dist", "build"}
        discovered: List[str] = []
        for p in sorted(ws_path.rglob("*")):
            try:
                rel = p.relative_to(ws_path)
            except ValueError:
                continue
            if any(part in skip_dirs for part in rel.parts):
                continue
            if p.is_file():
                discovered.append(str(rel).replace("\\", "/"))
            if len(discovered) >= 120:
                break

        files_list = discovered or list(existing_files or [])
        if not files_list:
            return f"Workspace '{ws_path.name}' is currently empty (greenfield project).", []

        terms = set(re.findall(r"[a-zA-Z_]\w{2,}", user_request.lower()))
        priority_names = {
            "package.json", "vite.config.js", "vite.config.ts", "tsconfig.json",
            "requirements.txt", "pyproject.toml", "index.html", "app.py", "main.py",
            "src/main.jsx", "src/main.tsx", "src/App.jsx", "src/App.tsx",
        }
        scored: List[Tuple[int, str]] = []
        for rel in files_list:
            score = 5 if rel in priority_names or Path(rel).name in priority_names else 0
            low_r = rel.lower()
            for t in terms:
                if t in low_r:
                    score += 3
            scored.append((score, rel))
        scored.sort(key=lambda x: (-x[0], x[1]))

        lines = [
            f"Workspace Root Name: {ws_path.name}",
            f"Total Non-Ignored Files ({len(files_list)}): {', '.join(files_list[:45])}",
        ]
        proj_rep = project_inspector.inspect_project(ws_path)
        compact_intel = project_inspector.format_compact_summary(proj_rep, max_chars=2600)
        if compact_intel:
            lines.append(f"Project Intelligence:\n{compact_intel}")
        git_st = workspace_git_manager.get_status(ws_path)
        if git_st.get("is_repo"):
            lines.append(f"Git Branch: {git_st.get('branch')} | Clean: {git_st.get('clean')}")

        budget = 4200
        used = sum(len(x) for x in lines)
        for _, rel in scored[:8]:
            if used >= budget:
                break
            fp = ws_path / rel
            try:
                if fp.is_file() and fp.stat().st_size <= 200_000:
                    snippet = fp.read_text(encoding="utf-8", errors="replace")[:900]
                    blk = f"\n--- {rel} ---\n{snippet}"
                    if used + len(blk) <= budget + 400:
                        lines.append(blk)
                        used += len(blk)
            except Exception:
                continue

        return "\n".join(lines), files_list

    def create_plan(
        self,
        user_request: str,
        research_dossier: Optional[ResearchDossier] = None,
        conversation_context: str = "",
        workspace_dir: Optional[str] = None,
        available_tools: Optional[List[str]] = None,
        existing_files: Optional[List[str]] = None,
        force_local: bool = True,
        cancel_event: Optional[threading.Event] = None,
        plan_id: Optional[str] = None,
        plan_version: int = 1,
    ) -> Tuple[ExecutionPlan, Dict[str, Any]]:
        """
        Generates and validates a structured DAG ExecutionPlan using local Qwen 3.5 4B.
        Unloads Qwen 3.5 4B cleanly on completion. Never substitutes dummy plans on failure.
        """
        t0 = time.perf_counter()
        pid = plan_id or f"plan_{uuid.uuid4().hex[:10]}"
        tools_str = ", ".join(
            available_tools
            or ["read_file", "write_file", "edit_file", "delete_file", "list_files", "search_text", "run_command", "verify"]
        )
        dossier_ctx = research_dossier.to_compact_context(max_chars=3500) if research_dossier else "None"
        proj_intel = project_inspector.inspect_project(Path(workspace_dir)) if workspace_dir else {"exists": False}
        ws_snapshot, discovered_files = self._inspect_workspace_snapshot(workspace_dir, user_request, existing_files)
        eff_model = ollama_client.resolve_model(self.model, ["qwen3.5:4b"])

        is_plan_only_request = bool(
            not workspace_dir
            and re.search(r"\b(?:implementation\s+plan|project\s+plan|complete\s+plan|roadmap|system\s+design\s+plan)\b", user_request.lower())
        )
        is_existing_project = bool(discovered_files)

        sys_prompt = (
            "You are Mark's Software Architect & Planner (Qwen 3.5 4B). "
            "Your ONLY job is to analyze the user's request and existing project, and output a valid JSON execution plan.\n"
            "Do NOT write full application source code in the plan.\n\n"
            "Rules:\n"
            "1. Identify project technologies, architecture, existing files to preserve, new files needed, risks, and expected outcome.\n"
            "2. Break work into logical, ordered, single-focus tasks (typically 2 to 6 tasks; avoid tiny trivial tasks).\n"
            "3. Every task MUST have explicit interface contracts:\n"
            "   - task_id ('t1', 't2', ...), description, objective\n"
            "   - task_type: write_file | edit_file | run_command | verify | design | analyze | research | synthesize\n"
            "   - assigned_agent: qwen_executor (for write_file/edit_file/run_command/analyze) | verifier (for verify) | planner | research_agent\n"
            "   - dependencies: list of prior task_ids\n"
            "   - relevant_files / files_to_read: existing files to inspect before acting\n"
            "   - files_to_create, files_to_modify, target_files: explicit workspace-relative files (keep <= 4 files per task)\n"
            "   - expected_imports, expected_exports, required_dependencies: exact symbols/packages matching Project Intelligence (never invent nonexistent exports or signatures!)\n"
            "   - instructions, expected_outputs, success_criteria, verification_procedure\n"
            "4. For run_command tasks, include \"commands\": [\"exact cli command\", ...] with real shell commands only (e.g., \"npm install\", \"npm run build\", \"python -m unittest test_students.py\"). Never put prose sentences in commands. Never schedule run_command as the first task in an empty workspace — always create package.json/source files via write_file first.\n"
            "5. When modifying an existing project, prefer edit_file/write_file targeting the actual existing files rather than overwriting unrelated files or inventing test_app_module.py. Always use clean relative POSIX paths (e.g., 'index.html', 'src/App.jsx'), never absolute filesystem paths. Keep every component/import inside declared files or existing workspace files.\n"
            "6. For vanilla HTML/CSS/JS websites: create index.html, styles.css, and script.js only — do NOT create package.json or React files unless requested.\n"
            "7. For React/Vite apps: ALWAYS create package.json (including react, react-dom, vite, AND @vitejs/plugin-react if vite.config.js imports it!), vite.config.js, index.html, src/main.jsx, components/styles first via write_file (do NOT run npm create/init), then run npm install and npm run build in a later run_command task.\n"
            "8. For Python apps: include runnable module(s) plus a unittest/test file and a run_command task executing python -m unittest or python test_*.py.\n"
            "9. Do NOT include a separate final 'verify' task if each coding task already ends with deterministic verification, OR include at most one 'verify' task at the end.\n"
            "10. Return ONLY valid JSON matching this schema:\n"
            "{\n"
            '  "plan_summary": "...",\n'
            '  "project_architecture": "...",\n'
            '  "technologies": ["..."],\n'
            '  "risks": ["..."],\n'
            '  "expected_outcome": "...",\n'
            '  "assumptions": ["..."],\n'
            '  "tasks": [\n'
            "    {\n"
            '      "task_id": "t1",\n'
            '      "description": "...",\n'
            '      "objective": "...",\n'
            '      "task_type": "write_file",\n'
            '      "assigned_agent": "qwen_executor",\n'
            '      "dependencies": [],\n'
            '      "relevant_files": [],\n'
            '      "files_to_read": [],\n'
            '      "files_to_create": ["..."],\n'
            '      "files_to_modify": [],\n'
            '      "target_files": ["..."],\n'
            '      "expected_imports": [],\n'
            '      "expected_exports": [],\n'
            '      "required_dependencies": [],\n'
            '      "instructions": "...",\n'
            '      "expected_outputs": ["..."],\n'
            '      "success_criteria": "...",\n'
            '      "verification_procedure": "...",\n'
            '      "commands": []\n'
            "    }\n"
            "  ]\n"
            "}"
        )

        user_prompt = (
            f"Original User Request:\n{user_request}\n\n"
            f"Workspace Mode: {'Existing Project' if is_existing_project else ('New Empty Workspace Project' if workspace_dir else 'Plan Only')}\n"
            f"Path Convention: Relative POSIX paths inside workspace only (e.g., index.html, src/App.jsx, test_students.py). Do NOT include drive letters or temp directory paths.\n"
            f"Available Tools: {tools_str}\n\n"
            f"Inspected Project Snapshot:\n{ws_snapshot}\n\n"
            f"Conversation / Project Context:\n{conversation_context[:2000] or 'None'}\n\n"
            f"Research Context:\n{dossier_ctx}"
        )
        if is_plan_only_request:
            user_prompt += "\nNote: User requested an architecture/implementation plan only (no workspace writes required)."
        else:
            user_prompt += "\nNote: This is an executable workspace coding request. You MUST include concrete write_file / edit_file tasks producing the actual deliverables."

        model_calls = 0
        last_error = ""
        parsed_plan: Optional[ExecutionPlan] = None
        llm_meta: Dict[str, Any] = {}

        with model_lifecycle_manager.use_model(
            model_name=eff_model,
            purpose="planning",
            num_ctx=12288,
            keep_alive="2m",
            unload_after=True,
            cancel_event=cancel_event,
        ) as lease:
            messages = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_prompt},
            ]
            for attempt in range(3):
                res = ollama_client.chat(
                    model=eff_model,
                    messages=messages,
                    options={"temperature": 0.1, "num_ctx": 12288, "num_predict": 4096},
                    think=False,
                    json_format=True,
                    timeout=120.0,
                    unload_after=False,
                    cancel_event=cancel_event,
                )
                model_calls += 1
                llm_meta = res.to_meta()
                if res.cancelled:
                    raise PlannerError("Planning cancelled by user.", category="CANCELLED")
                if res.error:
                    last_error = f"Planner model error: {res.error}"
                    logger.warning(f"[Planner] Attempt {attempt + 1} failed: {last_error}")
                    continue

                candidate, parse_err = self._parse_and_validate_json(
                    raw_text=res.text,
                    plan_id=pid,
                    plan_version=plan_version,
                    objective=user_request,
                    model_used=res.model_used,
                    require_executable_tasks=(bool(workspace_dir) and not is_plan_only_request),
                    workspace_dir=workspace_dir,
                    is_existing_project=is_existing_project,
                )
                if candidate is not None:
                    parsed_plan = candidate
                    break

                last_error = parse_err or "Invalid planner JSON output"
                logger.warning(f"[Planner] Attempt {attempt + 1} validation issue: {last_error}")
                # Ask Qwen 3.5 4B to repair its JSON plan once
                messages = [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_prompt},
                    {"role": "assistant", "content": res.text[:2500]},
                    {
                        "role": "user",
                        "content": (
                            f"Your previous JSON plan failed validation: {last_error}\n"
                            "Return ONLY a corrected valid JSON plan fulfilling the exact schema and original request."
                        ),
                    },
                ]

        if parsed_plan is None:
            raise PlannerError(
                f"Qwen 3.5 4B failed to generate a valid structured execution plan: {last_error}",
                category="PLANNING_FAILED",
            )

        return parsed_plan, {
            "model_calls": model_calls,
            "duration_sec": round(time.perf_counter() - t0, 4),
            "llm_meta": llm_meta,
            "lifecycle": lease.to_dict(),
            "project_inspection": proj_intel,
        }

    def review_task(
        self,
        plan: ExecutionPlan,
        task: PlannedTask,
        report: TaskExecutionReport,
        verification_report: Optional[Dict[str, Any]],
        workspace_dir: Optional[Path] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Tuple[PlannerReviewDecision, Dict[str, Any]]:
        """
        Loads Qwen 3.5 4B sequentially to review an executed task against the original plan,
        actual files changed, git diff, execution report, and deterministic verification evidence.
        Mandatory rule: cannot APPROVE if deterministic verification failed.
        """
        t0 = time.perf_counter()
        eff_model = ollama_client.resolve_model(self.model, ["qwen3.5:4b"])

        # Collect actual changed file contents & git diff evidence from disk
        changed_files = list(dict.fromkeys((report.files_created or []) + (report.files_modified or [])))
        file_evidence_blocks: List[str] = []
        if workspace_dir:
            ws_dir = Path(workspace_dir) if not isinstance(workspace_dir, Path) else workspace_dir
            if ws_dir.is_dir():
                ev_budget = 16000
                ev_used = 0
                for rel in (changed_files or task.target_files)[:6]:
                    if ev_used >= ev_budget:
                        break
                    norm_rel = self._normalize_rel_path(rel, ws_dir)
                    fp = ws_dir / norm_rel
                    if fp.is_file():
                        try:
                            txt = fp.read_text(encoding="utf-8", errors="replace")
                            cap = min(6500, max(1800, ev_budget - ev_used))
                            shown = txt[:cap]
                            eof_note = (
                                "[FULL FILE SHOWN - EOF REACHED]"
                                if len(txt) <= cap
                                else f"[EXCERPT SHOWN: {cap}/{len(txt)} chars; {len(txt) - cap} chars omitted due to prompt budget]"
                            )
                            blk = f"--- DISK FILE `{norm_rel}` ({len(txt)} chars, {len(txt.splitlines())} lines) {eof_note} ---\n{shown}"
                            file_evidence_blocks.append(blk)
                            ev_used += len(blk)
                        except Exception as exc:
                            file_evidence_blocks.append(f"--- DISK FILE `{norm_rel}` read error: {exc} ---")
                    else:
                        file_evidence_blocks.append(f"--- DISK FILE `{norm_rel}` MISSING ON DISK ---")

        git_diff_text = ""
        if workspace_dir and workspace_dir.is_dir():
            gst = workspace_git_manager.get_status(workspace_dir)
            if gst.get("is_repo"):
                gdiff = workspace_git_manager.get_diff(workspace_dir)
                git_diff_text = (gdiff.get("diff") or "")[:1800]

        v_passed = bool((verification_report or {}).get("passed", True))
        v_errors = (verification_report or {}).get("errors") or []
        v_checks = (verification_report or {}).get("deterministic_checks") or []

        # Hard deterministic gate (Stage 6 & Stage 8): analyze tasks MUST have real disk inspection evidence
        if task.task_type == PlannerTaskType.ANALYZE and not (report.files_inspected or report.inspected_evidence):
            decision = PlannerReviewDecision(
                status=PlannerDecisionStatus.REJECTED,
                task_id=task.task_id,
                plan_version=plan.plan_version,
                summary=f"Task {task.task_id} rejected: analyze task recorded zero inspected files/evidence on disk.",
                problems=["Analyze task failed to read/record any workspace file contents or inspection evidence."],
                evidence=["report.files_inspected=[]", "report.inspected_evidence=[]"],
                required_corrections=["Read the target/relevant files from disk using WorkspaceTools and attach real evidence."],
                relevant_files=task.files_to_read or task.relevant_files or task.target_files,
                reviewer_model="deterministic_gate+qwen3.5:4b",
                duration_sec=round(time.perf_counter() - t0, 4),
            )
            return decision, {"model_calls": 0, "deterministic_gate": True}

        if not file_evidence_blocks and report.inspected_evidence:
            for item in report.inspected_evidence[:6]:
                if isinstance(item, dict) and item.get("path"):
                    file_evidence_blocks.append(
                        f"--- INSPECTED EVIDENCE `{item['path']}` ({item.get('chars', '?')} chars) ---\n{str(item.get('excerpt', ''))[:3000]}"
                    )

        # Hard deterministic gate (Part 7 / Stage 8): failed execution or failed mandatory verification CANNOT be approved
        if not report.success:
            decision = PlannerReviewDecision(
                status=PlannerDecisionStatus.REJECTED,
                task_id=task.task_id,
                plan_version=plan.plan_version,
                summary=f"Task {task.task_id} rejected automatically because coder execution failed.",
                problems=[report.error or "Coder execution reported failure."],
                evidence=[f"execution_report.success=False", f"error={report.error}"],
                required_corrections=[f"Fix execution failure in {task.task_id}: {report.error or 'check error logs'}"],
                relevant_files=changed_files or task.target_files,
                reviewer_model="deterministic_gate+qwen3.5:4b",
                duration_sec=round(time.perf_counter() - t0, 4),
            )
            return decision, {"model_calls": 0, "deterministic_gate": True}

        if verification_report is not None and not v_passed:
            decision = PlannerReviewDecision(
                status=PlannerDecisionStatus.REJECTED,
                task_id=task.task_id,
                plan_version=plan.plan_version,
                summary=f"Task {task.task_id} rejected because deterministic verification checks failed.",
                problems=[str(e) for e in v_errors] or ["One or more deterministic verification checks failed."],
                evidence=[json.dumps(v_checks)[:1200]],
                required_corrections=[
                    f"Resolve all verification failures: {'; '.join(str(e) for e in v_errors[:5])}"
                ],
                relevant_files=changed_files or task.target_files,
                additional_tests_required=["Re-run failed deterministic verification checks and confirm PASS."],
                reviewer_model="deterministic_gate+qwen3.5:4b",
                duration_sec=round(time.perf_counter() - t0, 4),
            )
            return decision, {"model_calls": 0, "deterministic_gate": True}

        sys_prompt = (
            "You are Mark's Task-Level Planner Reviewer (Qwen 3.5 4B). "
            "Do NOT trust the coder's summary alone. Evaluate the ACTUAL files on disk, diffs, commands, and verification results "
            "against the original user objective and task acceptance criteria.\n"
            "IMPORTANT FOR `run_command` / `verify` TASKS: Build/test/verify tasks do NOT normally create or modify source files "
            "(only `dist/` artifacts). If `commands_executed` succeeded (exit_code == 0), `build_verification` passed (`dist_produced == True` when building Vite/React), "
            "and `Deterministic Verification Report.passed` is True, mark as APPROVED even when `files_created`/`files_modified` is empty.\n"
            "Return ONLY valid JSON with one of three statuses:\n"
            '- "APPROVED": Implementation satisfies acceptance criteria, files exist and are non-trivial (or command/build succeeded for run_command/verify), no unrelated breakage, verification is sufficient.\n'
            '- "REJECTED": Missing functionality, placeholders/TODOs/stubs, incomplete files, wrong paths, mismatched HTML/CSS/JS selectors or exports, or verification gaps.\n'
            '- "PLAN_REVISION_REQUIRED": Only if a concrete technical discovery makes the original plan unworkable.\n\n'
            "JSON Schema:\n"
            "{\n"
            '  "status": "APPROVED|REJECTED|PLAN_REVISION_REQUIRED",\n'
            '  "summary": "...",\n'
            '  "problems": ["..."],\n'
            '  "evidence": ["..."],\n'
            '  "required_corrections": ["..."],\n'
            '  "relevant_files": ["..."],\n'
            '  "additional_tests_required": ["..."],\n'
            '  "revision_reason": "",\n'
            '  "affected_task_ids": []\n'
            "}"
        )

        cmd_ev = [
            {
                "command": c.get("command"),
                "exit_code": c.get("exit_code"),
                "stdout": str(c.get("stdout") or "")[-400:],
                "stderr": str(c.get("stderr") or "")[-400:],
            }
            for c in (report.commands_executed or [])[-5:]
        ]
        review_prompt = (
            f"1. Original Project Objective:\n{plan.objective}\n\n"
            f"2. Plan Summary (v{plan.plan_version}): {plan.plan_summary}\n"
            f"3. Current Task ({task.task_id} / {task.task_type.value}):\n"
            f"   Description: {task.description}\n"
            f"   Instructions: {task.instructions}\n"
            f"   Target Files: {task.target_files}\n"
            f"   Acceptance Criteria: {task.success_criteria}\n\n"
            f"4. Actual Files Created/Modified: {changed_files}\n"
            f"5. Commands Executed & Build Verification: {json.dumps({'commands': cmd_ev, 'build_verification': (verification_report or {}).get('build_verification')}, indent=2)[:1500]}\n"
            f"6. Coder Execution Report:\n{report.model_dump_json(indent=2)[:1500]}\n\n"
            f"7. Deterministic Verification Report:\n{json.dumps(verification_report or {}, indent=2)[:2000]}\n\n"
            f"8. Actual File Contents Inspected on Disk:\n" + ("\n".join(file_evidence_blocks) or "No file contents.") + "\n\n"
            + (f"9. Git Diff:\n{git_diff_text}\n" if git_diff_text else "")
        )

        model_calls = 0
        parsed_decision: Optional[PlannerReviewDecision] = None
        last_err = ""
        llm_meta: Dict[str, Any] = {}

        with model_lifecycle_manager.use_model(
            model_name=eff_model,
            purpose=f"planner_review:{task.task_id}",
            num_ctx=12288,
            keep_alive="2m",
            unload_after=True,
            cancel_event=cancel_event,
        ) as lease:
            res = ollama_client.chat(
                model=eff_model,
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": review_prompt},
                ],
                options={"temperature": 0.1, "num_ctx": 12288, "num_predict": 900},
                think=False,
                json_format=True,
                timeout=60.0,
                unload_after=False,
                cancel_event=cancel_event,
            )
            model_calls += 1
            llm_meta = res.to_meta()
            if res.cancelled:
                raise PlannerError("Planner review cancelled by user.", category="CANCELLED")
            if res.error:
                last_err = res.error
            else:
                parsed_decision = self._parse_review_json(
                    raw_text=res.text,
                    task_id=task.task_id,
                    plan_version=plan.plan_version,
                    reviewer_model=res.model_used,
                    duration_sec=time.perf_counter() - t0,
                )
                if parsed_decision is None:
                    last_err = f"Malformed planner review JSON: {res.text[:250]}"

        if parsed_decision is None:
            # Fail safely as REJECTED (never auto-approve on malformed/failed reviewer response)
            parsed_decision = PlannerReviewDecision(
                status=PlannerDecisionStatus.REJECTED,
                task_id=task.task_id,
                plan_version=plan.plan_version,
                summary=f"Planner review could not validate completion of {task.task_id}: {last_err}",
                problems=[last_err or "Reviewer returned invalid output"],
                required_corrections=["Verify outputs and re-submit structured implementation for review."],
                relevant_files=changed_files or task.target_files,
                reviewer_model=f"ollama:{eff_model}",
                duration_sec=round(time.perf_counter() - t0, 4),
            )

        # Deterministic post-check: if WRITE_FILE/EDIT_FILE produced zero files on disk, cannot approve
        if (
            parsed_decision.status == PlannerDecisionStatus.APPROVED
            and task.task_type in (PlannerTaskType.WRITE_FILE, PlannerTaskType.EDIT_FILE)
            and workspace_dir is not None
        ):
            expected_on_disk = [f for f in (changed_files or task.target_files) if (workspace_dir / f).is_file()]
            if not expected_on_disk:
                parsed_decision.status = PlannerDecisionStatus.REJECTED
                parsed_decision.problems.append("Target file(s) missing on disk despite coder claim.")
                parsed_decision.required_corrections.append(f"Actually write target files: {task.target_files}")

        return parsed_decision, {
            "model_calls": model_calls,
            "llm_meta": llm_meta,
            "lifecycle": lease.to_dict(),
        }

    def apply_plan_revision(
        self,
        original_plan: ExecutionPlan,
        review_decision: PlannerReviewDecision,
        completed_ids: List[str],
        cancel_event: Optional[threading.Event] = None,
    ) -> Tuple[ExecutionPlan, Dict[str, Any]]:
        """Creates a new versioned ExecutionPlan preserving previously approved tasks."""
        t0 = time.perf_counter()
        eff_model = ollama_client.resolve_model(self.model, ["qwen3.5:4b"])
        preserved = [t for t in original_plan.tasks if t.task_id in set(completed_ids)]
        remaining = [t for t in original_plan.tasks if t.task_id not in set(completed_ids)]

        sys_prompt = (
            "You are Mark's Planner (Qwen 3.5 4B). Revise the remaining unfinished tasks of the plan while "
            "preserving all already-approved tasks unchanged. Return JSON ONLY: "
            '{"plan_summary": "...", "tasks": [...]}'
        )
        user_prompt = (
            f"Objective: {original_plan.objective}\n"
            f"Revision Reason: {review_decision.revision_reason or review_decision.summary}\n"
            f"Approved Tasks (DO NOT modify IDs): {[t.task_id for t in preserved]}\n"
            f"Remaining Tasks to Revise: {json.dumps([t.model_dump() for t in remaining], indent=2)[:2500]}"
        )

        revised_plan: Optional[ExecutionPlan] = None
        last_err = ""
        with model_lifecycle_manager.use_model(
            model_name=eff_model,
            purpose="plan_revision",
            num_ctx=8192,
            keep_alive="2m",
            unload_after=True,
            cancel_event=cancel_event,
        ):
            res = ollama_client.chat(
                model=eff_model,
                messages=[{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}],
                options={"temperature": 0.1, "num_ctx": 8192, "num_predict": 1800},
                think=False,
                json_format=True,
                timeout=60.0,
                unload_after=False,
                cancel_event=cancel_event,
            )
            if not res.error and res.text:
                cand, err = self._parse_and_validate_json(
                    raw_text=res.text,
                    plan_id=original_plan.plan_id,
                    plan_version=original_plan.plan_version + 1,
                    objective=original_plan.objective,
                    model_used=res.model_used,
                    require_executable_tasks=False,
                )
                if cand is not None:
                    # Merge preserved approved tasks + revised remaining tasks cleanly
                    rev_only = [t for t in cand.tasks if t.task_id not in set(completed_ids)]
                    merged = preserved + rev_only
                    try:
                        revised_plan = original_plan.model_copy(
                            update={
                                "plan_version": original_plan.plan_version + 1,
                                "plan_summary": cand.plan_summary or f"Revised v{original_plan.plan_version + 1}",
                                "tasks": merged,
                            }
                        )
                    except Exception as merge_exc:
                        last_err = str(merge_exc)
                else:
                    last_err = err

        if revised_plan is None:
            raise PlannerError(f"Plan revision failed: {last_err}", category="PLAN_REVISION_FAILED")

        return revised_plan, {"model_calls": 1, "duration_sec": round(time.perf_counter() - t0, 4)}

    def replan_on_failure(
        self,
        original_plan: ExecutionPlan,
        failed_task: PlannedTask,
        error_message: str,
        completed_outputs: Dict[str, Any],
    ) -> ExecutionPlan:
        """Creates a bounded diagnosis + recovery plan version preserving completed tasks."""
        new_tasks: List[PlannedTask] = []
        for t in original_plan.tasks:
            if t.task_id == failed_task.task_id:
                recover_deps = list(t.dependencies)
                if t.task_type in (PlannerTaskType.RUN_COMMAND, PlannerTaskType.VERIFY) and t.metadata.get("auto_diagnose", True):
                    diag_id = f"{t.task_id}_diagnose"
                    candidate_files = [
                        f for f in (t.target_files or [])
                        if not f.startswith("test_")
                    ] or [
                        ft
                        for prev in original_plan.tasks
                        if prev.task_type in (PlannerTaskType.WRITE_FILE, PlannerTaskType.EDIT_FILE)
                        for ft in prev.target_files
                    ][:4]
                    if candidate_files:
                        new_tasks.append(
                            PlannedTask(
                                task_id=diag_id,
                                description=f"Diagnose & repair failure from {t.task_id}",
                                task_type=PlannerTaskType.EDIT_FILE,
                                assigned_agent=AssignedAgent.QWEN_EXECUTOR,
                                dependencies=list(t.dependencies),
                                expected_outputs=candidate_files,
                                instructions=(
                                    f"Command/verification '{t.description}' failed with error:\n{error_message[:900]}\n"
                                    f"Inspect the existing files, fix the root cause bug cleanly, and update them."
                                ),
                                success_criteria="Root cause repaired in target files.",
                                retry_policy=RetryPolicy(max_retries=0, allow_replan=False),
                                target_files=candidate_files,
                                metadata={"recovered_from": t.task_id},
                            )
                        )
                        recover_deps = [diag_id]

                recovery_task = PlannedTask(
                    task_id=f"{t.task_id}_recover",
                    description=f"Recover and retry: {t.description}",
                    task_type=t.task_type,
                    assigned_agent=t.assigned_agent,
                    dependencies=recover_deps,
                    required_inputs=t.required_inputs,
                    expected_outputs=t.expected_outputs,
                    instructions=(
                        f"Previous attempt failed with error: {error_message}. "
                        f"Adjust approach and fulfill: {t.instructions}"
                    ),
                    success_criteria=t.success_criteria,
                    retry_policy=RetryPolicy(max_retries=1, allow_replan=False),
                    target_files=t.target_files,
                    metadata={**t.metadata, "recovered_from": t.task_id},
                )
                new_tasks.append(recovery_task)
            else:
                updated_deps = [
                    f"{failed_task.task_id}_recover" if d == failed_task.task_id else d
                    for d in t.dependencies
                ]
                new_tasks.append(t.model_copy(update={"dependencies": updated_deps}))

        return ExecutionPlan(
            plan_id=original_plan.plan_id,
            plan_version=original_plan.plan_version + 1,
            objective=original_plan.objective,
            plan_summary=f"Replanned after failure in {failed_task.task_id}: {error_message[:120]}",
            project_architecture=original_plan.project_architecture,
            technologies=original_plan.technologies,
            risks=original_plan.risks,
            expected_outcome=original_plan.expected_outcome,
            tasks=new_tasks,
            model_used=original_plan.model_used,
            used_fallback=original_plan.used_fallback,
            fallback_reason=original_plan.fallback_reason,
            reduced_capabilities=original_plan.reduced_capabilities,
        )

    @staticmethod
    def _parse_json_object(raw_text: str) -> Optional[Dict[str, Any]]:
        if not raw_text:
            return None
        clean = raw_text.strip()
        # Strip markdown fences if model wrapped JSON
        clean = re.sub(r"^```(?:json)?\s*\n?", "", clean)
        clean = re.sub(r"\n?```\s*$", "", clean).strip()
        try:
            obj = json.loads(clean)
            return obj if isinstance(obj, dict) else None
        except Exception:
            m = re.search(r"\{[\s\S]*\}", clean)
            if not m:
                return None
            try:
                obj = json.loads(m.group(0))
                return obj if isinstance(obj, dict) else None
            except Exception:
                return None

    @staticmethod
    def _normalize_rel_path(raw_path: str, workspace_dir: Optional[Any] = None) -> str:
        s = str(raw_path or "").strip().replace("\\", "/")
        if workspace_dir is not None and str(workspace_dir).strip():
            ws_posix = str(Path(workspace_dir).resolve()).replace("\\", "/").rstrip("/")
            if s.lower().startswith(ws_posix.lower() + "/"):
                s = s[len(ws_posix) + 1:]
        return s.lstrip("./")

    @classmethod
    def _parse_and_validate_json(
        cls,
        raw_text: str,
        plan_id: str,
        plan_version: int,
        objective: str,
        model_used: str,
        require_executable_tasks: bool = True,
        workspace_dir: Optional[Path] = None,
        is_existing_project: bool = True,
    ) -> Tuple[Optional[ExecutionPlan], str]:
        data = cls._parse_json_object(raw_text)
        if data is None:
            return None, "Could not parse JSON object from planner output."

        raw_tasks = data.get("tasks", [])
        if not isinstance(raw_tasks, list) or not raw_tasks:
            return None, "Planner JSON missing non-empty 'tasks' list."

        tasks: List[PlannedTask] = []
        seen_ids = set()
        for idx, item in enumerate(raw_tasks, 1):
            if not isinstance(item, dict):
                continue
            tid = str(item.get("task_id") or f"t{idx}").strip()
            if tid in seen_ids:
                tid = f"{tid}_{idx}"
            seen_ids.add(tid)

            t_type_raw = str(item.get("task_type", "analyze")).lower().strip()
            if t_type_raw in ("create_file", "write", "code"):
                t_type_raw = "write_file"
            elif t_type_raw in ("modify_file", "edit", "update_file", "fix"):
                t_type_raw = "edit_file"
            elif t_type_raw in ("command", "shell", "test", "build", "run"):
                t_type_raw = "run_command"
            t_type = PlannerTaskType(t_type_raw) if t_type_raw in {e.value for e in PlannerTaskType} else PlannerTaskType.ANALYZE

            agent_raw = str(item.get("assigned_agent", "qwen_executor")).lower().strip()
            if agent_raw in ("coder", "qwen_coder", "executor"):
                agent_raw = "qwen_executor"
            agent = AssignedAgent(agent_raw) if agent_raw in {e.value for e in AssignedAgent} else AssignedAgent.QWEN_EXECUTOR
            if t_type in (PlannerTaskType.WRITE_FILE, PlannerTaskType.EDIT_FILE, PlannerTaskType.RUN_COMMAND):
                agent = AssignedAgent.QWEN_EXECUTOR
            elif t_type == PlannerTaskType.VERIFY:
                agent = AssignedAgent.VERIFIER

            meta = dict(item.get("metadata") or {})
            cmds = item.get("commands")
            if isinstance(cmds, list) and cmds:
                meta["commands"] = [str(c).strip() for c in cmds if str(c).strip()]

            target_files = [
                cls._normalize_rel_path(str(f), workspace_dir)
                for f in item.get("target_files", [])
                if str(f).strip()
            ]
            relevant_files = [
                cls._normalize_rel_path(str(f), workspace_dir)
                for f in item.get("relevant_files", [])
                if str(f).strip()
            ]
            files_to_read = [
                cls._normalize_rel_path(str(f), workspace_dir)
                for f in item.get("files_to_read", [])
                if str(f).strip()
            ] or list(relevant_files)
            files_to_create = [
                cls._normalize_rel_path(str(f), workspace_dir)
                for f in item.get("files_to_create", [])
                if str(f).strip()
            ]
            files_to_modify = [
                cls._normalize_rel_path(str(f), workspace_dir)
                for f in item.get("files_to_modify", [])
                if str(f).strip()
            ]
            if not target_files and (files_to_create or files_to_modify):
                target_files = list(dict.fromkeys(files_to_create + files_to_modify))

            # Guard against placeholder app_module.py hallucinated when user didn't ask for it
            if target_files == ["app_module.py"] and "app_module" not in objective.lower():
                target_files = []

            tasks.append(
                PlannedTask(
                    task_id=tid,
                    description=str(item.get("description") or f"Step {idx}"),
                    objective=str(item.get("objective") or item.get("description") or ""),
                    task_type=t_type,
                    assigned_agent=agent,
                    dependencies=[str(d) for d in item.get("dependencies", []) if d and str(d) in seen_ids],
                    required_inputs=[str(i) for i in item.get("required_inputs", []) if i],
                    expected_outputs=[str(o) for o in item.get("expected_outputs", []) if o],
                    instructions=str(item.get("instructions") or item.get("description") or objective),
                    success_criteria=str(item.get("success_criteria") or "Task completes and passes verification."),
                    verification_procedure=str(item.get("verification_procedure") or ""),
                    relevant_files=relevant_files,
                    target_files=target_files,
                    files_to_read=files_to_read,
                    files_to_create=files_to_create,
                    files_to_modify=files_to_modify,
                    expected_imports=[str(x) for x in item.get("expected_imports", []) if str(x).strip()],
                    expected_exports=[str(x) for x in item.get("expected_exports", []) if str(x).strip()],
                    required_dependencies=[str(x) for x in item.get("required_dependencies", []) if str(x).strip()],
                    metadata=meta,
                )
            )

        if not tasks:
            return None, "No valid task entries parsed."

        if require_executable_tasks:
            has_file_mut = any(t.task_type in (PlannerTaskType.WRITE_FILE, PlannerTaskType.EDIT_FILE) for t in tasks)
            if not has_file_mut:
                return None, "Executable workspace plan must include at least one write_file or edit_file task."
            if (not is_existing_project) and tasks[0].task_type == PlannerTaskType.RUN_COMMAND:
                return (
                    None,
                    "In a new empty workspace, task t1 cannot be run_command before source/config files exist. Schedule write_file tasks first.",
                )

        try:
            plan = ExecutionPlan(
                plan_id=plan_id,
                plan_version=plan_version,
                objective=objective,
                plan_summary=str(data.get("plan_summary", "")),
                project_architecture=str(data.get("project_architecture", "")),
                technologies=[str(x) for x in data.get("technologies", []) if x],
                risks=[str(x) for x in data.get("risks", []) if x],
                expected_outcome=str(data.get("expected_outcome", "")),
                assumptions=[str(x) for x in data.get("assumptions", []) if x],
                tasks=tasks,
                model_used=model_used,
            )
            return plan, ""
        except Exception as val_exc:
            return None, f"ExecutionPlan DAG validation failed: {val_exc}"

    @classmethod
    def _parse_review_json(
        cls,
        raw_text: str,
        task_id: str,
        plan_version: int,
        reviewer_model: str,
        duration_sec: float,
    ) -> Optional[PlannerReviewDecision]:
        data = cls._parse_json_object(raw_text)
        if data is None:
            return None
        raw_status = str(data.get("status", "")).strip().upper()
        if raw_status not in ("APPROVED", "REJECTED", "PLAN_REVISION_REQUIRED"):
            return None
        return PlannerReviewDecision(
            status=PlannerDecisionStatus(raw_status),
            task_id=task_id,
            plan_version=plan_version,
            summary=str(data.get("summary", "")),
            problems=[str(p) for p in data.get("problems", []) if p],
            evidence=[str(e) for e in data.get("evidence", []) if e],
            required_corrections=[str(c) for c in data.get("required_corrections", []) if c],
            relevant_files=[str(f) for f in data.get("relevant_files", []) if f],
            additional_tests_required=[str(t) for t in data.get("additional_tests_required", []) if t],
            revision_reason=str(data.get("revision_reason", "")),
            affected_task_ids=[str(a) for a in data.get("affected_task_ids", []) if a],
            reviewer_model=reviewer_model,
            duration_sec=round(duration_sec, 4),
        )


agentic_planner = AgenticPlanner()
