"""
Qwen 2.5 Coder 7B Execution Agent (Phase 2).
Executes ONE approved PlannedTask at a time using authorized WorkspaceTools,
sequential ModelLifecycleManager leasing, streaming per-file generation, and
structured TaskExecutionReport outputs without silent stubs or false successes.
"""

from dataclasses import dataclass, field
import json
import logging
import os
from pathlib import Path
import re
import shlex
import shutil
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from backend.code_engine.reliability import project_inspector
from backend.controller.tools import WorkspaceToolError, WorkspaceTools
from backend.model_router.lifecycle import ModelLifecycleError, model_lifecycle_manager
from backend.planner.models import ExecutionPlan, PlannedTask, PlannerTaskType, TaskExecutionReport
from backend.providers.llm_clients import ollama_client
from backend.workspace.git_ops import workspace_git_manager
from backend.workspace.security import is_natural_language_task_instruction

logger = logging.getLogger("Mark.CoderExecutor")


@dataclass
class TaskExecutionResult:
    task_id: str
    success: bool
    output_text: str = ""
    files_written: List[str] = field(default_factory=list)
    files_modified: List[str] = field(default_factory=list)
    files_deleted: List[str] = field(default_factory=list)
    files_inspected: List[str] = field(default_factory=list)
    inspected_evidence: List[Dict[str, Any]] = field(default_factory=list)
    command_results: List[Dict[str, Any]] = field(default_factory=list)
    dependencies_added: List[str] = field(default_factory=list)
    implementation_summary: str = ""
    remaining_issues: List[str] = field(default_factory=list)
    deviations: List[str] = field(default_factory=list)
    error: str = ""
    transient_error: bool = False
    model_used: str = ""
    model_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    tokens_per_second: float = 0.0
    duration_sec: float = 0.0
    execution_report: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "success": self.success,
            "output_text": self.output_text,
            "files_written": self.files_written,
            "files_modified": self.files_modified,
            "files_deleted": self.files_deleted,
            "files_inspected": self.files_inspected,
            "inspected_evidence": self.inspected_evidence,
            "command_results": self.command_results,
            "dependencies_added": self.dependencies_added,
            "implementation_summary": self.implementation_summary,
            "remaining_issues": self.remaining_issues,
            "deviations": self.deviations,
            "error": self.error,
            "transient_error": self.transient_error,
            "model_used": self.model_used,
            "model_calls": self.model_calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "tokens_per_second": round(self.tokens_per_second, 2),
            "duration_sec": round(self.duration_sec, 4),
            "execution_report": self.execution_report or self.build_report().model_dump(),
        }

    def build_report(self, attempt: int = 1) -> TaskExecutionReport:
        return TaskExecutionReport(
            task_id=self.task_id,
            attempt=attempt,
            success=self.success,
            files_created=list(self.files_written),
            files_modified=list(self.files_modified),
            files_deleted=list(self.files_deleted),
            files_inspected=list(self.files_inspected),
            inspected_evidence=list(self.inspected_evidence),
            commands_executed=list(self.command_results),
            dependencies_added=list(self.dependencies_added),
            implementation_summary=self.implementation_summary or self.output_text[:500],
            remaining_issues=list(self.remaining_issues),
            deviations=list(self.deviations),
            error=self.error,
            coder_model=self.model_used or "ollama:qwen2.5-coder:7b",
            duration_sec=round(self.duration_sec, 4),
            prompt_tokens=self.prompt_tokens,
            completion_tokens=self.completion_tokens,
            tokens_per_second=round(self.tokens_per_second, 2),
        )


class QwenExecutor:
    """Task execution agent backed sequentially by Ollama Qwen 2.5 Coder 7B."""

    def __init__(self):
        self.model = os.environ.get("CODER_MODEL", model_lifecycle_manager.coder_model).strip() or "qwen2.5-coder:7b"

    def execute_task(
        self,
        task: PlannedTask,
        tools: Optional[WorkspaceTools],
        prior_outputs: Dict[str, Any],
        research_context: str = "",
        plan: Optional[ExecutionPlan] = None,
        attempt: int = 1,
        cancel_event: Optional[threading.Event] = None,
        token_callback: Optional[Callable[[str], None]] = None,
    ) -> TaskExecutionResult:
        t0 = time.perf_counter()
        eff_model = ollama_client.resolve_model(self.model, ["qwen2.5-coder:7b", "qwen3.5:4b"])

        try:
            if cancel_event is not None and cancel_event.is_set():
                return TaskExecutionResult(
                    task_id=task.task_id,
                    success=False,
                    error="Task cancelled before execution.",
                    model_used=f"ollama:{eff_model}",
                    duration_sec=time.perf_counter() - t0,
                )

            if task.task_type in (PlannerTaskType.WRITE_FILE, PlannerTaskType.EDIT_FILE) and tools is not None:
                rej_fb = task.metadata.get("rejection_feedback") if isinstance(task.metadata, dict) else None
                rej_txt = json.dumps(rej_fb).lower() if rej_fb else ""
                needs_cross_file_repair = any(
                    k in rej_txt
                    for k in ("import", "export", "package.json", "dependency", "cannot find", "argument(s)", "build", "script")
                )
                use_tool_loop = (
                    task.task_type == PlannerTaskType.EDIT_FILE
                    or needs_cross_file_repair
                    or bool(isinstance(task.metadata, dict) and task.metadata.get("use_tool_loop"))
                )
                if use_tool_loop:
                    return self._execute_agentic_tool_task(
                        task=task,
                        tools=tools,
                        prior_outputs=prior_outputs,
                        research_context=research_context,
                        eff_model=eff_model,
                        t0=t0,
                        plan=plan,
                        attempt=attempt,
                        cancel_event=cancel_event,
                        token_callback=token_callback,
                        max_steps=10,
                    )
                return self._execute_file_task(
                    task=task,
                    tools=tools,
                    prior_outputs=prior_outputs,
                    research_context=research_context,
                    eff_model=eff_model,
                    t0=t0,
                    plan=plan,
                    attempt=attempt,
                    cancel_event=cancel_event,
                    token_callback=token_callback,
                )

            if task.task_type == PlannerTaskType.RUN_COMMAND and tools is not None:
                if isinstance(task.metadata, dict) and task.metadata.get("rejection_feedback"):
                    return self._execute_agentic_tool_task(
                        task=task,
                        tools=tools,
                        prior_outputs=prior_outputs,
                        research_context=research_context,
                        eff_model=eff_model,
                        t0=t0,
                        plan=plan,
                        attempt=attempt,
                        cancel_event=cancel_event,
                        token_callback=token_callback,
                        max_steps=8,
                    )
                return self._execute_command_task(task, tools, prior_outputs, eff_model, t0, attempt=attempt)

            if task.task_type == PlannerTaskType.ANALYZE:
                return self._execute_analyze_task(
                    task=task,
                    tools=tools,
                    prior_outputs=prior_outputs,
                    research_context=research_context,
                    eff_model=eff_model,
                    t0=t0,
                    attempt=attempt,
                    cancel_event=cancel_event,
                )

            # Analytical / Design / Synthesis task via sequential model lease
            dep_summary = "\n".join(
                f"- {dep}: {str(prior_outputs.get(dep, {}).get('output_text', ''))[:900]}"
                for dep in task.dependencies
                if dep in prior_outputs
            )
            prompt = (
                f"Task ({task.task_id}): {task.description}\n"
                f"Instructions: {task.instructions}\n"
                f"Success Criteria: {task.success_criteria}\n"
            )
            if dep_summary:
                prompt += f"\nDependency Inputs:\n{dep_summary}\n"
            if research_context:
                prompt += f"\nGrounded Research Context:\n{research_context[:3000]}\n"

            with model_lifecycle_manager.use_model(
                model_name=eff_model,
                purpose=f"execute_analysis:{task.task_id}",
                num_ctx=8192,
                keep_alive="2m",
                unload_after=True,
                cancel_event=cancel_event,
            ):
                res = ollama_client.chat(
                    model=eff_model,
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "You are Mark's Qwen 2.5 Coder Execution Agent. Complete the assigned task concisely, "
                                "accurately, and directly fulfilling the success criteria."
                            ),
                        },
                        {"role": "user", "content": prompt},
                    ],
                    options={"temperature": 0.2, "num_ctx": 8192, "num_predict": 1200},
                    think=False,
                    timeout=90.0,
                    unload_after=False,
                    cancel_event=cancel_event,
                )

            if res.error or not res.text:
                return TaskExecutionResult(
                    task_id=task.task_id,
                    success=False,
                    error=res.error or "Empty model output",
                    transient_error=not res.cancelled,
                    model_used=res.model_used,
                    model_calls=1,
                    duration_sec=time.perf_counter() - t0,
                )
            out_res = TaskExecutionResult(
                task_id=task.task_id,
                success=True,
                output_text=res.text,
                implementation_summary=res.text[:400],
                model_used=res.model_used,
                model_calls=1,
                prompt_tokens=res.prompt_tokens,
                completion_tokens=res.completion_tokens,
                tokens_per_second=res.tokens_per_second,
                duration_sec=time.perf_counter() - t0,
            )
            out_res.execution_report = out_res.build_report(attempt=attempt).model_dump()
            return out_res
        except ModelLifecycleError as mle:
            return TaskExecutionResult(
                task_id=task.task_id,
                success=False,
                error=str(mle),
                transient_error=mle.retryable,
                model_used=f"ollama:{eff_model}",
                duration_sec=time.perf_counter() - t0,
            )
        except WorkspaceToolError as wte:
            return TaskExecutionResult(
                task_id=task.task_id,
                success=False,
                error=str(wte),
                transient_error=wte.transient,
                model_used=f"ollama:{eff_model}",
                duration_sec=time.perf_counter() - t0,
            )
        except Exception as exc:
            return TaskExecutionResult(
                task_id=task.task_id,
                success=False,
                error=str(exc),
                model_used=f"ollama:{eff_model}",
                duration_sec=time.perf_counter() - t0,
            )

    def _execute_analyze_task(
        self,
        task: PlannedTask,
        tools: Optional[WorkspaceTools],
        prior_outputs: Dict[str, Any],
        research_context: str,
        eff_model: str,
        t0: float,
        attempt: int = 1,
        cancel_event: Optional[threading.Event] = None,
    ) -> TaskExecutionResult:
        """
        Stage 6 Evidence-Based Analyze Task Handler:
        Reads requested/relevant workspace files on disk, inspects project interfaces via AST/parser,
        and fails cleanly if no disk inspection evidence can be collected.
        """
        if tools is None:
            res_fail = TaskExecutionResult(
                task_id=task.task_id,
                success=False,
                error="Analyze task failed: no workspace tools attached to inspect files on disk.",
                model_used=f"ollama:{eff_model}",
                duration_sec=time.perf_counter() - t0,
            )
            res_fail.execution_report = res_fail.build_report(attempt=attempt).model_dump()
            return res_fail

        all_files = tools.list_files()
        req_files = list(dict.fromkeys(
            [self._normalize_target_path(f, tools) for f in (task.files_to_read or []) + (task.relevant_files or []) + (task.target_files or []) if f]
        ))
        if not req_files:
            req_files = [
                f for f in all_files
                if f in ("package.json", "vite.config.js", "index.html", "main.py", "app.py")
                or f.startswith("src/")
                or f.endswith((".py", ".jsx", ".tsx", ".mjs", ".js"))
            ][:8]

        inspected_paths: List[str] = []
        evidence_list: List[Dict[str, Any]] = []
        file_blocks: List[str] = []

        for rel in req_files[:10]:
            if rel not in all_files:
                continue
            try:
                content = tools.read_file(rel, task_id=task.task_id)
                inspected_paths.append(rel)
                evidence_list.append({
                    "path": rel,
                    "chars": len(content),
                    "lines": len(content.splitlines()),
                    "excerpt": content[:2200],
                })
                file_blocks.append(f"--- DISK FILE `{rel}` ({len(content)} chars) ---\n{content[:2200]}")
            except Exception as exc:
                evidence_list.append({"path": rel, "error": str(exc)})

        if not inspected_paths:
            res_fail = TaskExecutionResult(
                task_id=task.task_id,
                success=False,
                error=f"Analyze task inspected zero files on disk (requested={req_files}, workspace_files={len(all_files)}).",
                files_inspected=[],
                inspected_evidence=evidence_list,
                model_used=f"ollama:{eff_model}",
                duration_sec=time.perf_counter() - t0,
            )
            res_fail.execution_report = res_fail.build_report(attempt=attempt).model_dump()
            return res_fail

        proj_rep = project_inspector.inspect_project(tools.workspace_dir)
        intel_summary = project_inspector.format_compact_summary(proj_rep, max_chars=2600)

        dep_summary = "\n".join(
            f"- {dep}: {str(prior_outputs.get(dep, {}).get('output_text', ''))[:700]}"
            for dep in task.dependencies
            if dep in prior_outputs
        )
        prompt = (
            f"Analyze Task ({task.task_id}): {task.description}\n"
            f"Instructions: {task.instructions}\n"
            f"Acceptance Criteria: {task.success_criteria}\n\n"
            f"Project Intelligence:\n{intel_summary}\n\n"
            f"Actual Inspected Disk Files ({', '.join(inspected_paths)}):\n" + "\n".join(file_blocks)
        )
        if dep_summary:
            prompt += f"\n\nPrior Outputs:\n{dep_summary}"
        if research_context:
            prompt += f"\n\nResearch Context:\n{research_context[:1500]}"

        with model_lifecycle_manager.use_model(
            model_name=eff_model,
            purpose=f"execute_analyze:{task.task_id}",
            num_ctx=12288,
            keep_alive="2m",
            unload_after=True,
            cancel_event=cancel_event,
        ):
            res = ollama_client.chat(
                model=eff_model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are Mark's Code Analysis Agent (Qwen 2.5 Coder 7B). Summarize your concrete findings "
                            "ONLY from the inspected files and Project Intelligence below. Quote exact exported symbols, "
                            "function signatures (including exact parameter lists), and needed modifications."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                options={"temperature": 0.1, "num_ctx": 12288, "num_predict": 1400},
                think=False,
                timeout=90.0,
                unload_after=False,
                cancel_event=cancel_event,
            )

        if res.error or not res.text:
            res_err = TaskExecutionResult(
                task_id=task.task_id,
                success=False,
                files_inspected=inspected_paths,
                inspected_evidence=evidence_list,
                error=res.error or "Analyze model returned empty output.",
                transient_error=not res.cancelled,
                model_used=res.model_used or f"ollama:{eff_model}",
                model_calls=1,
                duration_sec=time.perf_counter() - t0,
            )
            res_err.execution_report = res_err.build_report(attempt=attempt).model_dump()
            return res_err

        out_res = TaskExecutionResult(
            task_id=task.task_id,
            success=True,
            output_text=res.text,
            files_inspected=inspected_paths,
            inspected_evidence=evidence_list,
            implementation_summary=f"Inspected {len(inspected_paths)} file(s) ({', '.join(inspected_paths)}): {res.text[:350]}",
            model_used=res.model_used,
            model_calls=1,
            prompt_tokens=res.prompt_tokens,
            completion_tokens=res.completion_tokens,
            tokens_per_second=res.tokens_per_second,
            duration_sec=time.perf_counter() - t0,
        )
        out_res.execution_report = out_res.build_report(attempt=attempt).model_dump()
        return out_res

    def _gather_context_snippets(
        self,
        task: PlannedTask,
        tools: WorkspaceTools,
        targets: List[str],
    ) -> str:
        snippets: List[str] = []
        seen = set()
        candidates = list(targets) + list(task.relevant_files or [])
        for ef in tools.list_files():
            if ef not in candidates and len(candidates) < 12:
                candidates.append(ef)

        budget = 7200
        used = 0
        for rel in candidates[:10]:
            if rel in seen or used >= budget:
                continue
            seen.add(rel)
            try:
                content = tools.read_file(rel, task_id=task.task_id)
                blk = f"--- Existing `{rel}` ---\n{content[:3200]}"
                if used + len(blk) <= budget + 800:
                    snippets.append(blk)
                    used += len(blk)
            except Exception:
                continue
        return "\n".join(snippets)

    @staticmethod
    def _normalize_target_path(raw: str, tools: Optional[WorkspaceTools]) -> str:
        s = str(raw or "").strip().replace("\\", "/")
        if tools is not None:
            ws_posix = str(tools.workspace_dir.resolve()).replace("\\", "/").rstrip("/")
            if s.lower().startswith(ws_posix.lower() + "/"):
                s = s[len(ws_posix) + 1:]
        return s.lstrip("./")

    def _execute_file_task(
        self,
        task: PlannedTask,
        tools: WorkspaceTools,
        prior_outputs: Dict[str, Any],
        research_context: str,
        eff_model: str,
        t0: float,
        plan: Optional[ExecutionPlan] = None,
        attempt: int = 1,
        cancel_event: Optional[threading.Event] = None,
        token_callback: Optional[Callable[[str], None]] = None,
    ) -> TaskExecutionResult:
        targets = [self._normalize_target_path(t, tools) for t in (task.target_files or []) if t and t.strip()]
        if not targets:
            # Infer reasonable default from instructions only if target_files omitted
            targets = ["main.py"]

        rejection_fb = task.metadata.get("rejection_feedback") if isinstance(task.metadata, dict) else None
        # Stage 7 Targeted Repair: when rejected, only regenerate the subset of failing/problematic target files
        if isinstance(rejection_fb, dict) and len(targets) > 1:
            prob_rels = [self._normalize_target_path(p, tools) for p in (rejection_fb.get("relevant_files") or []) if p]
            subset = [t for t in targets if t in prob_rels]
            if subset:
                targets = subset

        dep_summary = "\n".join(
            f"- {dep}: {str(prior_outputs.get(dep, {}).get('implementation_summary') or prior_outputs.get(dep, {}).get('output_text', ''))[:600]}"
            for dep in task.dependencies
            if dep in prior_outputs
        )
        existing_ctx = self._gather_context_snippets(task, tools, targets)
        proj_rep = project_inspector.inspect_project(tools.workspace_dir)
        intel_summary = project_inspector.format_compact_summary(proj_rep, max_chars=2000)

        plan_header = ""
        if plan is not None:
            plan_header = (
                f"Original User Objective: {plan.objective}\n"
                f"Plan Summary (v{plan.plan_version}): {plan.plan_summary}\n"
                f"Technologies: {', '.join(plan.technologies) or 'Auto'}\n"
            )
            if plan.project_architecture:
                plan_header += f"Architecture: {plan.project_architecture}\n"

        written: List[str] = []
        modified: List[str] = []
        existing_set = set(tools.list_files())
        total_calls = 0
        total_p_tok = 0
        total_c_tok = 0
        tps_samples: List[float] = []
        deps_added: List[str] = []
        generated_in_task: Dict[str, str] = {}
        file_errors: List[str] = []
        last_model_used = f"ollama:{eff_model}"

        with model_lifecycle_manager.use_model(
            model_name=eff_model,
            purpose=f"execute_code:{task.task_id}",
            num_ctx=12288,
            keep_alive="3m",
            unload_after=True,
            cancel_event=cancel_event,
        ):
            # Generate files individually within the same coder lease so:
            # 1) No oversized multi-file JSON timeouts or escaping bugs occur
            # 2) Each file gets full streaming token budget and sees prior files created in this task
            for idx, target_path in enumerate(targets):
                if cancel_event is not None and cancel_event.is_set():
                    return TaskExecutionResult(
                        task_id=task.task_id,
                        success=False,
                        files_written=written,
                        files_modified=modified,
                        error="Execution cancelled by user.",
                        model_used=last_model_used,
                        model_calls=total_calls,
                        duration_sec=time.perf_counter() - t0,
                    )

                is_existing = target_path in existing_set
                action_word = "Modify/Update" if is_existing else "Create"
                sibling_ctx = "\n".join(
                    f"--- Already Generated In This Task `{p}` ---\n{txt[:1400]}"
                    for p, txt in generated_in_task.items()
                )

                sys_msg = (
                    "You are Mark's Qwen 2.5 Coder 7B Execution Agent. Implement ONLY the requested target file cleanly and completely.\n"
                    "Rules:\n"
                    "1. Output complete, production-ready, syntactically valid code with NO placeholders, TODOs, or '...' omissions.\n"
                    "2. Preserve existing functionality when modifying an existing file.\n"
                    "3. NEVER import local components, hooks, or helpers (e.g. ./components/Header.jsx, ./hooks/useTheme) unless that exact file ALREADY exists in Existing Workspace Files or is listed in All Target Files in This Task! Implement all UI inline if no separate component file is in target_files.\n"
                    "4. Match exact exported symbol names, function signatures/argument counts, and declared package.json dependencies (if vite.config.js imports @vitejs/plugin-react, include it in package.json devDependencies).\n"
                    "5. Output either a single <file path=\"" + target_path + "\">...</file> block OR a single fenced code block "
                    "OR JSON {\"files\": [{\"path\": ..., \"content\": ...}]}."
                )

                contract_notes = []
                if task.expected_imports:
                    contract_notes.append(f"Expected Imports: {', '.join(task.expected_imports)}")
                if task.expected_exports:
                    contract_notes.append(f"Expected Exports: {', '.join(task.expected_exports)}")
                if task.required_dependencies:
                    contract_notes.append(f"Required Dependencies: {', '.join(task.required_dependencies)}")
                contract_blk = ("\nInterface Contracts:\n" + "\n".join(contract_notes) + "\n") if contract_notes else ""

                user_msg = (
                    f"{plan_header}"
                    f"Current Task ({task.task_id}): {task.description}\n"
                    f"Task Instructions: {task.instructions}\n"
                    f"Acceptance Criteria: {task.success_criteria}\n"
                    f"All Target Files in This Task: {', '.join(targets)}\n"
                    f"Workspace Files Currently on Disk: {', '.join(sorted(existing_set)[:35]) or 'None'}\n"
                    f"NOW {action_word.upper()} FILE ({idx + 1}/{len(targets)}): `{target_path}`\n"
                    f"{contract_blk}"
                )
                if intel_summary and not proj_rep.get("empty"):
                    user_msg += f"\nProject Intelligence (exact existing exports & function signatures):\n{intel_summary}\n"
                if rejection_fb:
                    user_msg += f"\nIMPORTANT — PLANNER REJECTION FEEDBACK TO FIX:\n{json.dumps(rejection_fb, indent=2)[:1800]}\n"
                if dep_summary:
                    user_msg += f"\nCompleted Dependency Context:\n{dep_summary}\n"
                if existing_ctx:
                    user_msg += f"\nExisting Workspace Files:\n{existing_ctx}\n"
                if sibling_ctx:
                    user_msg += f"\nFiles Created Earlier in This Task:\n{sibling_ctx}\n"
                if research_context:
                    user_msg += f"\nReference Context:\n{research_context[:1800]}\n"

                file_content: Optional[str] = None
                file_err = ""

                for file_try in range(2):
                    prompt_msgs = [
                        {"role": "system", "content": sys_msg},
                        {"role": "user", "content": user_msg},
                    ]
                    if file_try == 1 and file_err:
                        prompt_msgs.append({
                            "role": "user",
                            "content": f"Previous attempt for `{target_path}` failed ({file_err}). Return the complete valid contents of `{target_path}` now.",
                        })

                    res = ollama_client.chat(
                        model=eff_model,
                        messages=prompt_msgs,
                        options={"temperature": 0.12, "num_ctx": 12288, "num_predict": 4500},
                        think=False,
                        stream_callback=token_callback,
                        timeout=150.0,
                        json_format=False,
                        unload_after=False,
                        cancel_event=cancel_event,
                    )
                    total_calls += 1
                    last_model_used = res.model_used or last_model_used
                    total_p_tok += res.prompt_tokens
                    total_c_tok += res.completion_tokens
                    if res.tokens_per_second > 0:
                        tps_samples.append(res.tokens_per_second)

                    if res.cancelled:
                        return TaskExecutionResult(
                            task_id=task.task_id,
                            success=False,
                            files_written=written,
                            files_modified=modified,
                            error="Task cancelled by user.",
                            model_used=last_model_used,
                            model_calls=total_calls,
                            prompt_tokens=total_p_tok,
                            completion_tokens=total_c_tok,
                            duration_sec=time.perf_counter() - t0,
                        )

                    if res.error:
                        file_err = f"Model error: {res.error}"
                        logger.warning(f"[Coder] {target_path} try {file_try + 1} error: {file_err}")
                        continue

                    if not res.text or not res.text.strip():
                        file_err = "Model returned empty output"
                        continue

                    extracted = self._extract_files_payload(res.text, targets, expected_path=target_path)
                    # Note: if a mock (like legacy tests) returned ALL target files in one JSON call, apply all matching files!
                    if len(extracted) > 1 and all(e["path"] in targets for e in extracted):
                        for item in extracted:
                            p = item["path"]
                            c = item["content"]
                            if c and c.strip():
                                was_ex = p in existing_set
                                tools.write_file(p, c, task_id=task.task_id)
                                generated_in_task[p] = c
                                existing_set.add(p)
                                if was_ex:
                                    if p not in modified:
                                        modified.append(p)
                                else:
                                    if p not in written:
                                        written.append(p)
                        file_content = generated_in_task.get(target_path)
                        break

                    matched = next((e["content"] for e in extracted if e["path"] == target_path), None)
                    if matched is None and len(extracted) == 1:
                        matched = extracted[0]["content"]

                    if (getattr(res, "finish_reason", "") == "length" or res.completion_tokens >= 4450) and file_try == 0:
                        file_err = "Generated output hit token limit; write concise complete file"
                        continue

                    if matched and matched.strip():
                        if target_path.lower().endswith(".html") and "</html>" not in matched.lower() and file_try == 0:
                            file_err = "HTML file appears incomplete (missing closing </html>)"
                            continue
                        if target_path.lower().endswith(".json") and "tsconfig" not in target_path.lower() and "jsconfig" not in target_path.lower():
                            try:
                                parsed_j = json.loads(matched)
                                if not isinstance(parsed_j, (dict, list)):
                                    raise ValueError("JSON root must be object or array")
                            except Exception as je:
                                file_err = f"Invalid strict JSON for `{target_path}`: {je}. Use double quotes and no comments or trailing commas."
                                continue
                        file_content = matched
                        break
                    file_err = f"Could not extract valid content for `{target_path}`"

                if file_content is None:
                    if target_path in generated_in_task:
                        continue
                    file_errors.append(f"{target_path}: {file_err or 'generation failed'}")
                    # Stop if first critical file failed to prevent cascading broken imports
                    continue

                if target_path not in generated_in_task:
                    was_ex = target_path in existing_set
                    tools.write_file(target_path, file_content, task_id=task.task_id)
                    generated_in_task[target_path] = file_content
                    existing_set.add(target_path)
                    if was_ex:
                        if target_path not in modified:
                            modified.append(target_path)
                    else:
                        if target_path not in written:
                            written.append(target_path)

                if target_path == "package.json":
                    try:
                        pkg = json.loads(file_content)
                        deps_added.extend(list((pkg.get("dependencies") or {}).keys()))
                    except Exception:
                        pass

                # If all remaining targets were already satisfied by a multi-file JSON return, exit loop
                if all(t in generated_in_task for t in targets):
                    break

        touched = written + modified
        avg_tps = sum(tps_samples) / len(tps_samples) if tps_samples else 0.0
        ok = (len(file_errors) == 0 and len(touched) > 0)
        summary = (
            f"Updated workspace file(s): {', '.join(touched)}"
            if ok
            else f"File generation failed for task {task.task_id}: {'; '.join(file_errors)}"
        )
        res_obj = TaskExecutionResult(
            task_id=task.task_id,
            success=ok,
            output_text=summary,
            files_written=written,
            files_modified=modified,
            dependencies_added=deps_added,
            implementation_summary=summary,
            remaining_issues=file_errors,
            error="" if ok else "; ".join(file_errors),
            transient_error=(not ok),
            model_used=last_model_used,
            model_calls=total_calls,
            prompt_tokens=total_p_tok,
            completion_tokens=total_c_tok,
            tokens_per_second=avg_tps,
            duration_sec=time.perf_counter() - t0,
        )
        res_obj.execution_report = res_obj.build_report(attempt=attempt).model_dump()
        return res_obj

    def _execute_command_task(
        self,
        task: PlannedTask,
        tools: WorkspaceTools,
        prior_outputs: Dict[str, Any],
        eff_model: str,
        t0: float,
        attempt: int = 1,
    ) -> TaskExecutionResult:
        written: List[str] = []
        existing = tools.list_files()
        test_files_py = [f for f in existing if (f.startswith("test_") or f.endswith("_test.py")) and f.endswith(".py")]

        # Preserve compatibility ONLY when app_module.py was explicitly created and test_app_module.py requested
        if not test_files_py and "test_app_module.py" in (task.target_files or []) and "app_module.py" in existing:
            test_code = (
                "import unittest\n"
                "import app_module\n\n"
                "class TestAppModule(unittest.TestCase):\n"
                "    def test_module_loads(self):\n"
                "        self.assertTrue(hasattr(app_module, '__name__'))\n\n"
                "if __name__ == '__main__':\n"
                "    unittest.main()\n"
            )
            tools.write_file("test_app_module.py", test_code, task_id=task.task_id)
            written.append("test_app_module.py")
            test_files_py = ["test_app_module.py"]

        commands_to_run: List[tuple] = []
        missing_tools: List[str] = []
        explicit_cmds = task.metadata.get("commands") if isinstance(task.metadata, dict) else None
        if isinstance(explicit_cmds, list) and explicit_cmds:
            for c in explicit_cmds:
                args = c if isinstance(c, list) else shlex.split(str(c), posix=(os.name != "nt"))
                if not args:
                    continue
                is_nl, _ = is_natural_language_task_instruction(args, " ".join(str(x) for x in args))
                if is_nl:
                    continue
                head = str(args[0]).lower()
                if head in ("npm", "pnpm", "yarn", "node") and not shutil.which(head):
                    missing_tools.append(head)
                    continue
                if head in ("gcc", "g++", "clang", "javac", "java") and not shutil.which(head):
                    missing_tools.append(head)
                    continue
                if head == "pytest" and not shutil.which("pytest"):
                    if test_files_py:
                        for tf in test_files_py[:3]:
                            commands_to_run.append(([sys.executable, tf], f"python {tf}", 25.0))
                    continue
                to = 120.0 if ("install" in str(args).lower() or "build" in str(args).lower()) else 30.0
                commands_to_run.append(([str(x) for x in args], " ".join(str(x) for x in args), to))

        if not commands_to_run:
            if "package.json" in existing:
                if not shutil.which("npm"):
                    missing_tools.append("npm")
                else:
                    try:
                        pkg = json.loads(tools.read_file("package.json", task_id=task.task_id))
                        scripts = pkg.get("scripts") or {}
                        has_deps = bool(pkg.get("dependencies") or pkg.get("devDependencies"))
                        if has_deps and not (tools.workspace_dir / "node_modules").is_dir():
                            commands_to_run.append((["npm", "install"], "npm install", 120.0))
                        if "build" in scripts:
                            commands_to_run.append((["npm", "run", "build"], "npm run build", 90.0))
                        if "test" in scripts:
                            commands_to_run.append((["npm", "test"], "npm test", 45.0))
                    except Exception:
                        pass
            for tf in test_files_py[:3]:
                commands_to_run.append(([sys.executable, tf], f"python {tf}", 25.0))
            node_tests = [f for f in existing if f.endswith(".test.mjs") or f.endswith(".test.js")]
            if node_tests and not any("npm test" == lbl for _, lbl, _ in commands_to_run):
                if shutil.which("node"):
                    for nt in node_tests[:3]:
                        commands_to_run.append((["node", "--test", nt], f"node --test {nt}", 25.0))
                else:
                    missing_tools.append("node")

            java_files = [f for f in existing if f.endswith(".java")]
            if java_files:
                if shutil.which("javac") and shutil.which("java"):
                    commands_to_run.append((["javac"] + java_files[:8], f"javac {' '.join(java_files[:8])}", 30.0))
                else:
                    missing_tools.append("javac/java")

            cpp_files = [f for f in existing if f.endswith((".cpp", ".cc", ".cxx"))]
            c_files = [f for f in existing if f.endswith(".c")]
            if cpp_files:
                comp = shutil.which("g++") or shutil.which("clang++")
                if comp:
                    commands_to_run.append(([comp, "-std=c++17", cpp_files[0], "-o", "app_cpp"], f"{Path(comp).name} {cpp_files[0]}", 30.0))
                else:
                    missing_tools.append("g++/clang++")
            if c_files:
                comp = shutil.which("gcc") or shutil.which("clang")
                if comp:
                    commands_to_run.append(([comp, c_files[0], "-o", "app_c"], f"{Path(comp).name} {c_files[0]}", 30.0))
                else:
                    missing_tools.append("gcc/clang")

            if not commands_to_run and not missing_tools:
                py_files = [f for f in existing if f.endswith(".py")]
                for pf in py_files[:4]:
                    commands_to_run.append(([sys.executable, "-m", "py_compile", pf], f"python -m py_compile {pf}", 15.0))
                js_files = [f for f in existing if f.endswith((".js", ".mjs", ".cjs")) and not f.startswith("dist/")]
                if js_files and shutil.which("node"):
                    for jf in js_files[:4]:
                        commands_to_run.append((["node", "--check", jf], f"node --check {jf}", 15.0))

        cmd_results: List[Dict[str, Any]] = []
        all_ok = True
        first_err = ""
        for cmd_args, label, to_sec in commands_to_run:
            cres = tools.run_command(cmd_args, timeout=to_sec, task_id=task.task_id)
            cmd_results.append({"command": label, **cres})
            if cres.get("exit_code") != 0:
                all_ok = False
                err_txt = (cres.get("stderr") or cres.get("stdout") or f"exit {cres.get('exit_code')}").strip()
                first_err = f"Command '{label}' failed (exit {cres.get('exit_code')}): {err_txt[:600]}"
                if "install" in label.lower():
                    break

        if missing_tools and not cmd_results:
            all_ok = False
            first_err = f"Required toolchain(s) not installed on host: {', '.join(sorted(set(missing_tools)))}"
        elif not cmd_results:
            all_ok = False
            first_err = "No runnable test, build, or validation command matched workspace files."

        res_obj = TaskExecutionResult(
            task_id=task.task_id,
            success=all_ok,
            output_text=json.dumps(cmd_results, indent=2) if cmd_results else first_err,
            files_written=written,
            command_results=cmd_results,
            implementation_summary=f"Executed {len(cmd_results)} command(s)" if all_ok else first_err,
            remaining_issues=[] if all_ok else [first_err],
            error="" if all_ok else first_err,
            model_used=f"ollama:{eff_model}",
            model_calls=0,
            duration_sec=time.perf_counter() - t0,
        )
        res_obj.execution_report = res_obj.build_report(attempt=attempt).model_dump()
        return res_obj

    @staticmethod
    def _parse_tool_call(raw: str) -> Optional[Dict[str, Any]]:
        if not raw:
            return None
        clean = raw.strip()
        m_tag = re.search(r"<tool_call>\s*(\{[\s\S]*?\})\s*</tool_call>", clean, flags=re.I)
        candidates = [m_tag.group(1)] if m_tag else []
        candidates.append(re.sub(r"^```(?:json)?\s*\n?", "", re.sub(r"\n?```\s*$", "", clean)).strip())
        m_obj = re.search(r"\{[\s\S]*\}", clean)
        if m_obj:
            candidates.append(m_obj.group(0))
        for cand in candidates:
            try:
                obj = json.loads(cand)
                if isinstance(obj, dict) and isinstance(obj.get("tool"), str):
                    return {"tool": obj["tool"].strip(), "args": obj.get("args") if isinstance(obj.get("args"), dict) else {}}
            except Exception:
                continue
        return None

    def _execute_agentic_tool_task(
        self,
        task: PlannedTask,
        tools: WorkspaceTools,
        prior_outputs: Dict[str, Any],
        research_context: str,
        eff_model: str,
        t0: float,
        plan: Optional[ExecutionPlan] = None,
        attempt: int = 1,
        cancel_event: Optional[threading.Event] = None,
        token_callback: Optional[Callable[[str], None]] = None,
        max_steps: int = 8,
    ) -> TaskExecutionResult:
        """
        Multi-step ReAct tool-calling execution loop for modifying, debugging, and fixing projects.
        Qwen 2.5 Coder 7B inspects real files/commands, edits source, runs builds/tests,
        reads actual errors, corrects them, and hands off for verification & planner review.
        """
        targets = [self._normalize_target_path(t, tools) for t in (task.target_files or []) if t and t.strip()]
        existing_set = set(tools.list_files())
        written: List[str] = []
        modified: List[str] = []
        deleted: List[str] = []
        cmd_results: List[Dict[str, Any]] = []
        total_calls = 0
        total_p_tok = 0
        total_c_tok = 0
        tps_samples: List[float] = []
        last_model_used = f"ollama:{eff_model}"
        rejection_fb = task.metadata.get("rejection_feedback") if isinstance(task.metadata, dict) else None
        initial_ctx = self._gather_context_snippets(task, tools, targets)
        proj_rep = project_inspector.inspect_project(tools.workspace_dir)
        intel_summary = project_inspector.format_compact_summary(proj_rep, max_chars=2400)

        plan_header = ""
        if plan is not None:
            plan_header = (
                f"Original User Objective: {plan.objective}\n"
                f"Plan Summary (v{plan.plan_version}): {plan.plan_summary}\n"
                f"Technologies: {', '.join(plan.technologies) or 'Auto'}\n"
            )

        sys_msg = (
            "You are Mark's Autonomous Coding Agent (Qwen 2.5 Coder 7B). You operate in a real workspace using tools.\n"
            "Execute ONLY the assigned task. Inspect files and command outputs before editing; after editing, run tests/builds to verify.\n"
            "Available tools (invoke ONE per turn as JSON {\"tool\": \"<name>\", \"args\": {...}}):\n"
            "- list_files: {\"subdir\": \".\"}\n"
            "- read_file: {\"path\": \"relative/path\"}\n"
            "- search_text: {\"query\": \"symbol or text\"}\n"
            "- write_file: {\"path\": \"relative/path\", \"content\": \"full file content\"}\n"
            "- edit_file: {\"path\": \"relative/path\", \"old_text\": \"exact existing snippet\", \"new_text\": \"replacement\"}\n"
            "- delete_file: {\"path\": \"relative/path\"}\n"
            "- run_command: {\"command\": \"npm run build\"}\n"
            "- git_status: {}\n"
            "- git_diff: {\"path\": \"optional/relative/path\"}\n"
            "- finish_task: {\"summary\": \"what changed & verification observed\", \"remaining_issues\": [], \"deviations\": []}\n"
            "Rules:\n"
            "1. Never guess file contents — read_file first if you haven't seen the full file.\n"
            "2. Preserve existing working functionality when editing.\n"
            "3. Never claim a file was edited or a command passed unless the tool result confirmed it.\n"
            "4. Call finish_task only after your changes and checks succeed."
        )

        user_prompt = (
            f"{plan_header}"
            f"Current Task ({task.task_id}): {task.description}\n"
            f"Instructions: {task.instructions}\n"
            f"Target Files: {', '.join(targets) or 'Determine from workspace inspection'}\n"
            f"Acceptance Criteria: {task.success_criteria}\n"
            f"Workspace Files ({len(existing_set)}): {', '.join(sorted(existing_set)[:40]) or 'Empty'}\n"
            f"Project Intelligence (exact existing exports & function signatures):\n{intel_summary}\n"
        )
        if rejection_fb:
            user_prompt += f"\nTARGETED REPAIR — FIX ONLY THESE REPORTED ERRORS (do not wipe working files):\n{json.dumps(rejection_fb, indent=2)[:2000]}\n"
        if initial_ctx:
            user_prompt += f"\nInitial File Excerpts:\n{initial_ctx}\n"
        if research_context:
            user_prompt += f"\nReference Context:\n{research_context[:1500]}\n"

        messages: List[Dict[str, str]] = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_prompt},
        ]

        finish_summary = ""
        remaining_issues: List[str] = []
        deviations: List[str] = []
        finished_cleanly = False
        last_error = ""

        with model_lifecycle_manager.use_model(
            model_name=eff_model,
            purpose=f"agent_tool_loop:{task.task_id}",
            num_ctx=12288,
            keep_alive="3m",
            unload_after=True,
            cancel_event=cancel_event,
        ):
            for step in range(max_steps):
                if cancel_event is not None and cancel_event.is_set():
                    last_error = "Task cancelled by user."
                    break

                res = ollama_client.chat(
                    model=eff_model,
                    messages=messages,
                    options={"temperature": 0.12, "num_ctx": 12288, "num_predict": 4096},
                    think=False,
                    stream_callback=token_callback,
                    timeout=150.0,
                    json_format=False,
                    unload_after=False,
                    cancel_event=cancel_event,
                )
                total_calls += 1
                last_model_used = res.model_used or last_model_used
                total_p_tok += res.prompt_tokens
                total_c_tok += res.completion_tokens
                if res.tokens_per_second > 0:
                    tps_samples.append(res.tokens_per_second)

                if res.cancelled:
                    last_error = "Task cancelled by user."
                    break
                if res.error or not res.text:
                    last_error = res.error or "Coder returned empty response"
                    break

                # Compatibility: if response directly returned {"files": [...]} or <file path="...">
                tc = self._parse_tool_call(res.text)
                if tc is None:
                    direct_files = self._extract_files_payload(res.text, targets)
                    if direct_files:
                        for fitem in direct_files:
                            p, c = fitem["path"], fitem["content"]
                            was_ex = p in existing_set
                            tools.write_file(p, c, task_id=task.task_id)
                            existing_set.add(p)
                            if was_ex:
                                if p not in modified:
                                    modified.append(p)
                            else:
                                if p not in written:
                                    written.append(p)
                        finish_summary = f"Updated file(s): {', '.join(written + modified)}"
                        finished_cleanly = True
                        break
                    messages.append({"role": "assistant", "content": res.text[:1500]})
                    messages.append({
                        "role": "user",
                        "content": 'Return a valid JSON tool call {"tool": "<name>", "args": {...}} (or call finish_task).',
                    })
                    continue

                tool_name = tc["tool"]
                args = tc["args"]
                messages.append({"role": "assistant", "content": res.text[:2200]})

                tool_out: Dict[str, Any] = {}
                try:
                    if tool_name == "list_files":
                        subdir = str(args.get("subdir", ".") or ".").strip().strip("./\\")
                        all_f = tools.list_files()
                        filtered = [f for f in all_f if not subdir or f.startswith(subdir + "/") or f == subdir]
                        tools._emit_event(
                            stage="listing_files",
                            category="file",
                            title="Explored Workspace Files",
                            message=f"Found {len(filtered)} file(s)",
                            status="completed",
                            task_id=task.task_id,
                            details={"count": len(filtered), "files": filtered[:40]},
                        )
                        tool_out = {"ok": True, "files": filtered[:80]}

                    elif tool_name == "read_file":
                        p = str(args.get("path", "")).strip()
                        txt = tools.read_file(p, task_id=task.task_id)
                        tool_out = {"ok": True, "path": p, "content": txt[:6000], "truncated": len(txt) > 6000}

                    elif tool_name == "search_text":
                        q = str(args.get("query", "")).strip()
                        matches = tools.search_text(q, max_matches=40)
                        tool_out = {"ok": True, "matches": matches}

                    elif tool_name == "write_file":
                        p = str(args.get("path", "")).strip().lstrip("./\\")
                        c = str(args.get("content", ""))
                        if not c.strip():
                            tool_out = {"ok": False, "error": "Refusing to write empty content."}
                        else:
                            was_ex = p in existing_set
                            tools.write_file(p, c, task_id=task.task_id)
                            existing_set.add(p)
                            if was_ex:
                                if p not in modified:
                                    modified.append(p)
                            else:
                                if p not in written:
                                    written.append(p)
                            tool_out = {"ok": True, "path": p, "bytes": len(c), "action": "modified" if was_ex else "created"}

                    elif tool_name == "edit_file":
                        p = str(args.get("path", "")).strip().lstrip("./\\")
                        old_t = str(args.get("old_text", ""))
                        new_t = str(args.get("new_text", ""))
                        tools.edit_file(p, old_t, new_t, task_id=task.task_id)
                        if p not in modified and p not in written:
                            modified.append(p)
                        tool_out = {"ok": True, "path": p, "action": "edited"}

                    elif tool_name == "delete_file":
                        p = str(args.get("path", "")).strip().lstrip("./\\")
                        tools.delete_file(p, recursive=False, task_id=task.task_id)
                        existing_set.discard(p)
                        if p not in deleted:
                            deleted.append(p)
                        tool_out = {"ok": True, "path": p, "action": "deleted"}

                    elif tool_name == "run_command":
                        raw_cmd = args.get("command", "")
                        cmd_args = raw_cmd if isinstance(raw_cmd, list) else shlex.split(str(raw_cmd), posix=(os.name != "nt"))
                        cres = tools.run_command([str(x) for x in cmd_args], timeout=60.0, task_id=task.task_id)
                        cmd_results.append({"command": str(raw_cmd), **cres})
                        tool_out = {
                            "ok": cres.get("exit_code") == 0,
                            "exit_code": cres.get("exit_code"),
                            "stdout": (cres.get("stdout") or "")[-2500:],
                            "stderr": (cres.get("stderr") or "")[-2500:],
                        }

                    elif tool_name == "git_status":
                        tool_out = {"ok": True, "git": workspace_git_manager.get_status(tools.workspace_dir)}

                    elif tool_name == "git_diff":
                        p = args.get("path")
                        tool_out = workspace_git_manager.get_diff(tools.workspace_dir, rel_path=str(p) if p else None)

                    elif tool_name == "finish_task":
                        finish_summary = str(args.get("summary", "")).strip()
                        remaining_issues = [str(x) for x in (args.get("remaining_issues") or []) if x]
                        deviations = [str(x) for x in (args.get("deviations") or []) if x]
                        # Truthfulness check: if last command failed without subsequent fix or no work done on file task
                        last_cmd_failed = bool(cmd_results and cmd_results[-1].get("exit_code") != 0)
                        if task.task_type in (PlannerTaskType.WRITE_FILE, PlannerTaskType.EDIT_FILE) and not (written or modified or deleted) and not cmd_results:
                            tool_out = {
                                "ok": False,
                                "error": "Cannot finish_task: no files have been created/modified and no commands executed yet.",
                            }
                        elif last_cmd_failed and not remaining_issues:
                            tool_out = {
                                "ok": False,
                                "error": f"Last command exited with {cmd_results[-1].get('exit_code')}; fix the error and re-run before calling finish_task.",
                            }
                        else:
                            finished_cleanly = True
                            break
                    else:
                        tool_out = {"ok": False, "error": f"Unknown tool '{tool_name}'"}
                except Exception as tex:
                    tool_out = {"ok": False, "error": str(tex)}

                messages.append({
                    "role": "user",
                    "content": f"Tool Result ({tool_name}):\n{json.dumps(tool_out, indent=2)[:4000]}",
                })

        touched = written + modified + deleted
        ok = finished_cleanly and not last_error and (bool(touched) or bool(cmd_results and cmd_results[-1].get("exit_code") == 0))
        if not ok and not last_error:
            last_error = f"Tool loop ended after {max_steps} steps without verified completion."
        avg_tps = sum(tps_samples) / len(tps_samples) if tps_samples else 0.0
        summary = finish_summary or (f"Updated {', '.join(touched)}" if ok else last_error)

        res_obj = TaskExecutionResult(
            task_id=task.task_id,
            success=ok,
            output_text=summary,
            files_written=written,
            files_modified=modified,
            files_deleted=deleted,
            command_results=cmd_results,
            implementation_summary=summary,
            remaining_issues=remaining_issues if ok else ([last_error] + remaining_issues),
            deviations=deviations,
            error="" if ok else last_error,
            transient_error=(not ok),
            model_used=last_model_used,
            model_calls=total_calls,
            prompt_tokens=total_p_tok,
            completion_tokens=total_c_tok,
            tokens_per_second=avg_tps,
            duration_sec=time.perf_counter() - t0,
        )
        res_obj.execution_report = res_obj.build_report(attempt=attempt).model_dump()
        return res_obj

    @staticmethod
    def _extract_files_payload(
        raw: str,
        default_targets: List[str],
        expected_path: Optional[str] = None,
    ) -> List[Dict[str, str]]:
        if not raw:
            return []

        # 1. XML-style <file path="...">...</file> tags
        tag_matches = re.findall(r'<file\s+path=["\']([^"\']+)["\']\s*>\s*([\s\S]*?)</file>', raw, flags=re.I)
        if tag_matches:
            out = []
            for p, body in tag_matches:
                clean_body = body.strip()
                clean_body = re.sub(r"^```[a-zA-Z0-9_\-+]*\n", "", clean_body)
                clean_body = re.sub(r"\n```$", "", clean_body).strip()
                if clean_body:
                    out.append({"path": p.strip().lstrip("./\\"), "content": clean_body + "\n"})
            if out:
                return out

        # 2. JSON {"files": [{"path": ..., "content": ...}]}
        data = None
        try:
            data = json.loads(raw)
        except Exception:
            m = re.search(r"\{[\s\S]*\}", raw)
            if m:
                try:
                    data = json.loads(m.group(0))
                except Exception:
                    data = None

        if isinstance(data, dict) and isinstance(data.get("files"), list):
            out = []
            for item in data["files"]:
                if isinstance(item, dict) and item.get("path") and item.get("content"):
                    out.append({"path": str(item["path"]).strip().lstrip("./\\"), "content": str(item["content"])})
            if out:
                return out

        # 3. Fenced markdown code blocks
        blocks = re.findall(r"```(?:[a-zA-Z0-9_\-+]*)\n([\s\S]*?)```", raw)
        if blocks:
            if expected_path and len(blocks) == 1:
                return [{"path": expected_path, "content": blocks[0].strip() + "\n"}]
            out = []
            for i, blk in enumerate(blocks[:len(default_targets)]):
                out.append({"path": default_targets[i], "content": blk.strip() + "\n"})
            return out

        # 4. Raw code output when generating a single expected file without fences
        if expected_path and len(raw.strip()) > 20:
            stripped = raw.strip()
            ext = Path(expected_path).suffix.lower()
            looks_like_code = (
                (ext in (".html", ".htm") and ("<!doctype" in stripped.lower() or "<html" in stripped.lower()))
                or (ext == ".json" and stripped.startswith("{"))
                or ext in (".css", ".js", ".mjs", ".jsx", ".ts", ".tsx", ".py", ".java", ".c", ".cpp", ".md")
            )
            if looks_like_code:
                return [{"path": expected_path, "content": stripped + "\n"}]

        return []

    @staticmethod
    def _extract_files_json(raw: str, default_targets: List[str]) -> List[Dict[str, str]]:
        """Legacy alias preserved for backward compatibility."""
        return QwenExecutor._extract_files_payload(raw, default_targets)

    @staticmethod
    def _fallback_file_artifacts(task: PlannedTask, targets: List[str]) -> List[Dict[str, str]]:
        """
        Retained ONLY as an explicit template helper for unit test fixtures.
        NEVER invoked automatically when coder LLM generation fails.
        """
        react_tpl = {
            "package.json": json.dumps({
                "name": "mark-react-app",
                "private": True,
                "version": "1.0.0",
                "type": "module",
                "scripts": {
                    "dev": "vite",
                    "build": "vite build",
                    "preview": "vite preview",
                    "test": "node --test tests/app.test.mjs",
                },
                "dependencies": {"react": "^18.3.1", "react-dom": "^18.3.1"},
                "devDependencies": {"@vitejs/plugin-react": "^4.3.4", "vite": "^5.4.11"},
            }, indent=2) + "\n",
            "vite.config.js": (
                "import { defineConfig } from 'vite';\n"
                "import react from '@vitejs/plugin-react';\n\n"
                "export default defineConfig({\n  plugins: [react()],\n});\n"
            ),
            "index.html": (
                "<!doctype html>\n<html lang=\"en\">\n  <head>\n"
                "    <meta charset=\"UTF-8\" />\n"
                "    <meta name=\"viewport\" content=\"width=device-width, initial-scale=1.0\" />\n"
                "    <title>Mark React Workspace App</title>\n"
                "  </head>\n  <body>\n"
                "    <div id=\"root\"></div>\n"
                "    <script type=\"module\" src=\"/src/main.jsx\"></script>\n"
                "  </body>\n</html>\n"
            ),
            "src/main.jsx": (
                "import React from 'react';\n"
                "import { createRoot } from 'react-dom/client';\n"
                "import App from './App.jsx';\n"
                "import './App.css';\n\n"
                "createRoot(document.getElementById('root')).render(<App />);\n"
            ),
            "src/appLogic.mjs": (
                "export function createTask(items, title) {\n"
                "  const clean = String(title || '').trim();\n"
                "  if (!clean) return items;\n"
                "  const next = { id: `${Date.now()}-${items.length}`, title: clean, done: false };\n"
                "  return [next, ...items];\n}\n\n"
                "export function toggleTask(items, id) {\n"
                "  return items.map((t) => (t.id === id ? { ...t, done: !t.done } : t));\n}\n\n"
                "export function filterTasks(items, filter) {\n"
                "  if (filter === 'active') return items.filter((t) => !t.done);\n"
                "  if (filter === 'done') return items.filter((t) => t.done);\n"
                "  return items;\n}\n"
            ),
            "src/App.jsx": (
                "import React, { useState } from 'react';\n"
                "import { createTask, filterTasks, toggleTask } from './appLogic.mjs';\n\n"
                "export default function App() {\n"
                "  const [tasks, setTasks] = useState([\n"
                "    { id: '1', title: 'Explore workspace architecture', done: true },\n"
                "    { id: '2', title: 'Verify Vite production build', done: false },\n"
                "  ]);\n"
                "  const [draft, setDraft] = useState('');\n"
                "  const [filter, setFilter] = useState('all');\n\n"
                "  function handleAdd(e) {\n"
                "    e.preventDefault();\n"
                "    if (!draft.trim()) return;\n"
                "    setTasks((prev) => createTask(prev, draft));\n"
                "    setDraft('');\n  }\n\n"
                "  const visible = filterTasks(tasks, filter);\n\n"
                "  return (\n    <main className=\"app-shell\">\n"
                "      <header className=\"app-hdr\">\n"
                "        <h1>Workspace Task Manager</h1>\n"
                "        <p>{tasks.filter((t) => !t.done).length} remaining</p>\n"
                "      </header>\n"
                "      <form onSubmit={handleAdd} className=\"task-form\">\n"
                "        <input value={draft} onChange={(e) => setDraft(e.target.value)} placeholder=\"Add a task...\" aria-label=\"Task title\" />\n"
                "        <button type=\"submit\">Add</button>\n"
                "      </form>\n"
                "      <div className=\"filters\">\n"
                "        {['all', 'active', 'done'].map((f) => (\n"
                "          <button key={f} type=\"button\" className={filter === f ? 'active' : ''} onClick={() => setFilter(f)}>{f}</button>\n"
                "        ))}\n      </div>\n"
                "      <ul className=\"task-list\">\n"
                "        {visible.map((t) => (\n"
                "          <li key={t.id} className={t.done ? 'done' : ''} onClick={() => setTasks((prev) => toggleTask(prev, t.id))}>\n"
                "            <input type=\"checkbox\" checked={t.done} readOnly /> <span>{t.title}</span>\n"
                "          </li>\n"
                "        ))}\n      </ul>\n    </main>\n  );\n}\n"
            ),
            "src/App.css": (
                "* { box-sizing: border-box; }\n"
                "body { margin: 0; font-family: system-ui, sans-serif; background: #0b1220; color: #e2e8f0; }\n"
                ".app-shell { max-width: 640px; margin: 2rem auto; padding: 1.5rem; background: #111a2e; border-radius: 12px; border: 1px solid #1e293b; }\n"
                ".app-hdr { display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 1rem; }\n"
                ".task-form { display: flex; gap: 0.5rem; margin-bottom: 1rem; }\n"
                ".task-form input { flex: 1; padding: 0.6rem; border-radius: 6px; border: 1px solid #334155; background: #0f172a; color: #f8fafc; }\n"
                ".task-form button, .filters button { padding: 0.5rem 0.9rem; border-radius: 6px; border: 1px solid #334155; background: #1e293b; color: #e2e8f0; cursor: pointer; }\n"
                ".filters { display: flex; gap: 0.5rem; margin-bottom: 1rem; }\n"
                ".filters button.active { background: #38bdf8; color: #0f172a; border-color: #38bdf8; font-weight: 600; }\n"
                ".task-list { list-style: none; padding: 0; margin: 0; display: flex; flex-direction: column; gap: 0.5rem; }\n"
                ".task-list li { display: flex; align-items: center; gap: 0.6rem; padding: 0.65rem; background: #0f172a; border-radius: 8px; cursor: pointer; }\n"
                ".task-list li.done span { text-decoration: line-through; opacity: 0.6; }\n"
            ),
            "tests/app.test.mjs": (
                "import test from 'node:test';\n"
                "import assert from 'node:assert/strict';\n"
                "import { createTask, toggleTask, filterTasks } from '../src/appLogic.mjs';\n\n"
                "test('createTask adds trimmed item', () => {\n"
                "  const res = createTask([], '  Build UI  ');\n"
                "  assert.equal(res.length, 1);\n"
                "  assert.equal(res[0].title, 'Build UI');\n"
                "  assert.equal(res[0].done, false);\n});\n\n"
                "test('toggleTask and filterTasks behave accurately', () => {\n"
                "  const list = [{ id: 'a', title: 'One', done: false }];\n"
                "  const toggled = toggleTask(list, 'a');\n"
                "  assert.equal(toggled[0].done, true);\n"
                "  assert.equal(filterTasks(toggled, 'done').length, 1);\n"
                "  assert.equal(filterTasks(toggled, 'active').length, 0);\n});\n"
            ),
        }
        return [{"path": t, "content": react_tpl[t]} for t in targets if t in react_tpl]


qwen_executor = QwenExecutor()
