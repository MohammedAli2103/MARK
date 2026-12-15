"""
Modules A & G — Conversational Intent Router & Automated Task Finisher for Mark 2.0.
Converts natural-language instructions into checkpointed, schema-validated,
permission-checked multi-step workflows using OperatorToolRegistry.
"""

from dataclasses import dataclass, field, asdict
import json
import logging
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import uuid

from backend.memory.personal_memory import personal_memory
from backend.operator_core.builtin_tools import register_core_operator_tools
from backend.operator_core.permissions import PermissionManager, permission_manager
from backend.operator_core.task_manager import parse_deadline, personal_task_manager
from backend.operator_core.tool_registry import OperatorToolRegistry, ToolExecutionOutcome, operator_tool_registry
from backend.persistence.database import MarkDatabase, mark_db

logger = logging.getLogger("Mark.Operator.Engine")


@dataclass
class OperatorStep:
    step_index: int
    tool_name: str
    args: Dict[str, Any]
    description: str
    max_retries: int = 1
    status: str = "pending"
    result: Dict[str, Any] = field(default_factory=dict)
    error: str = ""
    verified: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class OperatorIntentDecision:
    is_operator_intent: bool
    intent: str = "conversation"
    clarification_needed: bool = False
    clarification_question: str = ""
    steps: List[OperatorStep] = field(default_factory=list)
    direct_reply: str = ""
    run_in_background: bool = False
    confidence: float = 0.0


class OperatorEngine:
    """Central Automated Task Finisher with SQLite checkpointing, retries, and background execution."""

    def __init__(
        self,
        db: Optional[MarkDatabase] = None,
        registry: Optional[OperatorToolRegistry] = None,
        permissions: Optional[PermissionManager] = None,
    ):
        self._db = db or mark_db
        self._registry = registry or operator_tool_registry
        self._permissions = permissions or permission_manager
        self._lock = threading.RLock()
        self._workers: Dict[str, threading.Thread] = {}
        self._tools_initialized = False

    def ensure_tools_registered(self) -> None:
        with self._lock:
            if self._tools_initialized:
                return
            register_core_operator_tools()
            # Optional modules registered gracefully as implemented
            for mod_path, fn_name in (
                ("backend.desktop.tools", "register_desktop_tools"),
                ("backend.files.tools", "register_file_tools"),
                ("backend.browser.tools", "register_browser_tools"),
                ("backend.collaboration.tools", "register_collaboration_tools"),
                ("backend.scheduler.tools", "register_scheduler_tools"),
                ("backend.integrations.tools", "register_integration_tools"),
                ("backend.notifications.tools", "register_notification_tools"),
            ):
                try:
                    mod = __import__(mod_path, fromlist=[fn_name])
                    fn = getattr(mod, fn_name, None)
                    if callable(fn):
                        fn()
                except ImportError:
                    pass
                except Exception as exc:
                    logger.warning("[OperatorEngine] Failed registering %s: %s", mod_path, exc)
            self._tools_initialized = True

    def refresh_tools(self) -> None:
        with self._lock:
            self._tools_initialized = False
        self.ensure_tools_registered()

    def classify_and_plan(self, user_message: str) -> OperatorIntentDecision:
        """
        Determines whether a natural-language message is a Mark 2.0 operator action,
        a task/memory update, an ambiguous command needing clarification, or normal chat.
        """
        self.ensure_tools_registered()
        text = (user_message or "").strip()
        if not text:
            return OperatorIntentDecision(is_operator_intent=False)
        low = text.lower()

        # 0. Check for genuinely ambiguous destructive or underspecified actions
        ambig = self._detect_ambiguity(text, low)
        if ambig:
            return OperatorIntentDecision(
                is_operator_intent=True,
                intent="clarification",
                clarification_needed=True,
                clarification_question=ambig,
                confidence=0.95,
            )

        # 1. Control commands (pause / resume / emergency stop)
        if re.search(r"^(?:mark,?\s*)?(?:emergency\s+stop|stop\s+all\s+automation|halt\s+everything)\b", low):
            res = self._permissions.trigger_emergency_stop("Requested via chat")
            return OperatorIntentDecision(
                is_operator_intent=True,
                intent="control_emergency_stop",
                direct_reply=f"Emergency stop activated. All autonomous operator tasks are halted. ({res})",
                confidence=1.0,
            )

        # 1b. Lightweight Memory Diagnostics & RAM Reclaim commands (work even under critical RAM pressure)
        if re.search(r"\b(?:free\s+(?:up\s+)?ram|free\s+(?:up\s+)?memory|unload\s+(?:the\s+)?(?:idle\s+)?model|reclaim\s+memory)\b", low):
            from backend.stability.runtime_manager import resource_monitor
            rec = resource_monitor.reclaim_memory(aggressive=True, unload_ollama=True)
            after = rec["after"]
            return OperatorIntentDecision(
                is_operator_intent=True,
                intent="system_free_memory",
                direct_reply=(
                    f"Memory cleanup complete (freed ~{rec['freed_ram_mb']:.0f} MB). "
                    f"Available RAM is now {after['available_mb']:.0f} MB / {after['total_mb']:.0f} MB "
                    f"({after['ram_percent']:.1f}% used, state: {after['level'].upper()})."
                ),
                confidence=0.98,
            )

        if re.search(
            r"^(?:mark,?\s*)?(?:check|show|get|display|report|what(?:'s| is)(?:\s+my|\s+the)?|how\s+much)\s+(?:the\s+|my\s+|current\s+)?(?:system\s+)?(?:memory\s+status|memory\s+diagnostics|ram\s+status|ram\s+usage|free\s+ram|available\s+ram)\b|^(?:mark,?\s*)?(?:memory\s+status|memory\s+diagnostics|ram\s+status)\b",
            low,
        ):
            from backend.stability.runtime_manager import resource_monitor
            diag = resource_monitor.get_detailed_diagnostics()
            ram = diag["ram"]
            gpu = diag["gpu"]
            ol = diag["ollama"]
            th = diag["thresholds"]
            loaded_str = ", ".join(m.get("name", "?") for m in ol.get("loaded_models", [])) or "none"
            return OperatorIntentDecision(
                is_operator_intent=True,
                intent="system_memory_status",
                direct_reply=(
                    f"**System Memory Diagnostics ({diag['pressure_level'].upper()}):**\n"
                    f"- System RAM: {ram['used_gb']:.2f} GB used / {ram['total_gb']:.2f} GB total "
                    f"(**{ram['available_mb']:.0f} MB available**, {ram['percent']:.1f}% used)\n"
                    f"- GPU VRAM ({gpu['name']}): {gpu['vram_used_mb']} MB used / {gpu['vram_total_mb']} MB total "
                    f"({gpu['vram_free_mb']} MB free)\n"
                    f"- Ollama ({ol['model_loading_status']}): {ol['process_ram_mb']:.0f} MB RAM, loaded models: {loaded_str}\n"
                    f"- Mark Backend: {diag['mark_backend']['process_ram_mb']:.0f} MB RAM\n"
                    f"- Thresholds: Warning < {th['warning_free_ram_mb']:.0f} MB / >= {th['warning_ram_percent']:.0f}%, "
                    f"Critical < {th['critical_free_ram_mb']:.0f} MB / >= {th['critical_ram_percent']:.0f}%"
                ),
                confidence=0.98,
            )

        # 2. Personal Task & Responsibility Manager (Module B) — skip if asking for a PDF/DOCX/Excel report
        wants_report_file = bool(re.search(r"\b(?:pdf|docx|word\s+doc|excel|xlsx|spreadsheet|report\s+(?:file|about|containing))\b", low))
        if not wants_report_file and not re.search(r"\b(?:schedule\s+a\s+task\s+for|every\s+day|every\s+morning|cron)\b", low):
            task_nl = personal_task_manager.handle_natural_language(text)
            if task_nl is not None:
                return OperatorIntentDecision(
                    is_operator_intent=True,
                    intent=f"task_manager:{task_nl['action']}",
                    direct_reply=self._format_task_nl_reply(task_nl),
                    confidence=0.96,
                )

        # 3. Deterministic multi-step & single-step tool routing
        steps = self._plan_deterministic_steps(text, low)
        if steps:
            bg = len(steps) >= 3 or any(s.tool_name.startswith(("browser.", "ai.collaborate")) for s in steps)
            return OperatorIntentDecision(
                is_operator_intent=True,
                intent="operator_workflow",
                steps=steps,
                run_in_background=False,  # Execute immediately and return verified output unless caller explicitly backgrounds
                confidence=0.9,
            )

        # 4. Detect operator-like action verbs that didn't match deterministic rules -> use LLM planner if available
        operator_signals = (
            "open ", "launch ", "switch to ", "focus ", "close ", "minimize ", "maximize ",
            "click ", "type ", "scroll ", "screenshot", "screen",
            "chrome", "vs code", "vscode", "notepad", "explorer", "settings", "folder",
            "downloads", "desktop", "documents", "find my", "latest pdf", "duplicate",
            "organize ", "rename ", "move file", "pdf ", "docx", "excel", "xlsx",
            "ask chatgpt", "chatgpt and gemini", "gemini and chatgpt", "compare ",
            "visit ", "website", "portal", "browser", "fill form", "download ",
            "schedule ", "remind me", "every morning", "daily briefing", "briefing",
            "email", "gmail", "inbox", "calendar", "meeting", "remember that",
            "pending work", "upcoming deadlines",
        )
        if any(sig in low for sig in operator_signals):
            llm_steps = self._plan_with_llm(text)
            if llm_steps:
                return OperatorIntentDecision(
                    is_operator_intent=True,
                    intent="operator_llm_workflow",
                    steps=llm_steps,
                    confidence=0.78,
                )

        return OperatorIntentDecision(is_operator_intent=False)

    @staticmethod
    def _detect_ambiguity(text: str, low: str) -> Optional[str]:
        if re.fullmatch(r"(?:mark,?\s*)?(?:delete|remove)\s+(?:my\s+)?files?\.?", low):
            return "Which specific folder or files do you want me to delete? Please provide the folder path or file pattern so I don't remove anything unintended."
        if re.fullmatch(r"(?:mark,?\s*)?(?:send|reply\s+to)\s+(?:the\s+|that\s+)?email\.?", low):
            return "Who should I send the email to, and what should the subject and message say?"
        if re.fullmatch(r"(?:mark,?\s*)?(?:submit|fill)\s+(?:the\s+|that\s+)?form\.?", low):
            return "Which website URL and form data would you like me to use?"
        if re.fullmatch(r"(?:mark,?\s*)?(?:open|launch)\s+(?:it|that|the\s+app)\.?", low):
            return "Which application or file would you like me to open?"
        return None

    def _plan_deterministic_steps(self, text: str, low: str) -> List[OperatorStep]:
        steps: List[OperatorStep] = []
        avail = {t["name"] for t in self._registry.list_tools()}

        # A. Daily Briefing
        if re.search(r"\b(?:daily\s+briefing|morning\s+briefing|give\s+me\s+(?:my\s+)?briefing)\b", low):
            if "briefing.generate" in avail:
                steps.append(OperatorStep(0, "briefing.generate", {}, "Generate daily briefing"))
                return steps

        # B. AI Collaboration: ChatGPT + Gemini
        if ("chatgpt" in low and "gemini" in low) and any(k in low for k in ("ask", "compare", "analyze", "research", "collaborate", "both")):
            if "open chrome" in low and "desktop.open_app" in avail and "browser." not in low:
                # Handle "Open Chrome, open ChatGPT and Gemini in separate tabs, and prepare both for a research task"
                if "desktop.open_chrome_tabs" in avail:
                    steps.append(OperatorStep(
                        0,
                        "desktop.open_chrome_tabs",
                        {"urls": ["https://chatgpt.com", "https://gemini.google.com"], "prompt_note": text},
                        "Open Chrome with ChatGPT and Gemini in separate tabs",
                    ))
                    return steps
            if "ai.collaborate" in avail:
                steps.append(OperatorStep(
                    0,
                    "ai.collaborate",
                    {"prompt": text, "models": ["chatgpt", "gemini"]},
                    "Query ChatGPT and Gemini and compare their responses",
                ))
                return steps

        # C. Prepare PDF / DOCX / Excel report about pending tasks/deadlines
        if re.search(r"\b(?:prepare|generate|create|export|make)\b", low) and re.search(r"\b(?:pending|deadlines|responsibilities|tasks|schedule)\b", low):
            fmt = "pdf"
            if any(w in low for w in ("docx", "word")):
                fmt = "docx"
            elif any(w in low for w in ("excel", "xlsx", "spreadsheet")):
                fmt = "xlsx"
            tool_name = f"files.generate_{fmt}_report"
            if tool_name in avail:
                steps.append(OperatorStep(
                    0,
                    tool_name,
                    {"title": "Pending Responsibilities & Upcoming Deadlines", "include_tasks": True, "query": text},
                    f"Generate professional {fmt.upper()} report from persistent task database",
                ))
                return steps

        # D. Organize Downloads / folder
        m_org = re.search(r"\borganize\s+(?:my\s+)?(downloads|desktop|documents|[a-z]:\\[^\s]+)\b", low)
        if m_org and "files.organize_folder" in avail:
            target = m_org.group(1)
            steps.append(OperatorStep(0, "files.organize_folder", {"folder": target}, f"Organize {target} folder by file category"))
            return steps

        # E. Find latest PDF / search files
        m_find = re.search(r"\bfind\s+(?:my\s+)?(?:latest|recent|newest)?\s*(pdf|docx|xlsx|pptx|image|file|files|documents?)\b(?:\s+(?:in|under|named|matching)\s+(.+))?", low)
        if m_find and "files.search" in avail:
            ftype = m_find.group(1).rstrip("s")
            extra = (m_find.group(2) or "").strip()
            ext = f".{ftype}" if ftype in ("pdf", "docx", "xlsx", "pptx") else ""
            steps.append(OperatorStep(0, "files.search", {"query": extra, "extension": ext, "sort_by": "mtime", "limit": 10}, f"Search local files ({ftype})"))
            return steps

        # F. Find duplicates
        m_dup = re.search(r"\b(?:find|check|detect)\s+duplicates?\s*(?:in\s+(.+))?", low)
        if m_dup and "files.find_duplicates" in avail:
            folder = (m_dup.group(1) or "downloads").strip()
            steps.append(OperatorStep(0, "files.find_duplicates", {"folder": folder}, f"Scan {folder} for duplicate files"))
            return steps

        # G. Schedule a recurring or future task/job
        m_sched = re.search(r"\bschedule\s+(?:a\s+)?(?:task|job|reminder|briefing)?\s*(?:to\s+)?(.+?)\s+(?:for|at|every)\s+(.+)$", low)
        if m_sched and "scheduler.create_job" in avail:
            desc = m_sched.group(1).strip()
            when = m_sched.group(2).strip()
            dl_ts, dl_iso = parse_deadline(when)
            steps.append(OperatorStep(
                0,
                "scheduler.create_job",
                {"name": desc[:80], "when": when, "run_at_ts": dl_ts, "instruction": text},
                f"Schedule persistent job '{desc[:50]}' ({dl_iso or when})",
            ))
            return steps

        # H. Open Chrome + search
        m_chrome_search = re.search(r"\bopen\s+chrome\s+and\s+search\s+(?:for\s+)?(.+)$", text, re.IGNORECASE)
        if m_chrome_search:
            query = m_chrome_search.group(1).strip()
            if "desktop.open_chrome_tabs" in avail:
                from urllib.parse import quote_plus
                url = f"https://www.google.com/search?q={quote_plus(query)}"
                steps.append(OperatorStep(0, "desktop.open_chrome_tabs", {"urls": [url]}, f"Open Chrome and search for '{query}'"))
                return steps

        # I. Open application / folder / settings
        m_open = re.match(r"^(?:mark,?\s*)?(?:open|launch|start)\s+(.+?)[.!]*$", text, re.IGNORECASE)
        if m_open and "desktop.open_app" in avail:
            target = m_open.group(1).strip()
            if target.lower() in ("downloads", "documents", "desktop", "pictures", "folder"):
                if "desktop.open_folder" in avail:
                    steps.append(OperatorStep(0, "desktop.open_folder", {"folder": target}, f"Open {target} folder"))
                    return steps
            elif "windows settings" in target.lower() or target.lower() == "settings":
                steps.append(OperatorStep(0, "desktop.open_app", {"app_name": "ms-settings:"}, "Open Windows Settings"))
                return steps
            else:
                steps.append(OperatorStep(0, "desktop.open_app", {"app_name": target}, f"Launch application '{target}'"))
                return steps

        # J. Switch / focus window
        m_switch = re.match(r"^(?:mark,?\s*)?(?:switch\s+to|focus(?:\s+on)?|activate)\s+(.+?)[.!]*$", text, re.IGNORECASE)
        if m_switch and "desktop.focus_window" in avail:
            win_title = m_switch.group(1).strip()
            steps.append(OperatorStep(0, "desktop.focus_window", {"title_query": win_title}, f"Focus window matching '{win_title}'"))
            return steps

        # K. Email / Calendar queries
        if any(k in low for k in ("unread email", "check my email", "summarize my email", "recent email")) and "email.list" in avail:
            steps.append(OperatorStep(0, "email.list", {"query": "is:unread" if "unread" in low else "", "max_results": 10}, "Fetch recent emails"))
            return steps
        if any(k in low for k in ("my calendar", "today's schedule", "upcoming events", "calendar conflicts")) and "calendar.list_events" in avail:
            steps.append(OperatorStep(0, "calendar.list_events", {"days_ahead": 7}, "Check Google Calendar events and conflicts"))
            return steps

        # L. Remember fact explicitly
        m_rem = re.match(r"^(?:mark,?\s*)?(?:remember\s+that|note\s+that)\s+(.+)$", text, re.IGNORECASE)
        if m_rem and "memory.remember" in avail:
            steps.append(OperatorStep(0, "memory.remember", {"content": m_rem.group(1).strip(), "category": "fact"}, "Save fact to persistent memory"))
            return steps

        return []

    def _plan_with_llm(self, user_message: str) -> List[OperatorStep]:
        """Uses local Ollama model to decompose novel multi-step operator commands into registered tool calls."""
        try:
            from backend.providers.llm_clients import ollama_client
        except Exception:
            return []

        tools_desc = self._registry.describe_for_prompt()
        sys_prompt = (
            "You are Mark's Operator Task Planner. Convert the user's instruction into a JSON array of tool steps.\n"
            "ONLY use tools from the list below. Never invent shell commands or unregistered tools.\n"
            "Return strictly valid JSON: {\"steps\": [{\"tool_name\": \"...\", \"args\": {...}, \"description\": \"...\"}]}\n"
            "If no tools apply, return {\"steps\": []}.\n\n"
            f"Available Tools:\n{tools_desc}"
        )
        model_name = os.environ.get("MODEL", "qwen3.5:4b")
        res = ollama_client.chat(
            model=model_name,
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_message[:1200]},
            ],
            options={"temperature": 0.0, "num_ctx": 4096, "num_predict": 512},
            think=False,
            json_format=True,
            timeout=25.0,
        )
        if not res.text:
            return []
        try:
            parsed = json.loads(res.text)
            raw_steps = parsed.get("steps", [])
            if not isinstance(raw_steps, list):
                return []
            avail = {t["name"] for t in self._registry.list_tools()}
            out: List[OperatorStep] = []
            for idx, item in enumerate(raw_steps[:8]):
                if not isinstance(item, dict):
                    continue
                tname = str(item.get("tool_name", "")).strip()
                if tname not in avail:
                    continue
                args = item.get("args") if isinstance(item.get("args"), dict) else {}
                desc = str(item.get("description", f"Execute {tname}"))
                out.append(OperatorStep(step_index=idx, tool_name=tname, args=args, description=desc))
            return out
        except Exception:
            return []

    def _save_run(
        self,
        run_id: str,
        conversation_id: str,
        user_request: str,
        intent: str,
        status: str,
        steps: List[OperatorStep],
        current_step_index: int,
        result_summary: str = "",
        error: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        now = time.time()
        with self._db.connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO operator_runs (
                    run_id, conversation_id, user_request, intent, status,
                    steps_json, current_step_index, result_summary, error,
                    metadata_json, created_at, updated_at
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                    COALESCE((SELECT created_at FROM operator_runs WHERE run_id = ?), ?),
                    ?
                )
                """,
                (
                    run_id, conversation_id, user_request, intent, status,
                    json.dumps([s.to_dict() for s in steps]), int(current_step_index),
                    result_summary[:4000], error[:1000], json.dumps(metadata or {}),
                    run_id, now, now,
                ),
            )

    def _save_checkpoint(self, run_id: str, step: OperatorStep) -> None:
        cp_id = f"opcp_{uuid.uuid4().hex[:10]}"
        with self._db.connection() as conn:
            conn.execute(
                """
                INSERT INTO operator_step_checkpoints (checkpoint_id, run_id, step_index, tool_name, status, state_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (cp_id, run_id, step.step_index, step.tool_name, step.status, json.dumps(step.to_dict()), time.time()),
            )

    def execute_steps(
        self,
        user_request: str,
        steps: List[OperatorStep],
        intent: str = "operator_workflow",
        conversation_id: str = "default",
        run_id: Optional[str] = None,
        start_index: int = 0,
        approved_step_index: Optional[int] = None,
        progress_callback: Optional[Callable[[str, str], None]] = None,
        step_event_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        self.ensure_tools_registered()
        rid = run_id or f"oprun_{uuid.uuid4().hex[:10]}"
        t_run_start = time.perf_counter()
        self._save_run(rid, conversation_id, user_request, intent, "running", steps, start_index)

        def _emit_step_state(overall_status: str, cur_idx: int) -> None:
            if callable(step_event_callback):
                try:
                    step_event_callback({
                        "type": "operator_execution",
                        "run_id": rid,
                        "status": overall_status,
                        "current_step_index": cur_idx,
                        "elapsed_sec": round(time.perf_counter() - t_run_start, 3),
                        "steps": [
                            {
                                "step_index": s.step_index,
                                "tool_name": s.tool_name,
                                "description": s.description,
                                "status": s.status,
                                "verified": s.verified,
                                "error": s.error,
                            }
                            for s in steps
                        ],
                    })
                except Exception:
                    pass

        _emit_step_state("running", start_index)

        completed_steps = 0
        failed_steps = 0
        waiting_approval = False
        approval_id = ""
        summaries: List[str] = []

        for idx in range(start_index, len(steps)):
            step = steps[idx]
            if self._permissions.is_emergency_stopped():
                self._save_run(rid, conversation_id, user_request, intent, "cancelled", steps, idx, error="Emergency stop triggered")
                return {
                    "run_id": rid,
                    "status": "cancelled",
                    "reply": "Execution halted: Emergency stop is active.",
                    "steps": [s.to_dict() for s in steps],
                }
            if self._permissions.is_paused():
                self._save_run(rid, conversation_id, user_request, intent, "paused", steps, idx, error="Paused by user")
                return {
                    "run_id": rid,
                    "status": "paused",
                    "reply": f"Workflow paused at step {idx + 1}/{len(steps)} ({step.description}).",
                    "steps": [s.to_dict() for s in steps],
                }

            if callable(progress_callback):
                try:
                    progress_callback("operator_step", f"Step {idx + 1}/{len(steps)}: {step.description}")
                except Exception:
                    pass

            step.status = "running"
            _emit_step_state("running", idx)
            outcome: Optional[ToolExecutionOutcome] = None
            attempts = 0
            max_attempts = max(1, step.max_retries + 1)
            is_approved = (approved_step_index == idx)

            while attempts < max_attempts:
                attempts += 1
                outcome = self._registry.execute(step.tool_name, step.args, run_id=rid, approved=is_approved)
                if outcome.success or outcome.requires_approval:
                    break
                if attempts < max_attempts:
                    time.sleep(0.4 * attempts)

            assert outcome is not None
            if outcome.requires_approval:
                step.status = "waiting_approval"
                step.error = outcome.error
                waiting_approval = True
                approval_id = outcome.approval_id
                self._save_checkpoint(rid, step)
                self._save_run(rid, conversation_id, user_request, intent, "waiting_approval", steps, idx, error=outcome.error)
                summaries.append(f"- **Step {idx + 1} ({step.description})**: Waiting for your confirmation (Approval ID: `{approval_id}`).")
                break

            if outcome.success:
                step.status = "completed"
                step.verified = outcome.verified
                step.result = outcome.data
                completed_steps += 1
                v_tag = "verified" if outcome.verified else "unverified"
                summaries.append(f"- **Step {idx + 1} ({step.description})**: {outcome.summary} [{v_tag}]")
            else:
                step.status = "failed"
                step.error = outcome.error
                failed_steps += 1
                summaries.append(f"- **Step {idx + 1} ({step.description})**: FAILED — {outcome.error}")

            self._save_checkpoint(rid, step)
            self._save_run(rid, conversation_id, user_request, intent, "running", steps, idx + 1)
            _emit_step_state("running", idx + 1)

        if waiting_approval:
            final_status = "waiting_approval"
        elif failed_steps > 0 and completed_steps == 0:
            final_status = "failed"
        elif failed_steps > 0:
            final_status = "partial"
        else:
            final_status = "completed"

        elapsed_total = round(time.perf_counter() - t_run_start, 3)
        _emit_step_state(final_status, len(steps))
        reply = self._format_execution_reply(final_status, summaries, steps)
        self._save_run(rid, conversation_id, user_request, intent, final_status, steps, len(steps), result_summary=reply)
        return {
            "run_id": rid,
            "status": final_status,
            "reply": reply,
            "elapsed_sec": elapsed_total,
            "completed_steps": completed_steps,
            "failed_steps": failed_steps,
            "approval_id": approval_id,
            "steps": [s.to_dict() for s in steps],
        }

    def start_background_run(
        self,
        user_request: str,
        steps: List[OperatorStep],
        intent: str = "operator_background",
        conversation_id: str = "default",
    ) -> str:
        rid = f"oprun_{uuid.uuid4().hex[:10]}"
        self._save_run(rid, conversation_id, user_request, intent, "pending", steps, 0)

        def _worker():
            try:
                self.execute_steps(
                    user_request=user_request,
                    steps=steps,
                    intent=intent,
                    conversation_id=conversation_id,
                    run_id=rid,
                )
            except Exception as exc:
                logger.exception("[OperatorEngine] Background run %s crashed", rid)
                self._save_run(rid, conversation_id, user_request, intent, "failed", steps, 0, error=str(exc))

        t = threading.Thread(target=_worker, name=f"MarkOp-{rid}", daemon=False)
        with self._lock:
            self._workers[rid] = t
        t.start()
        return rid

    def resume_run(self, run_id: str, approved_step_index: Optional[int] = None) -> Optional[Dict[str, Any]]:
        run = self.get_run(run_id)
        if not run:
            return None
        steps = [OperatorStep(**s) for s in run["steps"]]
        idx = int(run.get("current_step_index", 0))
        return self.execute_steps(
            user_request=run["user_request"],
            steps=steps,
            intent=run["intent"],
            conversation_id=run["conversation_id"],
            run_id=run_id,
            start_index=idx,
            approved_step_index=approved_step_index,
        )

    def resume_unfinished_runs(self) -> List[str]:
        """Finds runs interrupted by shutdown/restart and resumes eligible ones in background."""
        resumed: List[str] = []
        with self._db.connection() as conn:
            rows = conn.execute(
                "SELECT run_id, user_request, intent, conversation_id, steps_json, current_step_index FROM operator_runs WHERE status IN ('running', 'pending')"
            ).fetchall()
        for r in rows:
            rid = r["run_id"]
            steps = [OperatorStep(**s) for s in json.loads(r["steps_json"] or "[]")]
            idx = int(r["current_step_index"] or 0)
            if idx < len(steps):
                def _bg(run_id=rid, req=r["user_request"], it=r["intent"], cid=r["conversation_id"], st=steps, si=idx):
                    self.execute_steps(req, st, intent=it, conversation_id=cid, run_id=run_id, start_index=si)
                t = threading.Thread(target=_bg, name=f"MarkResume-{rid}", daemon=False)
                t.start()
                resumed.append(rid)
        return resumed

    def get_run(self, run_id: str) -> Optional[Dict[str, Any]]:
        with self._db.connection() as conn:
            row = conn.execute("SELECT * FROM operator_runs WHERE run_id = ?", (run_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        d["steps"] = json.loads(d.pop("steps_json") or "[]")
        d["metadata"] = json.loads(d.pop("metadata_json") or "{}")
        return d

    def list_runs(self, limit: int = 30) -> List[Dict[str, Any]]:
        with self._db.connection() as conn:
            rows = conn.execute("SELECT * FROM operator_runs ORDER BY updated_at DESC LIMIT ?", (int(limit),)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["steps"] = json.loads(d.pop("steps_json") or "[]")
            d["metadata"] = json.loads(d.pop("metadata_json") or "{}")
            out.append(d)
        return out

    @staticmethod
    def _format_task_nl_reply(res: Dict[str, Any]) -> str:
        action = res.get("action")
        if action == "tasks_created":
            created = res.get("created_tasks", [])
            analysis = res.get("analysis", {})
            lines = [f"Saved **{len(created)}** task(s) to your persistent responsibility tracker:"]
            for t in created:
                dl = t.get("deadline_iso") or "No deadline"
                lines.append(f"- **{t['title']}** — Priority: `{t['priority'].upper()}`, Deadline: `{dl}`")
            sched = analysis.get("recommended_schedule") or []
            if sched:
                lines.append("\n**Recommended Preparation Schedule:**")
                for s in sched[:5]:
                    lines.append(f"{s['order']}. **{s['title']}** (`{s['priority'].upper()}`, due `{s['deadline']}`) -> {s['suggested_slot']}")
            conflicts = analysis.get("conflicts") or []
            if conflicts:
                lines.append("\n**Scheduling Notice:**")
                for c in conflicts:
                    lines.append(f"- Conflict between **{c['task_a']}** and **{c['task_b']}** around `{c['window']}`.")
            return "\n".join(lines)

        if action == "task_completed":
            comp = res["completed_task"]
            rem = res.get("remaining_tasks", [])
            lines = [f"Marked **{comp['title']}** as **COMPLETED** (100%)."]
            if rem:
                lines.append(f"\nUpdated active priorities ({len(rem)} remaining):")
                for t in rem[:5]:
                    lines.append(f"- **{t['title']}** — Priority: `{t['priority'].upper()}`, Deadline: `{t.get('deadline_iso') or 'None'}`")
            else:
                lines.append("You have no remaining active tasks.")
            return "\n".join(lines)

        if action == "task_rescheduled":
            t = res["task"]
            return f"Updated **{t['title']}** deadline to `{res['new_deadline']}`."

        if action == "list_tasks":
            tasks = res.get("tasks", [])
            analysis = res.get("analysis", {})
            if not tasks:
                return "You have no active pending responsibilities right now."
            lines = [f"You have **{len(tasks)}** active responsibility item(s):"]
            for t in tasks[:12]:
                lines.append(f"- **[{t['priority'].upper()}] {t['title']}** — Status: `{t['status']}`, Deadline: `{t.get('deadline_iso') or 'None'}`")
            if analysis.get("overdue"):
                lines.append(f"\nAttention: **{len(analysis['overdue'])}** task(s) are currently overdue.")
            return "\n".join(lines)

        return "Task database updated."

    @staticmethod
    def _format_execution_reply(status: str, summaries: List[str], steps: List[OperatorStep]) -> str:
        header = {
            "completed": "Completed",
            "partial": "Partially Completed (some steps failed)",
            "failed": "Failed",
            "waiting_approval": "Paused — Confirmation Required",
        }.get(status, status.title())
        lines = [f"**Operator Execution {header}:**", ""] + summaries
        for s in steps:
            if s.status == "completed" and isinstance(s.result, dict):
                if s.result.get("output_path"):
                    lines.append(f"\nOutput file: `{s.result['output_path']}`")
                if s.result.get("comparison_markdown"):
                    lines.append("\n" + s.result["comparison_markdown"])
                elif s.result.get("briefing_markdown"):
                    lines.append("\n" + s.result["briefing_markdown"])
        return "\n".join(lines)


operator_engine = OperatorEngine()
