"""
Module H — Persistent Background Automation & Scheduler for Mark 2.0.
Uses APScheduler (when installed) + SQLite (`scheduled_jobs`) persistence so scheduled
tasks, deadline reminders, and daily briefings survive application and Windows restarts.
Explicitly distinguishes cloud/data jobs from desktop GUI jobs requiring an active session.
"""

from datetime import datetime, timedelta
import json
import logging
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional
import uuid

try:
    from apscheduler.schedulers.background import BackgroundScheduler
    from apscheduler.triggers.cron import CronTrigger
    from apscheduler.triggers.date import DateTrigger
    from apscheduler.triggers.interval import IntervalTrigger
except ImportError:
    BackgroundScheduler = None
    CronTrigger = DateTrigger = IntervalTrigger = None

from backend.desktop.operator import desktop_operator
from backend.notifications.briefing import briefing_generator
from backend.notifications.manager import notification_manager
from backend.operator_core.permissions import permission_manager
from backend.operator_core.task_manager import parse_deadline, personal_task_manager
from backend.persistence.database import MarkDatabase, mark_db

logger = logging.getLogger("Mark.Scheduler")


class PersistentBackgroundScheduler:
    """SQLite-backed persistent job scheduler with restart recovery and session awareness."""

    def __init__(
        self,
        db: Optional[MarkDatabase] = None,
        tick_interval_sec: float = 15.0,
    ):
        self._db = db or mark_db
        self._tick_interval_sec = tick_interval_sec
        self._lock = threading.RLock()
        self._running = False
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._apscheduler = BackgroundScheduler(daemon=True) if BackgroundScheduler is not None else None
        self._custom_handlers: Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]] = {}

    def register_handler(self, job_type: str, fn: Callable[[Dict[str, Any]], Dict[str, Any]]) -> None:
        self._custom_handlers[job_type] = fn

    def start(self) -> Dict[str, Any]:
        with self._lock:
            if self._running:
                return {"running": True, "recovered_jobs": 0}
            self._stop_event.clear()
            self._running = True
            if self._apscheduler is not None and not self._apscheduler.running:
                self._apscheduler.start()
            recovered = self._recover_persisted_jobs()
            self._thread = threading.Thread(target=self._monitor_loop, name="MarkSchedulerWorker", daemon=True)
            self._thread.start()
            logger.info("[Scheduler] Started persistent background worker (recovered %d job(s)).", recovered)
            return {"running": True, "recovered_jobs": recovered}

    def stop(self) -> None:
        with self._lock:
            self._running = False
            self._stop_event.set()
            if self._apscheduler is not None and self._apscheduler.running:
                try:
                    self._apscheduler.shutdown(wait=False)
                except Exception:
                    pass

    def _recover_persisted_jobs(self) -> int:
        jobs = self.list_jobs(enabled_only=True)
        count = 0
        for job in jobs:
            self._sync_apscheduler_job(job)
            count += 1
        return count

    def _compute_next_run(self, trigger_type: str, trigger_spec: Dict[str, Any], from_ts: Optional[float] = None) -> Optional[float]:
        now = from_ts or time.time()
        tt = trigger_type.lower().strip()
        if tt == "once":
            if trigger_spec.get("run_at_ts"):
                return float(trigger_spec["run_at_ts"])
            if trigger_spec.get("when"):
                ts, _ = parse_deadline(str(trigger_spec["when"]))
                if ts is not None:
                    return ts
            return now + float(trigger_spec.get("delay_seconds", 60))
        if tt == "interval":
            sec = max(5.0, float(trigger_spec.get("seconds", 3600)))
            return now + sec
        if tt == "cron":
            hour = int(trigger_spec.get("hour", 8))
            minute = int(trigger_spec.get("minute", 0))
            dt_now = datetime.fromtimestamp(now)
            target = dt_now.replace(hour=hour, minute=minute, second=0, microsecond=0)
            if target <= dt_now:
                target += timedelta(days=1)
            return target.timestamp()
        return None

    def schedule_job(
        self,
        name: str,
        job_type: str = "operator_instruction",
        trigger_type: str = "once",
        trigger_spec: Optional[Dict[str, Any]] = None,
        payload: Optional[Dict[str, Any]] = None,
        requires_active_session: bool = False,
    ) -> Dict[str, Any]:
        spec = dict(trigger_spec or {})
        pl = dict(payload or {})
        now = time.time()
        next_run = self._compute_next_run(trigger_type, spec, from_ts=now)
        job_id = f"job_{uuid.uuid4().hex[:10]}"

        with self._lock:
            with self._db.connection() as conn:
                conn.execute(
                    """
                    INSERT INTO scheduled_jobs (
                        job_id, name, job_type, trigger_type, trigger_spec_json,
                        payload_json, requires_active_session, enabled, status,
                        next_run_at, last_run_at, last_result_json, last_error,
                        run_count, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 1, 'scheduled', ?, NULL, '{}', '', 0, ?, ?)
                    """,
                    (
                        job_id, name[:180], job_type, trigger_type.lower().strip(),
                        json.dumps(spec), json.dumps(pl), 1 if requires_active_session else 0,
                        next_run, now, now,
                    ),
                )
        job = self.get_job(job_id)
        if job and self._running:
            self._sync_apscheduler_job(job)
        return job or {"job_id": job_id, "name": name}

    def _sync_apscheduler_job(self, job: Dict[str, Any]) -> None:
        if self._apscheduler is None or not self._apscheduler.running:
            return
        jid = job["job_id"]
        try:
            if self._apscheduler.get_job(jid):
                self._apscheduler.remove_job(jid)
        except Exception:
            pass
        tt = job["trigger_type"]
        spec = job["trigger_spec"]
        try:
            if tt == "once" and job.get("next_run_at"):
                run_dt = datetime.fromtimestamp(max(time.time() + 0.5, float(job["next_run_at"])))
                self._apscheduler.add_job(self.execute_job_now, DateTrigger(run_date=run_dt), args=[jid], id=jid, replace_existing=True)
            elif tt == "interval":
                sec = max(5, int(spec.get("seconds", 3600)))
                self._apscheduler.add_job(self.execute_job_now, IntervalTrigger(seconds=sec), args=[jid], id=jid, replace_existing=True)
            elif tt == "cron":
                self._apscheduler.add_job(
                    self.execute_job_now,
                    CronTrigger(hour=int(spec.get("hour", 8)), minute=int(spec.get("minute", 0))),
                    args=[jid],
                    id=jid,
                    replace_existing=True,
                )
        except Exception as exc:
            logger.debug("[Scheduler] APScheduler sync notice for %s: %s", jid, exc)

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._db.connection() as conn:
            r = conn.execute("SELECT * FROM scheduled_jobs WHERE job_id = ?", (job_id,)).fetchone()
        return self._row_to_job(r) if r else None

    def list_jobs(self, enabled_only: bool = False) -> List[Dict[str, Any]]:
        with self._db.connection() as conn:
            if enabled_only:
                rows = conn.execute("SELECT * FROM scheduled_jobs WHERE enabled = 1 ORDER BY COALESCE(next_run_at, 9e12) ASC").fetchall()
            else:
                rows = conn.execute("SELECT * FROM scheduled_jobs ORDER BY created_at DESC").fetchall()
        return [self._row_to_job(r) for r in rows]

    def cancel_job(self, job_id: str) -> bool:
        with self._lock:
            if self._apscheduler is not None:
                try:
                    if self._apscheduler.get_job(job_id):
                        self._apscheduler.remove_job(job_id)
                except Exception:
                    pass
            with self._db.connection() as conn:
                cur = conn.execute(
                    "UPDATE scheduled_jobs SET enabled = 0, status = 'cancelled', updated_at = ? WHERE job_id = ?",
                    (time.time(), job_id),
                )
                return cur.rowcount > 0

    @staticmethod
    def _row_to_job(r: Any) -> Dict[str, Any]:
        d = dict(r)
        d["requires_active_session"] = bool(d["requires_active_session"])
        d["enabled"] = bool(d["enabled"])
        d["trigger_spec"] = json.loads(d.pop("trigger_spec_json") or "{}")
        d["payload"] = json.loads(d.pop("payload_json") or "{}")
        d["last_result"] = json.loads(d.pop("last_result_json") or "{}")
        d["next_run_iso"] = datetime.fromtimestamp(d["next_run_at"]).strftime("%Y-%m-%d %H:%M:%S") if d.get("next_run_at") else ""
        return d

    def execute_job_now(self, job_id: str) -> Dict[str, Any]:
        job = self.get_job(job_id)
        if not job or not job["enabled"]:
            return {"success": False, "error": "Job missing or disabled"}

        if permission_manager.is_emergency_stopped() or permission_manager.is_paused():
            return {"success": False, "deferred": True, "error": "Paused or emergency stop active"}

        if job["requires_active_session"]:
            active, reason = desktop_operator.is_session_active()
            if not active:
                notification_manager.notify(
                    title=f"Deferred Desktop Job: {job['name']}",
                    message=f"Waiting for active Windows session ({reason}).",
                    category="system",
                    send_desktop_toast=False,
                )
                with self._db.connection() as conn:
                    conn.execute(
                        "UPDATE scheduled_jobs SET status = 'deferred_locked', last_error = ?, updated_at = ? WHERE job_id = ?",
                        (reason, time.time(), job_id),
                    )
                return {"success": False, "deferred": True, "error": reason}

        now = time.time()
        result: Dict[str, Any] = {}
        err = ""
        try:
            jtype = job["job_type"]
            payload = job["payload"]
            if jtype in self._custom_handlers:
                result = self._custom_handlers[jtype](payload)
            elif jtype == "daily_briefing":
                result = briefing_generator.generate()
                notification_manager.notify("Mark 2.0 Daily Briefing", result.get("summary", "Briefing ready"), category="briefing")
            elif jtype == "reminder":
                msg = str(payload.get("message") or job["name"])
                result = notification_manager.notify(f"Reminder: {job['name']}", msg, category="deadline", severity="high")
                result["success"] = True
            elif jtype == "operator_instruction":
                from backend.operator_core.engine import operator_engine
                instr = str(payload.get("instruction") or job["name"])
                dec = operator_engine.classify_and_plan(instr)
                if dec.direct_reply:
                    result = {"success": True, "reply": dec.direct_reply}
                elif dec.steps:
                    result = operator_engine.execute_steps(instr, dec.steps, intent=dec.intent)
                    result["success"] = result.get("status") in ("completed", "partial")
                else:
                    result = {"success": True, "summary": f"Reminder triggered: {instr}"}
            else:
                result = {"success": False, "error": f"Unknown job_type '{jtype}'"}
        except Exception as exc:
            err = str(exc)
            result = {"success": False, "error": err}

        is_once = (job["trigger_type"] == "once")
        next_ts = None if is_once else self._compute_next_run(job["trigger_type"], job["trigger_spec"], from_ts=now + 1.0)
        new_status = "completed" if (is_once and result.get("success", True)) else ("scheduled" if not err else "error")
        new_enabled = 0 if is_once else 1

        with self._db.connection() as conn:
            conn.execute(
                """
                UPDATE scheduled_jobs
                SET enabled = ?, status = ?, next_run_at = ?, last_run_at = ?,
                    last_result_json = ?, last_error = ?, run_count = run_count + 1, updated_at = ?
                WHERE job_id = ?
                """,
                (new_enabled, new_status, next_ts, now, json.dumps(result, default=str)[:4000], err[:800], now, job_id),
            )
        return result

    def check_due_jobs_and_deadlines(self) -> Dict[str, int]:
        """Checks due scheduled jobs and personal task reminders/overdue items."""
        now = time.time()
        ran = 0
        for job in self.list_jobs(enabled_only=True):
            if job.get("next_run_at") is not None and float(job["next_run_at"]) <= now:
                self.execute_job_now(job["job_id"])
                ran += 1

        notified = 0
        for task in personal_task_manager.list_tasks(include_completed=False):
            changed = False
            for rem in task.reminders:
                if not rem.get("sent") and rem.get("remind_at") and float(rem["remind_at"]) <= now:
                    notification_manager.notify(
                        title=f"Deadline Reminder: {task.title}",
                        message=f"Priority: {task.priority.upper()} | Due: {task.deadline_iso or 'Soon'}",
                        category="deadline",
                        severity="high" if task.priority in ("critical", "high") else "normal",
                    )
                    rem["sent"] = True
                    changed = True
                    notified += 1
            if changed:
                personal_task_manager.update_task(task.task_id, reminders=task.reminders)
        return {"jobs_executed": ran, "reminders_sent": notified}

    def _monitor_loop(self) -> None:
        while not self._stop_event.wait(self._tick_interval_sec):
            if not self._running:
                break
            try:
                self.check_due_jobs_and_deadlines()
            except Exception as exc:
                logger.debug("[Scheduler] Monitor tick error: %s", exc)

    def register_windows_startup(self, enable: bool = True) -> Dict[str, Any]:
        """Creates or removes a Windows Task Scheduler logon task (or Startup batch launcher) for Mark."""
        if sys.platform != "win32":
            return {"success": False, "error": "Windows startup integration requires Windows."}
        root = Path(__file__).resolve().parent.parent.parent
        python_exe = sys.executable
        launcher = root / "launcher.py"
        startup_dir = Path(os.environ.get("APPDATA", "")) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Startup"
        bat_path = startup_dir / "Mark2_AutoStart.bat"

        if not enable:
            removed = False
            if bat_path.is_file():
                bat_path.unlink()
                removed = True
            return {"success": True, "verified": not bat_path.exists(), "removed": removed, "summary": "Removed Mark 2.0 from Windows Startup."}

        startup_dir.mkdir(parents=True, exist_ok=True)
        bat_content = f'@echo off\ncd /d "{root}"\nstart "" /min "{python_exe}" "{launcher}"\n'
        bat_path.write_text(bat_content, encoding="utf-8")
        ok = bat_path.is_file()
        return {
            "success": ok,
            "verified": ok,
            "startup_script": str(bat_path),
            "summary": f"Registered Mark 2.0 Windows Startup launcher at `{bat_path}`.",
        }


background_scheduler = PersistentBackgroundScheduler()
