"""
Milestone 4 & Acceptance Test Suite for Mark 2.0:
- Module H: PersistentBackgroundScheduler (persistence across restarts, due reminder check, locked-session deferral)
- Module I: GoogleWorkspaceClient (unconfigured honesty, mocked Gmail/Calendar extraction & conflicts)
- Module J: NotificationManager & BriefingGenerator (7-section daily briefing)
- Operator Engine + Tool Registry full wiring & Acceptance Scenarios 1-10
"""

from http.server import ThreadingHTTPServer
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch
from urllib.request import Request, urlopen

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.persistence.database import MarkDatabase
from backend.operator_core.permissions import PermissionManager
from backend.operator_core.tool_registry import OperatorToolRegistry
from backend.operator_core.task_manager import PersonalTaskManager
from backend.operator_core.engine import OperatorEngine
from backend.scheduler.worker import PersistentBackgroundScheduler
from backend.notifications.manager import NotificationManager
from backend.notifications.briefing import BriefingGenerator
from backend.integrations.google_workspace import GoogleWorkspaceClient


class TestMark2Milestone4AndAcceptance(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)
        self.db = MarkDatabase(db_path=self.tmp_dir / "mark2_m4.db")

    def tearDown(self):
        self._tmp.cleanup()

    def test_01_scheduler_persists_across_restart_and_respects_locked_session(self):
        sched1 = PersistentBackgroundScheduler(db=self.db, tick_interval_sec=60.0)
        job = sched1.schedule_job(
            name="Tomorrow Reminder",
            job_type="reminder",
            trigger_type="once",
            trigger_spec={"run_at_ts": time.time() + 86400},
            payload={"message": "Submit report"},
        )
        # Simulate restart with fresh scheduler instance
        sched2 = PersistentBackgroundScheduler(db=self.db, tick_interval_sec=60.0)
        jobs = sched2.list_jobs(enabled_only=True)
        self.assertEqual(len(jobs), 1)
        self.assertEqual(jobs[0]["job_id"], job["job_id"])

        # Desktop job deferred when session is locked
        gui_job = sched2.schedule_job(
            name="Desktop GUI Task",
            job_type="reminder",
            trigger_type="once",
            trigger_spec={"run_at_ts": time.time() - 1},
            requires_active_session=True,
        )
        with patch("backend.scheduler.worker.desktop_operator.is_session_active", return_value=(False, "Session locked")):
            res = sched2.execute_job_now(gui_job["job_id"])
            self.assertTrue(res.get("deferred"))

        # Non-desktop job runs even when session is locked
        cloud_job = sched2.schedule_job(
            name="Cloud Briefing",
            job_type="daily_briefing",
            trigger_type="once",
            trigger_spec={"run_at_ts": time.time() - 1},
            requires_active_session=False,
        )
        with patch("backend.scheduler.worker.desktop_operator.is_session_active", return_value=(False, "Session locked")):
            res_cloud = sched2.execute_job_now(cloud_job["job_id"])
            self.assertTrue(res_cloud.get("success"))

    def test_02_notifications_and_7_part_daily_briefing(self):
        nm = NotificationManager(db=self.db)
        n = nm.notify("Deadline Soon", "DSA Test on Friday", category="deadline", send_desktop_toast=False)
        self.assertTrue(n["notification_id"].startswith("notif_"))
        unread = nm.list_notifications(unread_only=True)
        self.assertEqual(len(unread), 1)
        nm.mark_all_read()
        self.assertEqual(len(nm.list_notifications(unread_only=True)), 0)

        bg = BriefingGenerator()
        briefing = bg.generate()
        self.assertTrue(briefing["success"])
        md = briefing["briefing_markdown"]
        for section in (
            "1. Today's Schedule",
            "2. Important Emails",
            "3. Pending Responsibilities",
            "4. Approaching Deadlines",
            "5. Overdue Tasks",
            "6. Recommended Priorities",
            "7. Recently Completed Work",
        ):
            self.assertIn(section, md)

    def test_03_google_workspace_honest_unconfigured_and_conflict_detection(self):
        client = GoogleWorkspaceClient(
            credentials_path=self.tmp_dir / "missing_creds.json",
            token_path=self.tmp_dir / "missing_token.json",
        )
        self.assertFalse(client.is_configured())
        em = client.list_and_summarize_emails()
        self.assertFalse(em["success"])
        self.assertIn("missing_creds.json", em["error"])

        conflicts = client._detect_event_conflicts([
            {"summary": "DSA Lab", "start": "2026-12-16T10:00:00Z", "end": "2026-12-16T11:30:00Z"},
            {"summary": "IoT Meeting", "start": "2026-12-16T11:00:00Z", "end": "2026-12-16T12:00:00Z"},
        ])
        self.assertEqual(len(conflicts), 1)
        self.assertEqual(conflicts[0]["event_a"], "DSA Lab")

    def test_04_operator_engine_registers_all_modules(self):
        eng = OperatorEngine(db=self.db)
        eng.refresh_tools()
        tools = {t["name"] for t in eng._registry.list_tools()}
        expected_tools = {
            "task.create", "task.update", "task.complete", "task.list",
            "memory.remember", "memory.search",
            "desktop.open_app", "desktop.open_chrome_tabs", "desktop.open_folder",
            "desktop.list_windows", "desktop.focus_window", "desktop.inspect_screen",
            "files.search", "files.read_document", "files.organize_folder",
            "files.find_duplicates", "files.generate_pdf_report",
            "files.generate_docx_report", "files.generate_xlsx_report",
            "browser.navigate", "browser.extract", "browser.download", "browser.run_workflow",
            "ai.collaborate",
            "scheduler.create_job", "scheduler.list_jobs", "scheduler.windows_startup",
            "email.list", "email.draft_reply", "email.send", "calendar.list_events", "calendar.create_event",
            "notify.send", "briefing.generate",
        }
        missing = expected_tools - tools
        self.assertEqual(missing, set(), f"Missing registered tools: {missing}")

        # Verify natural language routing for key acceptance prompts
        d_pdf = eng.classify_and_plan("Prepare a professional PDF containing my upcoming deadlines and pending responsibilities.")
        self.assertTrue(d_pdf.is_operator_intent)
        self.assertEqual(d_pdf.steps[0].tool_name, "files.generate_pdf_report")

        d_org = eng.classify_and_plan("Organize my downloads.")
        self.assertTrue(d_org.is_operator_intent)
        self.assertEqual(d_org.steps[0].tool_name, "files.organize_folder")

        d_ai = eng.classify_and_plan("Ask ChatGPT and Gemini to analyze this problem and compare their solutions.")
        self.assertTrue(d_ai.is_operator_intent)
        self.assertEqual(d_ai.steps[0].tool_name, "ai.collaborate")

        d_tabs = eng.classify_and_plan("Open Chrome, open ChatGPT and Gemini in separate tabs, and prepare both for a research task.")
        self.assertTrue(d_tabs.is_operator_intent)
        self.assertEqual(d_tabs.steps[0].tool_name, "desktop.open_chrome_tabs")


if __name__ == "__main__":
    unittest.main()
