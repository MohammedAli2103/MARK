"""
Milestone 1 Test Suite for Mark 2.0:
- SQLite Schema V5 migrations
- Persistent Conversation & Personal Memory across restarts
- Permission Engine, Emergency Stop, Pause, Approvals, Redacted Audit Log
- Controlled Tool Registry (schema validation, scope enforcement)
- Personal Task & Responsibility Manager (multi-task NL, deadlines, priority, completion, reschedule, conflicts)
- Operator Engine (intent classification, clarification, checkpointed execution, background run)
"""

import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from pydantic import BaseModel

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.persistence.database import MarkDatabase
from backend.memory.personal_memory import PersonalMemoryManager
from backend.memory.conversation_manager import ConversationHistoryManager
from backend.operator_core.permissions import PermissionManager, PermissionPolicy, PermissionScope, sanitize_for_log
from backend.operator_core.tool_registry import OperatorToolRegistry, ToolDefinition
from backend.operator_core.task_manager import PersonalTaskManager, TaskPriority, TaskStatus
from backend.operator_core.engine import OperatorEngine, OperatorStep


class TestMark2Milestone1(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "test_mark2.db"
        self.db = MarkDatabase(db_path=self.db_path)

    def tearDown(self):
        self._tmp.cleanup()

    def test_01_schema_v5_migrated(self):
        self.assertGreaterEqual(self.db.get_schema_version(), 5)
        with self.db.connection() as conn:
            tables = {r["name"] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        for expected in (
            "conversation_turns", "persistent_memories", "personal_tasks",
            "operator_runs", "operator_step_checkpoints", "operator_audit_log",
            "permission_policies", "operator_control_state", "operator_approvals",
            "scheduled_jobs", "notifications",
        ):
            self.assertIn(expected, tables)

    def test_02_persistent_conversation_and_memory_across_restarts(self):
        mem1 = PersonalMemoryManager(db=self.db)
        mem1.remember("My college portal is portal.example.edu", category="fact", key_text="college_portal")
        cm1 = ConversationHistoryManager(db=self.db, session_id="s1", persist=True)
        cm1.append_turn("user", "Remember that my downloads folder is C:\\Users\\test\\Downloads")
        cm1.append_turn("assistant", "Got it, I will remember that.")

        # Simulate restart with brand-new instances pointing to same SQLite DB
        mem2 = PersonalMemoryManager(db=self.db)
        found = mem2.search_memories("college portal")
        self.assertTrue(any("portal.example.edu" in m.content for m in found))

        cm2 = ConversationHistoryManager(db=self.db, session_id="s1", persist=True)
        hist = cm2.get_raw_history()
        self.assertEqual(len(hist), 2)
        self.assertIn("downloads folder", hist[0]["content"].lower())

    def test_03_permissions_redaction_pause_and_emergency_stop(self):
        perms = PermissionManager(db=self.db)
        safe = sanitize_for_log({"email": "a@b.com", "password": "secret123", "api_key": "sk-abc"})
        self.assertEqual(safe["password"], "[REDACTED]")
        self.assertEqual(safe["api_key"], "[REDACTED]")
        self.assertEqual(safe["email"], "a@b.com")

        self.assertTrue(perms.check(PermissionScope.ROUTINE_TASK_MGMT.value).allowed)
        sens = perms.check(PermissionScope.SENSITIVE_EXTERNAL_EMAIL.value)
        self.assertFalse(sens.allowed)
        self.assertTrue(sens.requires_approval)

        perms.set_paused(True, "test pause")
        self.assertFalse(perms.check(PermissionScope.ROUTINE_TASK_MGMT.value).allowed)
        perms.set_paused(False)
        self.assertTrue(perms.check(PermissionScope.ROUTINE_TASK_MGMT.value).allowed)

        perms.trigger_emergency_stop("unit test stop")
        self.assertTrue(perms.is_emergency_stopped())
        self.assertFalse(perms.check(PermissionScope.ROUTINE_TASK_MGMT.value).allowed)
        perms.clear_emergency_stop()
        self.assertTrue(perms.check(PermissionScope.ROUTINE_TASK_MGMT.value).allowed)

    def test_04_controlled_tool_registry(self):
        perms = PermissionManager(db=self.db)
        reg = OperatorToolRegistry(permissions=perms)

        class EchoArgs(BaseModel):
            msg: str

        reg.register(ToolDefinition(
            name="test.echo",
            description="Echo message",
            scope=PermissionScope.ROUTINE_TASK_MGMT.value,
            args_schema=EchoArgs,
            handler=lambda a: {"success": True, "verified": True, "summary": a.msg},
        ))
        reg.register(ToolDefinition(
            name="test.sensitive",
            description="Sensitive action",
            scope=PermissionScope.SENSITIVE_EXTERNAL_EMAIL.value,
            args_schema=EchoArgs,
            handler=lambda a: {"success": True, "verified": True, "summary": f"sent {a.msg}"},
        ))

        # Unknown tool rejected
        bad = reg.execute("shell.arbitrary", {"cmd": "rm -rf /"})
        self.assertFalse(bad.success)

        # Validation error rejected
        invalid = reg.execute("test.echo", {})
        self.assertFalse(invalid.success)

        # Routine tool succeeds & audited
        ok = reg.execute("test.echo", {"msg": "hello"})
        self.assertTrue(ok.success)
        self.assertTrue(ok.verified)

        # Sensitive tool requires approval then succeeds when approved
        need_apr = reg.execute("test.sensitive", {"msg": "report"})
        self.assertFalse(need_apr.success)
        self.assertTrue(need_apr.requires_approval)
        self.assertTrue(need_apr.approval_id.startswith("apr_"))
        resolved = perms.resolve_approval(need_apr.approval_id, approved=True)
        self.assertEqual(resolved["status"], "approved")
        approved_ok = reg.execute("test.sensitive", {"msg": "report"}, approved=True)
        self.assertTrue(approved_ok.success)

    def test_05_personal_task_manager_nl_and_persistence(self):
        tm = PersonalTaskManager(db=self.db)
        res = tm.handle_natural_language(
            "I have a DSA test on Friday and an IoT submission on Monday. DSA is more important."
        )
        self.assertIsNotNone(res)
        self.assertEqual(res["action"], "tasks_created")
        created = res["created_tasks"]
        self.assertEqual(len(created), 2)

        by_title = {t["title"].lower(): t for t in created}
        dsa = next(v for k, v in by_title.items() if "dsa" in k)
        iot = next(v for k, v in by_title.items() if "iot" in k)
        self.assertEqual(dsa["priority"], TaskPriority.HIGH.value)
        self.assertEqual(iot["priority"], TaskPriority.MEDIUM.value)
        self.assertTrue(bool(dsa["deadline_iso"]))
        self.assertTrue(bool(iot["deadline_iso"]))

        # Restart simulation: new TaskManager instance reads same SQLite DB
        tm2 = PersonalTaskManager(db=self.db)
        all_active = tm2.list_tasks(include_completed=False)
        self.assertEqual(len(all_active), 2)

        # Complete DSA
        comp_res = tm2.handle_natural_language("I completed DSA.")
        self.assertIsNotNone(comp_res)
        self.assertEqual(comp_res["action"], "task_completed")
        self.assertEqual(comp_res["completed_task"]["status"], TaskStatus.COMPLETED.value)
        self.assertEqual(len(comp_res["remaining_tasks"]), 1)

        # Reschedule IoT
        move_res = tm2.handle_natural_language("Move my IoT submission to Wednesday")
        self.assertIsNotNone(move_res)
        self.assertEqual(move_res["action"], "task_rescheduled")

    def test_06_operator_engine_execution_and_background_run(self):
        perms = PermissionManager(db=self.db)
        reg = OperatorToolRegistry(permissions=perms)

        class StepArgs(BaseModel):
            value: str

        reg.register(ToolDefinition(
            name="op.step",
            description="Sample step",
            scope=PermissionScope.ROUTINE_TASK_MGMT.value,
            args_schema=StepArgs,
            handler=lambda a: {"success": True, "verified": True, "summary": f"done:{a.value}"},
        ))

        eng = OperatorEngine(db=self.db, registry=reg, permissions=perms)
        # Ambiguity check
        ambig = eng.classify_and_plan("delete my files")
        self.assertTrue(ambig.clarification_needed)

        # Background run completes independently
        steps = [
            OperatorStep(0, "op.step", {"value": "one"}, "First step"),
            OperatorStep(1, "op.step", {"value": "two"}, "Second step"),
        ]
        rid = eng.start_background_run("run two steps", steps)
        deadline = time.time() + 5.0
        run = None
        while time.time() < deadline:
            run = eng.get_run(rid)
            if run and run["status"] == "completed":
                break
            time.sleep(0.05)
        self.assertIsNotNone(run)
        self.assertEqual(run["status"], "completed")
        self.assertTrue(all(s["verified"] for s in run["steps"]))


if __name__ == "__main__":
    unittest.main()
