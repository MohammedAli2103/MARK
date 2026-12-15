"""Unit and integration tests for Phase 3 Planner & Phase 4/5 Execution Controller."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.controller.controller import ExecutionController
from backend.controller.tools import WorkspaceToolError, WorkspaceTools
from backend.controller.verifier import WorkVerifier
from backend.planner.models import (
    AssignedAgent,
    ExecutionPlan,
    PlannedTask,
    PlannerTaskType,
    RetryPolicy,
)
from backend.planner.planner import AgenticPlanner


class TestPlannerAndController(unittest.TestCase):
    def test_01_execution_plan_rejects_cycles_and_unknown_deps(self):
        with self.assertRaises(ValueError):
            ExecutionPlan(
                plan_id="p_bad_1",
                objective="Invalid unknown dep",
                tasks=[
                    PlannedTask(
                        task_id="t1",
                        description="Task 1",
                        task_type=PlannerTaskType.ANALYZE,
                        assigned_agent=AssignedAgent.QWEN_EXECUTOR,
                        dependencies=["missing_id"],
                        instructions="Do work",
                        success_criteria="Done",
                    )
                ],
            )
        with self.assertRaises(ValueError):
            ExecutionPlan(
                plan_id="p_bad_2",
                objective="Cycle",
                tasks=[
                    PlannedTask(
                        task_id="t1",
                        description="T1",
                        task_type=PlannerTaskType.ANALYZE,
                        assigned_agent=AssignedAgent.QWEN_EXECUTOR,
                        dependencies=["t2"],
                        instructions="A",
                        success_criteria="Done",
                    ),
                    PlannedTask(
                        task_id="t2",
                        description="T2",
                        task_type=PlannerTaskType.ANALYZE,
                        assigned_agent=AssignedAgent.QWEN_EXECUTOR,
                        dependencies=["t1"],
                        instructions="B",
                        success_criteria="Done",
                    ),
                ],
            )

    def test_02_workspace_tools_block_path_traversal(self):
        with tempfile.TemporaryDirectory() as tmp:
            tools = WorkspaceTools(Path(tmp))
            with self.assertRaises(WorkspaceToolError):
                tools.write_file("../escape.txt", "bad")
            with self.assertRaises(WorkspaceToolError):
                tools.run_command(["powershell", "-Command", "dir"])

            tools.write_file("sub/ok.txt", "hello")
            self.assertEqual(tools.read_file("sub/ok.txt"), "hello")

    def test_03_failure_recovery_retries_and_preserves_completed_tasks(self):
        plan = ExecutionPlan(
            plan_id="plan_fail_rec",
            objective="Build module and test with simulated tool failure",
            tasks=[
                PlannedTask(
                    task_id="t1",
                    description="Create module",
                    task_type=PlannerTaskType.WRITE_FILE,
                    assigned_agent=AssignedAgent.QWEN_EXECUTOR,
                    instructions="Create app_module.py",
                    success_criteria="File created",
                    target_files=["app_module.py"],
                ),
                PlannedTask(
                    task_id="t2",
                    description="Run validation",
                    task_type=PlannerTaskType.RUN_COMMAND,
                    assigned_agent=AssignedAgent.QWEN_EXECUTOR,
                    dependencies=["t1"],
                    instructions="Run test_app_module.py",
                    success_criteria="Tests pass",
                    target_files=["test_app_module.py"],
                    retry_policy=RetryPolicy(max_retries=2, retry_on_transient=True),
                ),
                PlannedTask(
                    task_id="t3",
                    description="Verify workspace",
                    task_type=PlannerTaskType.VERIFY,
                    assigned_agent=AssignedAgent.VERIFIER,
                    dependencies=["t2"],
                    instructions="Verify output",
                    success_criteria="Verified",
                ),
            ],
        )

        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            ctrl = ExecutionController()
            with patch("backend.controller.executor.ollama_client.chat") as mock_chat, \
                 patch("backend.controller.verifier.verifier_client.verify") as mock_verif:
                from backend.providers.llm_clients import LLMCallResult
                mock_chat.return_value = LLMCallResult(
                    text='{"files": [{"path": "app_module.py", "content": "def add(a, b):\\n    return a + b\\n"}]}',
                    model_used="ollama:qwen3.5:4b",
                    provider="ollama",
                    requested_model="qwen3.5:4b",
                )
                mock_verif.return_value = LLMCallResult(
                    text='{"approved": true, "summary": "All checks passed", "missing_requirements": []}',
                    model_used="groq:openai/gpt-oss-120b",
                    provider="groq_free_tier",
                    requested_model="openai/gpt-oss-120b",
                )
                outcome = ctrl.execute_plan(
                    plan=plan,
                    workspace_dir=ws,
                    simulate_failure_on_task="t2",
                    require_planner_review=False,
                )
            self.assertEqual(outcome["status"], "completed")
            self.assertEqual(outcome["completed_count"], 3)
            self.assertIn("app_module.py", outcome["files_created"])
            self.assertTrue(outcome["verification_report"]["passed"])

    def test_04_checkpoint_interrupt_and_resume_without_duplicate_work(self):
        plan = ExecutionPlan(
            plan_id="plan_cp_resume",
            objective="Checkpoint test",
            assumptions=["Use standard library only"],
            tasks=[
                PlannedTask(
                    task_id="t1",
                    description="Step 1",
                    task_type=PlannerTaskType.WRITE_FILE,
                    assigned_agent=AssignedAgent.QWEN_EXECUTOR,
                    instructions="Create a.py",
                    success_criteria="a.py created",
                    target_files=["a.py"],
                ),
                PlannedTask(
                    task_id="t2",
                    description="Step 2",
                    task_type=PlannerTaskType.WRITE_FILE,
                    assigned_agent=AssignedAgent.QWEN_EXECUTOR,
                    dependencies=["t1"],
                    instructions="Create b.py",
                    success_criteria="b.py created",
                    target_files=["b.py"],
                ),
            ],
        )

        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            ctrl = ExecutionController()
            with patch("backend.controller.executor.ollama_client.chat") as mock_chat:
                from backend.providers.llm_clients import LLMCallResult
                mock_chat.side_effect = [
                    LLMCallResult(
                        text='{"files": [{"path": "a.py", "content": "X = 1\\n"}]}',
                        model_used="ollama:qwen3.5:4b",
                        provider="ollama",
                        requested_model="qwen3.5:4b",
                    ),
                    LLMCallResult(
                        text='{"files": [{"path": "b.py", "content": "Y = 2\\n"}]}',
                        model_used="ollama:qwen3.5:4b",
                        provider="ollama",
                        requested_model="qwen3.5:4b",
                    ),
                ]
                part1 = ctrl.execute_plan(plan=plan, workspace_dir=ws, interrupt_after_task="t1", require_planner_review=False)
                self.assertTrue(part1["interrupted"])
                self.assertEqual(part1["completed_tasks"], ["t1"])

                loaded = ctrl.load_plan(plan.plan_id)
                part2 = ctrl.execute_plan(plan=loaded, workspace_dir=ws, resume_from_checkpoint=True, require_planner_review=False)
                self.assertEqual(part2["status"], "completed")
                self.assertEqual(part2["repeated_work_count"], 0)
                self.assertEqual(mock_chat.call_count, 2)  # t1 was NOT re-run!
                self.assertIn("Use standard library only", part2["decisions_preserved"])
                self.assertTrue((ws / "a.py").is_file() and (ws / "b.py").is_file())


if __name__ == "__main__":
    unittest.main()
