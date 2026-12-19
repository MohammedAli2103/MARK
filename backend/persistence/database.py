"""
SQLite Persistence & Schema Migration Manager for Mark.
Stores research dossiers, execution plans, tasks, checkpoints, telemetry runs,
and free-tier API usage metrics in data/mark_state.db.
"""

from contextlib import contextmanager
import json
import logging
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any, Dict, Iterator, List, Optional

logger = logging.getLogger("Mark.Persistence")

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "mark_state.db"

MIGRATIONS: List[Tuple[int, str]] if False else []  # Typed below


SCHEMA_SQL_V1 = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    applied_at REAL NOT NULL,
    description TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS research_dossiers (
    dossier_id TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL DEFAULT 'default',
    task_id TEXT NOT NULL DEFAULT '',
    objective TEXT NOT NULL,
    query_key TEXT NOT NULL,
    dossier_json TEXT NOT NULL,
    is_time_sensitive INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    expires_at REAL NOT NULL,
    provider_summary TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_dossiers_query_key ON research_dossiers(query_key, expires_at);
CREATE INDEX IF NOT EXISTS idx_dossiers_conv ON research_dossiers(conversation_id, created_at);

CREATE TABLE IF NOT EXISTS execution_plans (
    plan_id TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL DEFAULT 'default',
    user_request TEXT NOT NULL,
    plan_json TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS execution_tasks (
    task_id TEXT NOT NULL,
    plan_id TEXT NOT NULL,
    task_order INTEGER NOT NULL DEFAULT 0,
    task_type TEXT NOT NULL,
    assigned_agent TEXT NOT NULL,
    status TEXT NOT NULL,
    retries INTEGER NOT NULL DEFAULT 0,
    dependencies_json TEXT NOT NULL DEFAULT '[]',
    inputs_json TEXT NOT NULL DEFAULT '{}',
    outputs_json TEXT NOT NULL DEFAULT '{}',
    error TEXT NOT NULL DEFAULT '',
    updated_at REAL NOT NULL,
    PRIMARY KEY (plan_id, task_id)
);

CREATE TABLE IF NOT EXISTS task_checkpoints (
    checkpoint_id TEXT PRIMARY KEY,
    plan_id TEXT NOT NULL,
    conversation_id TEXT NOT NULL DEFAULT 'default',
    state_json TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_checkpoints_plan ON task_checkpoints(plan_id, created_at);

CREATE TABLE IF NOT EXISTS telemetry_runs (
    run_id TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL DEFAULT 'default',
    task_type TEXT NOT NULL,
    route TEXT NOT NULL,
    total_elapsed_sec REAL NOT NULL,
    ttft_sec REAL NOT NULL DEFAULT 0.0,
    metrics_json TEXT NOT NULL,
    cost_json TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_telemetry_created ON telemetry_runs(created_at);

CREATE TABLE IF NOT EXISTS provider_usage (
    provider TEXT NOT NULL,
    date_utc TEXT NOT NULL,
    requests_count INTEGER NOT NULL DEFAULT 0,
    tokens_count INTEGER NOT NULL DEFAULT 0,
    quota_errors INTEGER NOT NULL DEFAULT 0,
    updated_at REAL NOT NULL,
    PRIMARY KEY (provider, date_utc)
);
"""


SCHEMA_SQL_V2 = """
CREATE TABLE IF NOT EXISTS runtime_tasks (
    task_id TEXT PRIMARY KEY,
    task_type TEXT NOT NULL,
    state TEXT NOT NULL,
    error_category TEXT NOT NULL DEFAULT '',
    error_message TEXT NOT NULL DEFAULT '',
    user_message TEXT NOT NULL DEFAULT '',
    traceback_text TEXT NOT NULL DEFAULT '',
    recovery_attempts INTEGER NOT NULL DEFAULT 0,
    checkpoint_id TEXT NOT NULL DEFAULT '',
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_runtime_tasks_state ON runtime_tasks(state, updated_at);

CREATE TABLE IF NOT EXISTS supervisor_events (
    event_id TEXT PRIMARY KEY,
    event_type TEXT NOT NULL,
    pid INTEGER,
    exit_code INTEGER,
    reason TEXT NOT NULL DEFAULT '',
    details_json TEXT NOT NULL DEFAULT '{}',
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_supervisor_events_created ON supervisor_events(created_at);
"""


SCHEMA_SQL_V3 = """
CREATE TABLE IF NOT EXISTS workspaces (
    workspace_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    root_path TEXT NOT NULL UNIQUE,
    trusted_mode INTEGER NOT NULL DEFAULT 1,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at REAL NOT NULL,
    last_opened_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_workspaces_opened ON workspaces(last_opened_at DESC);

CREATE TABLE IF NOT EXISTS workspace_index (
    workspace_id TEXT NOT NULL,
    rel_path TEXT NOT NULL,
    size_bytes INTEGER NOT NULL DEFAULT 0,
    mtime REAL NOT NULL DEFAULT 0.0,
    sha256 TEXT NOT NULL DEFAULT '',
    language TEXT NOT NULL DEFAULT '',
    symbols_json TEXT NOT NULL DEFAULT '[]',
    imports_json TEXT NOT NULL DEFAULT '[]',
    updated_at REAL NOT NULL,
    PRIMARY KEY (workspace_id, rel_path)
);
CREATE INDEX IF NOT EXISTS idx_ws_index_lang ON workspace_index(workspace_id, language);

CREATE TABLE IF NOT EXISTS workspace_memory (
    workspace_id TEXT PRIMARY KEY,
    summary_json TEXT NOT NULL DEFAULT '{}',
    decisions_json TEXT NOT NULL DEFAULT '[]',
    modified_files_json TEXT NOT NULL DEFAULT '[]',
    known_bugs_json TEXT NOT NULL DEFAULT '[]',
    pending_tasks_json TEXT NOT NULL DEFAULT '[]',
    verified_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS workspace_audit_log (
    audit_id TEXT PRIMARY KEY,
    workspace_id TEXT NOT NULL,
    action TEXT NOT NULL,
    target TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL,
    details_json TEXT NOT NULL DEFAULT '{}',
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_ws_audit_created ON workspace_audit_log(workspace_id, created_at DESC);

CREATE TABLE IF NOT EXISTS workspace_approvals (
    approval_id TEXT PRIMARY KEY,
    workspace_id TEXT NOT NULL,
    command_text TEXT NOT NULL,
    reason TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'pending',
    created_at REAL NOT NULL,
    resolved_at REAL
);
CREATE INDEX IF NOT EXISTS idx_ws_approvals ON workspace_approvals(workspace_id, status);
"""


SCHEMA_SQL_V4 = """
CREATE TABLE IF NOT EXISTS plan_versions (
    version_id TEXT PRIMARY KEY,
    plan_id TEXT NOT NULL,
    version_number INTEGER NOT NULL,
    objective TEXT NOT NULL,
    plan_json TEXT NOT NULL,
    reason TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_plan_versions_unique ON plan_versions(plan_id, version_number);

CREATE TABLE IF NOT EXISTS task_attempts (
    attempt_id TEXT PRIMARY KEY,
    plan_id TEXT NOT NULL,
    plan_version INTEGER NOT NULL DEFAULT 1,
    task_id TEXT NOT NULL,
    attempt_number INTEGER NOT NULL,
    status TEXT NOT NULL,
    report_json TEXT NOT NULL,
    verification_json TEXT NOT NULL DEFAULT '{}',
    files_changed_json TEXT NOT NULL DEFAULT '[]',
    error TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_task_attempts_plan ON task_attempts(plan_id, task_id, attempt_number);

CREATE TABLE IF NOT EXISTS planner_reviews (
    review_id TEXT PRIMARY KEY,
    plan_id TEXT NOT NULL,
    plan_version INTEGER NOT NULL DEFAULT 1,
    task_id TEXT NOT NULL,
    attempt_number INTEGER NOT NULL DEFAULT 1,
    decision TEXT NOT NULL,
    decision_json TEXT NOT NULL,
    reviewer_model TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_planner_reviews_plan ON planner_reviews(plan_id, task_id, created_at DESC);

CREATE TABLE IF NOT EXISTS workflow_runs (
    run_id TEXT PRIMARY KEY,
    plan_id TEXT NOT NULL,
    conversation_id TEXT NOT NULL DEFAULT 'default',
    workspace_dir TEXT NOT NULL DEFAULT '',
    current_task_id TEXT NOT NULL DEFAULT '',
    current_stage TEXT NOT NULL DEFAULT '',
    plan_version INTEGER NOT NULL DEFAULT 1,
    status TEXT NOT NULL,
    error TEXT NOT NULL DEFAULT '',
    git_checkpoint TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_workflow_runs_conv ON workflow_runs(conversation_id, updated_at DESC);
"""


SCHEMA_SQL_V5 = """
CREATE TABLE IF NOT EXISTS conversation_turns (
    turn_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL DEFAULT 'default',
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    tokens INTEGER NOT NULL DEFAULT 0,
    is_pinned INTEGER NOT NULL DEFAULT 0,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_conv_turns_session ON conversation_turns(session_id, created_at ASC);

CREATE TABLE IF NOT EXISTS persistent_memories (
    memory_id TEXT PRIMARY KEY,
    category TEXT NOT NULL DEFAULT 'fact',
    key_text TEXT NOT NULL DEFAULT '',
    content TEXT NOT NULL,
    confidence REAL NOT NULL DEFAULT 1.0,
    source TEXT NOT NULL DEFAULT 'conversation',
    active INTEGER NOT NULL DEFAULT 1,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_memories_active ON persistent_memories(active, category, updated_at DESC);

CREATE TABLE IF NOT EXISTS personal_tasks (
    task_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    deadline_ts REAL,
    deadline_iso TEXT NOT NULL DEFAULT '',
    priority TEXT NOT NULL DEFAULT 'medium',
    status TEXT NOT NULL DEFAULT 'pending',
    progress INTEGER NOT NULL DEFAULT 0,
    reminders_json TEXT NOT NULL DEFAULT '[]',
    related_tasks_json TEXT NOT NULL DEFAULT '[]',
    dependencies_json TEXT NOT NULL DEFAULT '[]',
    completion_info TEXT NOT NULL DEFAULT '',
    completed_at REAL,
    tags_json TEXT NOT NULL DEFAULT '[]',
    source TEXT NOT NULL DEFAULT 'chat',
    metadata_json TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_personal_tasks_status ON personal_tasks(status, deadline_ts);

CREATE TABLE IF NOT EXISTS operator_runs (
    run_id TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL DEFAULT 'default',
    user_request TEXT NOT NULL,
    intent TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'pending',
    steps_json TEXT NOT NULL DEFAULT '[]',
    current_step_index INTEGER NOT NULL DEFAULT 0,
    result_summary TEXT NOT NULL DEFAULT '',
    error TEXT NOT NULL DEFAULT '',
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_operator_runs_status ON operator_runs(status, updated_at DESC);

CREATE TABLE IF NOT EXISTS operator_step_checkpoints (
    checkpoint_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    step_index INTEGER NOT NULL,
    tool_name TEXT NOT NULL,
    status TEXT NOT NULL,
    state_json TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_op_checkpoints_run ON operator_step_checkpoints(run_id, step_index);

CREATE TABLE IF NOT EXISTS operator_audit_log (
    log_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL DEFAULT '',
    tool_name TEXT NOT NULL,
    scope TEXT NOT NULL,
    args_summary TEXT NOT NULL DEFAULT '{}',
    decision TEXT NOT NULL,
    status TEXT NOT NULL,
    result_summary TEXT NOT NULL DEFAULT '',
    error TEXT NOT NULL DEFAULT '',
    verified INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_op_audit_created ON operator_audit_log(created_at DESC);

CREATE TABLE IF NOT EXISTS permission_policies (
    scope_name TEXT PRIMARY KEY,
    policy TEXT NOT NULL,
    updated_at REAL NOT NULL,
    notes TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS operator_control_state (
    key TEXT PRIMARY KEY,
    value_json TEXT NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS operator_approvals (
    approval_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL DEFAULT '',
    tool_name TEXT NOT NULL,
    scope TEXT NOT NULL,
    description TEXT NOT NULL,
    args_json TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'pending',
    created_at REAL NOT NULL,
    resolved_at REAL
);
CREATE INDEX IF NOT EXISTS idx_op_approvals_status ON operator_approvals(status, created_at DESC);

CREATE TABLE IF NOT EXISTS scheduled_jobs (
    job_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    job_type TEXT NOT NULL,
    trigger_type TEXT NOT NULL,
    trigger_spec_json TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    requires_active_session INTEGER NOT NULL DEFAULT 0,
    enabled INTEGER NOT NULL DEFAULT 1,
    status TEXT NOT NULL DEFAULT 'scheduled',
    next_run_at REAL,
    last_run_at REAL,
    last_result_json TEXT NOT NULL DEFAULT '{}',
    last_error TEXT NOT NULL DEFAULT '',
    run_count INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_sched_jobs_enabled ON scheduled_jobs(enabled, next_run_at);

CREATE TABLE IF NOT EXISTS notifications (
    notification_id TEXT PRIMARY KEY,
    category TEXT NOT NULL DEFAULT 'info',
    title TEXT NOT NULL,
    message TEXT NOT NULL,
    severity TEXT NOT NULL DEFAULT 'normal',
    read INTEGER NOT NULL DEFAULT 0,
    dismissed INTEGER NOT NULL DEFAULT 0,
    desktop_sent INTEGER NOT NULL DEFAULT 0,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_notifications_unread ON notifications(dismissed, read, created_at DESC);
"""


SCHEMA_SQL_V6 = """
CREATE TABLE IF NOT EXISTS calendar_events (
    event_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    start_iso TEXT NOT NULL,
    end_iso TEXT NOT NULL DEFAULT '',
    all_day INTEGER NOT NULL DEFAULT 0,
    location TEXT NOT NULL DEFAULT '',
    category TEXT NOT NULL DEFAULT 'event',
    reminder_minutes INTEGER NOT NULL DEFAULT 30,
    source TEXT NOT NULL DEFAULT 'local',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_calendar_events_start ON calendar_events(start_iso);

CREATE TABLE IF NOT EXISTS user_settings (
    section TEXT PRIMARY KEY,
    settings_json TEXT NOT NULL DEFAULT '{}',
    updated_at REAL NOT NULL
);
"""


class MarkDatabase:
    """Thread-safe SQLite database wrapper with automatic migrations."""

    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = (db_path or DEFAULT_DB_PATH).resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._run_migrations()

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            conn = sqlite3.connect(str(self.db_path), timeout=15.0, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            try:
                conn.execute("PRAGMA journal_mode=WAL;")
                conn.execute("PRAGMA synchronous=NORMAL;")
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def _run_migrations(self) -> None:
        with self.connection() as conn:
            conn.executescript(SCHEMA_SQL_V1)
            row = conn.execute("SELECT version FROM schema_migrations WHERE version = 1").fetchone()
            if not row:
                conn.execute(
                    "INSERT INTO schema_migrations (version, applied_at, description) VALUES (?, ?, ?)",
                    (1, time.time(), "Initial agentic research, planner, controller, and telemetry schema"),
                )
            conn.executescript(SCHEMA_SQL_V2)
            row2 = conn.execute("SELECT version FROM schema_migrations WHERE version = 2").fetchone()
            if not row2:
                conn.execute(
                    "INSERT INTO schema_migrations (version, applied_at, description) VALUES (?, ?, ?)",
                    (2, time.time(), "Runtime task isolation, failure tracking, and supervisor event log"),
                )
            conn.executescript(SCHEMA_SQL_V3)
            row3 = conn.execute("SELECT version FROM schema_migrations WHERE version = 3").fetchone()
            if not row3:
                conn.execute(
                    "INSERT INTO schema_migrations (version, applied_at, description) VALUES (?, ?, ?)",
                    (3, time.time(), "Workspace registry, project index, per-workspace memory, audit & approvals"),
                )
            conn.executescript(SCHEMA_SQL_V4)
            row4 = conn.execute("SELECT version FROM schema_migrations WHERE version = 4").fetchone()
            if not row4:
                conn.execute(
                    "INSERT INTO schema_migrations (version, applied_at, description) VALUES (?, ?, ?)",
                    (4, time.time(), "Versioned plans, task execution attempts, planner reviews, and resumable workflow runs"),
                )
            conn.executescript(SCHEMA_SQL_V5)
            row5 = conn.execute("SELECT version FROM schema_migrations WHERE version = 5").fetchone()
            if not row5:
                conn.execute(
                    "INSERT INTO schema_migrations (version, applied_at, description) VALUES (?, ?, ?)",
                    (5, time.time(), "Mark 2.0 persistent conversation, personal memory, task manager, operator engine, permissions, scheduler, and notifications"),
                )
            conn.executescript(SCHEMA_SQL_V6)
            row6 = conn.execute("SELECT version FROM schema_migrations WHERE version = 6").fetchone()
            if not row6:
                conn.execute(
                    "INSERT INTO schema_migrations (version, applied_at, description) VALUES (?, ?, ?)",
                    (6, time.time(), "Local calendar events and persistent user settings"),
                )

    def get_schema_version(self) -> int:
        with self.connection() as conn:
            row = conn.execute("SELECT MAX(version) AS v FROM schema_migrations").fetchone()
            return int(row["v"] or 0) if row else 0

    def save_telemetry_run(
        self,
        run_id: str,
        conversation_id: str,
        task_type: str,
        route: str,
        total_elapsed_sec: float,
        ttft_sec: float,
        metrics: Dict[str, Any],
        cost: Dict[str, Any],
    ) -> None:
        with self.connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO telemetry_runs
                (run_id, conversation_id, task_type, route, total_elapsed_sec, ttft_sec, metrics_json, cost_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    conversation_id,
                    task_type,
                    route,
                    float(total_elapsed_sec),
                    float(ttft_sec),
                    json.dumps(metrics),
                    json.dumps(cost),
                    time.time(),
                ),
            )

    def get_recent_telemetry(self, limit: int = 20) -> List[Dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM telemetry_runs ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            out = []
            for r in rows:
                out.append({
                    "run_id": r["run_id"],
                    "conversation_id": r["conversation_id"],
                    "task_type": r["task_type"],
                    "route": r["route"],
                    "total_elapsed_sec": r["total_elapsed_sec"],
                    "ttft_sec": r["ttft_sec"],
                    "metrics": json.loads(r["metrics_json"]),
                    "cost": json.loads(r["cost_json"]),
                    "created_at": r["created_at"],
                })
            return out

    def save_plan_version(
        self,
        plan_id: str,
        version_number: int,
        objective: str,
        plan_json: str,
        reason: str = "",
    ) -> None:
        version_id = f"{plan_id}_v{version_number}"
        with self.connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO plan_versions
                (version_id, plan_id, version_number, objective, plan_json, reason, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (version_id, plan_id, int(version_number), objective, plan_json, reason, time.time()),
            )

    def get_plan_versions(self, plan_id: str) -> List[Dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM plan_versions WHERE plan_id = ? ORDER BY version_number ASC",
                (plan_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def save_task_attempt(
        self,
        attempt_id: str,
        plan_id: str,
        plan_version: int,
        task_id: str,
        attempt_number: int,
        status: str,
        report: Dict[str, Any],
        verification: Optional[Dict[str, Any]] = None,
        files_changed: Optional[List[str]] = None,
        error: str = "",
    ) -> None:
        with self.connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO task_attempts
                (attempt_id, plan_id, plan_version, task_id, attempt_number, status,
                 report_json, verification_json, files_changed_json, error, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    attempt_id,
                    plan_id,
                    int(plan_version),
                    task_id,
                    int(attempt_number),
                    status,
                    json.dumps(report),
                    json.dumps(verification or {}),
                    json.dumps(files_changed or []),
                    error,
                    time.time(),
                ),
            )

    def get_task_attempts(self, plan_id: str, task_id: Optional[str] = None) -> List[Dict[str, Any]]:
        with self.connection() as conn:
            if task_id:
                rows = conn.execute(
                    "SELECT * FROM task_attempts WHERE plan_id = ? AND task_id = ? ORDER BY attempt_number ASC",
                    (plan_id, task_id),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM task_attempts WHERE plan_id = ? ORDER BY created_at ASC",
                    (plan_id,),
                ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["report"] = json.loads(d.pop("report_json") or "{}")
                d["verification"] = json.loads(d.pop("verification_json") or "{}")
                d["files_changed"] = json.loads(d.pop("files_changed_json") or "[]")
                out.append(d)
            return out

    def save_planner_review(
        self,
        review_id: str,
        plan_id: str,
        plan_version: int,
        task_id: str,
        attempt_number: int,
        decision: str,
        decision_data: Dict[str, Any],
        reviewer_model: str = "",
    ) -> None:
        with self.connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO planner_reviews
                (review_id, plan_id, plan_version, task_id, attempt_number, decision,
                 decision_json, reviewer_model, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    review_id,
                    plan_id,
                    int(plan_version),
                    task_id,
                    int(attempt_number),
                    decision,
                    json.dumps(decision_data),
                    reviewer_model,
                    time.time(),
                ),
            )

    def get_planner_reviews(self, plan_id: str, task_id: Optional[str] = None) -> List[Dict[str, Any]]:
        with self.connection() as conn:
            if task_id:
                rows = conn.execute(
                    "SELECT * FROM planner_reviews WHERE plan_id = ? AND task_id = ? ORDER BY created_at ASC",
                    (plan_id, task_id),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM planner_reviews WHERE plan_id = ? ORDER BY created_at ASC",
                    (plan_id,),
                ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["decision_data"] = json.loads(d.pop("decision_json") or "{}")
                out.append(d)
            return out

    def upsert_workflow_run(
        self,
        run_id: str,
        plan_id: str,
        conversation_id: str,
        workspace_dir: str,
        current_task_id: str,
        current_stage: str,
        plan_version: int,
        status: str,
        error: str = "",
        git_checkpoint: str = "",
    ) -> None:
        now = time.time()
        with self.connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO workflow_runs
                (run_id, plan_id, conversation_id, workspace_dir, current_task_id,
                 current_stage, plan_version, status, error, git_checkpoint, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                    COALESCE((SELECT created_at FROM workflow_runs WHERE run_id = ?), ?), ?)
                """,
                (
                    run_id,
                    plan_id,
                    conversation_id,
                    workspace_dir,
                    current_task_id,
                    current_stage,
                    int(plan_version),
                    status,
                    error,
                    git_checkpoint,
                    run_id,
                    now,
                    now,
                ),
            )

    def get_workflow_run(self, run_id: str) -> Optional[Dict[str, Any]]:
        with self.connection() as conn:
            r = conn.execute("SELECT * FROM workflow_runs WHERE run_id = ?", (run_id,)).fetchone()
            return dict(r) if r else None

    def get_latest_unfinished_workflow_run(self, conversation_id: str) -> Optional[Dict[str, Any]]:
        with self.connection() as conn:
            r = conn.execute(
                """
                SELECT * FROM workflow_runs
                WHERE conversation_id = ? AND status IN ('running', 'interrupted', 'awaiting_review', 'paused')
                ORDER BY updated_at DESC LIMIT 1
                """,
                (conversation_id,),
            ).fetchone()
            return dict(r) if r else None


mark_db = MarkDatabase()
