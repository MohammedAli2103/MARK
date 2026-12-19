"""
Module B — Personal Task & Responsibility Manager for Mark 2.0.
Maintains a persistent SQLite database of user responsibilities, deadlines,
priorities, statuses, reminders, dependencies, related tasks, progress, and
proactive schedule / conflict / overdue intelligence.
"""

from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta
from enum import Enum
import json
import logging
import re
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
import uuid

try:
    import dateparser
except ImportError:
    dateparser = None

from backend.persistence.database import MarkDatabase, mark_db

logger = logging.getLogger("Mark.Operator.TaskManager")


class TaskStatus(str, Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    WAITING = "waiting"
    COMPLETED = "completed"
    OVERDUE = "overdue"
    CANCELLED = "cancelled"


class TaskPriority(str, Enum):
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


PRIORITY_RANK = {
    TaskPriority.CRITICAL.value: 4,
    TaskPriority.HIGH.value: 3,
    TaskPriority.MEDIUM.value: 2,
    TaskPriority.LOW.value: 1,
}

WEEKDAY_MAP = {
    "monday": 0, "mon": 0,
    "tuesday": 1, "tue": 1, "tues": 1,
    "wednesday": 2, "wed": 2,
    "thursday": 3, "thu": 3, "thur": 3, "thurs": 3,
    "friday": 4, "fri": 4,
    "saturday": 5, "sat": 5,
    "sunday": 6, "sun": 6,
}


@dataclass
class PersonalTask:
    task_id: str
    title: str
    description: str = ""
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    deadline_ts: Optional[float] = None
    deadline_iso: str = ""
    priority: str = TaskPriority.MEDIUM.value
    status: str = TaskStatus.PENDING.value
    progress: int = 0
    reminders: List[Dict[str, Any]] = field(default_factory=list)
    related_tasks: List[str] = field(default_factory=list)
    dependencies: List[str] = field(default_factory=list)
    completion_info: str = ""
    completed_at: Optional[float] = None
    tags: List[str] = field(default_factory=list)
    source: str = "chat"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def parse_deadline(text: str, now: Optional[datetime] = None) -> Tuple[Optional[float], str]:
    """
    Parses natural-language date/deadline expressions into (epoch_ts, iso_string).
    Handles 'today', 'tomorrow', weekday names ('Friday', 'next Monday'), 'in N days/hours',
    and explicit date strings.
    """
    if not text or not text.strip():
        return None, ""
    ref = now or datetime.now()
    low = text.lower().strip()

    # Check explicit relative keywords first for deterministic accuracy
    if re.search(r"\btonight\b", low):
        dt = ref.replace(hour=21, minute=0, second=0, microsecond=0)
        if dt <= ref:
            dt += timedelta(days=1)
        return dt.timestamp(), dt.strftime("%Y-%m-%d %H:%M")

    if re.search(r"\btoday\b", low):
        dt = ref.replace(hour=18, minute=0, second=0, microsecond=0)
        if dt <= ref:
            dt = (ref + timedelta(hours=2)).replace(minute=0, second=0, microsecond=0)
        return dt.timestamp(), dt.strftime("%Y-%m-%d %H:%M")

    if re.search(r"\btomorrow\b", low):
        dt = (ref + timedelta(days=1)).replace(hour=17, minute=0, second=0, microsecond=0)
        return dt.timestamp(), dt.strftime("%Y-%m-%d %H:%M")

    m_rel = re.search(r"\bin\s+(\d+)\s+(hour|hours|hr|hrs|day|days|week|weeks)\b", low)
    if m_rel:
        val = int(m_rel.group(1))
        unit = m_rel.group(2)
        if unit.startswith("h"):
            dt = ref + timedelta(hours=val)
        elif unit.startswith("d"):
            dt = (ref + timedelta(days=val)).replace(hour=17, minute=0, second=0, microsecond=0)
        else:
            dt = (ref + timedelta(weeks=val)).replace(hour=17, minute=0, second=0, microsecond=0)
        return dt.timestamp(), dt.strftime("%Y-%m-%d %H:%M")

    # Weekday detection ("on Friday", "next Monday", "by Wednesday")
    m_wd = re.search(
        r"\b(?:(next|this)\s+)?(monday|mon|tuesday|tue|tues|wednesday|wed|thursday|thu|thur|thurs|friday|fri|saturday|sat|sunday|sun)\b",
        low,
    )
    if m_wd:
        modifier = m_wd.group(1) or ""
        target_wd = WEEKDAY_MAP[m_wd.group(2)]
        days_ahead = (target_wd - ref.weekday()) % 7
        if days_ahead == 0:
            days_ahead = 7
        if modifier == "next" and days_ahead < 7:
            days_ahead += 7
        dt = (ref + timedelta(days=days_ahead)).replace(hour=17, minute=0, second=0, microsecond=0)
        return dt.timestamp(), dt.strftime("%Y-%m-%d %H:%M")

    # ISO date YYYY-MM-DD
    m_iso = re.search(r"\b(\d{4}-\d{2}-\d{2})(?:\s+(\d{1,2}:\d{2}))?\b", low)
    if m_iso:
        date_part = m_iso.group(1)
        time_part = m_iso.group(2) or "17:00"
        try:
            dt = datetime.strptime(f"{date_part} {time_part}", "%Y-%m-%d %H:%M")
            return dt.timestamp(), dt.strftime("%Y-%m-%d %H:%M")
        except ValueError:
            pass

    if dateparser is not None:
        try:
            parsed = dateparser.parse(
                text,
                settings={
                    "PREFER_DATES_FROM": "future",
                    "RELATIVE_BASE": ref,
                },
            )
            if parsed is not None:
                if parsed.hour == 0 and parsed.minute == 0 and ":" not in text:
                    parsed = parsed.replace(hour=17, minute=0, second=0, microsecond=0)
                return parsed.timestamp(), parsed.strftime("%Y-%m-%d %H:%M")
        except Exception:
            pass

    return None, ""


class PersonalTaskManager:
    """Persistent task, deadline, priority, dependency, and schedule manager."""

    def __init__(self, db: Optional[MarkDatabase] = None):
        self._db = db or mark_db
        self._lock = threading.RLock()

    @staticmethod
    def _row_to_task(row: Any) -> PersonalTask:
        return PersonalTask(
            task_id=row["task_id"],
            title=row["title"],
            description=row["description"] or "",
            created_at=float(row["created_at"]),
            updated_at=float(row["updated_at"]),
            deadline_ts=float(row["deadline_ts"]) if row["deadline_ts"] is not None else None,
            deadline_iso=row["deadline_iso"] or "",
            priority=row["priority"] or TaskPriority.MEDIUM.value,
            status=row["status"] or TaskStatus.PENDING.value,
            progress=int(row["progress"] or 0),
            reminders=json.loads(row["reminders_json"] or "[]"),
            related_tasks=json.loads(row["related_tasks_json"] or "[]"),
            dependencies=json.loads(row["dependencies_json"] or "[]"),
            completion_info=row["completion_info"] or "",
            completed_at=float(row["completed_at"]) if row["completed_at"] is not None else None,
            tags=json.loads(row["tags_json"] or "[]"),
            source=row["source"] or "chat",
            metadata=json.loads(row["metadata_json"] or "{}"),
        )

    @staticmethod
    def _normalize_priority(priority: str) -> str:
        p = (priority or "medium").lower().strip()
        if p in PRIORITY_RANK:
            return p
        if p in ("urgent", "top", "important"):
            return TaskPriority.HIGH.value
        return TaskPriority.MEDIUM.value

    @staticmethod
    def _normalize_status(status: str) -> str:
        s = (status or "pending").lower().strip().replace(" ", "_")
        valid = {e.value for e in TaskStatus}
        return s if s in valid else TaskStatus.PENDING.value

    def create_task(
        self,
        title: str,
        description: str = "",
        deadline: Optional[str] = None,
        deadline_ts: Optional[float] = None,
        priority: str = "medium",
        status: str = "pending",
        reminders: Optional[List[Dict[str, Any]]] = None,
        related_tasks: Optional[List[str]] = None,
        dependencies: Optional[List[str]] = None,
        tags: Optional[List[str]] = None,
        source: str = "chat",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> PersonalTask:
        clean_title = (title or "").strip()
        if not clean_title:
            raise ValueError("Task title cannot be empty")
        now = time.time()
        dl_ts = deadline_ts
        dl_iso = ""
        if dl_ts is None and deadline:
            dl_ts, dl_iso = parse_deadline(deadline)
        elif dl_ts is not None:
            dl_iso = datetime.fromtimestamp(dl_ts).strftime("%Y-%m-%d %H:%M")

        norm_prio = self._normalize_priority(priority)
        norm_status = self._normalize_status(status)
        if dl_ts is not None and dl_ts < now and norm_status in (TaskStatus.PENDING.value, TaskStatus.IN_PROGRESS.value, TaskStatus.WAITING.value):
            norm_status = TaskStatus.OVERDUE.value

        rem_list = list(reminders or [])
        if dl_ts is not None and not rem_list:
            # Default reminder 24h before deadline (or 2h before if closer)
            rem_ts = dl_ts - 86400 if (dl_ts - now) > 86400 else max(now + 60, dl_ts - 7200)
            rem_list.append({
                "reminder_id": f"rem_{uuid.uuid4().hex[:8]}",
                "remind_at": rem_ts,
                "remind_iso": datetime.fromtimestamp(rem_ts).strftime("%Y-%m-%d %H:%M"),
                "sent": False,
                "note": f"Upcoming deadline for {clean_title}",
            })

        task = PersonalTask(
            task_id=f"ptask_{uuid.uuid4().hex[:10]}",
            title=clean_title,
            description=(description or "").strip(),
            created_at=now,
            updated_at=now,
            deadline_ts=dl_ts,
            deadline_iso=dl_iso,
            priority=norm_prio,
            status=norm_status,
            progress=100 if norm_status == TaskStatus.COMPLETED.value else 0,
            reminders=rem_list,
            related_tasks=list(related_tasks or []),
            dependencies=list(dependencies or []),
            tags=list(tags or []),
            source=source,
            metadata=dict(metadata or {}),
        )

        with self._lock:
            with self._db.connection() as conn:
                conn.execute(
                    """
                    INSERT INTO personal_tasks (
                        task_id, title, description, created_at, updated_at,
                        deadline_ts, deadline_iso, priority, status, progress,
                        reminders_json, related_tasks_json, dependencies_json,
                        completion_info, completed_at, tags_json, source, metadata_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        task.task_id, task.title, task.description, task.created_at, task.updated_at,
                        task.deadline_ts, task.deadline_iso, task.priority, task.status, task.progress,
                        json.dumps(task.reminders), json.dumps(task.related_tasks), json.dumps(task.dependencies),
                        task.completion_info, task.completed_at, json.dumps(task.tags), task.source, json.dumps(task.metadata),
                    ),
                )
        return task

    def get_task(self, task_id: str) -> Optional[PersonalTask]:
        with self._lock:
            with self._db.connection() as conn:
                row = conn.execute("SELECT * FROM personal_tasks WHERE task_id = ?", (task_id,)).fetchone()
        return self._row_to_task(row) if row else None

    def refresh_overdue(self) -> int:
        now = time.time()
        with self._lock:
            with self._db.connection() as conn:
                cur = conn.execute(
                    """
                    UPDATE personal_tasks
                    SET status = ?, updated_at = ?
                    WHERE deadline_ts IS NOT NULL AND deadline_ts < ?
                      AND status IN ('pending', 'in_progress', 'waiting')
                    """,
                    (TaskStatus.OVERDUE.value, now, now),
                )
                return cur.rowcount

    def list_tasks(
        self,
        status: Optional[str] = None,
        include_completed: bool = True,
        limit: int = 100,
    ) -> List[PersonalTask]:
        self.refresh_overdue()
        with self._lock:
            with self._db.connection() as conn:
                if status:
                    rows = conn.execute(
                        "SELECT * FROM personal_tasks WHERE status = ? ORDER BY COALESCE(deadline_ts, 9999999999) ASC, updated_at DESC LIMIT ?",
                        (self._normalize_status(status), int(limit)),
                    ).fetchall()
                elif not include_completed:
                    rows = conn.execute(
                        """
                        SELECT * FROM personal_tasks
                        WHERE status NOT IN ('completed', 'cancelled')
                        ORDER BY COALESCE(deadline_ts, 9999999999) ASC, updated_at DESC LIMIT ?
                        """,
                        (int(limit),),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        "SELECT * FROM personal_tasks ORDER BY COALESCE(deadline_ts, 9999999999) ASC, updated_at DESC LIMIT ?",
                        (int(limit),),
                    ).fetchall()
        tasks = [self._row_to_task(r) for r in rows]
        tasks.sort(key=lambda t: (
            1 if t.status in (TaskStatus.COMPLETED.value, TaskStatus.CANCELLED.value) else 0,
            0 if t.status == TaskStatus.OVERDUE.value else 1,
            -PRIORITY_RANK.get(t.priority, 2),
            t.deadline_ts if t.deadline_ts is not None else 9e12,
        ))
        return tasks

    def find_best_match(self, query: str, include_completed: bool = False) -> Optional[PersonalTask]:
        q = (query or "").strip().lower()
        if not q:
            return None
        tasks = self.list_tasks(include_completed=include_completed)
        if not tasks:
            return None

        # Exact ID match
        for t in tasks:
            if t.task_id.lower() == q:
                return t

        stop = {"my", "the", "a", "an", "for", "of", "to", "on", "in", "preparation", "prep", "task", "assignment", "work", "project"}
        q_tokens = [w for w in re.findall(r"[a-z0-9]+", q) if w not in stop and len(w) >= 2]
        if not q_tokens:
            q_tokens = re.findall(r"[a-z0-9]+", q)

        best_score = 0.0
        best_task: Optional[PersonalTask] = None
        for t in tasks:
            title_low = t.title.lower()
            hay = f"{title_low} {t.description.lower()} {' '.join(t.tags).lower()}"
            score = 0.0
            if q in title_low or title_low in q:
                score += 5.0
            for tok in q_tokens:
                if tok in title_low:
                    score += 3.0
                elif tok in hay:
                    score += 1.5
            if score > best_score:
                best_score = score
                best_task = t
        return best_task if best_score >= 1.5 else None

    def update_task(
        self,
        task_id: str,
        title: Optional[str] = None,
        description: Optional[str] = None,
        deadline: Optional[str] = None,
        deadline_ts: Optional[float] = None,
        priority: Optional[str] = None,
        status: Optional[str] = None,
        progress: Optional[int] = None,
        completion_info: Optional[str] = None,
        reminders: Optional[List[Dict[str, Any]]] = None,
        dependencies: Optional[List[str]] = None,
        related_tasks: Optional[List[str]] = None,
    ) -> Optional[PersonalTask]:
        existing = self.get_task(task_id)
        if not existing:
            return None

        now = time.time()
        new_title = title.strip() if title is not None else existing.title
        new_desc = description.strip() if description is not None else existing.description
        new_dl_ts = existing.deadline_ts
        new_dl_iso = existing.deadline_iso
        if deadline_ts is not None:
            new_dl_ts = deadline_ts
            new_dl_iso = datetime.fromtimestamp(deadline_ts).strftime("%Y-%m-%d %H:%M")
        elif deadline is not None:
            parsed_ts, parsed_iso = parse_deadline(deadline)
            if parsed_ts is not None:
                new_dl_ts = parsed_ts
                new_dl_iso = parsed_iso

        new_prio = self._normalize_priority(priority) if priority is not None else existing.priority
        new_status = self._normalize_status(status) if status is not None else existing.status
        if deadline is not None and new_dl_ts is not None and new_dl_ts > now and new_status == TaskStatus.OVERDUE.value:
            new_status = TaskStatus.PENDING.value

        new_prog = existing.progress if progress is None else max(0, min(100, int(progress)))
        new_comp_info = completion_info if completion_info is not None else existing.completion_info
        new_comp_at = existing.completed_at
        if new_status == TaskStatus.COMPLETED.value:
            new_prog = 100
            if new_comp_at is None:
                new_comp_at = now

        new_rems = reminders if reminders is not None else existing.reminders
        new_deps = dependencies if dependencies is not None else existing.dependencies
        new_rel = related_tasks if related_tasks is not None else existing.related_tasks

        with self._lock:
            with self._db.connection() as conn:
                conn.execute(
                    """
                    UPDATE personal_tasks
                    SET title = ?, description = ?, updated_at = ?,
                        deadline_ts = ?, deadline_iso = ?, priority = ?, status = ?,
                        progress = ?, reminders_json = ?, related_tasks_json = ?,
                        dependencies_json = ?, completion_info = ?, completed_at = ?
                    WHERE task_id = ?
                    """,
                    (
                        new_title, new_desc, now, new_dl_ts, new_dl_iso, new_prio, new_status,
                        new_prog, json.dumps(new_rems), json.dumps(new_rel), json.dumps(new_deps),
                        new_comp_info, new_comp_at, task_id,
                    ),
                )
        return self.get_task(task_id)

    def complete_task(self, task_id_or_query: str, completion_info: str = "") -> Tuple[Optional[PersonalTask], List[PersonalTask]]:
        """Marks a task completed and returns (completed_task, updated_remaining_tasks)."""
        task = self.get_task(task_id_or_query) or self.find_best_match(task_id_or_query, include_completed=False)
        if not task:
            return None, self.list_tasks(include_completed=False)
        updated = self.update_task(
            task.task_id,
            status=TaskStatus.COMPLETED.value,
            progress=100,
            completion_info=completion_info or f"Completed via Mark on {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        )
        # Re-evaluate remaining tasks: boost next urgent task if needed
        remaining = self.list_tasks(include_completed=False)
        now = time.time()
        for rem in remaining:
            if rem.deadline_ts and (rem.deadline_ts - now) <= 72 * 3600 and rem.priority == TaskPriority.MEDIUM.value:
                self.update_task(rem.task_id, priority=TaskPriority.HIGH.value)
        return updated, self.list_tasks(include_completed=False)

    def delete_task(self, task_id: str) -> bool:
        with self._lock:
            with self._db.connection() as conn:
                cur = conn.execute("DELETE FROM personal_tasks WHERE task_id = ?", (task_id,))
                return cur.rowcount > 0

    def analyze_responsibilities(self) -> Dict[str, Any]:
        """Proactively inspects tasks for upcoming deadlines, overdue items, conflicts, and forgotten work."""
        all_tasks = self.list_tasks(include_completed=True)
        now = time.time()
        active = [t for t in all_tasks if t.status not in (TaskStatus.COMPLETED.value, TaskStatus.CANCELLED.value)]
        completed_recent = [
            t for t in all_tasks
            if t.status == TaskStatus.COMPLETED.value and t.completed_at and (now - t.completed_at) <= 7 * 86400
        ]

        overdue = [t for t in active if t.status == TaskStatus.OVERDUE.value]
        upcoming = [
            t for t in active
            if t.deadline_ts is not None and now <= t.deadline_ts <= now + 7 * 86400 and t.status != TaskStatus.OVERDUE.value
        ]
        forgotten = [
            t for t in active
            if t.status == TaskStatus.PENDING.value and t.progress == 0 and (now - t.updated_at) > 5 * 86400
        ]

        # Conflict detection: multiple active tasks due within 12h or same day
        conflicts: List[Dict[str, Any]] = []
        dated = sorted([t for t in active if t.deadline_ts is not None], key=lambda x: x.deadline_ts or 0)
        for i in range(len(dated)):
            for j in range(i + 1, len(dated)):
                t1, t2 = dated[i], dated[j]
                if t1.deadline_ts and t2.deadline_ts and abs(t2.deadline_ts - t1.deadline_ts) <= 12 * 3600:
                    conflicts.append({
                        "task_a": t1.title,
                        "task_b": t2.title,
                        "window": t1.deadline_iso,
                        "reason": "Both deadlines fall within 12 hours of each other.",
                    })

        immediate = [
            t for t in active
            if t.status == TaskStatus.OVERDUE.value
            or t.priority == TaskPriority.CRITICAL.value
            or (t.deadline_ts is not None and (t.deadline_ts - now) <= 48 * 3600)
        ]

        schedule = self.build_recommended_schedule(active)
        return {
            "total_active": len(active),
            "overdue": [t.to_dict() for t in overdue],
            "upcoming": [t.to_dict() for t in upcoming],
            "forgotten": [t.to_dict() for t in forgotten],
            "conflicts": conflicts,
            "immediate_attention": [t.to_dict() for t in immediate],
            "recently_completed": [t.to_dict() for t in completed_recent],
            "recommended_schedule": schedule,
        }

    def build_recommended_schedule(self, active_tasks: Optional[List[PersonalTask]] = None) -> List[Dict[str, Any]]:
        tasks = active_tasks if active_tasks is not None else self.list_tasks(include_completed=False)
        now = datetime.now()
        ordered = sorted(
            tasks,
            key=lambda t: (
                0 if t.status == TaskStatus.OVERDUE.value else 1,
                -PRIORITY_RANK.get(t.priority, 2),
                t.deadline_ts if t.deadline_ts is not None else 9e12,
            ),
        )
        schedule: List[Dict[str, Any]] = []
        for idx, t in enumerate(ordered[:8]):
            slot_day = now + timedelta(days=min(idx, 5))
            if t.status == TaskStatus.OVERDUE.value or idx == 0:
                slot_label = "Today (Immediate Focus)"
            elif t.deadline_ts is not None and t.deadline_ts - time.time() <= 48 * 3600:
                slot_label = "Today / Tomorrow"
            else:
                slot_label = slot_day.strftime("%A, %b %d")
            schedule.append({
                "order": idx + 1,
                "task_id": t.task_id,
                "title": t.title,
                "priority": t.priority,
                "deadline": t.deadline_iso or "No deadline",
                "suggested_slot": slot_label,
            })
        return schedule

    def handle_natural_language(self, utterance: str) -> Optional[Dict[str, Any]]:
        """
        Deterministically handles conversational task updates, multi-task capture,
        rescheduling, completion, and status queries. Returns structured outcome or None.
        """
        text = (utterance or "").strip()
        if not text:
            return None
        low = text.lower()

        # 1. Completion update: "I completed DSA", "I finished my DSA preparation", "mark IoT as done"
        m_done = re.search(
            r"\b(?:i\s+(?:have\s+)?(?:completed|finished|done\s+with|submitted)|mark\s+)(?:my\s+)?(.+?)(?:\s+as\s+(?:completed|done))?[.!]*$",
            text,
            re.IGNORECASE,
        )
        if m_done and not re.search(r"\b(?:have\s+a|due\s+on|remind\s+me)\b", low):
            target_phrase = m_done.group(1).strip()
            completed_task, remaining = self.complete_task(target_phrase)
            if completed_task:
                analysis = self.analyze_responsibilities()
                return {
                    "action": "task_completed",
                    "completed_task": completed_task.to_dict(),
                    "remaining_tasks": [t.to_dict() for t in remaining],
                    "analysis": analysis,
                }

        # 2. Reschedule / move deadline: "Move my project submission to Monday"
        m_move = re.search(
            r"\b(?:move|reschedule|postpone|shift|push)\s+(?:my\s+)?(.+?)\s+(?:to|until|for)\s+(.+?)[.!]*$",
            text,
            re.IGNORECASE,
        )
        if m_move:
            target_phrase = m_move.group(1).strip()
            new_dl_phrase = m_move.group(2).strip()
            matched = self.find_best_match(target_phrase, include_completed=False)
            dl_ts, dl_iso = parse_deadline(new_dl_phrase)
            if matched and dl_ts is not None:
                updated = self.update_task(matched.task_id, deadline_ts=dl_ts)
                return {
                    "action": "task_rescheduled",
                    "task": updated.to_dict() if updated else matched.to_dict(),
                    "new_deadline": dl_iso,
                }

        # 3. Query pending / upcoming responsibilities
        if re.search(r"\b(?:what\s+(?:are|is)\s+my\s+(?:tasks|deadlines|pending|responsibilities|schedule)|show\s+(?:my\s+)?(?:tasks|deadlines)|pending\s+work)\b", low) and not re.search(r"\bpdf\b|\breport\b", low):
            tasks = self.list_tasks(include_completed=False)
            analysis = self.analyze_responsibilities()
            return {
                "action": "list_tasks",
                "tasks": [t.to_dict() for t in tasks],
                "analysis": analysis,
            }

        # 4. Task / assignment / reminder creation (including multi-task sentences!)
        is_task_capture = bool(
            re.search(r"\b(?:i\s+have\s+(?:a|an)|remind\s+me\s+to|assignment\s+due|submission\s+(?:on|due)|test\s+on|exam\s+on|deadline\s+(?:is|on)|need\s+to\s+submit)\b", low)
        )
        if is_task_capture:
            created = self._extract_and_create_tasks(text)
            if created:
                analysis = self.analyze_responsibilities()
                return {
                    "action": "tasks_created",
                    "created_tasks": [t.to_dict() for t in created],
                    "analysis": analysis,
                }

        return None

    def _extract_and_create_tasks(self, text: str) -> List[PersonalTask]:
        """
        Extracts one or more tasks, deadlines, and comparative priorities from natural speech.
        Example: 'I have a DSA test on Friday and an IoT submission on Monday. DSA is more important.'
        """
        # Separate priority hints sentence if present
        sentences = [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]
        priority_hints: List[str] = []
        task_clauses: List[str] = []

        for sent in sentences:
            s_low = sent.lower()
            if re.search(r"\b(?:more\s+important|higher\s+priority|top\s+priority|critical|most\s+urgent)\b", s_low) and not re.search(r"\b(?:have\s+a|remind\s+me|due)\b", s_low):
                priority_hints.append(sent)
            else:
                # Split compound "and" clauses if both sides look like separate dated responsibilities
                parts = re.split(r"\s+and\s+(?=(?:an?\s+|the\s+|my\s+)?[a-z0-9].*?\b(?:on|by|due|tomorrow|today|next)\b)", sent, flags=re.IGNORECASE)
                for p in parts:
                    clean_p = p.strip()
                    if clean_p:
                        task_clauses.append(clean_p)

        extracted_specs: List[Dict[str, Any]] = []
        for clause in task_clauses:
            c = re.sub(r"^(?:mark,?\s*)?(?:i\s+have\s+(?:a|an)\s+|remind\s+me\s+to\s+|don'?t\s+forget\s+to\s+)", "", clause, flags=re.IGNORECASE).strip()
            c = re.sub(r"^(?:a|an)\s+", "", c, flags=re.IGNORECASE).strip()

            # Extract deadline suffix ("due Friday", "on Friday", "by Monday", "tomorrow")
            dl_phrase = ""
            title = c
            m_dl = re.search(
                r"\s+(?:due(?:\s+on)?|on|by|before)\s+((?:next|this)?\s*(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|mon|tue|wed|thu|fri|sat|sun|\d{4}-\d{2}-\d{2}|[a-z]+\s+\d{1,2}))\b.*$",
                c,
                re.IGNORECASE,
            )
            if m_dl:
                dl_phrase = m_dl.group(1).strip()
                title = c[:m_dl.start()].strip()
            else:
                m_rel_dl = re.search(r"\s+(tomorrow|today|tonight|in\s+\d+\s+(?:hours?|days?|weeks?))\b.*$", c, re.IGNORECASE)
                if m_rel_dl:
                    dl_phrase = m_rel_dl.group(1).strip()
                    title = c[:m_rel_dl.start()].strip()

            title = re.sub(r"\s+(?:is|are)\s+due$", "", title, flags=re.IGNORECASE).strip(" ,.-")
            if not title:
                continue

            prio = TaskPriority.MEDIUM.value
            c_low = clause.lower()
            if any(w in c_low for w in ("critical", "asap", "immediately")):
                prio = TaskPriority.CRITICAL.value
            elif any(w in c_low for w in ("important", "urgent", "high priority", "test", "exam")):
                prio = TaskPriority.HIGH.value

            # Apply comparative priority hints ("DSA is more important")
            for hint in priority_hints:
                h_low = hint.lower()
                title_words = [w for w in re.findall(r"[a-z0-9]+", title.lower()) if len(w) >= 2]
                if any(tw in h_low for tw in title_words):
                    if "critical" in h_low or "most" in h_low:
                        prio = TaskPriority.HIGH.value
                    elif "more important" in h_low or "higher priority" in h_low:
                        prio = TaskPriority.HIGH.value
                elif len(task_clauses) > 1 and "more important" in h_low:
                    # The other task when one is explicitly marked more important defaults to medium
                    if prio == TaskPriority.HIGH.value and "test" not in c_low and "exam" not in c_low:
                        prio = TaskPriority.MEDIUM.value

            extracted_specs.append({
                "title": title[:140],
                "deadline": dl_phrase,
                "priority": prio,
                "description": clause,
            })

        # If one spec was explicitly boosted by a hint, ensure non-hinted peer tasks stay medium unless critical
        if priority_hints and len(extracted_specs) > 1:
            hints_joined = " ".join(priority_hints).lower()
            for spec in extracted_specs:
                t_words = [w for w in re.findall(r"[a-z0-9]+", spec["title"].lower()) if len(w) >= 2]
                if any(w in hints_joined for w in t_words):
                    spec["priority"] = TaskPriority.HIGH.value
                elif spec["priority"] == TaskPriority.HIGH.value:
                    spec["priority"] = TaskPriority.MEDIUM.value

        created: List[PersonalTask] = []
        for spec in extracted_specs:
            created.append(self.create_task(
                title=spec["title"],
                description=spec["description"],
                deadline=spec["deadline"] or None,
                priority=spec["priority"],
                source="natural_language",
            ))

        # Link created tasks as related_tasks
        if len(created) > 1:
            all_ids = [t.task_id for t in created]
            for t in created:
                others = [tid for tid in all_ids if tid != t.task_id]
                self.update_task(t.task_id, related_tasks=others)
            created = [self.get_task(t.task_id) or t for t in created]

        return created


personal_task_manager = PersonalTaskManager()
