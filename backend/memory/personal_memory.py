"""
Persistent Personal Memory Manager for Mark 2.0 (Module A).
Stores long-term user facts, preferences, commitments, rules, and context
in SQLite (`persistent_memories`) so Mark remembers across restarts.
"""

from dataclasses import dataclass, asdict
import logging
import re
import threading
import time
from typing import Any, Dict, List, Optional
import uuid

from backend.persistence.database import MarkDatabase, mark_db

logger = logging.getLogger("Mark.PersonalMemory")

VALID_CATEGORIES = ("fact", "preference", "rule", "commitment", "contact", "context")


@dataclass
class MemoryItem:
    memory_id: str
    category: str
    key_text: str
    content: str
    confidence: float
    source: str
    active: bool
    created_at: float
    updated_at: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class PersonalMemoryManager:
    """Thread-safe SQLite-backed long-term memory for user preferences, facts, and commitments."""

    def __init__(self, db: Optional[MarkDatabase] = None):
        self._db = db or mark_db
        self._lock = threading.RLock()

    def remember(
        self,
        content: str,
        category: str = "fact",
        key_text: str = "",
        source: str = "conversation",
        confidence: float = 1.0,
    ) -> MemoryItem:
        clean_content = (content or "").strip()
        if not clean_content:
            raise ValueError("Memory content cannot be empty")
        cat = category.lower().strip()
        if cat not in VALID_CATEGORIES:
            cat = "fact"
        now = time.time()
        norm_key = (key_text or clean_content[:80]).strip().lower()

        with self._lock:
            with self._db.connection() as conn:
                # Upsert by exact key_text + category or exact content to prevent duplicates
                existing = conn.execute(
                    """
                    SELECT memory_id, created_at FROM persistent_memories
                    WHERE active = 1 AND ((key_text != '' AND LOWER(key_text) = ? AND category = ?) OR LOWER(content) = ?)
                    LIMIT 1
                    """,
                    (norm_key, cat, clean_content.lower()),
                ).fetchone()

                if existing:
                    mid = existing["memory_id"]
                    created_at = float(existing["created_at"])
                    conn.execute(
                        """
                        UPDATE persistent_memories
                        SET content = ?, confidence = ?, source = ?, updated_at = ?
                        WHERE memory_id = ?
                        """,
                        (clean_content, float(confidence), source, now, mid),
                    )
                else:
                    mid = f"mem_{uuid.uuid4().hex[:10]}"
                    created_at = now
                    conn.execute(
                        """
                        INSERT INTO persistent_memories
                        (memory_id, category, key_text, content, confidence, source, active, created_at, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?)
                        """,
                        (mid, cat, norm_key, clean_content, float(confidence), source, created_at, now),
                    )

        return MemoryItem(
            memory_id=mid,
            category=cat,
            key_text=norm_key,
            content=clean_content,
            confidence=float(confidence),
            source=source,
            active=True,
            created_at=created_at,
            updated_at=now,
        )

    def forget(self, memory_id: str) -> bool:
        with self._lock:
            with self._db.connection() as conn:
                cur = conn.execute(
                    "UPDATE persistent_memories SET active = 0, updated_at = ? WHERE memory_id = ?",
                    (time.time(), memory_id),
                )
                return cur.rowcount > 0

    def list_memories(self, category: Optional[str] = None, limit: int = 50) -> List[MemoryItem]:
        with self._lock:
            with self._db.connection() as conn:
                if category:
                    rows = conn.execute(
                        """
                        SELECT * FROM persistent_memories
                        WHERE active = 1 AND category = ?
                        ORDER BY updated_at DESC LIMIT ?
                        """,
                        (category.lower().strip(), int(limit)),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        """
                        SELECT * FROM persistent_memories
                        WHERE active = 1
                        ORDER BY updated_at DESC LIMIT ?
                        """,
                        (int(limit),),
                    ).fetchall()
        return [
            MemoryItem(
                memory_id=r["memory_id"],
                category=r["category"],
                key_text=r["key_text"],
                content=r["content"],
                confidence=float(r["confidence"]),
                source=r["source"],
                active=bool(r["active"]),
                created_at=float(r["created_at"]),
                updated_at=float(r["updated_at"]),
            )
            for r in rows
        ]

    def search_memories(self, query: str, limit: int = 15) -> List[MemoryItem]:
        q = (query or "").strip().lower()
        if not q:
            return self.list_memories(limit=limit)
        terms = [t for t in re.findall(r"[a-z0-9_]+", q) if len(t) >= 2]
        items = self.list_memories(limit=200)
        scored: List[tuple[int, MemoryItem]] = []
        for item in items:
            hay = f"{item.category} {item.key_text} {item.content}".lower()
            score = sum(1 for t in terms if t in hay)
            if q in hay:
                score += 3
            if score > 0:
                scored.append((score, item))
        scored.sort(key=lambda x: (-x[0], -x[1].updated_at))
        return [x[1] for x in scored[:limit]]

    def extract_and_store_from_message(self, user_message: str) -> List[MemoryItem]:
        """Deterministically extracts explicit personal facts/preferences/rules from user utterances."""
        text = (user_message or "").strip()
        if not text:
            return []
        saved: List[MemoryItem] = []

        patterns = [
            (r"\b(?:remember\s+that|note\s+that|keep\s+in\s+mind\s+that|don'?t\s+forget\s+that)\s+(.+)$", "fact"),
            (r"\b(?:my\s+(?:name|college|university|email|major|course|downloads\s+folder|browser)\s+is)\s+(.+)$", "fact"),
            (r"\b(?:i\s+prefer|i\s+always\s+want|please\s+always|never\s+)\s*(.+)$", "preference"),
        ]
        for pat, cat in patterns:
            m = re.search(pat, text, re.IGNORECASE)
            if m:
                extracted = m.group(0).strip().rstrip(".")
                if 6 <= len(extracted) <= 280:
                    key = re.sub(r"[^a-z0-9]+", "_", extracted[:48].lower()).strip("_")
                    saved.append(self.remember(extracted, category=cat, key_text=key, source="auto_extract"))
                    break
        return saved

    def format_for_prompt(self, query: str = "", max_chars: int = 1200) -> str:
        items = self.search_memories(query, limit=8) if query else self.list_memories(limit=8)
        if not items:
            items = self.list_memories(limit=6)
        if not items:
            return ""
        lines = []
        used = 0
        for item in items:
            line = f"- [{item.category}] {item.content}"
            if used + len(line) + 1 > max_chars:
                break
            lines.append(line)
            used += len(line) + 1
        return "\n".join(lines)


personal_memory = PersonalMemoryManager()
