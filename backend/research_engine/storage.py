"""
Research Storage & Memory Subsystem (Phase 2.6).
Persists ResearchDossiers in SQLite with conversation/task IDs,
freshness checks, and time-sensitive expiration policies.
"""

import hashlib
import json
import re
import time
from typing import Optional

from backend.persistence.database import mark_db
from backend.research_engine.models import ResearchDossier

TIME_SENSITIVE_PATTERN = re.compile(
    r"\b(?:today|latest|current|recent|breaking|news|2026|2027|price|stock|weather|release|version)\b",
    re.IGNORECASE,
)


class ResearchStorage:
    """SQLite-backed research memory with freshness and expiration."""

    EVERGREEN_TTL_SEC = 24 * 3600.0
    TIME_SENSITIVE_TTL_SEC = 900.0  # 15 minutes

    @staticmethod
    def normalize_objective(objective: str) -> str:
        clean = " ".join(objective.strip().lower().split())
        return hashlib.sha256(clean.encode("utf-8")).hexdigest()[:24]

    @staticmethod
    def is_time_sensitive_query(objective: str) -> bool:
        return bool(TIME_SENSITIVE_PATTERN.search(objective or ""))

    def save(self, dossier: ResearchDossier) -> None:
        now = time.time()
        ttl = self.TIME_SENSITIVE_TTL_SEC if dossier.is_time_sensitive else self.EVERGREEN_TTL_SEC
        if dossier.created_at <= 0:
            dossier.created_at = now
        if dossier.expires_at <= 0:
            dossier.expires_at = dossier.created_at + ttl

        q_key = self.normalize_objective(dossier.research_objective)
        prov_summary = ", ".join(sorted({p.provider for p in dossier.extracted_pages if p.provider}))
        with mark_db.connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO research_dossiers
                (dossier_id, conversation_id, task_id, objective, query_key, dossier_json,
                 is_time_sensitive, created_at, expires_at, provider_summary)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    dossier.dossier_id,
                    dossier.conversation_id,
                    dossier.task_id,
                    dossier.research_objective,
                    q_key,
                    dossier.model_dump_json(),
                    1 if dossier.is_time_sensitive else 0,
                    dossier.created_at,
                    dossier.expires_at,
                    prov_summary,
                ),
            )

    def get_fresh(
        self,
        objective: str,
        conversation_id: Optional[str] = None,
        allow_expired: bool = False,
    ) -> Optional[ResearchDossier]:
        q_key = self.normalize_objective(objective)
        now = time.time()
        with mark_db.connection() as conn:
            if conversation_id:
                row = conn.execute(
                    """
                    SELECT dossier_json, expires_at FROM research_dossiers
                    WHERE query_key = ? AND conversation_id = ?
                    ORDER BY created_at DESC LIMIT 1
                    """,
                    (q_key, conversation_id),
                ).fetchone()
            else:
                row = conn.execute(
                    """
                    SELECT dossier_json, expires_at FROM research_dossiers
                    WHERE query_key = ?
                    ORDER BY created_at DESC LIMIT 1
                    """,
                    (q_key,),
                ).fetchone()

            if not row:
                return None
            if not allow_expired and float(row["expires_at"]) < now:
                return None

            dossier = ResearchDossier.model_validate_json(row["dossier_json"])
            dossier.cache_hit = True
            return dossier

    def clear_all(self) -> None:
        with mark_db.connection() as conn:
            conn.execute("DELETE FROM research_dossiers")


research_storage = ResearchStorage()
