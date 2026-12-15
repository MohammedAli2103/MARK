"""
Mark Self-Improvement Engine (MSIE) — Persistent Quality Learning Memory.

Stores verified quality lessons in data/quality_memory/quality_lessons.json.
Deduplicates entries, tracks occurrence frequency, and retrieves relevant
lessons to inject into future generator prompts to prevent repeating mistakes.
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import logging
from pathlib import Path
import re
import threading
from typing import Dict, Any, List, Optional, Set

from backend.msie.config import msie_config

logger = logging.getLogger("MSIE.LearningMemory")


@dataclass
class QualityLesson:
    id: str
    pattern: str
    correction: str
    domain: str
    tags: List[str]
    occurrences: int = 1
    first_seen: str = ""
    last_seen: str = ""
    verified: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "pattern": self.pattern,
            "correction": self.correction,
            "domain": self.domain,
            "tags": self.tags,
            "occurrences": self.occurrences,
            "first_seen": self.first_seen,
            "last_seen": self.last_seen,
            "verified": self.verified,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "QualityLesson":
        return cls(
            id=data.get("id", ""),
            pattern=data.get("pattern", ""),
            correction=data.get("correction", ""),
            domain=data.get("domain", "GENERAL_CHAT"),
            tags=data.get("tags", []),
            occurrences=int(data.get("occurrences", 1)),
            first_seen=data.get("first_seen", ""),
            last_seen=data.get("last_seen", ""),
            verified=bool(data.get("verified", True)),
        )


class QualityLearningMemory:
    """Manages persistent lessons and quality pattern memory."""

    def __init__(self, config=None):
        self.config = config or msie_config
        self._lock = threading.Lock()
        self._lessons_file: Path = self.config.get_effective_memory_dir() / "quality_lessons.json"
        self._lessons: Dict[str, QualityLesson] = {}
        self._load_lessons()

    @staticmethod
    def _now_iso() -> str:
        return datetime.now(timezone.utc).isoformat()

    @staticmethod
    def _normalize_text(text: str) -> str:
        return re.sub(r"[^a-zA-Z0-9\s]", "", text.lower()).strip()

    @classmethod
    def _generate_id(cls, pattern: str, domain: str) -> str:
        norm = f"{domain}:{cls._normalize_text(pattern)}"
        return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]

    @classmethod
    def _extract_tags(cls, text: str) -> List[str]:
        words = cls._normalize_text(text).split()
        stopwords = {
            "the", "a", "an", "is", "in", "to", "for", "with", "on", "and", "or",
            "at", "by", "from", "of", "this", "that", "it", "not", "be", "are",
            "does", "do", "did", "have", "has", "had", "was", "were", "been",
            "answer", "provide", "please", "would", "could", "should", "using",
            "write", "function", "python", "code", "return", "returns", "implement",
            "given", "input", "output", "create", "each", "explain", "describe",
            "detail", "state", "list", "show", "without", "between",
        }
        filtered = [w for w in words if len(w) >= 3 and w not in stopwords]
        seen = set()
        result = []
        for w in filtered:
            if w not in seen:
                seen.add(w)
                result.append(w)
        return result[:30]

    def record_lesson(
        self,
        pattern: str,
        correction: str,
        domain: str = "GENERAL_CHAT",
        verified: bool = True,
    ) -> QualityLesson:
        """
        Records a quality lesson. If an identical or highly similar pattern exists,
        increments occurrences and updates timestamp instead of duplicating.
        """
        if not pattern or not correction:
            return None

        clean_pattern = pattern.strip()
        clean_correction = correction.strip()
        tags = self._extract_tags(f"{clean_pattern} {clean_correction}")
        now_str = self._now_iso()

        with self._lock:
            # 1. Check exact match by ID
            lesson_id = self._generate_id(clean_pattern, domain)
            if lesson_id in self._lessons:
                existing = self._lessons[lesson_id]
                existing.occurrences += 1
                existing.last_seen = now_str
                existing.correction = clean_correction
                self._save_lessons()
                return existing

            # 2. Check semantic/keyword overlap for deduplication
            cand_tokens = set(self._normalize_text(clean_pattern).split())
            for existing in self._lessons.values():
                if existing.domain == domain:
                    exist_tokens = set(self._normalize_text(existing.pattern).split())
                    if cand_tokens and exist_tokens:
                        intersection = cand_tokens.intersection(exist_tokens)
                        union = cand_tokens.union(exist_tokens)
                        similarity = len(intersection) / len(union) if union else 0.0
                        if similarity >= 0.40 or len(intersection) >= 3:
                            existing.occurrences += 1
                            existing.last_seen = now_str
                            # Update correction if new one is more descriptive
                            if len(clean_correction) > len(existing.correction):
                                existing.correction = clean_correction
                            self._save_lessons()
                            return existing

            # 3. Create new lesson
            new_lesson = QualityLesson(
                id=lesson_id,
                pattern=clean_pattern,
                correction=clean_correction,
                domain=domain,
                tags=tags,
                occurrences=1,
                first_seen=now_str,
                last_seen=now_str,
                verified=verified,
            )
            self._lessons[lesson_id] = new_lesson
            self._save_lessons()
            return new_lesson

    def retrieve_relevant_lessons(
        self,
        prompt: str,
        domain: str = "GENERAL_CHAT",
        max_lessons: int = 3,
    ) -> List[str]:
        """
        Retrieves top relevant lessons matching the prompt keywords and domain.
        Returns concise guidance bullets ready for prompt injection.
        """
        if not prompt or not self._lessons:
            return []

        prompt_tokens = set(self._extract_tags(prompt))
        scored_lessons: List[Tuple[float, QualityLesson]] = []

        with self._lock:
            for lesson in self._lessons.values():
                # Keyword overlap is strictly required to prevent cross-topic contamination
                lesson_tokens = set(lesson.tags)
                overlap = prompt_tokens.intersection(lesson_tokens)
                if not overlap:
                    continue  # Zero keyword relevance: reject to prevent polluting generator prompt

                score = 0.0
                # Domain match boost
                if lesson.domain == domain:
                    score += 2.0
                elif domain in ("CODE_GENERATION", "CODE_REPAIR", "DEBUGGING") and lesson.domain in ("CODE_GENERATION", "CODE_REPAIR", "DEBUGGING"):
                    score += 1.0

                score += len(overlap) * 2.0
                score += min(lesson.occurrences * 0.2, 1.0)

                if score >= 3.0:
                    scored_lessons.append((score, lesson))

        scored_lessons.sort(key=lambda x: x[0], reverse=True)
        return [f"{l.correction}" for _, l in scored_lessons[:max_lessons]]

    def get_all_lessons(self) -> List[Dict[str, Any]]:
        """Returns all stored lessons formatted for inspection."""
        with self._lock:
            return [l.to_dict() for l in self._lessons.values()]

    def count(self) -> int:
        """Returns total number of unique quality lessons."""
        with self._lock:
            return len(self._lessons)

    def clear_for_testing(self) -> None:
        """Clears memory for isolated testing."""
        with self._lock:
            self._lessons.clear()
            self._save_lessons()

    def _save_lessons(self) -> None:
        """Persists lessons to disk atomically."""
        data = {lid: l.to_dict() for lid, l in self._lessons.items()}
        try:
            self._lessons_file.parent.mkdir(parents=True, exist_ok=True)
            temp_file = self._lessons_file.with_suffix(".tmp")
            with open(temp_file, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            temp_file.replace(self._lessons_file)
        except Exception as e:
            # Fallback direct write
            try:
                with open(self._lessons_file, "w", encoding="utf-8") as f:
                    json.dump(data, f, indent=2)
            except Exception as err:
                logger.error(f"[MSIE] Failed to persist quality lessons: {err}")

    def _load_lessons(self) -> None:
        """Loads lessons from disk."""
        if not self._lessons_file.is_file():
            return
        try:
            with open(self._lessons_file, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    self._lessons = {k: QualityLesson.from_dict(v) for k, v in data.items() if isinstance(v, dict)}
        except Exception as e:
            logger.warning(f"[MSIE] Notice loading quality lessons: {e}")


# Singleton instance
quality_learning_memory = QualityLearningMemory()
