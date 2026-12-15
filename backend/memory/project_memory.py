"""
Project State & Codebase Context Memory Engine for Mark.
Tracks modified files, module dependencies, architectural decisions,
and checkpointed project state to enable seamless task resumption across sessions.
"""

from dataclasses import asdict, dataclass, field
import json
import logging
from pathlib import Path
import re
import threading
import time
from typing import Any, Dict, List, Optional, Set

logger = logging.getLogger("Mark.ProjectMemory")

CHECKPOINT_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "project_checkpoints"


@dataclass
class ProjectCheckpoint:
    """Serializable snapshot of ongoing project development state."""
    name: str = "active_project"
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    architectural_decisions: List[str] = field(default_factory=list)
    modified_files: List[str] = field(default_factory=list)
    completed_milestones: List[str] = field(default_factory=list)
    active_tasks: List[str] = field(default_factory=list)
    key_symbols: Dict[str, List[str]] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ProjectCheckpoint":
        return cls(
            name=data.get("name", "active_project"),
            created_at=data.get("created_at", time.time()),
            updated_at=data.get("updated_at", time.time()),
            architectural_decisions=data.get("architectural_decisions", []),
            modified_files=data.get("modified_files", []),
            completed_milestones=data.get("completed_milestones", []),
            active_tasks=data.get("active_tasks", []),
            key_symbols=data.get("key_symbols", {}),
            notes=data.get("notes", []),
        )


class ProjectMemoryStore:
    """
    Manages long-term project memory, codebase awareness, and checkpointing.
    Allows Mark to resume complex tasks without repeating completed work.
    """

    def __init__(self, checkpoint_dir: Optional[Path] = None):
        self._lock = threading.RLock()
        self._checkpoint_dir = checkpoint_dir or CHECKPOINT_DIR
        try:
            self._checkpoint_dir.mkdir(parents=True, exist_ok=True)
        except Exception as e:
            logger.warning(f"[ProjectMemory] Could not create checkpoint directory {self._checkpoint_dir}: {e}")
        self._current_checkpoint = ProjectCheckpoint()
        self._load_active_checkpoint()

    def _load_active_checkpoint(self):
        """Attempts to load active project checkpoint if present on disk."""
        active_path = self._checkpoint_dir / "active_project.json"
        if active_path.exists():
            try:
                data = json.loads(active_path.read_text(encoding="utf-8"))
                self._current_checkpoint = ProjectCheckpoint.from_dict(data)
                logger.info(f"[ProjectMemory] Restored project checkpoint '{self._current_checkpoint.name}'.")
            except Exception as e:
                logger.warning(f"[ProjectMemory] Failed to load checkpoint: {e}")

    def save_checkpoint(self, name: Optional[str] = None):
        """Persists the current project state to disk atomically."""
        with self._lock:
            if name:
                self._current_checkpoint.name = name
            self._current_checkpoint.updated_at = time.time()
            target_file = self._checkpoint_dir / f"{self._current_checkpoint.name}.json"
            try:
                temp_file = target_file.with_suffix(".tmp")
                temp_file.write_text(json.dumps(self._current_checkpoint.to_dict(), indent=2), encoding="utf-8")
                temp_file.replace(target_file)
                logger.info(f"[ProjectMemory] Saved checkpoint to {target_file}")
            except (PermissionError, OSError) as pe:
                # Fallback to system temp directory if local workspace data path is write-restricted
                try:
                    import tempfile
                    fallback_dir = Path(tempfile.gettempdir()) / "mark_checkpoints"
                    fallback_dir.mkdir(parents=True, exist_ok=True)
                    fallback_target = fallback_dir / f"{self._current_checkpoint.name}.json"
                    fallback_target.write_text(json.dumps(self._current_checkpoint.to_dict(), indent=2), encoding="utf-8")
                    logger.info(f"[ProjectMemory] Saved checkpoint to fallback: {fallback_target}")
                except Exception as ex:
                    logger.warning(f"[ProjectMemory] Fallback save failed: {ex}")
            except Exception as e:
                logger.error(f"[ProjectMemory] Error saving checkpoint: {e}")

    def record_modified_file(self, file_path: str):
        """Records a modified file path in the project state."""
        with self._lock:
            p_str = str(file_path).replace("\\", "/")
            if p_str not in self._current_checkpoint.modified_files:
                self._current_checkpoint.modified_files.append(p_str)
                self.save_checkpoint()

    def record_decision(self, decision: str):
        """Records an architectural decision into persistent project memory."""
        with self._lock:
            d_str = decision.strip()
            if d_str and d_str not in self._current_checkpoint.architectural_decisions:
                self._current_checkpoint.architectural_decisions.append(d_str)
                self.save_checkpoint()

    def record_milestone(self, milestone: str):
        """Records a completed milestone to avoid repeating completed work."""
        with self._lock:
            m_str = milestone.strip()
            if m_str and m_str not in self._current_checkpoint.completed_milestones:
                self._current_checkpoint.completed_milestones.append(m_str)
                self.save_checkpoint()

    def set_active_tasks(self, tasks: List[str]):
        """Sets the list of pending / active tasks for the project."""
        with self._lock:
            self._current_checkpoint.active_tasks = list(tasks)
            self.save_checkpoint()

    def format_project_context(self, max_tokens: int = 1500) -> str:
        """
        Formats active project state into a compact, token-efficient context block
        for injection into LLM prompts.
        """
        with self._lock:
            sections = []

            if self._current_checkpoint.architectural_decisions:
                decisions_text = "\n".join(f"- {d}" for d in self._current_checkpoint.architectural_decisions[-8:])
                sections.append(f"Architectural Decisions:\n{decisions_text}")

            if self._current_checkpoint.modified_files:
                files_text = "\n".join(f"- {f}" for f in self._current_checkpoint.modified_files[-15:])
                sections.append(f"Recently Modified Files:\n{files_text}")

            if self._current_checkpoint.completed_milestones:
                milestones_text = "\n".join(f"- {m}" for m in self._current_checkpoint.completed_milestones[-10:])
                sections.append(f"Completed Milestones:\n{milestones_text}")

            if self._current_checkpoint.active_tasks:
                tasks_text = "\n".join(f"- {t}" for t in self._current_checkpoint.active_tasks[:8])
                sections.append(f"Active Goals / Unfinished Tasks:\n{tasks_text}")

            if not sections:
                return ""

            return "<active_project_checkpoint>\n" + "\n\n".join(sections) + "\n</active_project_checkpoint>"

    def select_relevant_codebase_files(
        self,
        query: str,
        workspace_root: Path,
        max_files: int = 5,
        max_file_size_kb: int = 50,
    ) -> List[Dict[str, str]]:
        """
        Intelligently identifies and reads key relevant files based on query tokens
        rather than blindly stuffing the entire repository into context.
        """
        query_words = set(re.findall(r"\b[a-zA-Z_][a-zA-Z0-9_]{2,}\b", query.lower()))
        if not query_words:
            return []

        scored_files: List[Tuple[int, Path]] = []
        ignore_dirs = {".git", ".venv", "node_modules", "__pycache__", "dist", "build", "data"}

        for p in workspace_root.rglob("*.*"):
            if any(part in ignore_dirs for part in p.parts):
                continue
            if not p.is_file():
                continue
            if p.suffix.lower() not in (".py", ".js", ".ts", ".html", ".css", ".md", ".json"):
                continue

            try:
                if p.stat().st_size > max_file_size_kb * 1024:
                    continue
            except Exception:
                continue

            score = 0
            fname_lower = p.name.lower()
            for w in query_words:
                if w in fname_lower:
                    score += 5

            if score > 0:
                scored_files.append((score, p))

        scored_files.sort(key=lambda x: x[0], reverse=True)
        results = []
        for _, fpath in scored_files[:max_files]:
            try:
                content = fpath.read_text(encoding="utf-8", errors="replace")
                rel_path = str(fpath.relative_to(workspace_root)).replace("\\", "/")
                results.append({"path": rel_path, "content": content[:4000]})
            except Exception:
                continue

        return results


# Shared singleton instance
project_memory = ProjectMemoryStore()
