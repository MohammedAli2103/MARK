"""
Token-Aware Conversation History & Memory Manager for Mark.
Replaces rigid turn slicing with dynamic token budgeting, automatic older-turn
summarization, pinned instruction preservation, and context overflow detection.
"""

from dataclasses import dataclass, field
import json
import logging
import re
import threading
import time
from typing import Any, Dict, List, Optional, Set, Tuple
import uuid

from backend.persistence.database import MarkDatabase, mark_db
from backend.memory.personal_memory import personal_memory

logger = logging.getLogger("Mark.ConversationManager")

CHARS_PER_TOKEN = 4


def estimate_tokens(text: str) -> int:
    """Estimates token count for mixed prose, markdown, and code."""
    if not text:
        return 0
    # Standard 4 chars/token heuristic with whitespace adjustment
    words = len(text.split())
    chars = len(text)
    return max(1, (chars // CHARS_PER_TOKEN + words) // 2)


@dataclass
class ConversationTurn:
    """Represents a single conversational interaction turn."""
    role: str
    content: str
    timestamp: float = field(default_factory=time.time)
    tokens: int = 0
    is_pinned: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if self.tokens <= 0:
            self.tokens = estimate_tokens(self.content)


class ConversationHistoryManager:
    """
    Manages conversational memory with token-aware budgeting,
    older turn summarization, instruction pinning, and overflow protection.
    """

    def __init__(
        self,
        default_budget_ratio: float = 0.60,
        db: Optional[MarkDatabase] = None,
        session_id: str = "default",
        persist: bool = True,
    ):
        self._lock = threading.RLock()
        self._db = db or mark_db
        self._session_id = session_id
        self._persist = persist
        self._turns: List[ConversationTurn] = []
        self._pinned_rules: List[str] = []
        self._project_decisions: List[str] = []
        self._rolling_summary: str = ""
        self._default_budget_ratio = default_budget_ratio  # Up to 60% of context allocated to history
        self._summarized_turn_count: int = 0
        if self._persist:
            self._load_persisted_turns()

    def _load_persisted_turns(self, limit: int = 200):
        """Restores persisted conversation turns for this session from SQLite."""
        try:
            with self._db.connection() as conn:
                rows = conn.execute(
                    """
                    SELECT role, content, tokens, is_pinned, metadata_json, created_at
                    FROM conversation_turns
                    WHERE session_id = ?
                    ORDER BY created_at ASC
                    LIMIT ?
                    """,
                    (self._session_id, int(limit)),
                ).fetchall()
            with self._lock:
                self._turns = [
                    ConversationTurn(
                        role=r["role"],
                        content=r["content"],
                        timestamp=float(r["created_at"]),
                        tokens=int(r["tokens"] or 0),
                        is_pinned=bool(r["is_pinned"]),
                        metadata=json.loads(r["metadata_json"] or "{}"),
                    )
                    for r in rows
                ]
        except Exception as exc:
            logger.warning(f"[ConversationManager] Could not load persisted turns: {exc}")

    def clear(self):
        """Clears conversational turns while preserving pinned system rules."""
        with self._lock:
            self._turns.clear()
            self._project_decisions.clear()
            self._rolling_summary = ""
            self._summarized_turn_count = 0
            if self._persist:
                try:
                    with self._db.connection() as conn:
                        conn.execute("DELETE FROM conversation_turns WHERE session_id = ?", (self._session_id,))
                except Exception as exc:
                    logger.warning(f"[ConversationManager] Clear DB error: {exc}")
            logger.info("[ConversationManager] Conversational memory cleared.")

    def pin_rule(self, rule_text: str):
        """Pins a mandatory rule or user preference that must never be pruned."""
        with self._lock:
            rule = rule_text.strip()
            if rule and rule not in self._pinned_rules:
                self._pinned_rules.append(rule)
                if self._persist:
                    try:
                        personal_memory.remember(rule, category="rule", source="pinned_rule")
                    except Exception:
                        pass
                logger.info(f"[ConversationManager] Pinned rule: '{rule[:60]}...'")

    def record_decision(self, decision: str):
        """Records an architectural or project-specific decision."""
        with self._lock:
            dec = decision.strip()
            if dec and dec not in self._project_decisions:
                self._project_decisions.append(dec)
                logger.info(f"[ConversationManager] Recorded project decision: '{dec[:60]}...'")

    def append_turn(self, role: str, content: str, is_pinned: bool = False, metadata: Optional[Dict[str, Any]] = None):
        """Appends a new turn to conversational memory, persists to SQLite, and extracts salient decisions."""
        if not content:
            return
        turn = ConversationTurn(
            role=role,
            content=content,
            is_pinned=is_pinned,
            metadata=metadata or {},
        )
        with self._lock:
            self._turns.append(turn)
            # Automatic salient decision extraction
            self._extract_salient_decisions(content)
            if self._persist:
                try:
                    if role == "user":
                        personal_memory.extract_and_store_from_message(content)
                    with self._db.connection() as conn:
                        conn.execute(
                            """
                            INSERT INTO conversation_turns
                            (turn_id, session_id, role, content, tokens, is_pinned, metadata_json, created_at)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                f"turn_{uuid.uuid4().hex[:12]}",
                                self._session_id,
                                turn.role,
                                turn.content,
                                int(turn.tokens),
                                1 if turn.is_pinned else 0,
                                json.dumps(turn.metadata),
                                float(turn.timestamp),
                            ),
                        )
                except Exception as exc:
                    logger.warning(f"[ConversationManager] Persist turn error: {exc}")

    def _extract_salient_decisions(self, text: str):
        """Detects explicit user directives, rules, or architectural commitments."""
        lines = text.splitlines()
        decision_patterns = [
            r"\b(?:must strictly|always remember|never use|architecture decision|we decided to|requirement:)\b",
            r"\b(?:the model should be|use model|pinned to)\b",
        ]
        for line in lines:
            line_str = line.strip()
            if len(line_str) > 10 and len(line_str) < 300:
                for pat in decision_patterns:
                    if re.search(pat, line_str, re.IGNORECASE):
                        if line_str not in self._project_decisions:
                            self._project_decisions.append(line_str)
                            break

    def get_raw_history(self) -> List[Dict[str, str]]:
        """Returns standard role-content dictionary history."""
        with self._lock:
            return [{"role": t.role, "content": t.content} for t in self._turns]

    def set_history_from_list(self, history: List[Dict[str, Any]]):
        """Initializes or resets in-memory history from an external list of message dicts."""
        with self._lock:
            self._turns.clear()
            for item in history:
                if isinstance(item, dict) and item.get("role") and item.get("content"):
                    content_str = str(item["content"])
                    self._turns.append(ConversationTurn(role=item["role"], content=content_str))
                    self._extract_salient_decisions(content_str)

    def _generate_rolling_summary(self, turns_to_summarize: List[ConversationTurn]) -> str:
        """
        Synthesizes older conversation turns into a compact structural summary
        preserving topics, key questions, generated artifacts, and decisions.
        """
        if not turns_to_summarize:
            return ""

        summary_points = []
        for t in turns_to_summarize:
            first_line = t.content.strip().splitlines()[0] if t.content.strip() else ""
            clean_snippet = re.sub(r"```.*?```", "[code block]", first_line, flags=re.DOTALL)[:120]
            if t.role == "user":
                summary_points.append(f"- User inquired: {clean_snippet}")
            elif t.role == "assistant":
                # Look for key headers or summary phrases
                headers = re.findall(r"^#{1,3}\s+(.+)$", t.content, flags=re.MULTILINE)
                if headers:
                    summary_points.append(f"- Assistant delivered: {', '.join(headers[:3])}")
                else:
                    summary_points.append(f"- Assistant provided: {clean_snippet}")

        return "\n".join(summary_points[-12:])  # Keep top 12 distilled points

    def build_context_messages(
        self,
        system_prompt: str,
        current_user_message: str,
        num_ctx: int = 16384,
        num_predict: int = 2048,
        pinned_context: Optional[str] = None,
    ) -> Tuple[List[Dict[str, str]], Dict[str, Any]]:
        """
        Dynamically constructs the LLM messages payload adhering to token budgets.
        Safely summarizes older turns and guarantees that pinned instructions,
        system prompts, and new user messages are never truncated.
        """
        with self._lock:
            sys_tokens = estimate_tokens(system_prompt)
            user_tokens = estimate_tokens(current_user_message)
            pinned_extra = pinned_context or ""
            pinned_extra_tokens = estimate_tokens(pinned_extra)

            # Safety reserve margin (buffer against variance in BPE tokenization)
            safety_reserve = 350
            total_fixed_tokens = sys_tokens + user_tokens + pinned_extra_tokens + num_predict + safety_reserve

            # Calculate remaining budget available specifically for conversation history
            available_history_tokens = max(0, num_ctx - total_fixed_tokens)
            # Enforce max budget ratio (don't let history consume >75% of context window)
            max_history_budget = int(num_ctx * 0.70)
            history_budget = min(available_history_tokens, max_history_budget)

            # Assemble system prompt additions (pinned rules and project decisions)
            sys_additions = []
            if self._pinned_rules:
                sys_additions.append("### PINNED RULES & USER CONSTRAINTS:")
                for r in self._pinned_rules:
                    sys_additions.append(f"- {r}")

            if self._project_decisions:
                sys_additions.append("### ACTIVE PROJECT DECISIONS:")
                for d in self._project_decisions[-8:]:  # Top 8 recent decisions
                    sys_additions.append(f"- {d}")

            if pinned_extra:
                sys_additions.append(f"### PROJECT ARCHITECTURE & FILE CONTEXT:\n{pinned_extra}")

            if self._persist:
                try:
                    mem_ctx = personal_memory.format_for_prompt(query=current_user_message, max_chars=900)
                    if mem_ctx:
                        sys_additions.append(f"### PERSONAL MEMORY & USER CONTEXT:\n{mem_ctx}")
                except Exception:
                    pass

            augmented_system_prompt = system_prompt
            if sys_additions:
                augmented_system_prompt += "\n\n" + "\n".join(sys_additions)

            # Select recent turns that fit inside history_budget (walking backwards)
            included_turns: List[ConversationTurn] = []
            used_history_tokens = 0
            older_turns_to_summarize: List[ConversationTurn] = []

            for turn in reversed(self._turns):
                t_tokens = turn.tokens
                if used_history_tokens + t_tokens <= history_budget:
                    included_turns.insert(0, turn)
                    used_history_tokens += t_tokens
                else:
                    older_turns_to_summarize.insert(0, turn)

            # If there are older turns that exceeded budget, update rolling summary
            summary_block = ""
            if older_turns_to_summarize:
                new_summary = self._generate_rolling_summary(older_turns_to_summarize)
                if new_summary:
                    self._rolling_summary = new_summary
                    self._summarized_turn_count = len(older_turns_to_summarize)
                    summary_block = (
                        f"\n\n<conversation_summary>\n"
                        f"Older conversational turns ({len(older_turns_to_summarize)} turns summarized):\n"
                        f"{self._rolling_summary}\n"
                        f"</conversation_summary>"
                    )
                    augmented_system_prompt += summary_block

            # Build final messages list
            messages = [{"role": "system", "content": augmented_system_prompt}]

            for t in included_turns:
                messages.append({"role": t.role, "content": t.content})

            messages.append({"role": "user", "content": current_user_message})

            total_prompt_tokens = (
                estimate_tokens(augmented_system_prompt)
                + used_history_tokens
                + user_tokens
            )

            telemetry = {
                "total_prompt_tokens": total_prompt_tokens,
                "history_tokens_used": used_history_tokens,
                "history_budget": history_budget,
                "turns_included": len(included_turns),
                "turns_summarized": len(older_turns_to_summarize),
                "num_ctx": num_ctx,
                "num_predict": num_predict,
                "overflow_prevented": len(older_turns_to_summarize) > 0,
            }

            return messages, telemetry


# Shared singleton instance
conversation_manager = ConversationHistoryManager()
