"""
Mark Output Assurance System (MOAS) - Completeness Verification Engine.
Performs multi-signal inspection of response completeness.
Combines structural markdown linting, syntax closure, finish reason metadata,
and semantic flow to detect cutoffs, dangling sections, and incomplete thoughts.
"""

from dataclasses import dataclass, field
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("Mark.MOAS.Completeness")


@dataclass
class CompletenessReport:
    """Detailed outcome of response completeness inspection."""
    is_complete: bool
    recoverable: bool = True
    issues: List[str] = field(default_factory=list)
    unclosed_code_blocks: List[str] = field(default_factory=list)
    unclosed_markdown: List[str] = field(default_factory=list)
    dangling_sentence: bool = False
    dangling_heading: bool = False
    unfulfilled_promise: bool = False
    suggested_action: str = "ACCEPT"  # ACCEPT, CONTINUE, REPAIR, REJECT
    clean_tail: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "is_complete": self.is_complete,
            "recoverable": self.recoverable,
            "issues": self.issues,
            "unclosed_code_blocks": self.unclosed_code_blocks,
            "unclosed_markdown": self.unclosed_markdown,
            "dangling_sentence": self.dangling_sentence,
            "dangling_heading": self.dangling_heading,
            "unfulfilled_promise": self.unfulfilled_promise,
            "suggested_action": self.suggested_action,
        }


class CompletenessChecker:
    """
    Evaluates response completeness using multi-signal analysis.
    Combines Ollama metadata, structural validation, and syntax tree inspections.
    """

    # Suspicious sentence ending characters indicating abrupt cutoffs
    SUSPICIOUS_TRAILING_CHARS = {",", "-", ":", "(", "[", "{", "\\", "=", "+", "*", "/", "&", "|", "<", ">", "~", "^"}

    # Phrases indicating a promise to continue
    PROMISE_CONTINUATION_PATTERNS = [
        re.compile(r"(?i)\b(?:in\s+the\s+next\s+section|continued\s+below|to\s+be\s+continued|i\s+will\s+now\s+show|next\s+we\s+will\s+implement)\s*[:.]?$"),
        re.compile(r"(?i)\b(?:step\s+\d+\s+is\s+as\s+follows|the\s+following\s+code\s+demonstrates)\s*:$"),
    ]

    @classmethod
    def verify(
        cls,
        text: str,
        finish_reason: str = "stop",
        prompt: str = "",
        expected_sections: Optional[List[str]] = None,
        eval_count: int = 0,
        num_predict: int = 0,
    ) -> CompletenessReport:
        """
        Inspects generated response for structural, syntactic, and semantic completeness.
        """
        if not text or not text.strip():
            return CompletenessReport(
                is_complete=False,
                recoverable=False,
                issues=["Response is empty or contains only whitespace."],
                suggested_action="REJECT",
            )

        raw = text.rstrip()
        issues: List[str] = []
        unclosed_code: List[str] = []
        unclosed_md: List[str] = []
        dangling_sent = False
        dangling_head = False
        unfulfilled_prom = False

        # 1. Ollama length finish metadata or token exhaustion check
        is_length_finish = (finish_reason == "length") or (num_predict > 0 and eval_count >= num_predict)
        if is_length_finish:
            issues.append(f"Response reached token generation limit (finish_reason={finish_reason}, tokens={eval_count}/{num_predict}).")

        # 2. Code Block Fences: ``` or ~~~
        fences = list(re.finditer(r"```([a-zA-Z0-9_\-+]*)\n?", raw))
        if len(fences) % 2 != 0:
            lang_tag = fences[-1].group(1) if fences else ""
            unclosed_code.append(lang_tag or "code")
            issues.append(f"Unclosed ```{lang_tag} code block detected.")

        tilde_fences = list(re.finditer(r"~~~([a-zA-Z0-9_\-+]*)\n?", raw))
        if len(tilde_fences) % 2 != 0:
            unclosed_code.append("tilde_code")
            issues.append("Unclosed ~~~ code block detected.")

        # 3. Trailing Syntax and Incomplete Sentences
        trailing_char = raw[-1] if raw else ""
        if trailing_char in cls.SUSPICIOUS_TRAILING_CHARS:
            dangling_sent = True
            issues.append(f"Suspicious abrupt syntax termination on character '{trailing_char}'.")

        # Check if sentence stops mid-word (no final punctuation and last token looks like a partial word)
        last_line = raw.splitlines()[-1].strip() if raw.splitlines() else ""
        if last_line and not any(last_line.endswith(p) for p in (".", "!", "?", '"""', "```", "`", ";", ")", "}", "]")):
            # If line is longer than 40 chars and ends on alphanumeric
            if len(last_line) > 30 and re.search(r"[a-zA-Z0-9]$", last_line):
                # Check if it looks like an unfinished sentence
                if not re.match(r"^#{1,6}\s+", last_line):  # not a heading
                    dangling_sent = True
                    issues.append(f"Last line terminates without standard terminal punctuation: '{last_line[-40:]}'")

        # 4. Dangling Headings
        if re.search(r"\n#{1,6}\s+[^\n]+$", raw):
            dangling_head = True
            issues.append("Response terminates immediately on a Markdown section heading without body content.")

        # 5. Incomplete Numbered Lists e.g. "3. " or "Step 4:" at tail
        if re.search(r"\n\s*(?:\d+\.|\bStep\s+\d+:?)\s*$", raw):
            dangling_sent = True
            issues.append("Response terminates on an incomplete numbered list entry.")

        # 6. Unfulfilled Continuation Promises
        for pat in cls.PROMISE_CONTINUATION_PATTERNS:
            if pat.search(raw):
                unfulfilled_prom = True
                issues.append("Response concludes with an explicit promise to continue that was not delivered.")
                break

        # 7. Unclosed Markdown Formatting: Bold/Italic unclosed markers
        # Count unescaped asterisks
        asterisk_count = len(re.findall(r"(?<!\\)\*", raw))
        if asterisk_count % 2 != 0:
            unclosed_md.append("asterisk_emphasis")
            # Only flag as issue if near the tail
            if "*" in raw[-100:]:
                issues.append("Unclosed bold/italic markdown asterisk near end of text.")

        # 8. Unclosed Tables: Table started but row cut off
        lines = [l.strip() for l in raw.splitlines() if l.strip()]
        if lines and "|" in lines[-1]:
            # If last line is a table row without closing pipe or partial columns
            if not lines[-1].endswith("|"):
                unclosed_md.append("table_row")
                issues.append("Incomplete Markdown table row at end of text.")

        # Overall Completeness Determination
        is_complete = len(issues) == 0
        recoverable = is_complete or (len(unclosed_code) > 0 or dangling_sent or dangling_head or is_length_finish or unfulfilled_prom)

        suggested_action = "ACCEPT"
        if not is_complete:
            if recoverable:
                suggested_action = "CONTINUE"
            else:
                suggested_action = "REJECT"

        return CompletenessReport(
            is_complete=is_complete,
            recoverable=recoverable,
            issues=issues,
            unclosed_code_blocks=unclosed_code,
            unclosed_markdown=unclosed_md,
            dangling_sentence=dangling_sent,
            dangling_heading=dangling_head,
            unfulfilled_promise=unfulfilled_prom,
            suggested_action=suggested_action,
            clean_tail=raw[-150:] if len(raw) > 150 else raw,
        )


completeness_checker = CompletenessChecker()
