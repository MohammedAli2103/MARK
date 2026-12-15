"""
Mark Reliable Output & Continuation Engine (MROCE) - Robust Continuation Manager.
Coordinates bounded, non-repetitive continuations for responses cut off by length limits,
unclosed code fences, interrupted streams, or premature terminations.
"""

from dataclasses import dataclass, field
import json
import logging
import re
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import urllib.request

logger = logging.getLogger("Mark.MROCE.Continuation")


@dataclass
class ContinuationState:
    """State tracking for multi-turn response continuation."""
    response_id: str
    generation_id: str
    status: str = "INITIAL"  # INITIAL, CONTINUING, COMPLETED, MAX_REACHED, FAILED
    continuation_attempt: int = 0
    max_continuations: int = 4
    last_complete_section: str = ""
    last_complete_sentence: str = ""
    generated_content: str = ""
    remaining_content_estimate: str = ""
    termination_reason: str = "stop"
    tokens_generated_total: int = 0
    history: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "response_id": self.response_id,
            "generation_id": self.generation_id,
            "status": self.status,
            "continuation_attempt": self.continuation_attempt,
            "max_continuations": self.max_continuations,
            "last_complete_section": self.last_complete_section,
            "last_complete_sentence": self.last_complete_sentence,
            "termination_reason": self.termination_reason,
            "tokens_generated_total": self.tokens_generated_total,
        }


@dataclass
class TruncationInspectionResult:
    """Detailed structural diagnostic of response completeness."""
    is_truncated: bool
    reason: Optional[str] = None
    unclosed_code_block: bool = False
    language_tag: str = ""
    clean_tail: str = ""
    unclosed_markdown: bool = False
    unclosed_structure_type: str = ""
    suggested_continuation_prompt: str = ""


class ContinuationManager:
    """
    Manages multi-segment continuations ensuring seamless joins,
    overlap deduplication, and termination safeguards.
    """

    @staticmethod
    def inspect_completeness(
        text: str,
        finish_reason: str = "stop",
        expected_sections: Optional[List[str]] = None,
    ) -> TruncationInspectionResult:
        """
        Inspects whether a generated response was abruptly terminated.
        Combines finish_reason, unclosed code fences, dangling punctuation,
        unclosed markdown structures, and promise indicators.
        """
        if not text or not text.strip():
            return TruncationInspectionResult(is_truncated=False)

        raw = text.rstrip()

        # 1. Ollama length finish reason
        is_length_finish = finish_reason == "length"

        # 2. Unclosed code fences: ``` or ~~~
        fences = list(re.finditer(r"```([a-zA-Z0-9_\-+]*)\n?", raw))
        unclosed_code = (len(fences) % 2 != 0)
        lang_tag = fences[-1].group(1) if unclosed_code and fences else ""

        # 3. Trailing abrupt syntax (ignore Markdown bold/emphasis '*' when model stopped cleanly)
        trailing_char = raw[-1] if raw else ""
        abrupt_chars = (",", "-", ":", "(", "[", "{", "\\", "=", "+", "*", "/", "&", "|") if is_length_finish else ("(", "[", "{", "\\", "=")
        abrupt_syntax = trailing_char in abrupt_chars

        # 4. Dangling section heading e.g. "### 4. Implementation Details" at the very end
        dangling_heading = bool(re.search(r"\n#{1,6}\s+[^#\n]+$", raw))

        # 5. Unfinished numbered list e.g. "3. " or "4. Some text" (only when cut at length or ending mid-label)
        unfinished_list = bool(
            is_length_finish and re.search(r"\n\s*\d+\.\s+[A-Za-z0-9 ,'-]+$", raw) and not raw.endswith(".")
        )

        # 6. Response explicitly promising continuation e.g. "Continued in the next section:"
        promise_to_continue = bool(re.search(
            r"(?i)\b(?:continued\s+in\s+the\s+next\s+section|to\s+be\s+continued|will\s+continue\s+below|in\s+the\s+following\s+section)\s*[:.]?$",
            raw
        ))

        # Combined cutoff determination
        is_truncated = (
            is_length_finish
            or unclosed_code
            or (abrupt_syntax and len(raw) > 200)
            or (dangling_heading and is_length_finish)
            or unfinished_list
            or promise_to_continue
        )

        reason = None
        unclosed_type = ""
        if is_length_finish and unclosed_code:
            reason = f"Length boundary reached with unclosed ```{lang_tag} code block"
            unclosed_type = "code"
        elif is_length_finish:
            reason = "Length boundary reached (token budget exhausted)"
        elif unclosed_code:
            reason = f"Unclosed ```{lang_tag} code block"
            unclosed_type = "code"
        elif dangling_heading:
            reason = "Response terminated on an empty or dangling section heading"
            unclosed_type = "heading"
        elif abrupt_syntax:
            reason = f"Abrupt syntax termination on '{trailing_char}'"
            unclosed_type = "syntax"
        elif unfinished_list:
            reason = "Response terminated mid-list item"
            unclosed_type = "list"
        elif promise_to_continue:
            reason = "Response ended with an unfulfilled promise to continue"
            unclosed_type = "promise"

        # Generate targeted, non-repetitive continuation prompt
        cont_prompt = ""
        if is_truncated:
            if unclosed_code:
                cont_prompt = (
                    f"Your previous response was cut off inside a {lang_tag or 'code'} block. "
                    "Continue the code and response EXACTLY from where you stopped. "
                    "Do NOT repeat any previous lines of code or explanation. "
                    "Do NOT include greetings or conversational transitions. "
                    "Resume output immediately:"
                )
            elif dangling_heading:
                cont_prompt = (
                    "Your previous response stopped directly at a section heading. "
                    "Provide the complete content for that section and conclude the response. "
                    "Do NOT repeat any previous text or headings. "
                    "Resume immediately:"
                )
            else:
                cont_prompt = (
                    "Your previous response was cut off at the token limit. "
                    "Continue the explanation and implementation EXACTLY from where you stopped. "
                    "Do NOT repeat any previous paragraphs or code. "
                    "Do NOT include conversational meta-commentary like 'Certainly' or 'Continuing below'. "
                    "Resume immediately from the exact stopping point:"
                )

        return TruncationInspectionResult(
            is_truncated=is_truncated,
            reason=reason,
            unclosed_code_block=unclosed_code,
            language_tag=lang_tag,
            clean_tail=raw[-150:] if len(raw) > 150 else raw,
            unclosed_markdown=unclosed_code or dangling_heading,
            unclosed_structure_type=unclosed_type,
            suggested_continuation_prompt=cont_prompt,
        )

    def execute_continuation(
        self,
        original_text: str,
        messages: List[Dict[str, str]],
        model: str,
        options: Dict[str, Any],
        ollama_url: str = "http://127.0.0.1:11434/api/chat",
        stream_callback: Optional[Callable[[str], None]] = None,
        lifecycle_callback: Optional[Callable[[str, Dict[str, Any]], None]] = None,
        max_continuations: int = 4,
        response_id: str = "",
    ) -> Tuple[str, bool, int, ContinuationState]:
        """
        Executes bounded, iterative continuation requests using Ollama.
        Guarantees that:
        - Options are adjusted to prevent re-truncating on the same small limit.
        - Redundant boundary sentences or code blocks are deduplicated.
        - Loop detection prevents endless repetition.
        - The caller receives the full, seamlessly assembled text.
        """
        current_text = original_text
        continuations = 0
        state = ContinuationState(
            response_id=response_id or f"resp_{int(time.time()*1000)}",
            generation_id=f"gen_{int(time.time()*1000)}",
            status="INITIAL",
            max_continuations=max_continuations,
            generated_content=current_text,
        )

        # Ensure continuation options have adequate predict budget (at least 2048 if possible)
        cont_options = dict(options)
        if cont_options.get("num_predict", 0) < 2048:
            max_p = int(cont_options.get("num_ctx", 16384) * 0.45)
            cont_options["num_predict"] = min(2048, max_p)

        last_chunk_signatures = set()

        for attempt in range(1, max_continuations + 1):
            finish_check = "length" if attempt == 1 else "stop"
            inspection = self.inspect_completeness(current_text, finish_reason=finish_check)

            if not inspection.is_truncated:
                state.status = "COMPLETED"
                break

            state.status = "CONTINUING"
            state.continuation_attempt = attempt
            state.termination_reason = inspection.reason or "length"

            logger.info(
                f"[MROCE.Continuation] Turn {state.response_id} cycle {attempt}/{max_continuations}: {inspection.reason}"
            )
            if callable(lifecycle_callback):
                lifecycle_callback("CONTINUING", {
                    "attempt": attempt,
                    "max_attempts": max_continuations,
                    "reason": inspection.reason,
                    "response_id": state.response_id,
                })

            # Build continuation messages
            cont_messages = list(messages)
            # Add current generated text as assistant output
            cont_messages.append({"role": "assistant", "content": current_text})
            # Add explicit directive as user prompt
            cont_messages.append({"role": "user", "content": inspection.suggested_continuation_prompt})

            payload = {
                "model": model,
                "messages": cont_messages,
                "stream": callable(stream_callback),
                "think": False,
                "options": cont_options,
            }

            try:
                req = urllib.request.Request(
                    ollama_url,
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )

                continued_chunk = ""
                if callable(stream_callback):
                    with urllib.request.urlopen(req, timeout=60) as resp:
                        for line in resp:
                            if not line:
                                continue
                            try:
                                chunk = json.loads(line.decode("utf-8"))
                                chunk_content = chunk.get("message", {}).get("content", "")
                                if chunk_content:
                                    continued_chunk += chunk_content
                                    stream_callback(chunk_content)
                            except Exception:
                                continue
                else:
                    with urllib.request.urlopen(req, timeout=60) as resp:
                        data = json.loads(resp.read().decode("utf-8"))
                        continued_chunk = data.get("message", {}).get("content", "")

                if not continued_chunk or not continued_chunk.strip():
                    logger.warning("[MROCE.Continuation] Ollama returned empty continuation chunk; halting.")
                    break

                # Loop and repetition guard: Check if the new chunk is repeating earlier text
                clean_chunk = continued_chunk.strip()
                chunk_sig = clean_chunk[:80]
                if chunk_sig in last_chunk_signatures:
                    logger.warning("[MROCE.Continuation] Repetitive continuation loop detected; breaking.")
                    break
                last_chunk_signatures.add(chunk_sig)

                # Merge chunk avoiding duplicated boundary tokens or code fences
                merged_text = self._merge_overlap(current_text, continued_chunk)
                current_text = merged_text
                continuations += 1
                state.tokens_generated_total += len(continued_chunk) // 4
                state.generated_content = current_text

            except Exception as exc:
                logger.warning(f"[MROCE.Continuation] Continuation cycle {attempt} failed: {exc}")
                state.status = "FAILED"
                break

        # Final structural safety check: ensure code fence is properly closed
        final_inspection = self.inspect_completeness(current_text)
        if final_inspection.unclosed_code_block:
            current_text += f"\n```{final_inspection.language_tag}\n"
            current_text += "\n*[Note: Code block closed automatically to ensure structural completeness]*"

        state.generated_content = current_text
        if state.status != "FAILED":
            state.status = "COMPLETED" if not final_inspection.is_truncated else "MAX_REACHED"

        return current_text, continuations > 0, continuations, state

    @classmethod
    def _merge_overlap(cls, base: str, addition: str) -> str:
        """
        Merges continuation addition onto base text.
        Eliminates duplicate boundary characters, words, sentences, or redundant code tags.
        """
        base_clean = base.rstrip()
        add_clean = addition.lstrip()

        if not base_clean:
            return addition
        if not add_clean:
            return base

        # 1. Exact string suffix-prefix overlap match (up to 80 chars down to 4 chars)
        max_overlap = min(80, len(base_clean), len(add_clean))
        for l in range(max_overlap, 3, -1):
            if base_clean[-l:] == add_clean[:l]:
                return base_clean + add_clean[l:]

        # 2. Word-level overlap match (up to 8 words)
        base_words = base_clean.split()
        add_words = add_clean.split()
        max_word_check = min(8, len(base_words), len(add_words))
        for w in range(max_word_check, 2, -1):
            if [x.lower() for x in base_words[-w:]] == [x.lower() for x in add_words[:w]]:
                # Found matching word sequence at boundary
                matched_tail = " ".join(add_words[w:])
                return base_clean + " " + matched_tail

        # 3. Code fence boundary deduplication
        # If base ends inside code and addition starts with a new opening ``` tag
        if base_clean.endswith("\n```") and add_clean.startswith("```"):
            return base_clean + "\n" + re.sub(r"^```[a-zA-Z0-9_\-+]*\n?", "", add_clean)

        # 4. Standard clean join with single spacing/newline
        separator = "\n" if not base.endswith("\n") else ""
        return base + separator + addition


continuation_manager = ContinuationManager()
