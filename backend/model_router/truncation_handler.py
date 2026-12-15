"""
Robust Response Completion & Truncation Continuation Engine for Mark.
Detects incomplete code blocks, length-limit cutoffs, and interrupted streams,
and coordinates seamless non-repetitive continuation without infinite loops.
"""

from dataclasses import dataclass
import json
import logging
import re
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import urllib.request

logger = logging.getLogger("Mark.TruncationHandler")


@dataclass
class TruncationAnalysis:
    """Diagnostic outcome of response completeness inspection."""
    is_truncated: bool
    reason: Optional[str] = None
    unclosed_code_block: bool = False
    language_tag: str = ""
    clean_tail: str = ""
    suggested_continuation_prompt: str = ""


class TruncationHandler:
    """Inspects response completeness and coordinates automated continuation."""

    @staticmethod
    def inspect(text: str, finish_reason: str = "stop") -> TruncationAnalysis:
        """
        Analyzes whether a generated response was abruptly cut off by length limits,
        unfinished code blocks, or incomplete syntax structures.
        """
        if not text or not text.strip():
            return TruncationAnalysis(is_truncated=False)

        raw = text.rstrip()

        # 1. Check explicit finish reason from Ollama
        is_length_finish = finish_reason == "length"

        # 2. Check for unclosed markdown code fences
        # Find all occurrences of ```
        fences = list(re.finditer(r"```([a-zA-Z0-9_\-+]*)\n?", raw))
        unclosed_code = (len(fences) % 2 != 0)
        lang_tag = fences[-1].group(1) if unclosed_code and fences else ""

        # 3. Check for abrupt sentence ending (ends with comma, hyphen, opening bracket, or mid-word)
        trailing_char = raw[-1] if raw else ""
        abrupt_syntax = trailing_char in (",", "-", ":", "(", "[", "{", "\\", "=")

        is_truncated = is_length_finish or unclosed_code or (abrupt_syntax and len(raw) > 300)

        reason = None
        if is_length_finish and unclosed_code:
            reason = f"Length boundary reached with unclosed ```{lang_tag} code block"
        elif is_length_finish:
            reason = "Length boundary reached (num_predict limit exhausted)"
        elif unclosed_code:
            reason = f"Unclosed ```{lang_tag} code block"
        elif abrupt_syntax:
            reason = f"Abrupt syntax termination on '{trailing_char}'"

        cont_prompt = ""
        if is_truncated:
            if unclosed_code:
                cont_prompt = (
                    f"Your previous response was cut off inside a {lang_tag or 'code'} block. "
                    "Continue the code and response exactly from where you left off. "
                    "Do NOT repeat any previous lines, and do NOT add conversational commentary. "
                    "Resume immediately:"
                )
            else:
                cont_prompt = (
                    "Your previous response was cut off at the length limit. "
                    "Continue exactly from where you left off. "
                    "Do NOT repeat any previous sentences, and do NOT add greetings. "
                    "Resume immediately:"
                )

        return TruncationAnalysis(
            is_truncated=is_truncated,
            reason=reason,
            unclosed_code_block=unclosed_code,
            language_tag=lang_tag,
            clean_tail=raw[-100:] if len(raw) > 100 else raw,
            suggested_continuation_prompt=cont_prompt,
        )

    @staticmethod
    def continue_generation(
        original_text: str,
        messages: List[Dict[str, str]],
        model: str,
        options: Dict[str, Any],
        ollama_url: str = "http://127.0.0.1:11434/api/chat",
        stream_callback: Optional[Callable[[str], None]] = None,
        max_continuations: int = 2,
    ) -> Tuple[str, bool, int]:
        """
        Executes bounded continuation requests if the response was truncated,
        joining continued text onto original text without duplicating phrases.
        Returns: (final_text, was_continued, continuations_performed)
        """
        current_text = original_text
        continuations = 0

        for attempt in range(max_continuations):
            analysis = TruncationHandler.inspect(current_text, finish_reason="length" if attempt == 0 else "stop")
            if not analysis.is_truncated:
                break

            logger.info(f"[TruncationHandler] Attempting continuation {attempt + 1}/{max_continuations}: {analysis.reason}")

            # Build continuation payload
            cont_messages = list(messages)
            cont_messages.append({"role": "assistant", "content": current_text})
            cont_messages.append({"role": "user", "content": analysis.suggested_continuation_prompt})

            payload = {
                "model": model,
                "messages": cont_messages,
                "stream": callable(stream_callback),
                "think": False,
                "options": dict(options),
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

                if continued_chunk and continued_chunk.strip():
                    # Deduplicate any small overlap at boundary
                    overlap_clean = TruncationHandler._merge_overlap(current_text, continued_chunk)
                    current_text = overlap_clean
                    continuations += 1
                else:
                    break
            except Exception as exc:
                logger.warning(f"[TruncationHandler] Continuation failed: {exc}")
                break

        # Final safety: If code block remains unclosed after max attempts, close it honestly
        final_analysis = TruncationHandler.inspect(current_text)
        if final_analysis.unclosed_code_block:
            current_text += "\n```\n*[Note: Code block closed automatically to maintain valid syntax]*"

        return current_text, continuations > 0, continuations

    @staticmethod
    def _merge_overlap(base: str, addition: str) -> str:
        """Merges addition onto base avoiding duplicated boundary words or code fences."""
        base_clean = base.rstrip()
        add_clean = addition.lstrip()

        # Check for matching overlap between end of base and start of addition (up to 40 chars)
        max_overlap_len = min(40, len(base_clean), len(add_clean))
        for l in range(max_overlap_len, 3, -1):
            if base_clean[-l:] == add_clean[:l]:
                return base_clean + add_clean[l:]

        # Seamless newline join
        return base + ("\n" if not base.endswith("\n") else "") + addition


# Shared singleton instance
truncation_handler = TruncationHandler()
