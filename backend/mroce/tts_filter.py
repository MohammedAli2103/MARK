"""
Mark Reliable Output & Continuation Engine (MROCE) - Response-Aware TTS Filter.
Guarantees TTS speech synthesis operates strictly on completed, verified sentence units.
Prevents speaking partial fragments, avoids duplicate speech during continuation,
and formats code/tables cleanly for natural voice delivery.
"""

import logging
import re
from typing import List, Optional, Set, Tuple

logger = logging.getLogger("Mark.MROCE.TTSFilter")


class TTSResponseBuffer:
    """
    Sentence-level audio dispatch guard for neural voice synthesis.
    Maintains a spoken sentence deduplication set and ensures incomplete sentence
    fragments are never synthesized during generation or continuation cycles.
    """

    def __init__(self, min_sentence_chars: int = 15):
        self.min_sentence_chars = min_sentence_chars
        self._spoken_sentences: Set[str] = set()
        self._pending_buffer = ""

    def reset(self):
        """Resets the deduplication set and buffer for a new turn."""
        self._spoken_sentences.clear()
        self._pending_buffer = ""

    def process_token(self, token: str) -> List[str]:
        """
        Ingests a streaming LLM token and returns list of newly completed,
        unspoken sentences ready for immediate TTS synthesis.
        """
        self._pending_buffer += token

        # Extract complete sentences from buffer
        ready_sentences: List[str] = []
        while True:
            sent, remaining = self._extract_next_sentence(self._pending_buffer)
            if sent is None:
                break
            self._pending_buffer = remaining

            clean_sent = self.format_for_speech(sent)
            if clean_sent and self._is_new_and_valid(clean_sent):
                self._spoken_sentences.add(clean_sent.lower().strip())
                ready_sentences.append(clean_sent)

        return ready_sentences

    def flush_final(self) -> List[str]:
        """Flushes any remaining text in the buffer at the end of generation."""
        if not self._pending_buffer.strip():
            self._pending_buffer = ""
            return []

        remaining = self.format_for_speech(self._pending_buffer)
        self._pending_buffer = ""

        if remaining and self._is_new_and_valid(remaining):
            self._spoken_sentences.add(remaining.lower().strip())
            return [remaining]

        return []

    def _is_new_and_valid(self, sentence: str) -> bool:
        """Checks whether sentence meets minimum length and has not been spoken."""
        clean = sentence.strip()
        if len(clean) < self.min_sentence_chars and not any(clean.endswith(p) for p in (".", "!", "?")):
            return False
        return clean.lower() not in self._spoken_sentences

    @classmethod
    def format_for_speech(cls, text: str) -> str:
        """
        Transforms Markdown and code structures into natural spoken narration.
        Strips markdown syntax, code fences, and raw URLs.
        """
        if not text:
            return ""

        clean = text

        # 1. Fenced code blocks -> spoken transition
        clean = re.sub(
            r"```[a-zA-Z0-9_-]*\n?[\s\S]*?(?:```|$)",
            " The complete implementation is displayed on your screen. ",
            clean
        )

        # 2. Inline code: `token` -> token
        clean = re.sub(r"`([^`]+)`", r"\1", clean)

        # 3. Math blocks
        clean = re.sub(r"\$\$[\s\S]*?\$\$", " The formula is shown on screen. ", clean)
        clean = re.sub(r"\$([^\$\n]+)\$", r" \1 ", clean)

        # 4. Markdown links: [Title](url) -> Title
        clean = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", clean)

        # 5. Raw URLs -> strip completely
        clean = re.sub(r"https?://\S+", "", clean)

        # 6. Markdown headers, lists, bullets
        clean = re.sub(r"^#{1,6}\s+", "", clean, flags=re.MULTILINE)
        clean = re.sub(r"^\s*[-*+]\s+", "", clean, flags=re.MULTILINE)
        clean = re.sub(r"^\s*\d+\.\s+", "", clean, flags=re.MULTILINE)
        clean = re.sub(r"[*_]{1,3}([^*_]+)[*_]{1,3}", r"\1", clean)

        # 7. Normalize whitespace
        clean = re.sub(r"\s+", " ", clean).strip()
        return clean

    @classmethod
    def _extract_next_sentence(cls, text: str) -> Tuple[Optional[str], str]:
        """
        Finds the first complete sentence in text ending with . ! or ?
        Respects common abbreviations and decimal numbers.
        """
        abbrevs = {"mr.", "mrs.", "ms.", "dr.", "prof.", "sr.", "jr.", "vs.", "etc.", "e.g.", "i.e.", "u.s."}

        match = re.search(r'([.!?]+|\n\n+)(\s+|$)', text)
        if not match:
            return None, text

        candidate = text[:match.start() + len(match.group(1))].strip()
        last_word = candidate.split()[-1].lower() if candidate.split() else ""

        # Abbreviations like "Dr." or "e.g."
        if last_word in abbrevs:
            return None, text

        # Decimal numbers like "3.14"
        if re.search(r"\d\.\d", candidate[-4:]):
            return None, text

        end_pos = match.end()
        remaining = text[end_pos:]
        return candidate, remaining
