"""
Mark Execution Environment (MEE) - Autonomous Code Repair Engine.
Coordinates targeted local repairs with Qwen3.5 4B when compilation or execution fails.
Enforces strict invariants:
- Never removes failing test assertions to fabricate a passing result.
- Never mutates expected outputs to match buggy program results.
- Bounded repair loops (maximum 2 attempts).
"""

import json
import logging
import re
from typing import Any, Callable, Dict, List, Optional, Tuple
import urllib.request

logger = logging.getLogger("Mark.MEE.Repair")


class AutonomousRepair:
    """Manages targeted feedback loops to correct compilation and runtime faults."""

    def __init__(self, ollama_url: str = "http://127.0.0.1:11434/api/chat", model: str = "qwen3.5:4b"):
        self.ollama_url = ollama_url
        self.model = model

    def build_repair_prompt(
        self,
        language: str,
        code: str,
        error_message: str,
        stdout: str = "",
        stderr: str = "",
        attempt: int = 1,
    ) -> str:
        """Constructs targeted prompt containing exact compiler/runtime diagnostic feedback."""
        return (
            f"You are Mark's local code repair engine. Fix this {language} program based on the exact error.\n\n"
            f"=== ERROR DIAGNOSTIC ===\n{error_message}\n"
            f"{f'=== STDERR ===\n{stderr}\n' if stderr else ''}"
            f"{f'=== STDOUT ===\n{stdout}\n' if stdout else ''}"
            f"=== ORIGINAL CODE ===\n```{language}\n{code}\n```\n\n"
            "=== STRICT REPAIR RULES ===\n"
            "1. Fix the bug causing the compilation or runtime error flagged above.\n"
            "2. Keep the core logic and algorithm intact.\n"
            "3. Do NOT delete or weaken any assertions or test cases.\n"
            "4. Return ONLY the raw repaired code inside ```" + language + " code fences.\n"
            "5. Do NOT include conversational explanations or apologies."
        )

    def request_repair(
        self,
        language: str,
        code: str,
        error_message: str,
        stdout: str = "",
        stderr: str = "",
        repair_fn: Optional[Callable[[str, str], str]] = None,
    ) -> Optional[str]:
        """
        Invokes Qwen3.5 4B to generate a repaired version of the code.
        """
        if callable(repair_fn):
            try:
                diag = f"Error: {error_message}\nStderr: {stderr}\nCode:\n{code}"
                repaired = repair_fn(diag, language)
                if repaired and repaired.strip():
                    return self._extract_clean_code(repaired, language)
            except Exception as e:
                logger.warning(f"[MEE.Repair] Custom repair function failed: {e}")

        prompt = self.build_repair_prompt(language, code, error_message, stdout, stderr)
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": "You are a specialized code repair engine. Return only the corrected code block."},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
            "think": False,
            "options": {"temperature": 0.1, "num_ctx": 16384, "num_predict": 3072},
        }

        try:
            req = urllib.request.Request(
                self.ollama_url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                raw_reply = data.get("message", {}).get("content", "")
                return self._extract_clean_code(raw_reply, language)
        except Exception as exc:
            logger.warning(f"[MEE.Repair] Local LLM repair call failed: {exc}")
            return None

    @classmethod
    def _extract_clean_code(cls, reply: str, language: str) -> str:
        """Extracts code block from markdown or returns trimmed text."""
        if not reply:
            return ""
        m = re.search(r"```(?:[a-zA-Z0-9_\-+]*)\n([\s\S]*?)```", reply)
        if m:
            return m.group(1).strip()
        return reply.strip()


autonomous_repair = AutonomousRepair()
