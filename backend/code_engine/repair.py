"""
Automatic AI-Assisted Code Repair Coordinator for Mark.
Conducts bounded diagnostic repair loops (default: 3 attempts) by feeding real compiler,
runtime, or test assertion evidence to Ollama (preferring qwen2.5-coder:7b or qwen3.5:4b),
and independently re-verifying every repaired iteration before acceptance.
"""

from dataclasses import dataclass
import json
import logging
import os
import re
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Tuple

from backend.code_engine.classifier import DiagnosticReport, error_classifier
from backend.code_engine.models import CodeBlock, VerificationResult, VerificationStatus

logger = logging.getLogger("Mark.RepairCoordinator")
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434/api/chat")
OLLAMA_CODE_MODEL = os.environ.get("MARK_CODE_MODEL", "qwen3.5:4b")
OLLAMA_FALLBACK_MODEL = os.environ.get("MARK_MODEL", "qwen3.5:4b")


class RepairCoordinator:
    """Orchestrates diagnostic AI code repair loops with real verification evidence."""

    def __init__(self, max_attempts: int = 3):
        self.max_attempts = max_attempts

    def repair(
        self,
        code_block: CodeBlock,
        verification: VerificationResult,
        verify_fn: Callable[[CodeBlock], VerificationResult],
        user_prompt: str = "",
    ) -> Tuple[CodeBlock, VerificationResult, int]:
        """
        Runs bounded diagnostic repair loop.
        Returns:
            (repaired_block: CodeBlock, final_verification: VerificationResult, attempts_taken: int)
        """
        if verification.valid and verification.status in (
            VerificationStatus.VERIFIED,
            VerificationStatus.TESTS_PASSED,
            VerificationStatus.EXECUTED_SUCCESS,
        ):
            return code_block, verification, 0

        curr_block = code_block
        curr_verif = verification
        attempts = 0

        for attempt in range(1, self.max_attempts + 1):
            attempts = attempt
            # 1. Classify current error and generate diagnostic prompt
            report = error_classifier.classify(
                language=curr_block.language,
                errors=curr_verif.errors,
                stderr=curr_verif.stderr,
                stdout=curr_verif.stdout,
                exit_code=curr_verif.exit_code,
                test_results=curr_verif.tests,
                timed_out=(curr_verif.status == VerificationStatus.TIMED_OUT),
            )

            prompt_text = report.format_diagnostic_prompt(curr_block.code, curr_block.language)
            if user_prompt:
                prompt_text = f"Original User Goal: '{user_prompt}'\n\n" + prompt_text

            logger.info(f"[RepairCoordinator] Attempt {attempt}/{self.max_attempts} for '{curr_block.id}' ({report.category.value})")

            # 2. Call Ollama for targeted correction
            corrected_code = self._call_repair_llm(prompt_text, curr_block.language)
            if not corrected_code or not corrected_code.strip():
                logger.warning(f"[RepairCoordinator] Model returned empty repair response on attempt {attempt}.")
                break

            # 3. Clean up code fences
            clean_code = re.sub(r"^```[a-zA-Z0-9_\-+]*\n", "", corrected_code.strip())
            clean_code = re.sub(r"\n```$", "", clean_code).strip()

            # 4. Formulate new candidate block
            candidate_block = CodeBlock(
                id=curr_block.id,
                code=clean_code,
                language=curr_block.language,
                raw_tag=curr_block.raw_tag,
                source=curr_block.source,
            )

            # 5. Independently re-run verification on candidate block
            candidate_verif = verify_fn(candidate_block)
            curr_block = candidate_block
            curr_verif = candidate_verif

            if candidate_verif.valid and candidate_verif.status in (
                VerificationStatus.VERIFIED,
                VerificationStatus.TESTS_PASSED,
                VerificationStatus.EXECUTED_SUCCESS,
                VerificationStatus.SYNTAX_CHECKED,
            ):
                logger.info(f"[RepairCoordinator] Code repaired successfully on attempt {attempt}!")
                return curr_block, curr_verif, attempts

        return curr_block, curr_verif, attempts

    def _call_repair_llm(self, prompt: str, language: str) -> Optional[str]:
        """Dispatches diagnostic prompt to Ollama using qwen3.5:4b."""
        models_to_try = [OLLAMA_CODE_MODEL] if OLLAMA_CODE_MODEL == OLLAMA_FALLBACK_MODEL else [OLLAMA_CODE_MODEL, OLLAMA_FALLBACK_MODEL]

        system_msg = (
            f"You are an expert compiler engineer and software debugger specializing in {language.upper()}.\n"
            "Your task is to fix the code based strictly on the provided compiler, runtime, or test diagnostic evidence.\n"
            "CRITICAL RULES:\n"
            "1. Output ONLY the raw corrected code inside triple backticks.\n"
            "2. Never delete tests, suppress compiler warnings, or weaken assertions.\n"
            "3. Ensure the code is complete, correct, and directly runnable."
        )

        for model_name in models_to_try:
            payload = {
                "model": model_name,
                "messages": [
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": prompt},
                ],
                "stream": False,
                "options": {
                    "temperature": 0.1,  # Low temperature for deterministic, precise bug fixing
                    "num_ctx": 8192,
                },
            }

            try:
                req = urllib.request.Request(
                    OLLAMA_URL,
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=30.0) as resp:
                    if resp.status == 200:
                        data = json.loads(resp.read().decode("utf-8"))
                        msg_content = data.get("message", {}).get("content", "")
                        if msg_content and msg_content.strip():
                            return msg_content
            except Exception as exc:
                logger.warning(f"[RepairCoordinator] Model {model_name} invocation failed: {exc}")
                continue

        return None


# Global singleton instance
repair_coordinator = RepairCoordinator()
