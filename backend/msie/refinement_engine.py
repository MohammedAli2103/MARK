"""
Mark Self-Improvement Engine (MSIE) — Targeted Refinement Engine.

Coordinates controlled refinement with the local generator ('qwen3.5:4b' on Ollama).
Feeds actionable critique and empirical error diagnostics back to the local model,
enforcing regression protection and bounded revision loops (max 2 attempts).
"""

import json
import logging
import re
import time
from typing import Dict, Any, List, Optional, Tuple
from urllib.request import Request, urlopen

from backend.msie.config import msie_config
from backend.msie.critic_service import QualityDecision
from backend.msie.decision_engine import FinalQualityAssessment
from backend.msie.learning_memory import quality_learning_memory
from backend.msie.telemetry import quality_telemetry
from backend.msie.verification_bridge import verification_bridge

logger = logging.getLogger("MSIE.RefinementEngine")


class RefinementEngine:
    """Manages targeted feedback loops to refine Mark's candidate responses."""

    def __init__(self, config=None):
        self.config = config or msie_config

    def refine(
        self,
        prompt: str,
        current_response: str,
        assessment: FinalQualityAssessment,
        task_domain_str: str = "GENERAL_CHAT",
        stream_callback=None,
    ) -> Tuple[str, bool]:
        """
        Executes a targeted refinement cycle using local qwen3.5:4b.
        Returns: (refined_response: str, was_successful: bool)
        """
        t0 = time.time()
        logger.info(f"[MSIE] Commencing refinement cycle for domain: {task_domain_str}")

        # 1. Retrieve any prior learned lessons relevant to this prompt & domain
        learned_lessons = quality_learning_memory.retrieve_relevant_lessons(
            prompt, domain=task_domain_str, max_lessons=2
        )

        # 2. Build structured refinement instructions
        refinement_prompt = self._build_refinement_prompt(
            prompt=prompt,
            candidate=current_response,
            assessment=assessment,
            learned_lessons=learned_lessons,
        )

        # 3. Request local model refinement
        revised_text = self._call_local_generator(refinement_prompt)
        if not revised_text:
            logger.warning("[MSIE] Local generator returned empty revision; retaining candidate.")
            quality_telemetry.record_revision(success=False)
            return current_response, False

        # 4. Regression Protection & Sanity Checks
        is_valid, regression_reason = self._check_regression(current_response, revised_text)
        if not is_valid:
            logger.warning(f"[MSIE] Revision rejected due to regression: {regression_reason}")
            quality_telemetry.record_revision(success=False)
            return current_response, False

        # 5. Empirical Verification of revised code if present
        code_verifs = verification_bridge.verify_code(revised_text)
        if code_verifs:
            has_failed_code = any(not cv.get("valid", True) for cv in code_verifs)
            if has_failed_code:
                logger.warning("[MSIE] Revised code failed compiler check; trying candidate fallback.")
                quality_telemetry.record_revision(success=False)
                return current_response, False

        # 6. Record quality lessons in persistent memory for future prevention
        for issue_desc in assessment.reasons:
            fix_guidance = (
                assessment.suggested_fixes[0]
                if assessment.suggested_fixes
                else "Follow strict syntax and constraint rules."
            )
            quality_learning_memory.record_lesson(
                pattern=issue_desc,
                correction=fix_guidance,
                domain=task_domain_str,
                verified=True,
            )

        quality_telemetry.record_revision(success=True)
        logger.info(f"[MSIE] Refinement successful in {round(time.time() - t0, 2)}s.")
        return revised_text, True

    def _build_refinement_prompt(
        self,
        prompt: str,
        candidate: str,
        assessment: FinalQualityAssessment,
        learned_lessons: List[str],
    ) -> str:
        issues_formatted = "\n".join(f"- {r}" for r in assessment.reasons)
        fixes_formatted = "\n".join(f"- {f}" for f in assessment.suggested_fixes) if assessment.suggested_fixes else "- Correct all identified errors."

        lessons_block = ""
        if learned_lessons:
            lessons_formatted = "\n".join(f"- {l}" for l in learned_lessons)
            lessons_block = f"\nRelevant Quality Guidelines:\n{lessons_formatted}\n"

        return (
            "You are Mark, an expert local AI assistant. A quality audit has reviewed your draft response and "
            "flagged specific defects that must be corrected.\n\n"
            f"=== ORIGINAL USER REQUEST ===\n{prompt}\n\n"
            f"=== CURRENT DRAFT ===\n{candidate}\n\n"
            f"=== DEFECTS IDENTIFIED ===\n{issues_formatted}\n\n"
            f"=== REQUIRED CORRECTIONS ===\n{fixes_formatted}\n"
            f"{lessons_block}\n"
            "=== STRICT REFINEMENT RULES ===\n"
            "1. Fix ONLY the specific errors, factual omissions, and missing requirements flagged above.\n"
            "2. Preserve all correct sections, mathematical calculations, and working code logic completely intact.\n"
            "3. For technical explanations: provide step-by-step mechanical causality, exact definitions, and clear examples.\n"
            "4. For research and factual queries: ground claims in verified facts, cite exact chronological milestones, and avoid speculation.\n"
            "5. Do NOT add meta-commentary like 'Here is the revised version' or 'I apologize for the mistake'.\n"
            "6. Deliver the full, polished, comprehensive response directly."
        )

    def _call_local_generator(self, prompt: str) -> str:
        """Invokes local Ollama qwen3.5:4b directly with extended timeout and warm keep-alive."""
        req_data = json.dumps({
            "model": self.config.LOCAL_GENERATOR_MODEL,
            "messages": [
                {
                    "role": "system",
                    "content": "You are Mark's internal refinement engine. Deliver precise, production-grade output correcting flagged defects.",
                },
                {"role": "user", "content": prompt},
            ],
            "stream": False,
            "think": False,
            "keep_alive": "15m",
            "options": {
                "temperature": 0.2,
                "num_ctx": 16384,
                "num_predict": 2048,
            },
        }).encode("utf-8")

        req = Request(
            self.config.OLLAMA_URL,
            data=req_data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        timeout_sec = getattr(self.config, "LOCAL_GENERATOR_TIMEOUT_SECONDS", 120)
        try:
            with urlopen(req, timeout=timeout_sec) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return data.get("message", {}).get("content", "").strip()
        except Exception as e:
            logger.error(f"[MSIE] Error invoking local Ollama during refinement: {e}")
            return ""

    @staticmethod
    def _check_regression(original: str, revised: str) -> Tuple[bool, str]:
        """Ensures revised text does not regress into an empty or severely damaged state."""
        if not revised or len(revised.strip()) < 10:
            return False, "Revised text is essentially empty."

        orig_len = len(original.strip())
        rev_len = len(revised.strip())

        # If original was substantial (>250 chars) and revision lost > 50% without justification
        if orig_len > 250 and rev_len < (orig_len * 0.45):
            return False, f"Revision suffered severe truncation ({rev_len} chars vs original {orig_len} chars)."

        # Check code block preservation: cannot lose all code blocks if original had code
        orig_code_blocks = re.findall(r"```[a-zA-Z0-9_\-+]*\n[\s\S]*?```", original)
        rev_code_blocks = re.findall(r"```[a-zA-Z0-9_\-+]*\n[\s\S]*?```", revised)
        if len(orig_code_blocks) > 0 and len(rev_code_blocks) == 0:
            return False, "Revision stripped out all code blocks."

        return True, "OK"


# Singleton instance
refinement_engine = RefinementEngine()
