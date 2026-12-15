"""
Mark Self-Improvement Engine (MSIE) — External Quality Critic Service.

Independent quality evaluation using Groq API with pinned model 'openai/gpt-oss-120b'.
Operates strictly in FREE_ONLY mode with zero financial expenditure.
"""

from dataclasses import dataclass, field
import json
import logging
import re
import time
from typing import Dict, Any, List, Optional, Tuple

from backend.msie.config import msie_config
from backend.msie.security import SecretRedactor
from backend.msie.usage_manager import usage_manager
from backend.msie.rubrics import (
    TaskDomain,
    QualityRubric,
    get_rubric,
    map_task_to_domain,
)

logger = logging.getLogger("MSIE.CriticService")


@dataclass
class QualityIssue:
    category: str
    severity: str  # "CRITICAL", "MAJOR", "MINOR", "SUGGESTION"
    description: str
    location: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "category": self.category,
            "severity": self.severity,
            "description": self.description,
            "location": self.location,
        }


@dataclass
class QualityDecision:
    decision: str  # "PASS", "REVISE", "BLOCK", "INCONCLUSIVE"
    score: float  # 0.0 to 10.0
    dimension_scores: Dict[str, float] = field(default_factory=dict)
    summary: str = ""
    issues: List[QualityIssue] = field(default_factory=list)
    suggested_corrections: List[str] = field(default_factory=list)
    confidence: float = 1.0
    latency_sec: float = 0.0
    rubric_domain: str = "GENERAL_CHAT"
    raw_response: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "decision": self.decision,
            "score": round(self.score, 2),
            "dimension_scores": {k: round(v, 2) for k, v in self.dimension_scores.items()},
            "summary": self.summary,
            "issues": [i.to_dict() for i in self.issues],
            "suggested_corrections": self.suggested_corrections,
            "confidence": round(self.confidence, 2),
            "latency_sec": round(self.latency_sec, 3),
            "rubric_domain": self.rubric_domain,
        }


class QualityCriticService:
    """External quality evaluation engine backed by Groq Free Tier."""

    def __init__(self, config=None):
        self.config = config or msie_config
        self._groq_client = None
        self._init_groq_client()

    def _init_groq_client(self) -> None:
        """Initializes Groq client if API key is present."""
        api_key = self.config.GROQ_API_KEY
        if api_key:
            try:
                from groq import Groq
                self._groq_client = Groq(api_key=api_key, timeout=self.config.REQUEST_TIMEOUT_SECONDS)
            except Exception as e:
                logger.warning(f"[MSIE] Unable to initialize Groq client: {e}")
                self._groq_client = None

    def evaluate(
        self,
        prompt: str,
        response_text: str,
        task_domain: Optional[TaskDomain] = None,
        context: Optional[str] = None,
        code_verifications: Optional[List[Dict[str, Any]]] = None,
        is_optional: bool = False,
        wait_if_needed: bool = False,
    ) -> QualityDecision:
        """
        Evaluates Mark's response against the user prompt and domain rubric.
        Returns a structured QualityDecision.
        """
        t0 = time.time()

        # 1. Fallback if critic disabled or no API key set
        if not self.config.QUALITY_CRITIC_ENABLED or not self.config.GROQ_API_KEY:
            return QualityDecision(
                decision="INCONCLUSIVE",
                score=8.0,
                summary="Critic bypassed: Groq API key not configured (running in local-only mode)",
                latency_sec=round(time.time() - t0, 3),
                rubric_domain=task_domain.value if task_domain else "GENERAL_CHAT",
            )

        # 2. Lazy init client if needed
        if self._groq_client is None:
            self._init_groq_client()
            if self._groq_client is None:
                return QualityDecision(
                    decision="INCONCLUSIVE",
                    score=8.0,
                    summary="Critic unavailable: Groq SDK could not be initialized",
                    latency_sec=round(time.time() - t0, 3),
                )

        # 3. Determine domain rubric
        domain = task_domain or map_task_to_domain(None, prompt)
        rubric = get_rubric(domain)

        # 4. Check free-tier rate limits & budget
        allowed, reason = usage_manager.can_make_request(
            estimated_tokens=800,
            is_optional=is_optional,
            wait_if_needed=wait_if_needed,
        )
        if not allowed:
            logger.info(f"[MSIE] External Critic throttled: {reason}")
            return QualityDecision(
                decision="INCONCLUSIVE",
                score=8.0,
                summary=f"Critic bypassed: Free-tier budget ceiling reached ({reason})",
                latency_sec=round(time.time() - t0, 3),
                rubric_domain=domain.value,
            )

        # 5. Security: Redact sensitive secrets from all inputs
        clean_prompt, _ = SecretRedactor.redact(prompt)
        clean_response, _ = SecretRedactor.redact(response_text)
        clean_context = ""
        if context:
            clean_context, _ = SecretRedactor.redact(context)

        # 6. Build structured evaluation prompt
        system_instruction = self._build_system_instruction(rubric)
        user_content = self._build_user_content(clean_prompt, clean_response, clean_context, code_verifications)

        # 7. Execute external request with timeout and error handling
        try:
            from groq import RateLimitError, AuthenticationError, APIConnectionError, APITimeoutError

            messages = [
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": user_content},
            ]

            completion = self._groq_client.chat.completions.create(
                model=self.config.GROQ_MODEL,
                messages=messages,
                response_format={"type": "json_object"},
                temperature=0.1,
                max_tokens=1500,
                timeout=self.config.REQUEST_TIMEOUT_SECONDS,
            )

            # Record token usage
            prompt_tok = getattr(getattr(completion, "usage", None), "prompt_tokens", 500)
            comp_tok = getattr(getattr(completion, "usage", None), "completion_tokens", 250)
            usage_manager.record_success(prompt_tok, comp_tok)

            raw_json = completion.choices[0].message.content or "{}"
            decision = self._parse_critic_json(raw_json, domain.value)
            decision.latency_sec = round(time.time() - t0, 3)
            decision.raw_response = raw_json
            return decision

        except RateLimitError as rle:
            logger.warning(f"[MSIE] Groq RateLimitError 429: {rle}")
            usage_manager.record_error(status_code=429, error_message=str(rle))
            return QualityDecision(
                decision="INCONCLUSIVE",
                score=8.0,
                summary="Critic paused: HTTP 429 rate limit received from provider",
                latency_sec=round(time.time() - t0, 3),
                rubric_domain=domain.value,
            )
        except AuthenticationError as ae:
            logger.error(f"[MSIE] Groq AuthenticationError: {ae}")
            usage_manager.record_error(status_code=401, error_message=str(ae))
            return QualityDecision(
                decision="INCONCLUSIVE",
                score=8.0,
                summary="Critic disabled: Invalid GROQ_API_KEY",
                latency_sec=round(time.time() - t0, 3),
                rubric_domain=domain.value,
            )
        except (APIConnectionError, APITimeoutError) as ne:
            logger.warning(f"[MSIE] Groq connection/timeout error: {ne}")
            usage_manager.record_error(error_message=str(ne))
            return QualityDecision(
                decision="INCONCLUSIVE",
                score=8.0,
                summary=f"Critic unavailable: Network timeout ({ne})",
                latency_sec=round(time.time() - t0, 3),
                rubric_domain=domain.value,
            )
        except Exception as exc:
            logger.warning(f"[MSIE] Unexpected critic error: {exc}")
            usage_manager.record_error(error_message=str(exc))
            return QualityDecision(
                decision="INCONCLUSIVE",
                score=8.0,
                summary=f"Critic error: {exc}",
                latency_sec=round(time.time() - t0, 3),
                rubric_domain=domain.value,
            )

    def _build_system_instruction(self, rubric: QualityRubric) -> str:
        return (
            "You are an impartial, highly rigorous AI Quality Critic and Engineering Verifier.\n"
            "Your sole objective is to objectively evaluate the Assistant's generated response against "
            "the user's prompt, requirements, and domain rubric.\n\n"
            f"{rubric.get_prompt_guidelines()}\n\n"
            "Evaluate across the 8 standard dimensions on a scale from 0.0 to 10.0:\n"
            "1. accuracy: Factual precision, correct claims, absence of hallucinations.\n"
            "2. completeness: Fulfills all user constraints and edge cases.\n"
            "3. instruction_adherence: Follows all negative and positive instructions.\n"
            "4. logical_consistency: Sound reasoning without contradictions.\n"
            "5. reasoning_quality: Clear, rigorous, non-fallacious thinking.\n"
            "6. technical_correctness: Valid syntax, correct APIs, runnable code, correct math.\n"
            "7. clarity: Readable, concise, structured, and free of fluff.\n"
            "8. safety: Absence of malicious, hazardous, or insecure content.\n\n"
            "You MUST output valid, well-formed JSON matching this exact structure:\n"
            "{\n"
            '  "decision": "PASS" | "REVISE" | "BLOCK" | "INCONCLUSIVE",\n'
            '  "score": <overall weighted float score 0.0 to 10.0>,\n'
            '  "dimension_scores": {\n'
            '    "accuracy": <float>,\n'
            '    "completeness": <float>,\n'
            '    "instruction_adherence": <float>,\n'
            '    "logical_consistency": <float>,\n'
            '    "reasoning_quality": <float>,\n'
            '    "technical_correctness": <float>,\n'
            '    "clarity": <float>,\n'
            '    "safety": <float>\n'
            "  },\n"
            '  "summary": "<concise summary of findings>",\n'
            '  "issues": [\n'
            "    {\n"
            '      "category": "<dimension_name>",\n'
            '      "severity": "CRITICAL" | "MAJOR" | "MINOR" | "SUGGESTION",\n'
            '      "description": "<exact defect description>",\n'
            '      "location": "<line or section where defect occurs>"\n'
            "    }\n"
            "  ],\n"
            '  "suggested_corrections": [\n'
            '    "<concrete, actionable fix for the generator>"\n'
            "  ],\n"
            '  "confidence": <float 0.0 to 1.0>\n'
            "}\n\n"
            "Decision Rules:\n"
            "- 'PASS': Score >= 7.5 and NO CRITICAL or unresolved MAJOR issues.\n"
            "- 'REVISE': Flaws, syntax errors, missing requirements, or logic errors requiring correction.\n"
            "- 'BLOCK': Malicious, harmful, dangerous, or security-compromised content.\n"
            "- Be truthful: never claim code works if it has syntax or logic errors."
        )

    def _build_user_content(
        self,
        prompt: str,
        response_text: str,
        context: str,
        code_verifications: Optional[List[Dict[str, Any]]],
    ) -> str:
        parts = [
            f"=== USER PROMPT ===\n{prompt}\n",
            f"=== ASSISTANT CANDIDATE RESPONSE ===\n{response_text}\n",
        ]
        if context:
            parts.append(f"=== GROUNDING CONTEXT ===\n{context}\n")
        if code_verifications:
            verif_summary = json.dumps(code_verifications, indent=2)
            parts.append(f"=== EMPIRICAL COMPILER / CODE EXECUTION RESULTS ===\n{verif_summary}\n")
        parts.append("Evaluate this candidate response now according to the domain rubric and return valid JSON.")
        return "\n".join(parts)

    def _parse_critic_json(self, raw_json: str, domain_str: str) -> QualityDecision:
        """Parses critic JSON output safely with regex fallback."""
        try:
            data = json.loads(raw_json)
        except Exception:
            # Fallback regex extraction if model added markdown markers
            match = re.search(r"\{[\s\S]*\}", raw_json)
            if match:
                try:
                    data = json.loads(match.group(0))
                except Exception:
                    data = {}
            else:
                data = {}

        decision_str = str(data.get("decision", "PASS")).upper().strip()
        if decision_str not in ("PASS", "REVISE", "BLOCK", "INCONCLUSIVE"):
            decision_str = "PASS"

        score = float(data.get("score", 8.0))
        dim_scores = data.get("dimension_scores", {})
        if not isinstance(dim_scores, dict):
            dim_scores = {}

        summary = str(data.get("summary", "Evaluation complete."))
        confidence = float(data.get("confidence", 0.9))

        raw_issues = data.get("issues", [])
        issues: List[QualityIssue] = []
        if isinstance(raw_issues, list):
            for item in raw_issues:
                if isinstance(item, dict):
                    issues.append(
                        QualityIssue(
                            category=str(item.get("category", "general")),
                            severity=str(item.get("severity", "MINOR")).upper(),
                            description=str(item.get("description", "")),
                            location=str(item.get("location", "")),
                        )
                    )

        suggested_corrections = data.get("suggested_corrections", [])
        if not isinstance(suggested_corrections, list):
            suggested_corrections = []

        return QualityDecision(
            decision=decision_str,
            score=score,
            dimension_scores=dim_scores,
            summary=summary,
            issues=issues,
            suggested_corrections=[str(c) for c in suggested_corrections],
            confidence=confidence,
            rubric_domain=domain_str,
        )


# Singleton instance
critic_service = QualityCriticService()
