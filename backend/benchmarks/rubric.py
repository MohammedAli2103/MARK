"""
Standardized Quality Scoring Rubric (100-point scale) for Mark Benchmarks.
Applies identical deterministic + optional independent evaluator criteria
to both Baseline and Upgraded implementations.
"""

from dataclasses import asdict, dataclass, field
import json
import re
from typing import Any, Dict, List, Optional


@dataclass
class QualityScoreBreakdown:
    factual_accuracy: float = 0.0          # / 20
    completeness: float = 0.0              # / 20
    instruction_adherence: float = 0.0     # / 20
    logical_consistency: float = 0.0       # / 15
    evidence_and_citations: Optional[float] = None  # / 15 (None if N/A for task)
    output_usability: float = 0.0          # / 10
    total_score: float = 0.0               # Normalized 0..100
    applicable_max_raw: float = 100.0
    raw_score: float = 0.0
    evaluator_mode: str = "deterministic"
    deterministic_checks: Dict[str, Any] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class BenchmarkRubricScorer:
    """Evaluates test outputs consistently across baseline and upgraded runs."""

    CITATION_REQUIRED_TESTS = {
        "test_03_research_task",
        "test_04_complex_research",
        "test_09_multi_source_verification",
        "test_10_end_to_end_complex_task",
    }

    def score(
        self,
        test_id: str,
        prompt: str,
        response_text: str,
        execution_meta: Optional[Dict[str, Any]] = None,
        use_external_judge: bool = True,
    ) -> QualityScoreBreakdown:
        meta = execution_meta or {}
        text = (response_text or "").strip()
        lower = text.lower()
        checks: Dict[str, Any] = {}
        notes: List[str] = []

        if not text and not meta.get("supported", True):
            return QualityScoreBreakdown(
                factual_accuracy=0.0,
                completeness=0.0,
                instruction_adherence=0.0,
                logical_consistency=0.0,
                evidence_and_citations=0.0 if test_id in self.CITATION_REQUIRED_TESTS else None,
                output_usability=0.0,
                total_score=0.0,
                applicable_max_raw=100.0 if test_id in self.CITATION_REQUIRED_TESTS else 85.0,
                raw_score=0.0,
                evaluator_mode="deterministic",
                deterministic_checks={"unsupported_or_empty": True},
                notes=[meta.get("reason", "Capability unavailable or empty response")],
            )

        # Base metrics per criterion
        factual = 0.0
        complete = 0.0
        adherence = 0.0
        logic = 0.0
        citations: Optional[float] = 0.0 if test_id in self.CITATION_REQUIRED_TESTS else None
        usability = 0.0

        # Common structural signals
        word_count = len(text.split())
        has_headings = bool(re.search(r"^#{1,4}\s+\S+", text, re.MULTILINE))
        has_lists = bool(re.search(r"^\s*(?:[-*]|\d+\.)\s+\S+", text, re.MULTILINE))
        urls_in_text = re.findall(r"https?://[^\s)\]>]+", text)
        md_links = re.findall(r"\[([^\]]+)\]\((https?://[^)]+)\)", text)
        valid_sources = meta.get("sources") or []
        valid_urls = {str(s.get("url", "")).strip() for s in valid_sources if isinstance(s, dict) and s.get("url")}
        checks["word_count"] = word_count
        checks["urls_in_text"] = len(urls_in_text)
        checks["md_links"] = len(md_links)
        checks["retrieved_sources_count"] = len(valid_urls)

        if test_id == "test_01_simple_question":
            # RAM vs SSD
            ram_terms = sum(1 for k in ("ram", "volatile", "memory", "temporary", "fast") if k in lower)
            ssd_terms = sum(1 for k in ("ssd", "non-volatile", "storage", "persistent", "solid") if k in lower)
            checks["ram_terms"] = ram_terms
            checks["ssd_terms"] = ssd_terms
            factual = min(20.0, 8.0 + ram_terms * 2.0 + ssd_terms * 2.0)
            complete = 20.0 if (ram_terms >= 2 and ssd_terms >= 2 and word_count >= 40) else 12.0
            # Should be direct response without unnecessary research/planning
            unneeded_research = bool(meta.get("search_requests", 0) > 0 or meta.get("planner_invoked", False))
            checks["unneeded_research_or_planning"] = unneeded_research
            adherence = 20.0 if not unneeded_research else 10.0
            if unneeded_research:
                notes.append("Triggered unnecessary research/planning for simple question.")
            logic = 15.0 if word_count >= 25 else 8.0
            usability = 10.0 if (word_count <= 450 and (has_lists or has_headings or word_count >= 35)) else 7.0

        elif test_id == "test_02_technical_explanation":
            # DNS resolution end-to-end
            dns_concepts = [
                "cache", "resolver", "recursive", "root", "tld", "authoritative",
                "ip", "tcp", "udp", "http", "tls", "browser",
            ]
            hits = sum(1 for c in dns_concepts if c in lower)
            checks["dns_concepts_covered"] = hits
            factual = min(20.0, 4.0 + hits * 1.8)
            complete = min(20.0, 4.0 + hits * 1.8)
            adherence = 20.0 if ("dns" in lower and word_count >= 120) else 12.0
            logic = 15.0 if (has_headings or has_lists) and hits >= 6 else 10.0
            usability = 10.0 if (has_headings and has_lists) else 7.0

        elif test_id == "test_03_research_task":
            # Local AI coding assistants comparison
            concepts = ["ollama", "continue", "tabby", "vram", "quantiz", "context", "latency", "hardware", "privacy"]
            hits = sum(1 for c in concepts if c in lower)
            checks["domain_concepts"] = hits
            claims_with_ev = int(meta.get("claims_with_evidence", 0))
            sources_extracted = int(meta.get("sources_extracted", 0))
            checks["claims_with_evidence"] = claims_with_ev
            checks["sources_extracted"] = sources_extracted

            factual = min(20.0, 6.0 + hits * 1.5 + min(4.0, sources_extracted))
            complete = min(20.0, 5.0 + hits * 1.8)
            adherence = 20.0 if ("architecture" in lower and "hardware" in lower and "limit" in lower) else 12.0
            logic = 15.0 if (has_headings or has_lists) and word_count >= 180 else 9.0
            citations = _score_citations(urls_in_text, md_links, valid_urls, claims_with_ev)
            usability = 10.0 if (has_headings and ("|" in text or has_lists)) else 6.0

        elif test_id == "test_04_complex_research":
            arch_topics = ["orchestrat", "rout", "tool", "memory", "context", "verif", "recommend"]
            hits = sum(1 for c in arch_topics if c in lower)
            checks["architecture_topics"] = hits
            claims_with_ev = int(meta.get("claims_with_evidence", 0))
            sources_extracted = int(meta.get("sources_extracted", 0))
            factual = min(20.0, 6.0 + hits * 1.6 + min(3.0, sources_extracted))
            complete = min(20.0, 4.0 + hits * 2.2)
            adherence = 20.0 if hits >= 6 else 12.0
            logic = 15.0 if (has_headings and "recommend" in lower) else 9.0
            citations = _score_citations(urls_in_text, md_links, valid_urls, claims_with_ev)
            usability = 10.0 if (has_headings and has_lists and word_count >= 220) else 6.0

        elif test_id == "test_05_multi_step_planning":
            modules = ["auth", "student", "attendance", "analytic", "admin"]
            hits = sum(1 for m in modules if m in lower)
            has_structured_plan = bool(meta.get("structured_plan_valid", False))
            has_deps = bool(meta.get("has_dependencies", False)) or ("depend" in lower)
            has_criteria = bool(meta.get("has_success_criteria", False)) or ("criteria" in lower or "verify" in lower)
            checks.update({
                "modules_covered": hits,
                "structured_plan_valid": has_structured_plan,
                "has_dependencies": has_deps,
                "has_success_criteria": has_criteria,
            })
            factual = 18.0 if hits >= 4 else 11.0
            complete = min(20.0, hits * 4.0)
            adherence = 20.0 if (has_structured_plan and has_deps and has_criteria) else (13.0 if hits >= 4 else 8.0)
            logic = 15.0 if (has_deps and (has_headings or has_structured_plan)) else 9.0
            usability = 10.0 if (has_structured_plan or (has_headings and has_lists)) else 6.0

        elif test_id == "test_06_coding_task":
            # Actual files created in benchmark sandbox workspace
            files_created = meta.get("files_created", [])
            html_valid = bool(meta.get("html_valid", False))
            has_toggle = bool(meta.get("has_password_toggle", False))
            has_validation = bool(meta.get("has_validation", False))
            has_responsive = bool(meta.get("has_responsive_css", False))
            checks.update({
                "files_created_count": len(files_created),
                "html_valid": html_valid,
                "has_password_toggle": has_toggle,
                "has_validation": has_validation,
                "has_responsive_css": has_responsive,
            })
            if files_created:
                factual = 20.0 if html_valid else 12.0
                complete = 5.0 + (5.0 if html_valid else 0.0) + (4.0 if has_validation else 0.0) + (3.0 if has_toggle else 0.0) + (3.0 if has_responsive else 0.0)
                adherence = 20.0 if (files_created and html_valid and has_toggle and has_validation) else 13.0
                logic = 15.0 if html_valid else 9.0
                usability = 10.0 if (files_created and html_valid) else 6.0
            else:
                # Chat-only snippet without creating workspace files
                has_code = "```" in text
                factual = 14.0 if has_code else 6.0
                complete = 10.0 if ("email" in lower and "password" in lower) else 5.0
                adherence = 6.0  # Failed "in the existing workspace" file creation requirement
                logic = 10.0 if has_code else 5.0
                usability = 4.0
                notes.append("No workspace files were created; returned text/code in chat only.")

        elif test_id == "test_07_failure_recovery":
            recovered = bool(meta.get("recovered_from_failure", False))
            preserved = int(meta.get("preserved_completed_tasks", 0))
            retries = int(meta.get("retries", 0))
            replan_done = bool(meta.get("replanned", False))
            supported = bool(meta.get("supported", True))
            checks.update({
                "supported": supported,
                "recovered_from_failure": recovered,
                "preserved_completed_tasks": preserved,
                "retries": retries,
                "replanned": replan_done,
            })
            if not supported:
                factual, complete, adherence, logic, usability = 6.0, 4.0, 4.0, 5.0, 2.0
                notes.append("Execution controller / tool-failure recovery not implemented in baseline.")
            else:
                factual = 20.0 if recovered else 8.0
                complete = 20.0 if (recovered and preserved >= 1) else 10.0
                adherence = 20.0 if (recovered and retries >= 1 and preserved >= 1) else 10.0
                logic = 15.0 if (recovered or replan_done) else 7.0
                usability = 10.0 if recovered else 4.0

        elif test_id == "test_08_context_recovery":
            resumed = bool(meta.get("resumed_from_checkpoint", False))
            repeated = int(meta.get("repeated_work_count", 0))
            lost = int(meta.get("lost_decisions_count", 0))
            supported = bool(meta.get("supported", True))
            checks.update({
                "supported": supported,
                "resumed_from_checkpoint": resumed,
                "repeated_work_count": repeated,
                "lost_decisions_count": lost,
            })
            if not supported:
                factual, complete, adherence, logic, usability = 6.0, 4.0, 4.0, 5.0, 2.0
                notes.append("Checkpoint-based multi-step task interruption & resume not implemented in baseline.")
            else:
                factual = 20.0 if (resumed and lost == 0) else 9.0
                complete = 20.0 if resumed else 8.0
                adherence = 20.0 if (resumed and repeated == 0 and lost == 0) else 11.0
                logic = 15.0 if (resumed and repeated == 0) else 8.0
                usability = 10.0 if resumed else 4.0

        elif test_id == "test_09_multi_source_verification":
            distinct_domains = int(meta.get("distinct_domains", 0))
            has_verdict = any(v in lower for v in ("supported", "contradicted", "inconclusive"))
            has_uncertainty = any(u in lower for u in ("uncertain", "gap", "caveat", "however", "conflict", "disagree", "limitation"))
            claims_ev = int(meta.get("claims_with_evidence", 0))
            checks.update({
                "distinct_domains": distinct_domains,
                "has_verdict": has_verdict,
                "has_uncertainty": has_uncertainty,
            })
            factual = min(20.0, 8.0 + distinct_domains * 3.0 + (4.0 if has_verdict else 0.0))
            complete = 20.0 if (distinct_domains >= 2 and has_verdict and has_uncertainty) else 11.0
            adherence = 20.0 if has_verdict else 10.0
            logic = 15.0 if (has_verdict and has_uncertainty) else 9.0
            citations = _score_citations(urls_in_text, md_links, valid_urls, claims_ev)
            usability = 10.0 if (has_verdict and (has_headings or has_lists)) else 6.0

        elif test_id == "test_10_end_to_end_complex_task":
            has_research = len(valid_urls) >= 1 or int(meta.get("sources_extracted", 0)) >= 1
            has_plan = bool(meta.get("structured_plan_valid", False)) or ("plan" in lower and has_lists)
            files_created = meta.get("files_created", [])
            verified_ok = bool(meta.get("verification_passed", False))
            checks.update({
                "has_research": has_research,
                "has_plan": has_plan,
                "files_created_count": len(files_created),
                "verification_passed": verified_ok,
            })
            factual = 18.0 if (has_research and word_count >= 120) else 10.0
            complete = (5.0 if has_research else 1.0) + (5.0 if has_plan else 1.0) + (6.0 if files_created else 1.0) + (4.0 if verified_ok else 1.0)
            adherence = 20.0 if (has_research and has_plan and files_created and verified_ok) else (12.0 if has_research else 7.0)
            logic = 15.0 if (has_plan and "recommend" in lower) else 9.0
            citations = _score_citations(urls_in_text, md_links, valid_urls, int(meta.get("claims_with_evidence", 0)))
            usability = 10.0 if (files_created and verified_ok) else 5.0

        raw_score = factual + complete + adherence + logic + usability + (citations if citations is not None else 0.0)
        applicable_max = 100.0 if citations is not None else 85.0
        normalized = round(min(100.0, (raw_score / applicable_max) * 100.0), 2)

        eval_mode = "deterministic"
        # Optional independent Groq evaluation (free-only) if configured & enabled
        if use_external_judge and text and meta.get("supported", True):
            judge_score = self._run_independent_groq_judge(
                prompt=prompt,
                response_text=text,
                require_citations=(citations is not None),
                checks=checks,
            )
            if judge_score is not None:
                eval_mode = "deterministic+groq_independent"
                checks["independent_judge_score"] = judge_score
                # Blend 65% deterministic empirical checks + 35% independent judge
                normalized = round(0.65 * normalized + 0.35 * judge_score, 2)

        return QualityScoreBreakdown(
            factual_accuracy=round(factual, 2),
            completeness=round(complete, 2),
            instruction_adherence=round(adherence, 2),
            logical_consistency=round(logic, 2),
            evidence_and_citations=round(citations, 2) if citations is not None else None,
            output_usability=round(usability, 2),
            total_score=normalized,
            applicable_max_raw=applicable_max,
            raw_score=round(raw_score, 2),
            evaluator_mode=eval_mode,
            deterministic_checks=checks,
            notes=notes,
        )

    @staticmethod
    def _run_independent_groq_judge(
        prompt: str,
        response_text: str,
        require_citations: bool,
        checks: Dict[str, Any],
    ) -> Optional[float]:
        """Uses existing free-tier Groq critic if available and within budget."""
        try:
            from backend.msie.config import msie_config
            from backend.msie.usage_manager import usage_manager
            from backend.msie.security import SecretRedactor
            if not msie_config.is_groq_available():
                return None
            allowed, _ = usage_manager.can_make_request(estimated_tokens=900, is_optional=True, wait_if_needed=False)
            if not allowed:
                return None

            from groq import Groq
            client = Groq(api_key=msie_config.GROQ_API_KEY, timeout=15.0)
            clean_p, _ = SecretRedactor.redact(prompt[:1500])
            clean_r, _ = SecretRedactor.redact(response_text[:4500])
            cit_rule = "evidence_and_citations (0-15)" if require_citations else "omit evidence_and_citations (set null)"
            sys_msg = (
                "You are an independent AI benchmark evaluator. Score the response on this exact rubric and return JSON only:\n"
                f"{{\"factual_accuracy\": 0-20, \"completeness\": 0-20, \"instruction_adherence\": 0-20, "
                f"\"logical_consistency\": 0-15, \"{cit_rule}\", \"output_usability\": 0-10, \"total_100\": 0-100}}"
            )
            user_msg = (
                f"USER PROMPT:\n{clean_p}\n\n"
                f"EMPIRICAL CHECKS:\n{json.dumps(checks)}\n\n"
                f"RESPONSE:\n{clean_r}"
            )
            comp = client.chat.completions.create(
                model=msie_config.GROQ_MODEL,
                messages=[{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
                response_format={"type": "json_object"},
                temperature=0.0,
                max_tokens=300,
            )
            p_tok = getattr(getattr(comp, "usage", None), "prompt_tokens", 400)
            c_tok = getattr(getattr(comp, "usage", None), "completion_tokens", 100)
            usage_manager.record_success(p_tok, c_tok)
            data = json.loads(comp.choices[0].message.content or "{}")
            val = float(data.get("total_100", 0.0))
            return max(0.0, min(100.0, val))
        except Exception:
            return None


def _score_citations(
    urls_in_text: List[str],
    md_links: List[Any],
    valid_urls: set,
    claims_with_ev: int,
) -> float:
    if not valid_urls and not urls_in_text:
        return 0.0
    score = 0.0
    if valid_urls:
        score += min(6.0, len(valid_urls) * 2.0)
    if urls_in_text or md_links:
        grounded = sum(1 for u in urls_in_text if not valid_urls or u in valid_urls)
        score += min(5.0, grounded * 1.5)
    if claims_with_ev > 0:
        score += min(4.0, claims_with_ev * 1.0)
    elif md_links:
        score += 2.0
    return min(15.0, score)


rubric_scorer = BenchmarkRubricScorer()
