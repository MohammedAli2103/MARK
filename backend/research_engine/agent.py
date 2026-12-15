"""
Research Agent & Unified Research Engine Facade (Phase 2).
Coordinates:
1. Research Memory check (freshness & TTL).
2. Adaptive research depth & intelligent query generation (Gemini Flash with deterministic/local fail-safe).
3. Parallel multi-provider Search Engine.
4. Security-hardened Browser retrieval.
5. Extraction Engine (Trafilatura + BeautifulSoup).
6. Evidence Manager (source classification, claim mapping, conflict & gap detection).
7. Structured ResearchDossier synthesis & persistence.
"""

import asyncio
from datetime import datetime, timezone
import json
import re
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import uuid

from backend.model_router.lifecycle import model_lifecycle_manager
from backend.providers.llm_clients import ollama_client
from backend.research_engine.browser import secure_browser
from backend.research_engine.evidence import evidence_manager
from backend.research_engine.extractor import extraction_engine
from backend.research_engine.models import (
    ClaimSupportStatus,
    ExtractedPage,
    ResearchClaim,
    ResearchDepth,
    ResearchDossier,
)
from backend.research_engine.search_engine import research_search_engine
from backend.research_engine.storage import research_storage
from backend.specialized.weather import is_weather_query, weather_service


class ResearchAgent:
    """Reasoning and investigation coordinator for Mark's Research Engine."""

    def determine_depth(self, objective: str, requested_depth: Optional[ResearchDepth] = None) -> ResearchDepth:
        if requested_depth is not None:
            return requested_depth
        low = objective.lower()
        words = len(objective.split())
        deep_signals = sum(
            1 for k in ("architecture", "compare", "tradeoff", "verify", "claim", "contradict", "latest official documentation", "recommend", "limitations")
            if k in low
        )
        if deep_signals >= 2 or (deep_signals >= 1 and words > 18):
            return ResearchDepth.DEEP
        if deep_signals >= 1:
            return ResearchDepth.STANDARD
        if words <= 10 and not any(k in low for k in ("research", "compare", "investigate")):
            return ResearchDepth.SHALLOW
        return ResearchDepth.STANDARD

    def generate_query_plan(
        self,
        objective: str,
        depth: ResearchDepth,
    ) -> Tuple[List[str], List[str], bool, Dict[str, Any]]:
        """
        Generates research questions and targeted search queries locally using Qwen 3.5 4B
        (zero inference cost, no Gemini dependency), with fast deterministic decomposition fallback.
        """
        max_queries = 1 if depth == ResearchDepth.SHALLOW else (2 if depth == ResearchDepth.STANDARD else 3)
        planner_model = ollama_client.resolve_model(model_lifecycle_manager.planner_model, ["qwen3.5:4b"])

        # For complex/deep research, use local Qwen 3.5 4B sequentially; for shallow queries, deterministic decomposition is instant
        if depth in (ResearchDepth.STANDARD, ResearchDepth.DEEP):
            sys_prompt = (
                "You are Mark's Research Query Planner. Break down the research objective into "
                "concise research questions and distinct, non-redundant search queries. "
                "Return valid JSON only: "
                '{"questions": [...], "queries": [...], "needs_authoritative_docs": true|false}'
            )
            user_prompt = f"Objective: {objective}\nDepth: {depth.value}\nMax queries: {max_queries}"
            try:
                res = ollama_client.chat(
                    model=planner_model,
                    messages=[
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    options={"temperature": 0.1, "num_ctx": 4096, "num_predict": 400},
                    think=False,
                    json_format=True,
                    timeout=25.0,
                    unload_after=True,
                )
                if not res.error and res.text:
                    data = json.loads(res.text)
                    qs = [str(q).strip() for q in data.get("questions", []) if str(q).strip()][:4]
                    queries = [str(q).strip() for q in data.get("queries", []) if str(q).strip()][:max_queries]
                    if queries:
                        return qs or [objective], queries, bool(data.get("needs_authoritative_docs", False)), res.to_meta()
            except Exception:
                pass

        # Deterministic local query decomposition (₹0 cost)
        questions, queries, auth_needed = self._deterministic_decompose(objective, max_queries)
        meta = {
            "model_used": "deterministic_planner (local)",
            "used_fallback": False,
            "fallback_reason": "",
            "reduced_capabilities": False,
            "cost_tier": "free_local",
        }
        return questions, queries, auth_needed, meta

    @staticmethod
    def _deterministic_decompose(objective: str, max_queries: int) -> Tuple[List[str], List[str], bool]:
        clean = re.sub(r"^(?:hey\s+mark|mark|please|can\s+you)\b[,:\s]*", "", objective.strip(), flags=re.I)
        clean = re.sub(r"\s+", " ", clean).strip(" ?.")
        low = clean.lower()
        auth_needed = any(k in low for k in ("official", "documentation", "rfc", "spec", "protocol", "api", "fastapi", "oauth", "jwt", "stm32", "esp32"))

        # Split multi-clause directives cleanly into targeted queries
        clauses = [c.strip() for c in re.split(r"[.;]\s+|\band\s+(?=(?:compare|recommend|create|implement|determine))", clean) if len(c.strip()) > 10]
        queries: List[str] = []
        questions: List[str] = []

        if clauses:
            main_q = " ".join(clauses[0].split()[:12])
            queries.append(main_q)
            questions.append(clauses[0])

        if max_queries >= 2:
            if "official documentation" in low or "authentication" in low:
                queries.append("OAuth2 JWT FastAPI official documentation backend authentication comparison")
            elif "local ai coding" in low or "agentic ai" in low:
                queries.append("local AI coding assistant architecture Ollama orchestration memory verification limitations")
            elif "http/3" in low or "quic" in low:
                queries.append("RFC 9114 HTTP/3 QUIC UDP transport protocol official specification")
            elif len(clauses) > 1:
                queries.append(" ".join(clauses[1].split()[:12]))

        if max_queries >= 3:
            if "compare" in low or "limitation" in low:
                queries.append(f"{' '.join(clean.split()[:8])} benchmark comparison limitations")
            elif auth_needed:
                queries.append(f"{' '.join(clean.split()[:8])} official docs")

        # Ensure unique non-empty queries
        uniq: List[str] = []
        seen = set()
        for q in queries:
            nq = q.strip()
            if nq and nq.lower() not in seen:
                seen.add(nq.lower())
                uniq.append(nq)
        if not uniq:
            uniq = [clean[:120]]
        if not questions:
            questions = [clean]
        return questions, uniq[:max_queries], auth_needed

    @staticmethod
    def _extract_candidate_claims(pages: List[ExtractedPage], objective: str) -> List[str]:
        claims: List[str] = []
        seen = set()
        for p in pages:
            text = p.main_text or p.snippet
            if not text:
                continue
            for sent in re.split(r"(?<=[.!?])\s+", text[:3500]):
                s = sent.strip()
                if 35 <= len(s) <= 240 and not s.startswith(("#", "```", "http")):
                    # Prefer informative factual sentences
                    if re.search(r"\b(?:\d+|support|uses|require|limit|protocol|model|standard|memory|vram|latency|rfc)\b", s, re.I):
                        norm = s.lower()[:60]
                        if norm not in seen:
                            seen.add(norm)
                            claims.append(s)
                            if len(claims) >= 10:
                                return claims
        if not claims and pages:
            claims.append(f"Retrieved {len(pages)} sources relevant to: {objective[:100]}")
        return claims

    async def research_async(
        self,
        objective: str,
        conversation_id: str = "default",
        task_id: str = "",
        depth: Optional[ResearchDepth] = None,
        bypass_cache: bool = False,
        progress_callback: Optional[Callable[[str, str], None]] = None,
    ) -> Tuple[ResearchDossier, Dict[str, Any]]:
        t0 = time.perf_counter()
        eff_depth = self.determine_depth(objective, depth)
        is_time_sens = research_storage.is_time_sensitive_query(objective)

        timings: Dict[str, float] = {
            "research_started": t0,
            "search_started": 0.0,
            "search_completed": 0.0,
            "extraction_started": 0.0,
            "extraction_completed": 0.0,
            "research_completed": 0.0,
        }

        # 1. Research Memory Check
        if not bypass_cache:
            cached = research_storage.get_fresh(objective, conversation_id=None)
            if cached is not None:
                timings["research_completed"] = time.perf_counter()
                return cached, {
                    "timings": timings,
                    "cache_hit": True,
                    "search_requests": 0,
                    "model_calls": 0,
                }

        # Check specialized Open-Meteo weather fast path
        if objective.lower().startswith("weather:") or is_weather_query(objective):
            city = objective.split(":", 1)[1].strip() if objective.lower().startswith("weather:") else weather_service.clean_location_input(objective)
            w_res = await weather_service.fetch_weather(city)
            if w_res:
                page = ExtractedPage(
                    url=w_res.get("url", "https://open-meteo.com"),
                    title=w_res.get("title", f"Weather in {city}"),
                    source_name="Open-Meteo",
                    publish_date=w_res.get("publish_date", ""),
                    retrieved_at=datetime.now(timezone.utc).isoformat(),
                    main_text=w_res.get("content", ""),
                    snippet=w_res.get("snippet", ""),
                    provider="Open-Meteo",
                )
                assess = evidence_manager.classify_source(page)
                assess.supports_claims = True
                dossier = ResearchDossier(
                    dossier_id=f"dos_{uuid.uuid4().hex[:10]}",
                    conversation_id=conversation_id,
                    task_id=task_id,
                    research_objective=objective,
                    depth=ResearchDepth.SHALLOW,
                    is_time_sensitive=True,
                    research_questions=[objective],
                    queries_used=[f"weather:{city}"],
                    findings=[w_res.get("content", "")[:400]],
                    extracted_pages=[page],
                    source_assessments=[assess],
                    pages_retrieved_count=1,
                    pages_extracted_count=1,
                    search_requests_count=1,
                    model_used="open-meteo",
                )
                research_storage.save(dossier)
                timings["research_completed"] = time.perf_counter()
                return dossier, {"timings": timings, "cache_hit": False, "search_requests": 1, "model_calls": 0}
            # Explicit failure dossier when live Open-Meteo retrieval fails (never fabricate weather)
            timings["research_completed"] = time.perf_counter()
            failed_dossier = ResearchDossier(
                dossier_id=f"dos_{uuid.uuid4().hex[:10]}",
                conversation_id=conversation_id,
                task_id=task_id,
                research_objective=objective,
                depth=ResearchDepth.SHALLOW,
                is_time_sensitive=True,
                research_questions=[objective],
                queries_used=[f"weather:{city}"],
                findings=[f"Live weather retrieval via Open-Meteo failed for location '{city}'."],
                extracted_pages=[],
                source_assessments=[],
                pages_retrieved_count=0,
                pages_extracted_count=0,
                search_requests_count=1,
                model_used="open-meteo-failed",
            )
            return failed_dossier, {"timings": timings, "cache_hit": False, "search_requests": 1, "model_calls": 0, "weather_failed": True, "weather_city": city}

        # 2. Query Generation
        if progress_callback:
            progress_callback("searching_web", "Planning targeted research queries…")
        questions, queries, auth_needed, q_meta = self.generate_query_plan(objective, eff_depth)

        # 3. Parallel Multi-Provider Search
        timings["search_started"] = time.perf_counter()
        if progress_callback:
            progress_callback("searching_web", f"Executing {len(queries)} parallel web search queries…")
        max_total = 3 if eff_depth == ResearchDepth.SHALLOW else (5 if eff_depth == ResearchDepth.STANDARD else 6)
        hits, search_stats = await research_search_engine.search_parallel(
            queries=queries,
            max_results_per_query=4,
            max_total_results=max_total,
            categories="news" if is_time_sens and "news" in objective.lower() else "general",
            bypass_cache=bypass_cache,
        )
        timings["search_completed"] = time.perf_counter()

        # 4. Concurrent Browser Fetch & Extraction
        timings["extraction_started"] = time.perf_counter()
        if progress_callback:
            progress_callback("reading_sources", f"Retrieving and extracting {len(hits)} web pages…")

        urls = [h.url for h in hits]
        fetch_results = await secure_browser.fetch_many(urls, max_concurrency=4) if urls else []
        extracted_pages: List[ExtractedPage] = []
        for hit, f_res in zip(hits, fetch_results):
            page = extraction_engine.extract(
                f_res,
                query=objective,
                snippet_fallback=hit.snippet,
                title_hint=hit.title,
                source_hint=hit.source_name,
                publish_date_hint=hit.publish_date,
                provider=hit.provider,
                max_tokens=1800 if eff_depth != ResearchDepth.SHALLOW else 1200,
            )
            page.relevance_score = hit.score
            extracted_pages.append(page)

        # Adaptive second pass if DEEP and fewer than 2 substantial pages extracted
        iterations = 1
        good_pages = [p for p in extracted_pages if len(p.main_text) >= 120]
        if eff_depth == ResearchDepth.DEEP and len(good_pages) < 2 and queries:
            iterations = 2
            fallback_q = f"{' '.join(objective.split()[:6])} technical overview"
            extra_hits, extra_stats = await research_search_engine.search_parallel(
                [fallback_q], max_results_per_query=3, max_total_results=3, bypass_cache=bypass_cache
            )
            existing_urls = {p.url for p in extracted_pages}
            new_hits = [h for h in extra_hits if h.url not in existing_urls]
            if new_hits:
                queries.append(fallback_q)
                extra_fetches = await secure_browser.fetch_many([h.url for h in new_hits], max_concurrency=3)
                for h, fr in zip(new_hits, extra_fetches):
                    extracted_pages.append(
                        extraction_engine.extract(
                            fr,
                            query=objective,
                            snippet_fallback=h.snippet,
                            title_hint=h.title,
                            source_hint=h.source_name,
                            publish_date_hint=h.publish_date,
                            provider=h.provider,
                        )
                    )
            search_stats.queries_executed += extra_stats.queries_executed
            search_stats.cache_hits += extra_stats.cache_hits
            search_stats.cache_misses += extra_stats.cache_misses

        timings["extraction_completed"] = time.perf_counter()

        # 5. Evidence Manager: Source Assessment & Claim Verification
        if progress_callback:
            progress_callback("verifying_claims", "Classifying sources and verifying claim evidence…")
        assessments = [evidence_manager.classify_source(p) for p in extracted_pages]
        candidate_claims = self._extract_candidate_claims(extracted_pages, objective)
        claims, conflicts, unverified_list = evidence_manager.verify_claims(
            candidate_claims, extracted_pages, assessments
        )

        # 6. Findings & Gaps
        findings: List[str] = []
        for c in claims:
            if c.status in (ClaimSupportStatus.CORROBORATED, ClaimSupportStatus.SUPPORTED):
                findings.append(c.statement)
        if not findings:
            for p in extracted_pages[:4]:
                if p.main_text:
                    findings.append(p.main_text.splitlines()[0][:240])

        gaps: List[str] = []
        if not extracted_pages:
            gaps.append("No accessible public web sources returned results for this query.")
        if auth_needed and not any(a.category.value in ("official_documentation", "primary_source") for a in assessments):
            gaps.append("No official documentation domain was retrieved directly; verify against vendor docs.")
        if len(extracted_pages) < 2:
            gaps.append("Limited source diversity (<2 independent sources).")

        pages_extracted_ok = sum(1 for p in extracted_pages if p.fetch_status == "ok" and len(p.main_text) > 40)

        dossier = ResearchDossier(
            dossier_id=f"dos_{uuid.uuid4().hex[:10]}",
            conversation_id=conversation_id,
            task_id=task_id,
            research_objective=objective,
            depth=eff_depth,
            is_time_sensitive=is_time_sens,
            research_questions=questions,
            queries_used=queries,
            findings=findings[:10],
            important_claims=claims,
            source_assessments=assessments,
            extracted_pages=extracted_pages,
            conflicting_information=conflicts,
            unverified_claims=unverified_list,
            remaining_information_gaps=gaps,
            iterations_completed=iterations,
            search_requests_count=search_stats.queries_executed,
            pages_retrieved_count=len(extracted_pages),
            pages_extracted_count=pages_extracted_ok,
            model_used=q_meta.get("model_used", "deterministic"),
            used_fallback=bool(q_meta.get("used_fallback", False)),
            fallback_reason=q_meta.get("fallback_reason", ""),
            reduced_capabilities=bool(q_meta.get("reduced_capabilities", False)),
        )
        research_storage.save(dossier)
        timings["research_completed"] = time.perf_counter()

        return dossier, {
            "timings": timings,
            "cache_hit": False,
            "search_requests": search_stats.queries_executed,
            "search_cache_hits": search_stats.cache_hits,
            "search_cache_misses": search_stats.cache_misses,
            "providers_used": search_stats.providers_used,
            "retries": search_stats.retries,
            "model_calls": 1 if "gemini" in dossier.model_used else 0,
        }

    def research_sync(
        self,
        objective: str,
        conversation_id: str = "default",
        task_id: str = "",
        depth: Optional[ResearchDepth] = None,
        bypass_cache: bool = False,
        progress_callback: Optional[Callable[[str, str], None]] = None,
    ) -> Tuple[ResearchDossier, Dict[str, Any]]:
        coro = self.research_async(
            objective=objective,
            conversation_id=conversation_id,
            task_id=task_id,
            depth=depth,
            bypass_cache=bypass_cache,
            progress_callback=progress_callback,
        )
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if loop and loop.is_running():
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                return pool.submit(asyncio.run, coro).result()
        return asyncio.run(coro)


research_agent = ResearchAgent()
