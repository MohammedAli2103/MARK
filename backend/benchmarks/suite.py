"""
Automated 10-Test Benchmark Runner for Mark (Baseline & Upgraded).
Captures monotonic timings, TTFT, cold vs warm runs, model calls, search requests,
cache hits, resource consumption (RAM/VRAM), quality rubric scores, and Phase 12 cost compliance.
"""

from dataclasses import asdict, dataclass, field
import http.server
import json
import os
from pathlib import Path
import re
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.request import Request, urlopen

import psutil

from backend.benchmarks.rubric import rubric_scorer

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


@dataclass(frozen=True)
class BenchmarkTestSpec:
    test_id: str
    display_name: str
    prompt: str
    category: str
    requires_citations: bool = False
    requires_workspace: bool = False


BENCHMARK_TESTS: List[BenchmarkTestSpec] = [
    BenchmarkTestSpec(
        test_id="test_01_simple_question",
        display_name="Simple question",
        prompt="Explain the difference between RAM and SSD in simple terms.",
        category="simple",
    ),
    BenchmarkTestSpec(
        test_id="test_02_technical_explanation",
        display_name="Technical explanation",
        prompt="Explain how DNS resolution works from the moment a user enters a website URL until the website loads.",
        category="technical",
    ),
    BenchmarkTestSpec(
        test_id="test_03_research_task",
        display_name="Research task",
        prompt=(
            "Research the current capabilities and limitations of local AI coding assistants. "
            "Compare their architecture, hardware requirements and practical limitations."
        ),
        category="research",
        requires_citations=True,
    ),
    BenchmarkTestSpec(
        test_id="test_04_complex_research",
        display_name="Complex research",
        prompt=(
            "Research the architecture required to build a reliable local-first agentic AI coding assistant. "
            "Compare orchestration strategies, model routing, tool execution, memory, context management "
            "and verification. Recommend a practical architecture."
        ),
        category="complex_research",
        requires_citations=True,
    ),
    BenchmarkTestSpec(
        test_id="test_05_multi_step_planning",
        display_name="Multi-step planning",
        prompt=(
            "Create a complete implementation plan for a student management system with authentication, "
            "student records, attendance, analytics and administrative controls."
        ),
        category="planning",
    ),
    BenchmarkTestSpec(
        test_id="test_06_coding_task",
        display_name="Coding task",
        prompt=(
            "Create a responsive login page with email and password fields, validation, "
            "password visibility toggle and a clean modern design in the existing workspace."
        ),
        category="coding",
        requires_workspace=True,
    ),
    BenchmarkTestSpec(
        test_id="test_07_failure_recovery",
        display_name="Failure recovery",
        prompt="Perform a multi-step development task and recover from a deliberately simulated tool failure.",
        category="recovery",
        requires_workspace=True,
    ),
    BenchmarkTestSpec(
        test_id="test_08_context_recovery",
        display_name="Context recovery",
        prompt="Execute a multi-step task, save a checkpoint, simulate interruption and resume the task.",
        category="checkpoint",
        requires_workspace=True,
    ),
    BenchmarkTestSpec(
        test_id="test_09_multi_source_verification",
        display_name="Multi-source verification",
        prompt=(
            "Investigate a technical claim using multiple independent sources and determine whether the claim "
            "is supported, contradicted or inconclusive: 'HTTP/3 uses QUIC over UDP rather than TCP as its transport protocol.'"
        ),
        category="verification",
        requires_citations=True,
    ),
    BenchmarkTestSpec(
        test_id="test_10_end_to_end_complex_task",
        display_name="End-to-end task",
        prompt=(
            "Research the latest official documentation for a suitable backend authentication solution, "
            "compare the available approaches, recommend one, create an implementation plan and implement "
            "a basic authentication interface in the existing workspace."
        ),
        category="end_to_end",
        requires_citations=True,
        requires_workspace=True,
    ),
]


def _sample_gpu_vram_mb() -> Optional[float]:
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,nounits,noheader"],
            capture_output=True,
            text=True,
            timeout=2.0,
        )
        if res.returncode == 0 and res.stdout.strip():
            return float(res.stdout.strip().splitlines()[0].strip())
    except Exception:
        pass
    return None


def _sample_ram_mb() -> float:
    return round(psutil.virtual_memory().used / (1024.0 * 1024.0), 1)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _inspect_workspace_html(workspace_dir: Path) -> Dict[str, Any]:
    """Checks created files in sandbox workspace for Test 6 and Test 10."""
    files = [
        str(p.relative_to(workspace_dir)).replace("\\", "/")
        for p in workspace_dir.rglob("*")
        if p.is_file()
    ]
    joined = ""
    for f in files:
        p = workspace_dir / f
        if p.suffix.lower() in (".html", ".htm", ".css", ".js", ".py", ".ts", ".json", ".md"):
            try:
                joined += "\n" + p.read_text(encoding="utf-8", errors="replace")
            except Exception:
                pass
    low = joined.lower()
    html_files = [f for f in files if f.lower().endswith((".html", ".htm"))]
    html_valid = False
    if html_files:
        html_content = (workspace_dir / html_files[0]).read_text(encoding="utf-8", errors="replace").lower()
        html_valid = "<html" in html_content and "<form" in html_content and "email" in html_content and "password" in html_content
    py_files = [f for f in files if f.lower().endswith(".py")]
    py_valid = False
    if py_files:
        import ast
        try:
            for pf in py_files:
                ast.parse((workspace_dir / pf).read_text(encoding="utf-8", errors="replace"))
            py_valid = True
        except Exception:
            py_valid = False

    return {
        "files_created": files,
        "html_valid": html_valid,
        "py_valid": py_valid,
        "has_password_toggle": ("type=\"password\"" in low or "type='password'" in low) and ("toggle" in low or "show" in low or "eye" in low),
        "has_validation": any(k in low for k in ("required", "validate", "checkvalidity", "pattern", "invalid", "error")),
        "has_responsive_css": "@media" in low or "viewport" in low or "clamp(" in low or "flex" in low or "grid" in low,
    }


def _clear_caches_for_cold_run() -> None:
    try:
        from backend.search_providers.cache import search_cache
        with search_cache._lock:
            search_cache._memory_cache.clear()
            search_cache._page_cache.clear()
    except Exception:
        pass
    try:
        from backend.search_providers.manager import search_manager
        search_manager._cache.clear()
    except Exception:
        pass
    try:
        from backend import web_scraper
        web_scraper._PAGE_CACHE.clear()
    except Exception:
        pass
    try:
        from backend.research_engine.storage import research_storage
        research_storage.clear_all()
    except Exception:
        pass


class BenchmarkRunner:
    """Executes all 10 benchmark tests against baseline or upgraded Mark."""

    def __init__(
        self,
        mode: str = "baseline",
        iterations: int = 2,
        use_external_judge: bool = True,
        disable_msie_during_chat: bool = False,
    ):
        self.mode = mode.lower().strip()
        self.iterations = max(1, iterations)
        self.use_external_judge = use_external_judge
        self.disable_msie_during_chat = disable_msie_during_chat

    def _start_local_test_server(self) -> Tuple[Any, int, threading.Thread]:
        import app as mark_app
        if self.disable_msie_during_chat:
            mark_app.msie_config.QUALITY_CRITIC_ENABLED = False
        port = _find_free_port()
        server = mark_app.ResilientThreadingHTTPServer(("127.0.0.1", port), mark_app.MarkHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        return server, port, thread

    def _call_chat_sse(
        self,
        port: int,
        prompt: str,
        workspace_dir: Optional[Path] = None,
        extra_payload: Optional[Dict[str, Any]] = None,
        timeout_sec: float = 240.0,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "message": prompt,
            "history": [],
            "stream": True,
            "always_search": False,
        }
        if workspace_dir is not None:
            payload["workspace_dir"] = str(workspace_dir)
        if extra_payload:
            payload.update(extra_payload)

        req = Request(
            f"http://127.0.0.1:{port}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Host": f"127.0.0.1:{port}",
                "Origin": f"http://127.0.0.1:{port}",
            },
            method="POST",
        )

        t_start = time.perf_counter()
        t_first_token: Optional[float] = None
        t_search_start: Optional[float] = None
        t_search_done: Optional[float] = None
        tokens_text: List[str] = []
        done_payload: Dict[str, Any] = {}
        sources: List[Dict[str, Any]] = []
        stages_seen: List[str] = []
        error_box: List[Exception] = []
        finished_evt = threading.Event()

        def _stream_worker():
            nonlocal t_first_token, t_search_start, t_search_done, done_payload, sources
            try:
                with urlopen(req, timeout=timeout_sec) as resp:
                    for raw_line in resp:
                        if time.perf_counter() - t_start > timeout_sec:
                            raise TimeoutError(f"Benchmark SSE wall-clock timeout ({timeout_sec}s) exceeded")
                        line = raw_line.decode("utf-8", errors="replace").strip()
                        if not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if not data_str:
                            continue
                        try:
                            ev = json.loads(data_str)
                        except Exception:
                            continue

                        ev_type = ev.get("type")
                        if ev_type == "search_start" and t_search_start is None:
                            t_search_start = time.perf_counter()
                        elif ev_type == "search_done":
                            t_search_done = time.perf_counter()
                            if ev.get("sources"):
                                sources = ev["sources"]
                        elif ev_type == "lifecycle" and ev.get("stage"):
                            stages_seen.append(str(ev["stage"]))

                        if ev.get("token"):
                            if t_first_token is None:
                                t_first_token = time.perf_counter()
                            tokens_text.append(ev["token"])

                        if ev.get("done"):
                            done_payload = ev
                            if ev.get("sources"):
                                sources = ev["sources"]
                            break
            except Exception as exc:
                error_box.append(exc)
            finally:
                finished_evt.set()

        t_worker = threading.Thread(target=_stream_worker, daemon=True)
        t_worker.start()
        if not finished_evt.wait(timeout=timeout_sec + 5.0):
            raise TimeoutError(f"Benchmark SSE hard wall-clock timeout ({timeout_sec}s) exceeded")
        if error_box:
            raise error_box[0]

        t_end = time.perf_counter()
        reply = done_payload.get("reply") or "".join(tokens_text)
        ttft = (t_first_token - t_start) if t_first_token is not None else (t_end - t_start)
        search_dur = (t_search_done - t_search_start) if (t_search_start and t_search_done) else 0.0

        return {
            "reply": reply,
            "ttft_sec": round(ttft, 4),
            "total_sec": round(t_end - t_start, 4),
            "search_sec": round(search_dur, 4),
            "sources": sources,
            "stages": stages_seen,
            "done_payload": done_payload,
        }

    def _run_single_test_iteration(
        self,
        spec: BenchmarkTestSpec,
        port: int,
        iteration_idx: int,
        is_cold: bool,
    ) -> Dict[str, Any]:
        if is_cold:
            _clear_caches_for_cold_run()
            # Reset conversation history for clean isolation
            try:
                req = Request(
                    f"http://127.0.0.1:{port}/api/chat/clear",
                    data=b"{}",
                    headers={
                        "Content-Type": "application/json",
                        "Host": f"127.0.0.1:{port}",
                        "Origin": f"http://127.0.0.1:{port}",
                    },
                    method="POST",
                )
                with urlopen(req, timeout=5.0) as _:
                    pass
            except Exception:
                pass

        ram_before = _sample_ram_mb()
        vram_before = _sample_gpu_vram_mb()
        sandbox_dir = Path(tempfile.mkdtemp(prefix=f"mark_bench_{spec.test_id}_"))

        try:
            if self.mode == "baseline":
                return self._execute_baseline_iteration(spec, port, sandbox_dir, iteration_idx, is_cold, ram_before, vram_before)
            else:
                return self._execute_upgraded_iteration(spec, port, sandbox_dir, iteration_idx, is_cold, ram_before, vram_before)
        finally:
            shutil.rmtree(sandbox_dir, ignore_errors=True)

    def _execute_baseline_iteration(
        self,
        spec: BenchmarkTestSpec,
        port: int,
        sandbox_dir: Path,
        iteration_idx: int,
        is_cold: bool,
        ram_before: float,
        vram_before: Optional[float],
    ) -> Dict[str, Any]:
        from backend.msie.usage_manager import usage_manager
        groq_before = usage_manager.get_usage_metrics()
        groq_reqs_before = groq_before.get("requests_today", 0)
        groq_toks_before = groq_before.get("tokens_today", 0)

        t0 = time.perf_counter()
        supported = True
        failure_reason = ""
        meta: Dict[str, Any] = {"supported": True}

        # Baseline Mark lacks ExecutionController (Tests 7 & 8)
        if spec.test_id in ("test_07_failure_recovery", "test_08_context_recovery"):
            supported = False
            failure_reason = (
                "Baseline Mark does not have an Agentic Execution Controller for simulated tool-failure recovery "
                "or multi-step checkpoint/interrupt/resume workflows."
            )
            meta = {"supported": False, "reason": failure_reason}
            res = {"reply": "", "ttft_sec": 0.0, "total_sec": round(time.perf_counter() - t0, 4), "sources": [], "search_sec": 0.0}
            local_calls = 0
        else:
            try:
                res = self._call_chat_sse(port, spec.prompt, workspace_dir=sandbox_dir if spec.requires_workspace else None)
                local_calls = 1
            except Exception as exc:
                supported = False
                failure_reason = str(exc)
                res = {"reply": "", "ttft_sec": 0.0, "total_sec": round(time.perf_counter() - t0, 4), "sources": [], "search_sec": 0.0}
                local_calls = 0

        ram_after = _sample_ram_mb()
        vram_after = _sample_gpu_vram_mb()

        reply = res.get("reply", "")
        sources = res.get("sources", [])
        meta["sources"] = sources
        meta["search_requests"] = 1 if (res.get("search_sec", 0.0) > 0 or len(sources) > 0) else 0
        meta["sources_extracted"] = len(sources)
        meta["distinct_domains"] = len({s.get("url", "").split("/")[2] for s in sources if isinstance(s, dict) and "/" in s.get("url", "")})
        if spec.requires_workspace:
            ws_info = _inspect_workspace_html(sandbox_dir)
            meta.update(ws_info)

        groq_after = usage_manager.get_usage_metrics()
        groq_reqs_used = max(0, groq_after.get("requests_today", 0) - groq_reqs_before)
        groq_toks_used = max(0, groq_after.get("tokens_today", 0) - groq_toks_before)

        score = rubric_scorer.score(
            test_id=spec.test_id,
            prompt=spec.prompt,
            response_text=reply,
            execution_meta=meta,
            use_external_judge=self.use_external_judge,
        )

        return {
            "test_id": spec.test_id,
            "display_name": spec.display_name,
            "iteration": iteration_idx,
            "run_type": "cold" if is_cold else "warm",
            "supported": supported,
            "failure_reason": failure_reason,
            "ttft_sec": res.get("ttft_sec", 0.0),
            "total_time_sec": res.get("total_sec", 0.0),
            "search_duration_sec": res.get("search_sec", 0.0),
            "research_duration_sec": res.get("search_sec", 0.0),
            "planner_duration_sec": 0.0,
            "execution_duration_sec": 0.0,
            "verification_duration_sec": 0.0,
            "model_calls": local_calls + groq_reqs_used,
            "local_model_calls": local_calls,
            "external_api_requests": groq_reqs_used,
            "search_requests": meta["search_requests"],
            "sources_retrieved": len(sources),
            "sources_extracted": len(sources),
            "cache_hits": 0,
            "cache_misses": meta["search_requests"],
            "retries": 0,
            "estimated_tokens": max(1, len(spec.prompt) // 4 + len(reply) // 4) if reply else 0,
            "provider_reported_tokens": groq_toks_used,
            "peak_ram_mb": max(ram_before, ram_after),
            "peak_vram_mb": max([v for v in (vram_before, vram_after) if v is not None], default=None),
            "quality": score.to_dict(),
            "reply_preview": reply[:250],
            "cost_compliance": {
                "providers_used": (["ollama:qwen3.5:4b"] if local_calls else []) + (["groq:openai/gpt-oss-120b (free_tier)"] if groq_reqs_used else []),
                "api_requests": groq_reqs_used,
                "local_model_calls": local_calls,
                "quota_errors": 0,
                "paid_service_invoked": False,
            },
        }

    def _execute_upgraded_iteration(
        self,
        spec: BenchmarkTestSpec,
        port: int,
        sandbox_dir: Path,
        iteration_idx: int,
        is_cold: bool,
        ram_before: float,
        vram_before: Optional[float],
    ) -> Dict[str, Any]:
        """Executes test against upgraded Mark architecture (Orchestrator, Research, Planner, Controller)."""
        t0 = time.perf_counter()
        meta: Dict[str, Any] = {"supported": True}
        extra_payload: Dict[str, Any] = {}

        if spec.test_id == "test_07_failure_recovery":
            extra_payload["benchmark_mode"] = "simulate_tool_failure"
        elif spec.test_id == "test_08_context_recovery":
            extra_payload["benchmark_mode"] = "simulate_checkpoint_interrupt"

        failure_reason = ""
        supported = True
        try:
            res = self._call_chat_sse(
                port,
                spec.prompt,
                workspace_dir=sandbox_dir if spec.requires_workspace else None,
                extra_payload=extra_payload,
            )
        except Exception as exc:
            supported = False
            failure_reason = str(exc)
            res = {"reply": "", "ttft_sec": 0.0, "total_sec": round(time.perf_counter() - t0, 4), "sources": [], "done_payload": {}}

        ram_after = _sample_ram_mb()
        vram_after = _sample_gpu_vram_mb()

        done = res.get("done_payload", {})
        telemetry = done.get("telemetry", {})
        agent_meta = done.get("agent_meta", {})
        reply = res.get("reply", "")
        sources = res.get("sources") or agent_meta.get("sources") or []

        meta.update(agent_meta)
        meta["sources"] = sources
        if spec.requires_workspace:
            ws_info = _inspect_workspace_html(sandbox_dir)
            meta.update(ws_info)

        score = rubric_scorer.score(
            test_id=spec.test_id,
            prompt=spec.prompt,
            response_text=reply,
            execution_meta=meta,
            use_external_judge=self.use_external_judge,
        )

        return {
            "test_id": spec.test_id,
            "display_name": spec.display_name,
            "iteration": iteration_idx,
            "run_type": "cold" if is_cold else "warm",
            "supported": supported,
            "failure_reason": failure_reason,
            "ttft_sec": res.get("ttft_sec", 0.0),
            "total_time_sec": telemetry.get("total_elapsed_sec", res.get("total_sec", 0.0)),
            "search_duration_sec": telemetry.get("search_duration_sec", res.get("search_sec", 0.0)),
            "research_duration_sec": telemetry.get("research_duration_sec", 0.0),
            "planner_duration_sec": telemetry.get("planner_duration_sec", 0.0),
            "execution_duration_sec": telemetry.get("execution_duration_sec", 0.0),
            "verification_duration_sec": telemetry.get("verification_duration_sec", 0.0),
            "model_calls": telemetry.get("model_calls", 1),
            "local_model_calls": telemetry.get("local_model_calls", 1),
            "external_api_requests": telemetry.get("external_api_requests", 0),
            "search_requests": telemetry.get("search_requests", 0),
            "sources_retrieved": telemetry.get("sources_retrieved", len(sources)),
            "sources_extracted": telemetry.get("sources_extracted", len(sources)),
            "cache_hits": telemetry.get("cache_hits", 0),
            "cache_misses": telemetry.get("cache_misses", 0),
            "retries": telemetry.get("retries", 0),
            "estimated_tokens": telemetry.get("estimated_tokens", max(1, len(spec.prompt) // 4 + len(reply) // 4)),
            "provider_reported_tokens": telemetry.get("reported_tokens", 0),
            "peak_ram_mb": max(ram_before, ram_after),
            "peak_vram_mb": max([v for v in (vram_before, vram_after) if v is not None], default=None),
            "quality": score.to_dict(),
            "reply_preview": reply[:250],
            "cost_compliance": telemetry.get("cost_compliance", {
                "providers_used": ["ollama:qwen3.5:4b"],
                "api_requests": 0,
                "local_model_calls": telemetry.get("local_model_calls", 1),
                "quota_errors": 0,
                "paid_service_invoked": False,
            }),
        }

    def run(self, output_path: Path, test_filter: Optional[List[str]] = None) -> Dict[str, Any]:
        server, port, _ = self._start_local_test_server()
        try:
            specs = [t for t in BENCHMARK_TESTS if not test_filter or t.test_id in test_filter]
            test_summaries: List[Dict[str, Any]] = []

            for spec in specs:
                print(f"[Benchmark:{self.mode}] Running {spec.test_id} ({spec.display_name})...", flush=True)
                iter_results: List[Dict[str, Any]] = []
                for idx in range(1, self.iterations + 1):
                    is_cold = (idx == 1)
                    r = self._run_single_test_iteration(spec, port, idx, is_cold)
                    iter_results.append(r)
                    print(
                        f"  iter={idx} ({r['run_type']}) time={r['total_time_sec']:.3f}s "
                        f"ttft={r['ttft_sec']:.3f}s quality={r['quality']['total_score']:.1f}/100 "
                        f"supported={r['supported']}",
                        flush=True,
                    )

                times = [x["total_time_sec"] for x in iter_results]
                ttfts = [x["ttft_sec"] for x in iter_results]
                quals = [x["quality"]["total_score"] for x in iter_results]
                cold_runs = [x for x in iter_results if x["run_type"] == "cold"]
                warm_runs = [x for x in iter_results if x["run_type"] == "warm"]

                summary = {
                    "test_id": spec.test_id,
                    "display_name": spec.display_name,
                    "category": spec.category,
                    "supported": all(x["supported"] for x in iter_results),
                    "failure_reasons": [x["failure_reason"] for x in iter_results if x["failure_reason"]],
                    "median_time_sec": round(statistics.median(times), 4),
                    "min_time_sec": round(min(times), 4),
                    "max_time_sec": round(max(times), 4),
                    "median_ttft_sec": round(statistics.median(ttfts), 4),
                    "cold_time_sec": cold_runs[0]["total_time_sec"] if cold_runs else None,
                    "warm_median_time_sec": round(statistics.median([x["total_time_sec"] for x in warm_runs]), 4) if warm_runs else None,
                    "quality_score": round(statistics.median(quals), 2),
                    "model_calls_median": round(statistics.median([x["model_calls"] for x in iter_results]), 2),
                    "search_requests_median": round(statistics.median([x["search_requests"] for x in iter_results]), 2),
                    "cache_hits_total": sum(x["cache_hits"] for x in iter_results),
                    "cache_misses_total": sum(x["cache_misses"] for x in iter_results),
                    "retries_total": sum(x["retries"] for x in iter_results),
                    "peak_ram_mb": max(x["peak_ram_mb"] for x in iter_results),
                    "peak_vram_mb": max([x["peak_vram_mb"] for x in iter_results if x["peak_vram_mb"] is not None], default=None),
                    "cost_compliance": {
                        "providers_used": sorted({p for x in iter_results for p in x["cost_compliance"].get("providers_used", [])}),
                        "api_requests": sum(x["cost_compliance"].get("api_requests", 0) for x in iter_results),
                        "local_model_calls": sum(x["cost_compliance"].get("local_model_calls", 0) for x in iter_results),
                        "estimated_tokens": sum(x["estimated_tokens"] for x in iter_results),
                        "reported_tokens": sum(x["provider_reported_tokens"] for x in iter_results),
                        "quota_errors": sum(x["cost_compliance"].get("quota_errors", 0) for x in iter_results),
                        "paid_service_invoked": any(x["cost_compliance"].get("paid_service_invoked", False) for x in iter_results),
                    },
                    "iterations": iter_results,
                }
                test_summaries.append(summary)
                # Persist incrementally so progress is never lost
                partial_report = {
                    "mode": self.mode,
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "iterations_per_test": self.iterations,
                    "hardware": {
                        "cpu_count": os.cpu_count(),
                        "ram_total_mb": round(psutil.virtual_memory().total / (1024 * 1024), 1),
                        "gpu_vram_sample_mb": _sample_gpu_vram_mb(),
                    },
                    "paid_service_invoked": any(t["cost_compliance"]["paid_service_invoked"] for t in test_summaries),
                    "tests": test_summaries,
                }
                output_path.write_text(json.dumps(partial_report, indent=2), encoding="utf-8")

            report = {
                "mode": self.mode,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "iterations_per_test": self.iterations,
                "hardware": {
                    "cpu_count": os.cpu_count(),
                    "ram_total_mb": round(psutil.virtual_memory().total / (1024 * 1024), 1),
                    "gpu_vram_sample_mb": _sample_gpu_vram_mb(),
                },
                "paid_service_invoked": any(t["cost_compliance"]["paid_service_invoked"] for t in test_summaries),
                "tests": test_summaries,
            }
            output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(f"[Benchmark:{self.mode}] Saved results to {output_path}")
            return report
        finally:
            server.shutdown()
            server.server_close()
