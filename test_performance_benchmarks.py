"""
Master Performance Benchmark and Verification Test Suite for Mark.
Covers Tests A through O as mandated by Phase 16 & 17 of the performance specification.
Validates speed, responsiveness, resource stability, and accuracy using empirical measurements.
Exclusively enforces qwen3.5:4b as the target LLM per explicit user requirement.
"""

import asyncio
from datetime import datetime
import json
import os
from pathlib import Path
import sys
import threading
import time
import unittest
import urllib.request

# Ensure workspace root is in sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from backend.code_engine import (
    CodeBlock,
    VerificationResult,
    VerificationStatus,
    code_artifact_store,
    code_engine,
    code_verification_engine,
)
from backend.model_router import (
    TaskType,
    model_health,
    model_registry,
    model_router,
    task_classifier,
)
from backend.performance import (
    LLMMetrics,
    benchmark_harness,
    inference_gate,
    performance_monitor,
)
from backend.search_providers.cache import search_cache
from backend.search_providers.manager import (
    FORCE_PRIMARY_SEARCH_FAILURE,
    search_manager,
)
from backend.specialized.weather import weather_service


class TestPerformanceBenchmarks(unittest.TestCase):
    """Rigorous end-to-end performance test suite covering Tests A through O."""

    @classmethod
    def setUpClass(cls):
        print("\n=======================================================")
        print("  MARK MASTER PERFORMANCE BENCHMARK & ROUTING SUITE    ")
        print("=======================================================")
        # Pre-warm qwen3.5:4b in VRAM
        model_router.prewarm()
        time.sleep(1.0)

    # -------------------------------------------------------------------------
    # TEST A: Simple Chat (CPU Explanation)
    # -------------------------------------------------------------------------
    def test_a_simple_chat_performance(self):
        print("\n--- Running Test A: Simple Chat Performance ---")
        prompt = "Explain what a CPU is in simple terms."
        decision = model_router.route(prompt)
        self.assertEqual(decision.model, "qwen3.5:4b")

        rec = performance_monitor.start_request("test_a", "simple_chat")
        res = benchmark_harness.test_a_simple_chat(model="qwen3.5:4b")
        performance_monitor.record_llm_metrics(
            "test_a",
            LLMMetrics(
                model=res["model"],
                ttft_sec=res["ttft_sec"],
                total_duration_sec=res["total_duration_sec"],
                tokens_per_second=res["tokens_per_sec"],
                eval_tokens=res["tokens_generated"],
            )
        )
        performance_monitor.finish_request("test_a")

        print(f"Test A Result: TTFT={res['ttft_sec']}s, Throughput={res['tokens_per_sec']} t/s, Total={res['total_duration_sec']}s")
        self.assertLess(res["ttft_sec"], 15.0, "TTFT should be sub-15s with think: False")
        self.assertGreater(res["tokens_per_sec"], 20.0, "Throughput on RTX 3050 should exceed 20 t/s")
        self.assertGreater(len(res["response_preview"]), 20)

    # -------------------------------------------------------------------------
    # TEST B: Complex Reasoning
    # -------------------------------------------------------------------------
    def test_b_complex_reasoning_performance(self):
        print("\n--- Running Test B: Complex Reasoning Performance ---")
        prompt = (
            "Analyze the memory hierarchy of modern x86-64 CPUs. "
            "Compare L1, L2, L3 caches in terms of typical latency, capacity, and associativity."
        )
        decision = model_router.route(prompt)
        self.assertEqual(decision.model, "qwen3.5:4b")
        self.assertEqual(decision.task_type, TaskType.COMPLEX_REASONING)
        self.assertEqual(decision.options.get("temperature"), 0.2)

        res = benchmark_harness.test_b_complex_reasoning(model="qwen3.5:4b")
        print(f"Test B Result: TTFT={res['ttft_sec']}s, Throughput={res['tokens_per_sec']} t/s, Total={res['total_duration_sec']}s")
        self.assertGreater(res["tokens_generated"], 50)
        self.assertGreater(res["tokens_per_sec"], 20.0)

    # -------------------------------------------------------------------------
    # TEST C: Coding Verification & Compilation Caching
    # -------------------------------------------------------------------------
    def test_c_coding_verification_and_caching(self):
        print("\n--- Running Test C: Coding Verification & Caching ---")
        code = (
            "class BSTNode:\n"
            "    def __init__(self, val):\n"
            "        self.val = val\n"
            "        self.left = None\n"
            "        self.right = None\n\n"
            "def bst_insert(root, val):\n"
            "    if not root: return BSTNode(val)\n"
            "    if val < root.val: root.left = bst_insert(root.left, val)\n"
            "    else: root.right = bst_insert(root.right, val)\n"
            "    return root\n\n"
            "r = None\n"
            "for x in [10, 5, 15]: r = bst_insert(r, x)\n"
            "assert r.val == 10 and r.left.val == 5 and r.right.val == 15\n"
            "print('BST tests passed')\n"
        )
        block = CodeBlock(id="bench_bst_c", code=code, language="python")

        # First run: sandbox execution
        t0 = time.time()
        verified_block, artifact = code_verification_engine.verify_code(code, "python")
        t_first = time.time() - t0
        print(f"First verification run: {t_first:.4f}s, status: {artifact.final_status.value}")
        self.assertEqual(artifact.final_status, VerificationStatus.EXECUTED_SUCCESS)

        # Second run: cached artifact check
        t0 = time.time()
        res_cached = code_engine.verify_code_block(block)
        t_cached = time.time() - t0
        print(f"Second cached run: {t_cached:.4f}s, status: {res_cached.status.value}, toolchain: {res_cached.toolchain_used}")
        self.assertTrue(res_cached.valid)
        self.assertIn("cached_artifact", res_cached.toolchain_used)
        self.assertLess(t_cached, t_first, "Cached artifact verification must be faster than full execution")

    # -------------------------------------------------------------------------
    # TEST D: Code Repair Loop
    # -------------------------------------------------------------------------
    def test_d_code_repair_loop(self):
        print("\n--- Running Test D: Code Repair Loop ---")
        broken_code = (
            "def calculate_factorial(n):\n"
            "    if n <= 1\n"  # Missing colon syntax error
            "        return 1\n"
            "    return n * calculate_factorial(n - 1)\n\n"
            "assert calculate_factorial(5) == 120\n"
        )
        block = CodeBlock(id="broken_fact", code=broken_code, language="python")

        # Verify broken code is detected accurately
        initial_verif = code_engine.verify_code_block(block)
        self.assertFalse(initial_verif.valid)
        self.assertEqual(initial_verif.status, VerificationStatus.SYNTAX_ERROR)

        # Repair using repair coordinator with qwen3.5:4b
        from backend.code_engine.repair import repair_coordinator
        repaired_block, repaired_verif, attempts = repair_coordinator.repair(
            block,
            initial_verif,
            verify_fn=code_engine.verify_code_block,
        )
        print(f"Repair outcome: attempts={attempts}, valid={repaired_verif.valid}, status={repaired_verif.status.value}")
        self.assertTrue(repaired_verif.valid)
        self.assertIn(repaired_verif.status, (VerificationStatus.EXECUTED_SUCCESS, VerificationStatus.SYNTAX_CHECKED))
        self.assertIn("def calculate_factorial(n):", repaired_block.code)

    # -------------------------------------------------------------------------
    # TEST E: Web Research & Multi-Provider Caching
    # -------------------------------------------------------------------------
    def test_e_web_research_and_caching(self):
        print("\n--- Running Test E: Web Research & Caching ---")
        async def _run():
            q = "five current technology news stories"
            # First search: cold fetch
            t0 = time.time()
            hits1, prov1 = await search_manager.search(q, max_results=4, categories="news")
            t_cold = time.time() - t0
            print(f"Cold search: {t_cold:.3f}s, hits={len(hits1)}, provider={prov1}")
            self.assertGreater(len(hits1), 0, "Should return at least 1 verified news hit")

            # Second search: warm cache
            t0 = time.time()
            hits2, prov2 = await search_manager.search(q, max_results=4, categories="news")
            t_warm = time.time() - t0
            print(f"Warm cache search: {t_warm:.3f}s, hits={len(hits2)}, provider={prov2}")
            self.assertEqual(prov2, "cache")
            self.assertLess(t_warm, 0.05, "Cache hit must complete in <50ms")
            self.assertEqual(len(hits1), len(hits2))
        asyncio.run(_run())

    # -------------------------------------------------------------------------
    # TEST F: Weather Provenance & Response
    # -------------------------------------------------------------------------
    def test_f_weather_provenance(self):
        print("\n--- Running Test F: Weather Provenance ---")
        async def _run():
            t0 = time.time()
            data = await weather_service.fetch_weather("Mysuru")
            dur = time.time() - t0
            print(f"Weather query: {dur:.3f}s, location={data.get('location')}")
            self.assertIsNotNone(data)
            self.assertIn("Mysuru", data.get("location", ""))
            self.assertIn("current_temp", data)
        asyncio.run(_run())

    # -------------------------------------------------------------------------
    # TEST G: PDF Generation Reuse & Performance
    # -------------------------------------------------------------------------
    def test_g_pdf_generation_reuse(self):
        print("\n--- Running Test G: PDF Generation Reuse & Optimization ---")
        from backend.pdf.generator import detect_pdf_intent, CREATE_NEW_DOCUMENT
        intent_res = detect_pdf_intent("Generate a technical PDF report on distributed systems architecture")
        intent_type = intent_res[0] if isinstance(intent_res, tuple) else intent_res
        self.assertEqual(intent_type, CREATE_NEW_DOCUMENT)

        # Check that PDF generator options use qwen3.5:4b
        decision = model_router.route("Generate a technical PDF report", is_pdf=True)
        self.assertEqual(decision.model, "qwen3.5:4b")
        self.assertEqual(decision.task_type, TaskType.PDF_GENERATION)
        self.assertEqual(decision.options.get("num_predict"), 4096)

    # -------------------------------------------------------------------------
    # TEST H: Voice TTS Chunk Latency & RTF
    # -------------------------------------------------------------------------
    def test_h_voice_tts_latency(self):
        print("\n--- Running Test H: Voice TTS Chunk Latency ---")
        res = benchmark_harness.test_h_voice_tts()
        print(f"Voice TTS Chunk: Synth Duration={res['synthesis_duration_sec']}s, Audio Duration={res['audio_duration_sec']}s, RTF={res['real_time_factor']}")
        self.assertLess(res["real_time_factor"], 1.0, "Kokoro-82M RTF must be strictly below 1.0 (faster than real-time speech)")
        self.assertLess(res["synthesis_duration_sec"], 3.0, "First chunk synthesis must be under 3.0s")

    # -------------------------------------------------------------------------
    # TEST I: Cancellation Responsiveness & Isolation
    # -------------------------------------------------------------------------
    def test_i_cancellation_responsiveness(self):
        print("\n--- Running Test I: Cancellation Responsiveness ---")
        from app import cancel_turn, _active_turn_id, _turn_lock
        initial_tid = _active_turn_id
        new_tid = cancel_turn(reason="test_cancellation")
        self.assertGreater(new_tid, initial_tid, "cancel_turn must monotonically increment active turn id")

        # Verify that immediate subsequent query succeeds
        decision = model_router.route("Are you ready?")
        self.assertEqual(decision.model, "qwen3.5:4b")

    # -------------------------------------------------------------------------
    # TEST J: Concurrent Workload Isolation
    # -------------------------------------------------------------------------
    def test_j_concurrent_workload_isolation(self):
        print("\n--- Running Test J: Concurrent Workload Isolation ---")
        results = []

        def task_chat():
            d = model_router.route("Explain quantum computing")
            results.append(("chat", d.model))

        def task_code():
            d = model_router.route("def bubble_sort(arr):")
            results.append(("code", d.model))

        def task_weather():
            d = model_router.route("weather in Tokyo")
            results.append(("weather", d.model))

        t1 = threading.Thread(target=task_chat)
        t2 = threading.Thread(target=task_code)
        t3 = threading.Thread(target=task_weather)

        for t in (t1, t2, t3):
            t.start()
        for t in (t1, t2, t3):
            t.join()

        self.assertEqual(len(results), 3)
        for task_name, model_name in results:
            self.assertEqual(model_name, "qwen3.5:4b")

    # -------------------------------------------------------------------------
    # TEST K: Long Conversation Context Budgeting
    # -------------------------------------------------------------------------
    def test_k_long_conversation_budgeting(self):
        print("\n--- Running Test K: Long Conversation Context Budgeting ---")
        # Build 30 synthetic conversation turns
        synthetic_history = []
        for i in range(30):
            synthetic_history.append({"role": "user", "content": f"Turn {i} question about system architecture."})
            synthetic_history.append({"role": "assistant", "content": f"Turn {i} answer detailing architectural components."})

        # Test internal_chat handles long history gracefully without crash or timeout
        from app import internal_chat
        ans = internal_chat("Give a brief 1-sentence confirmation that you remember our topic.", history=synthetic_history)
        self.assertIsInstance(ans, str)
        self.assertGreater(len(ans), 5)

    # -------------------------------------------------------------------------
    # TEST L: Search Provider Failure Resilience
    # -------------------------------------------------------------------------
    def test_l_search_provider_failure_resilience(self):
        print("\n--- Running Test L: Search Provider Failure Resilience ---")
        async def _run():
            global FORCE_PRIMARY_SEARCH_FAILURE
            try:
                import backend.search_providers.manager as mgr_mod
                mgr_mod.FORCE_PRIMARY_SEARCH_FAILURE = True
                t0 = time.time()
                hits, prov = await search_manager.search("latest science developments", max_results=3, categories="news")
                dur = time.time() - t0
                print(f"Fallback search under primary failure: {dur:.3f}s, provider={prov}, hits={len(hits)}")
                self.assertNotEqual(prov, "SearXNG", "Should successfully fail over to alternative provider")
                self.assertGreater(len(hits), 0, "Alternative provider must return usable hits")
            finally:
                mgr_mod.FORCE_PRIMARY_SEARCH_FAILURE = False
        asyncio.run(_run())

    # -------------------------------------------------------------------------
    # TEST M: Model Health & Router Policy
    # -------------------------------------------------------------------------
    def test_m_model_health_and_policy(self):
        print("\n--- Running Test M: Model Health & Policy ---")
        is_healthy = model_health.check_health()
        self.assertTrue(is_healthy, "Ollama server at 127.0.0.1:11434 must be healthy")
        self.assertTrue(model_health.is_model_available("qwen3.5:4b"))

        # Check performance mode switching
        model_router.set_performance_mode("FAST")
        self.assertEqual(model_router.current_mode, "FAST")
        d_fast = model_router.route("Hello")
        self.assertIn(d_fast.options.get("num_ctx"), (4096, 8192))

        model_router.set_performance_mode("BALANCED")
        self.assertEqual(model_router.current_mode, "BALANCED")

    # -------------------------------------------------------------------------
    # TEST N: Resource Pressure & Hardware Telemetry
    # -------------------------------------------------------------------------
    def test_n_resource_pressure_telemetry(self):
        print("\n--- Running Test N: Resource Pressure & Hardware Telemetry ---")
        snap = performance_monitor.sample_system()
        print(f"Hardware Snapshot: CPU={snap.cpu_percent}%, RAM={snap.ram_used_gb}/{snap.ram_total_gb} GB ({snap.ram_percent}%), GPU={snap.gpu_name}")
        self.assertGreater(snap.ram_total_gb, 8.0, "System RAM total should be ~16 GB")
        self.assertIn("NVIDIA", snap.gpu_name)
        self.assertEqual(snap.vram_total_mb, 6144, "Physical VRAM must be recognized as 6144 MB")

    # -------------------------------------------------------------------------
    # TEST O: Full Regression & Performance Reporting
    # -------------------------------------------------------------------------
    def test_o_performance_summary_and_regression(self):
        print("\n--- Running Test O: Performance Summary Statistics ---")
        stats = performance_monitor.get_summary_statistics()
        print("Performance Rolling Telemetry:")
        print(json.dumps(stats, indent=2))
        self.assertIn("requests_tracked", stats)
        self.assertGreater(stats["requests_tracked"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
