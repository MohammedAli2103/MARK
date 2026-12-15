"""
Benchmark Performance Script for Mark & MSIE
Measures generation speed, context profiles, latencies, resource utilization (RAM/VRAM),
and pipeline stages before and after optimizations.
"""

import os
import sys
import time
import json
import psutil
import requests
from typing import Dict, Any, List

# Ensure project root is in sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.msie.config import msie_config
from backend.msie.usage_manager import usage_manager
from backend.msie.orchestrator import msie_orchestrator
from backend.model_router import model_registry

OLLAMA_URL = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
MODEL_NAME = "qwen3.5:4b"

def get_gpu_memory():
    """Query NVIDIA GPU VRAM usage if available."""
    try:
        import subprocess
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,nounits,noheader"],
            capture_output=True, text=True, timeout=3
        )
        if res.returncode == 0:
            used, total = res.stdout.strip().split(",")
            return float(used.strip()), float(total.strip())
    except Exception:
        pass
    return 0.0, 0.0

def get_system_ram():
    """Get system RAM usage in MB."""
    vm = psutil.virtual_memory()
    return vm.used / (1024 * 1024), vm.total / (1024 * 1024)

def benchmark_ollama_profile(profile_name: str, context_len: int, max_tokens: int, prompt: str) -> Dict[str, Any]:
    """Benchmark local Ollama generation under specific context profile."""
    url = f"{OLLAMA_URL}/api/generate"
    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False,
        "options": {
            "num_ctx": context_len,
            "num_predict": max_tokens,
            "temperature": 0.2,
        },
        "keep_alive": "15m"
    }

    ram_start, _ = get_system_ram()
    vram_start, _ = get_gpu_memory()

    t0 = time.perf_counter()
    resp = requests.post(url, json=payload, timeout=180)
    dur = time.perf_counter() - t0

    ram_end, _ = get_system_ram()
    vram_end, _ = get_gpu_memory()

    if resp.status_code != 200:
        return {"error": f"Ollama HTTP {resp.status_code}: {resp.text}"}

    data = resp.json()
    eval_count = data.get("eval_count", 0)
    eval_dur_ns = data.get("eval_duration", 1)
    prompt_eval_count = data.get("prompt_eval_count", 0)
    prompt_eval_dur_ns = data.get("prompt_eval_duration", 1)
    total_dur_ns = data.get("total_duration", 1)

    tps = (eval_count / (eval_dur_ns / 1e9)) if eval_dur_ns > 0 else 0.0
    prompt_tps = (prompt_eval_count / (prompt_eval_dur_ns / 1e9)) if prompt_eval_dur_ns > 0 else 0.0
    ttft_sec = prompt_eval_dur_ns / 1e9

    return {
        "profile": profile_name,
        "num_ctx": context_len,
        "num_predict": max_tokens,
        "prompt_tokens": prompt_eval_count,
        "completion_tokens": eval_count,
        "ttft_sec": round(ttft_sec, 4),
        "tps": round(tps, 2),
        "prompt_tps": round(prompt_tps, 2),
        "total_wall_sec": round(dur, 4),
        "reported_total_sec": round(total_dur_ns / 1e9, 4),
        "ram_used_mb": round(ram_end, 1),
        "vram_used_mb": round(vram_end, 1),
    }

def benchmark_msie_pipeline(prompt: str, domain: str = "general") -> Dict[str, Any]:
    """Benchmark full MSIE pipeline: initial Qwen gen -> Groq Critic eval -> refinement (if any)."""
    # 1. Measure initial Qwen generation
    t0 = time.perf_counter()
    ollama_resp = requests.post(
        f"{OLLAMA_URL}/api/generate",
        json={"model": MODEL_NAME, "prompt": prompt, "stream": False, "think": False, "options": {"num_ctx": 8192, "num_predict": 1024}},
        timeout=90
    )
    qwen_dur = time.perf_counter() - t0
    initial_text = ollama_resp.json().get("response", "") if ollama_resp.status_code == 200 else ""

    # 2. Measure MSIE evaluation & refinement
    t1 = time.perf_counter()
    final_text, msie_meta = msie_orchestrator.evaluate_and_refine(
        prompt=prompt,
        candidate_response=initial_text,
        task_type_str=domain
    )
    msie_dur = time.perf_counter() - t1

    total_pipeline_dur = qwen_dur + msie_dur
    critic_eval_sec = msie_meta.get("critic_latency_sec", 0.0)
    total_msie_sec = msie_meta.get("total_msie_latency_sec", msie_dur)
    refine_sec = max(0.0, total_msie_sec - critic_eval_sec)

    return {
        "qwen_initial_sec": round(qwen_dur, 4),
        "critic_latency_sec": round(critic_eval_sec, 4),
        "refinement_latency_sec": round(refine_sec, 4),
        "msie_total_sec": round(total_msie_sec, 4),
        "total_pipeline_sec": round(total_pipeline_dur, 4),
        "action": msie_meta.get("action", "UNKNOWN"),
        "initial_score": msie_meta.get("initial_score", 0.0),
        "final_score": msie_meta.get("final_score", 0.0),
        "revisions_count": msie_meta.get("revisions_count", 0),
    }

def benchmark_streaming(prompt: str) -> Dict[str, Any]:
    """Measure streaming Time-to-First-Token and inter-token latencies."""
    url = f"{OLLAMA_URL}/api/generate"
    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": True,
        "options": {"num_ctx": 8192, "num_predict": 256}
    }
    t0 = time.perf_counter()
    resp = requests.post(url, json=payload, stream=True, timeout=60)
    first_token_time = None
    token_times = []
    tokens = []

    last_t = t0
    for line in resp.iter_lines():
        if not line:
            continue
        now = time.perf_counter()
        try:
            chunk = json.loads(line.decode("utf-8"))
            tok = chunk.get("response", "") or chunk.get("thinking", "")
            if tok:
                if first_token_time is None:
                    first_token_time = now - t0
                else:
                    token_times.append(now - last_t)
                last_t = now
                tokens.append(tok)
            if chunk.get("done", False):
                break
        except Exception:
            pass

    total_stream_dur = time.perf_counter() - t0
    avg_inter_token_ms = (sum(token_times) / len(token_times) * 1000) if token_times else 0.0

    return {
        "stream_ttft_sec": round(first_token_time or 0.0, 4),
        "total_tokens": len(tokens),
        "avg_inter_token_ms": round(avg_inter_token_ms, 2),
        "streaming_total_sec": round(total_stream_dur, 4),
        "streaming_tps": round(len(tokens) / total_stream_dur, 2) if total_stream_dur > 0 else 0.0
    }

def run_full_benchmark():
    print("=== STARTING MARK PERFORMANCE BENCHMARK ===")
    
    # 1. Warm up
    print("Warming up model...")
    try:
        requests.post(f"{OLLAMA_URL}/api/generate", json={"model": MODEL_NAME, "prompt": "Hi", "stream": False, "keep_alive": "15m"}, timeout=60)
    except Exception:
        pass
    time.sleep(1)

    # 2. Context Profiles Benchmarks
    profiles_to_test = [
        ("FAST", 8192, 400, "Explain in detail the mathematical derivation of gradient descent optimization with momentum."),
        ("BALANCED", 16384, 1024, "Provide a comprehensive comparative architecture analysis between PostgreSQL and Redis, covering storage engine, locking mechanisms, persistence models, and memory layouts."),
        ("QUALITY", 24576, 1024, "Write an in-depth technical guide explaining how modern Linux kernel virtual memory managers implement page tables, TLB shootdown, dirty bit tracking, and copy-on-write page faults."),
        ("EXPERIMENTAL", 32768, 1024, "Draft a full technical whitepaper describing an end-to-end event-driven microservices architecture using Apache Kafka, event sourcing, CQRS, and idempotent consumer patterns with code examples.")
    ]

    profile_results = []
    for name, ctx, max_tok, pr in profiles_to_test:
        print(f"Benchmarking Profile: {name} (ctx={ctx}, max_tok={max_tok})...")
        res = benchmark_ollama_profile(name, ctx, max_tok, pr)
        print(f"  -> TPS: {res.get('tps')}, TTFT: {res.get('ttft_sec')}s, Total: {res.get('total_wall_sec')}s, VRAM: {res.get('vram_used_mb')}MB")
        profile_results.append(res)
        time.sleep(1)

    # 3. MSIE Pipeline Latency Benchmark
    print("\nBenchmarking MSIE Pipeline (Initial Gen + Live Groq Critic + Refinement)...")
    usage_manager.reset_usage_for_testing()
    test_prompts = [
        ("Explain the difference between TCP and UDP with three real-world examples each.", "general"),
        ("Write a Python function to find all anagram pairs in a list of words with O(N*K) complexity.", "code"),
    ]
    pipeline_results = []
    for pr, dom in test_prompts:
        print(f"Testing MSIE prompt: '{pr[:50]}...' (domain={dom})")
        res = benchmark_msie_pipeline(pr, dom)
        print(f"  -> Qwen: {res['qwen_initial_sec']}s, Critic: {res['critic_latency_sec']}s, Action: {res['action']}, Final Score: {res['final_score']}")
        pipeline_results.append(res)
        time.sleep(2)

    # 4. Streaming UX Benchmark
    print("\nBenchmarking Streaming Performance...")
    stream_res = benchmark_streaming("Describe the life cycle of a star from stellar nebula to supernova.")
    print(f"  -> Stream TTFT: {stream_res['stream_ttft_sec']}s, Inter-token: {stream_res['avg_inter_token_ms']}ms, TPS: {stream_res['streaming_tps']}")

    # Save results
    output = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hardware": {
            "gpu": "NVIDIA RTX 3050 Laptop GPU (6GB VRAM)",
            "cpu": "Intel Core i5 13th Gen",
            "ram": "16GB DDR5"
        },
        "model": MODEL_NAME,
        "profiles": profile_results,
        "msie_pipeline": pipeline_results,
        "streaming": stream_res
    }

    with open("benchmark_performance_results.json", "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print("\nBenchmark completed. Results written to benchmark_performance_results.json")
    return output

if __name__ == "__main__":
    run_full_benchmark()
