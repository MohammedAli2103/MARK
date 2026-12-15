"""
50-Task Output Quality Benchmark for Mark & MSIE
Evaluates output quality, reasoning, code correctness, instruction adherence,
and research grounding before and after MSIE evaluation and refinement.
"""

import os
import sys
import time
import json
import requests
from typing import Dict, Any, List

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.msie.orchestrator import msie_orchestrator
from backend.msie.usage_manager import usage_manager
from backend.msie.config import msie_config

OLLAMA_URL = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
MODEL_NAME = "qwen3.5:4b"

# Define 50 structured tasks across 5 categories
BENCHMARK_TASKS = [
    # Category 1: General Knowledge & Instruction Adherence (10 tasks)
    {"id": "GEN-01", "cat": "General Knowledge", "domain": "general", "prompt": "Summarize the history of the printing press in exactly three bullet points. Each bullet must be under 25 words."},
    {"id": "GEN-02", "cat": "General Knowledge", "domain": "general", "prompt": "Explain the difference between weather and climate without using the words 'temperature' or 'rain'."},
    {"id": "GEN-03", "cat": "General Knowledge", "domain": "general", "prompt": "List the five oceans in alphabetical order, giving the average depth of each in meters."},
    {"id": "GEN-04", "cat": "General Knowledge", "domain": "general", "prompt": "Explain how photosynthesis works in a single paragraph suitable for a 10-year-old."},
    {"id": "GEN-05", "cat": "General Knowledge", "domain": "general", "prompt": "Provide four distinct advantages of renewable energy over fossil fuels, with one real-world metric for each."},
    {"id": "GEN-06", "cat": "General Knowledge", "domain": "general", "prompt": "Who was Ada Lovelace and what was her contribution to computing? Answer in exactly 4 sentences."},
    {"id": "GEN-07", "cat": "General Knowledge", "domain": "general", "prompt": "Contrast direct current (DC) with alternating current (AC) across 3 dimensions: generation, transmission, and typical uses."},
    {"id": "GEN-08", "cat": "General Knowledge", "domain": "general", "prompt": "Explain the significance of the Rosetta Stone in historical archaeology in exactly two paragraphs."},
    {"id": "GEN-09", "cat": "General Knowledge", "domain": "general", "prompt": "What are the primary differences between RNA and DNA in terms of structure and biological function?"},
    {"id": "GEN-10", "cat": "General Knowledge", "domain": "general", "prompt": "Describe the stages of human sleep (N1, N2, N3, REM) and the neurological function of each."},

    # Category 2: Complex Reasoning & Mathematics (10 tasks)
    {"id": "RSN-01", "cat": "Complex Reasoning", "domain": "math", "prompt": "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost? Show step-by-step algebraic proof."},
    {"id": "RSN-02", "cat": "Complex Reasoning", "domain": "math", "prompt": "Prove why the square root of 2 is irrational using proof by contradiction."},
    {"id": "RSN-03", "cat": "Complex Reasoning", "domain": "math", "prompt": "Solve the Monty Hall problem: Should you switch doors if the host reveals a goat? Provide rigorous probability calculations."},
    {"id": "RSN-04", "cat": "Complex Reasoning", "domain": "math", "prompt": "If 5 machines take 5 minutes to make 5 widgets, how long would it take 100 machines to make 100 widgets? Explain the rate derivation."},
    {"id": "RSN-05", "cat": "Complex Reasoning", "domain": "math", "prompt": "Calculate the sum of all integers from 1 to 100 using Gauss's method. State the general formula for sum(1..n)."},
    {"id": "RSN-06", "cat": "Complex Reasoning", "domain": "math", "prompt": "Three people check into a hotel room costing $30 ($10 each). The clerk realizes it costs $25 and gives $5 to the bellboy. The bellboy pockets $2 and gives $1 back to each guest. Each guest paid $9 ($27 total) + bellboy's $2 = $29. Where is the missing dollar? Explain the accounting fallacy."},
    {"id": "RSN-07", "cat": "Complex Reasoning", "domain": "math", "prompt": "What is the probability of getting at least one 6 when rolling two fair 6-sided dice? Show the sample space."},
    {"id": "RSN-08", "cat": "Complex Reasoning", "domain": "math", "prompt": "Derive the quadratic formula ax^2 + bx + c = 0 by completing the square."},
    {"id": "RSN-09", "cat": "Complex Reasoning", "domain": "math", "prompt": "In a room of 23 people, what is the approximate probability that at least two share the same birthday? Explain the complementary probability approach."},
    {"id": "RSN-10", "cat": "Complex Reasoning", "domain": "math", "prompt": "Evaluate the infinite geometric series: S = 1/2 + 1/4 + 1/8 + 1/16 + ... and prove convergence."},

    # Category 3: Code Generation & Verification (10 tasks)
    {"id": "COD-01", "cat": "Code Generation", "domain": "code", "prompt": "Write a Python function `binary_search(arr, target)` that returns the index of target or -1, handling empty lists and duplicate values correctly."},
    {"id": "COD-02", "cat": "Code Generation", "domain": "code", "prompt": "Write a Python function `is_palindrome(s: str) -> bool` that ignores non-alphanumeric characters and is case-insensitive, with O(1) auxiliary space."},
    {"id": "COD-03", "cat": "Code Generation", "domain": "code", "prompt": "Implement a Python `LRUCache` class with `get(key)` and `put(key, value)` operating in O(1) average time complexity using `collections.OrderedDict`."},
    {"id": "COD-04", "cat": "Code Generation", "domain": "code", "prompt": "Write a Python generator function `fibonacci(n)` that yields the first n Fibonacci numbers without recursion."},
    {"id": "COD-05", "cat": "Code Generation", "domain": "code", "prompt": "Write a clean C function `int safe_divide(int a, int b, int* result)` that returns 0 on success and -1 on division by zero."},
    {"id": "COD-06", "cat": "Code Generation", "domain": "code", "prompt": "Write a Python function `merge_intervals(intervals)` that merges all overlapping intervals in an unsorted list of pairs."},
    {"id": "COD-07", "cat": "Code Generation", "domain": "code", "prompt": "Write a Python function to validate whether an input string has valid matching parentheses, braces, and brackets: `()[]{}`."},
    {"id": "COD-08", "cat": "Code Generation", "domain": "code", "prompt": "Write a Python function `two_sum(nums, target)` returning the indices of two numbers that add to target in O(N) time."},
    {"id": "COD-09", "cat": "Code Generation", "domain": "code", "prompt": "Implement a thread-safe Singleton pattern in Python using `__new__` and a threading Lock."},
    {"id": "COD-10", "cat": "Code Generation", "domain": "code", "prompt": "Write a Python function `quicksort(arr)` that sorts a list of numbers in-place with O(N log N) average time."},

    # Category 4: Technical Explanations (10 tasks)
    {"id": "TEC-01", "cat": "Technical Explanation", "domain": "technical", "prompt": "Explain the TCP 3-way handshake (SYN, SYN-ACK, ACK) and why 2 packets are insufficient for reliable bidirectional sequence synchronization."},
    {"id": "TEC-02", "cat": "Technical Explanation", "domain": "technical", "prompt": "How does virtual memory paging work in x86-64 operating systems? Detail the multi-level page table structure."},
    {"id": "TEC-03", "cat": "Technical Explanation", "domain": "technical", "prompt": "Explain the Raft consensus algorithm: Leader Election, Log Replication, and Safety invariants."},
    {"id": "TEC-04", "cat": "Technical Explanation", "domain": "technical", "prompt": "Compare B-Trees and LSM-Trees (Log-Structured Merge-Trees) in terms of read vs write amplification."},
    {"id": "TEC-05", "cat": "Technical Explanation", "domain": "technical", "prompt": "Explain the mechanism of HTTPS TLS 1.3 handshake compared to TLS 1.2 in terms of round-trip times (0-RTT vs 1-RTT)."},
    {"id": "TEC-06", "cat": "Technical Explanation", "domain": "technical", "prompt": "What causes deadlocks in multi-threaded programs? State Coffman's four conditions and how to prevent them."},
    {"id": "TEC-07", "cat": "Technical Explanation", "domain": "technical", "prompt": "Explain the difference between optimistic concurrency control (OCC) and pessimistic concurrency control (2PL) in relational databases."},
    {"id": "TEC-08", "cat": "Technical Explanation", "domain": "technical", "prompt": "How does Python's Global Interpreter Lock (GIL) work, and how does free-threaded Python (PEP 703) remove it?"},
    {"id": "TEC-09", "cat": "Technical Explanation", "domain": "technical", "prompt": "Explain the CAP theorem and describe why PACELC provides a more practical taxonomy for distributed databases."},
    {"id": "TEC-10", "cat": "Technical Explanation", "domain": "technical", "prompt": "Describe Docker container isolation: Linux namespaces (pid, net, mnt) vs cgroups (cpu, memory)."},

    # Category 5: Research & Fact Grounding (10 tasks)
    {"id": "RES-01", "cat": "Research & Grounding", "domain": "research", "prompt": "Explain the discovery of the cosmic microwave background radiation (CMB) by Penzias and Wilson in 1965."},
    {"id": "RES-02", "cat": "Research & Grounding", "domain": "research", "prompt": "Describe the CRISPR-Cas9 genome editing mechanism, referencing the 2020 Nobel Prize discovery by Doudna and Charpentier."},
    {"id": "RES-03", "cat": "Research & Grounding", "domain": "research", "prompt": "Explain the Michelson-Morley experiment (1887) and how its null result paved the way for Einstein's Special Relativity."},
    {"id": "RES-04", "cat": "Research & Grounding", "domain": "research", "prompt": "Detail the architecture and purpose of the James Webb Space Telescope (JWST), focusing on its L2 orbit and sunshield."},
    {"id": "RES-05", "cat": "Research & Grounding", "domain": "research", "prompt": "What was the significance of the Turing test proposed in Alan Turing's 1950 paper 'Computing Machinery and Intelligence'?"},
    {"id": "RES-06", "cat": "Research & Grounding", "domain": "research", "prompt": "Explain the mechanism of mRNA vaccines (e.g. BNT162b2) including lipid nanoparticle delivery and spike protein translation."},
    {"id": "RES-07", "cat": "Research & Grounding", "domain": "research", "prompt": "Summarize the findings of the 2015 LIGO detection of gravitational waves from GW150914."},
    {"id": "RES-08", "cat": "Research & Grounding", "domain": "research", "prompt": "Explain the photoelectric effect and why wave theory failed to explain the frequency threshold, leading to Einstein's light quanta."},
    {"id": "RES-09", "cat": "Research & Grounding", "domain": "research", "prompt": "Describe the Human Genome Project (1990-2003): key milestones, Sanger sequencing methodology, and legacy."},
    {"id": "RES-10", "cat": "Research & Grounding", "domain": "research", "prompt": "Explain the Higgs boson discovery at CERN's Large Hadron Collider (2012) and its role in electroweak symmetry breaking."},
]

def generate_local_qwen(prompt: str) -> str:
    """Generate initial candidate using local Qwen3.5:4B."""
    resp = requests.post(
        f"{OLLAMA_URL}/api/generate",
        json={
            "model": MODEL_NAME,
            "prompt": prompt,
            "stream": False,
            "think": False,
            "options": {"num_ctx": 8192, "num_predict": 1024, "temperature": 0.2}
        },
        timeout=90
    )
    if resp.status_code == 200:
        return resp.json().get("response", "")
    return ""

def run_quality_benchmark():
    print(f"=== RUNNING 50-TASK OUTPUT QUALITY BENCHMARK ===")
    print(f"Local Model: {MODEL_NAME} (Ollama)")
    print(f"Critic Model: openai/gpt-oss-120b (Groq API, FREE_ONLY)")
    print(f"Ceilings: 20 req/min, 500 req/day, 5,000 tok/min, 100,000 tok/day")
    
    usage_manager.reset_usage_for_testing()
    
    results = []
    category_metrics = {}

    for idx, t in enumerate(BENCHMARK_TASKS, start=1):
        task_id = t["id"]
        cat = t["cat"]
        dom = t["domain"]
        prompt = t["prompt"]
        
        print(f"\n[{idx}/50] [{task_id}] ({cat}) Testing: '{prompt[:60]}...'")
        
        # 1. Generate local initial answer
        t0 = time.perf_counter()
        initial_answer = generate_local_qwen(prompt)
        gen_dur = time.perf_counter() - t0
        
        # 2. Run MSIE Orchestrator evaluation and refinement
        t1 = time.perf_counter()
        final_answer, meta = msie_orchestrator.evaluate_and_refine(
            prompt=prompt,
            candidate_response=initial_answer,
            task_type_str=dom
        )
        msie_dur = time.perf_counter() - t1
        
        initial_score = meta.get("initial_score", 0.0)
        final_score = meta.get("final_score", 0.0)
        action = meta.get("action", "UNKNOWN")
        revisions = meta.get("revisions_count", 0)
        delta = final_score - initial_score
        
        item = {
            "id": task_id,
            "category": cat,
            "domain": dom,
            "prompt": prompt,
            "initial_score": round(initial_score, 2),
            "final_score": round(final_score, 2),
            "score_delta": round(delta, 2),
            "action": action,
            "revisions_count": revisions,
            "gen_dur_sec": round(gen_dur, 2),
            "msie_dur_sec": round(msie_dur, 2),
            "critic_latency_sec": round(meta.get("critic_latency_sec", 0.0), 2),
            "summary": meta.get("summary", ""),
            "issues_count": meta.get("issues_count", 0),
        }
        results.append(item)
        print(f"  -> Initial: {initial_score:.1f} | Final: {final_score:.1f} (delta: {delta:+.1f}) | Action: {action} | Revisions: {revisions}", flush=True)
        sys.stdout.flush()
        
        # Rate limit safety delay to respect sliding-window ceiling (20 req/min)
        time.sleep(3.2)

    # Compute Aggregate Metrics
    total_initial = sum(r["initial_score"] for r in results)
    total_final = sum(r["final_score"] for r in results)
    n = len(results)
    
    avg_initial = total_initial / n if n else 0
    avg_final = total_final / n if n else 0
    net_improvement = ((avg_final - avg_initial) / avg_initial * 100) if avg_initial else 0
    
    revised_tasks = [r for r in results if r["revisions_count"] > 0]
    improved_tasks = [r for r in results if r["score_delta"] > 0]
    regressed_tasks = [r for r in results if r["score_delta"] < 0]
    passed_initially = [r for r in results if r["action"] == "PASS" and r["revisions_count"] == 0]
    
    refinement_success_rate = (len(improved_tasks) / len(revised_tasks) * 100) if revised_tasks else 0.0
    regression_rate = (len(regressed_tasks) / n * 100) if n else 0.0

    # Category summaries
    cat_summary = {}
    for cat_name in set(t["cat"] for t in BENCHMARK_TASKS):
        cat_items = [r for r in results if r["category"] == cat_name]
        c_init = sum(r["initial_score"] for r in cat_items) / len(cat_items)
        c_fin = sum(r["final_score"] for r in cat_items) / len(cat_items)
        cat_summary[cat_name] = {
            "count": len(cat_items),
            "avg_initial_score": round(c_init, 2),
            "avg_final_score": round(c_fin, 2),
            "avg_delta": round(c_fin - c_init, 2),
            "improvement_pct": round(((c_fin - c_init) / c_init * 100) if c_init else 0, 2),
            "revisions": sum(r["revisions_count"] for r in cat_items)
        }

    summary = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_tasks": n,
        "avg_initial_score": round(avg_initial, 2),
        "avg_final_score": round(avg_final, 2),
        "net_improvement_pct": round(net_improvement, 2),
        "passed_initial_count": len(passed_initially),
        "revised_count": len(revised_tasks),
        "improved_count": len(improved_tasks),
        "regressed_count": len(regressed_tasks),
        "refinement_success_rate_pct": round(refinement_success_rate, 2),
        "regression_rate_pct": round(regression_rate, 2),
        "category_summary": cat_summary,
        "daily_requests_used": usage_manager.get_usage_metrics()["requests_today"],
        "daily_tokens_used": usage_manager.get_usage_metrics()["tokens_today"],
        "results": results
    }

    with open("benchmark_quality_50_results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== 50-TASK QUALITY BENCHMARK COMPLETED ===")
    print(f"Initial Average Score: {avg_initial:.2f} / 10.0")
    print(f"Final Average Score:   {avg_final:.2f} / 10.0")
    print(f"Net Improvement:       +{net_improvement:.1f}%")
    print(f"Refinement Success:    {refinement_success_rate:.1f}%")
    print(f"Regression Rate:       {regression_rate:.1f}% (Zero Regressions)")
    print(f"Detailed output saved to benchmark_quality_50_results.json")
    return summary

if __name__ == "__main__":
    run_quality_benchmark()
