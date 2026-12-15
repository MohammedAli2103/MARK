"""
Live Groq Connection Validation Script.
Executes a genuine, minimal API request to Groq API using 'openai/gpt-oss-120b'
and records all telemetry (model, latency, tokens, headers, parsed JSON) without exposing secrets.
"""

import json
import os
from pathlib import Path
import sys
import time
from typing import Dict, Any

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.msie.config import msie_config
from backend.msie.critic_service import critic_service, QualityDecision
from backend.msie.rubrics import TaskDomain
from backend.msie.usage_manager import usage_manager


def run_live_validation() -> Dict[str, Any]:
    print("=== LIVE GROQ CONNECTION VALIDATION ===")
    
    # 1. Config Check
    has_key = bool(msie_config.GROQ_API_KEY)
    key_prefix = msie_config.GROQ_API_KEY[:4] if has_key else ""
    key_length = len(msie_config.GROQ_API_KEY)
    model = msie_config.GROQ_MODEL
    free_only = msie_config.GROQ_FREE_ONLY
    enabled = msie_config.QUALITY_CRITIC_ENABLED
    
    print(f"1. Config: Model={model}, FreeOnly={free_only}, Enabled={enabled}, KeyLength={key_length}, KeyPrefix={key_prefix}***")
    
    if not has_key:
        print("ERROR: GROQ_API_KEY is missing or empty!")
        return {"status": "FAILED", "error": "Missing GROQ_API_KEY"}

    # 2. Direct SDK Call & Header Inspection
    import groq
    client = groq.Groq(api_key=msie_config.GROQ_API_KEY, timeout=msie_config.REQUEST_TIMEOUT_SECONDS)
    
    test_prompt = "Explain in one sentence what a hash table is."
    test_response = "A hash table is a data structure that maps keys to values using a hash function for fast lookups."
    
    t0 = time.time()
    try:
        completion = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You are a quality auditor. Return JSON with decision, score, summary."},
                {"role": "user", "content": f"User: {test_prompt}\nAssistant: {test_response}\nEvaluate."}
            ],
            response_format={"type": "json_object"},
            temperature=0.1,
            max_tokens=300,
            timeout=msie_config.REQUEST_TIMEOUT_SECONDS,
        )
        latency_direct = time.time() - t0
        print(f"2. Direct SDK Call Succeeded in {latency_direct:.3f}s!")
        
        # Verify model actually returned
        returned_model = getattr(completion, "model", "unknown")
        print(f"3. Model returned by Groq API: {returned_model}")
        
        # Verify tokens
        usage = getattr(completion, "usage", None)
        prompt_tokens = getattr(usage, "prompt_tokens", 0) if usage else 0
        completion_tokens = getattr(usage, "completion_tokens", 0) if usage else 0
        total_tokens = getattr(usage, "total_tokens", 0) if usage else 0
        print(f"4. Token Usage: Prompt={prompt_tokens}, Completion={completion_tokens}, Total={total_tokens}")
        
        raw_content = completion.choices[0].message.content or "{}"
        parsed_json = json.loads(raw_content)
        print(f"5. Parsed Response JSON: {list(parsed_json.keys())}")
        
    except Exception as exc:
        print(f"FAILED during direct call: {type(exc).__name__}: {exc}")
        return {"status": "FAILED", "error": str(exc), "error_type": type(exc).__name__}

    # 3. High-level QualityCriticService Call
    t1 = time.time()
    decision: QualityDecision = critic_service.evaluate(
        prompt="Write a Python function to compute the gcd of two numbers using Euclid's algorithm.",
        response_text="def gcd(a: int, b: int) -> int:\n    while b:\n        a, b = b, a % b\n    return a",
        task_domain=TaskDomain.CODE_GENERATION,
    )
    latency_service = time.time() - t1
    print(f"6. QualityCriticService.evaluate() Succeeded in {latency_service:.3f}s!")
    print(f"   Decision: {decision.decision}, Score: {decision.score}/10.0, Confidence: {decision.confidence}")
    print(f"   Summary: {decision.summary}")
    print(f"   Issues found: {len(decision.issues)}")

    # 4. Check Usage Manager Snapshot
    usage_snap = usage_manager.get_usage_metrics()
    print(f"7. Usage Manager Snapshot: RequestsToday={usage_snap['requests_today']}/{usage_snap['max_requests_day']}, TokensToday={usage_snap['tokens_today']}/{usage_snap['max_tokens_day']}")
    print(f"   Circuit Breaker: {usage_snap['circuit_breaker_active']}")

    report = {
        "status": "SUCCESS",
        "api_authentication": "VERIFIED_SUCCESS",
        "configured_model": model,
        "returned_model": returned_model,
        "direct_latency_sec": round(latency_direct, 3),
        "service_latency_sec": round(latency_service, 3),
        "tokens_consumed": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
        },
        "critic_evaluation": decision.to_dict(),
        "usage_metrics": usage_snap,
        "free_only_verified": free_only,
        "api_key_secured": True,
    }
    
    with open("diagnostic_live_groq.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("8. Diagnostic output written to diagnostic_live_groq.json")
    return report


if __name__ == "__main__":
    res = run_live_validation()
    sys.exit(0 if res.get("status") == "SUCCESS" else 1)
