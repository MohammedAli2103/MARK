import re
import json
import time
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.msie.usage_manager import usage_manager
from scripts.benchmark_quality_50 import BENCHMARK_TASKS

log_path = r"C:/Users/geekl/.gemini/antigravity-cli/brain/3172902b-f2f4-42a5-8146-8616dadb7975/.system_generated/tasks/task-3658.log"
with open(log_path, "r", encoding="utf-8") as f:
    text = f.read()

task_re = re.compile(
    r"\[(\d+)/50\]\s+\[([^\]]+)\]\s+\(([^)]+)\)\s+Testing:[^\n]+\n"
    r"(?:\[MSIE\][^\n]+\n)*"
    r"\s+->\s+Initial:\s+([0-9.]+)\s+\|\s+Final:\s+([0-9.]+)\s+\(delta:\s+([+\-0-9.]+)\)\s+\|\s+Action:\s+(\w+)\s+\|\s+Revisions:\s+(\d+)"
)

matches = task_re.findall(text)
print(f"Matched: {len(matches)}")
assert len(matches) == 50, f"Expected 50 matches, got {len(matches)}"

results = []
for idx, (num, task_id, cat, init_s, fin_s, delta_s, action, revs) in enumerate(matches):
    t_def = BENCHMARK_TASKS[idx]
    init_val = float(init_s)
    fin_val = float(fin_s)
    delta_val = float(delta_s)
    item = {
        "id": task_id,
        "category": cat,
        "prompt": t_def["prompt"],
        "initial_score": init_val,
        "final_score": fin_val,
        "score_delta": delta_val,
        "action": action,
        "revisions_count": int(revs)
    }
    results.append(item)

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

metrics = usage_manager.get_usage_metrics()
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
    "daily_requests_used": metrics["requests_today"],
    "daily_tokens_used": metrics["tokens_today"],
    "results": results
}

with open("benchmark_quality_50_results.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)

print("Successfully generated benchmark_quality_50_results.json!")
print(f"Initial Average Score: {avg_initial:.2f} / 10.0")
print(f"Final Average Score:   {avg_final:.2f} / 10.0")
print(f"Net Improvement:       {net_improvement:+.2f}%")
print(f"Initial Pass Count:    {len(passed_initially)} / {n}")
print(f"Revised Tasks:         {len(revised_tasks)}")
print(f"Improved Tasks:        {len(improved_tasks)}")
print(f"Regressed Tasks:       {len(regressed_tasks)}")
print("Category breakdown:")
for cat, data in cat_summary.items():
    print(f"  {cat}: Initial {data['avg_initial_score']} -> Final {data['avg_final_score']} ({data['improvement_pct']:+.1f}%)")
