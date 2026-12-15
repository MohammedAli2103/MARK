import json
import os

with open("benchmark_quality_50_results.json", "r", encoding="utf-8") as f:
    data = json.load(f)

results = data["results"]
print(f"Total tasks in benchmark: {len(results)}")

actions = {}
categories = {}

for r in results:
    a = r["action"]
    actions[a] = actions.get(a, 0) + 1
    cat = r["category"]
    if cat not in categories:
        categories[cat] = {"count": 0, "pass": 0, "revise": 0, "inconclusive": 0, "regressed": 0, "sum_init": 0.0, "sum_final": 0.0}
    categories[cat]["count"] += 1
    categories[cat]["sum_init"] += r["initial_score"]
    categories[cat]["sum_final"] += r["final_score"]
    if a == "PASS":
        categories[cat]["pass"] += 1
    elif a == "REVISE":
        categories[cat]["revise"] += 1
    elif a == "INCONCLUSIVE":
        categories[cat]["inconclusive"] += 1
    if r["score_delta"] < 0:
        categories[cat]["regressed"] += 1

print("\n--- ACTION BREAKDOWN ---")
for a, cnt in sorted(actions.items()):
    print(f"  {a:15s}: {cnt:2d} ({cnt/len(results)*100:5.1f}%)")

print("\n--- CATEGORY BREAKDOWN ---")
for cat, stats in categories.items():
    avg_init = stats["sum_init"] / stats["count"]
    avg_fin = stats["sum_final"] / stats["count"]
    delta = avg_fin - avg_init
    print(f"  {cat:22s} | N={stats['count']} | Init: {avg_init:.2f} | Fin: {avg_fin:.2f} (delta: {delta:+.2f}) | Pass: {stats['pass']:2d} | Rev: {stats['revise']:2d} | Inconc: {stats['inconclusive']:2d} | Regr: {stats['regressed']:2d}")

print("\n--- TASKS WITH SCORE DECREASE (REGRESSIONS) ---")
regressed = [r for r in results if r["score_delta"] < 0]
for r in regressed:
    print(f"  Task: {r['id']} ({r['category']})")
    print(f"    Prompt: {r['prompt']}")
    print(f"    Initial Score: {r['initial_score']} | Final Score: {r['final_score']} (Delta: {r['score_delta']})")
    print(f"    Action: {r['action']} | Revisions: {r['revisions_count']}")

print("\n--- REVISED TASKS (revisions_count > 0 or action == 'REVISE') ---")
revised = [r for r in results if r["revisions_count"] > 0 or r["action"] == "REVISE"]
for r in revised:
    print(f"  {r['id']:8s} ({r['category']:22s}) | Action: {r['action']:10s} | Init: {r['initial_score']:.1f} | Fin: {r['final_score']:.1f} (delta: {r['score_delta']:+.1f}) | Revs: {r['revisions_count']}")

print("\n--- INCONCLUSIVE TASKS (16/50) ---")
inconc = [r for r in results if r["action"] == "INCONCLUSIVE"]
for r in inconc:
    print(f"  {r['id']:8s} ({r['category']:22s}) | Init: {r['initial_score']:.1f} | Fin: {r['final_score']:.1f} | Prompt: {r['prompt'][:70]}...")


print("\n--- REVISED TASK DETAILS & SUMMARIES ---")
for r in data["results"]:
    if r["action"] == "REVISE":
        print(f"\n[{r['id']}] {r['category']} | Init: {r['initial_score']} | Fin: {r['final_score']} | Revs: {r['revisions_count']}")
        print(f"  Summary: {r.get('summary', '')}")
        print(f"  Issues Count: {r.get('issues_count', 0)}")
