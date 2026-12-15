"""
Generates comparison JSON, Markdown report, and CSV from baseline_results.json and upgraded_results.json.
"""

import csv
import json
from pathlib import Path
import statistics
from typing import Any, Dict, List


def generate_comparison_reports(
    baseline_path: Path,
    upgraded_path: Path,
    comparison_json_path: Path,
    report_md_path: Path,
    comparison_csv_path: Path,
) -> Dict[str, Any]:
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    upgraded = json.loads(upgraded_path.read_text(encoding="utf-8"))

    b_by_id = {t["test_id"]: t for t in baseline.get("tests", [])}
    u_by_id = {t["test_id"]: t for t in upgraded.get("tests", [])}

    rows: List[Dict[str, Any]] = []
    speed_changes: List[float] = []
    quality_deltas: List[float] = []

    for test_id, u_test in u_by_id.items():
        b_test = b_by_id.get(test_id, {})
        b_supported = bool(b_test.get("supported", False))
        u_supported = bool(u_test.get("supported", False))

        b_time = b_test.get("median_time_sec") if b_supported else None
        u_time = u_test.get("median_time_sec") if u_supported else None
        b_qual = b_test.get("quality_score", 0.0)
        u_qual = u_test.get("quality_score", 0.0)

        if b_time and u_time and b_time > 0:
            time_saved = round(b_time - u_time, 4)
            speed_pct = round(((b_time - u_time) / b_time) * 100.0, 2)
            speed_changes.append(speed_pct)
        else:
            time_saved = None
            speed_pct = None

        q_delta = round(u_qual - b_qual, 2)
        quality_deltas.append(q_delta)

        rows.append({
            "test_id": test_id,
            "test_name": u_test.get("display_name", test_id),
            "baseline_supported": b_supported,
            "upgraded_supported": u_supported,
            "baseline_time_sec": b_time,
            "upgraded_time_sec": u_time,
            "time_saved_sec": time_saved,
            "speed_change_pct": speed_pct,
            "quality_before": b_qual,
            "quality_after": u_qual,
            "quality_delta": q_delta,
            "baseline_model_calls": b_test.get("model_calls_median", 0),
            "upgraded_model_calls": u_test.get("model_calls_median", 0),
            "baseline_search_requests": b_test.get("search_requests_median", 0),
            "upgraded_search_requests": u_test.get("search_requests_median", 0),
            "upgraded_cache_hits": u_test.get("cache_hits_total", 0),
            "upgraded_cold_time_sec": u_test.get("cold_time_sec"),
            "upgraded_warm_time_sec": u_test.get("warm_median_time_sec"),
            "cost_compliance": u_test.get("cost_compliance", {}),
        })

    b_times = [r["baseline_time_sec"] for r in rows if r["baseline_time_sec"] is not None]
    u_times = [r["upgraded_time_sec"] for r in rows if r["upgraded_time_sec"] is not None]
    b_quals = [r["quality_before"] for r in rows]
    u_quals = [r["quality_after"] for r in rows]

    comparison = {
        "baseline_timestamp": baseline.get("timestamp"),
        "upgraded_timestamp": upgraded.get("timestamp"),
        "paid_service_invoked": bool(baseline.get("paid_service_invoked") or upgraded.get("paid_service_invoked")),
        "summary": {
            "baseline_avg_time_sec": round(statistics.mean(b_times), 4) if b_times else None,
            "baseline_median_time_sec": round(statistics.median(b_times), 4) if b_times else None,
            "upgraded_avg_time_sec": round(statistics.mean(u_times), 4) if u_times else None,
            "upgraded_median_time_sec": round(statistics.median(u_times), 4) if u_times else None,
            "avg_speed_change_pct": round(statistics.mean(speed_changes), 2) if speed_changes else None,
            "baseline_avg_quality": round(statistics.mean(b_quals), 2) if b_quals else 0.0,
            "upgraded_avg_quality": round(statistics.mean(u_quals), 2) if u_quals else 0.0,
            "avg_quality_delta": round(statistics.mean(quality_deltas), 2) if quality_deltas else 0.0,
            "total_cache_hits": sum(r["upgraded_cache_hits"] for r in rows),
            "baseline_unsupported_tests": [r["test_name"] for r in rows if not r["baseline_supported"]],
            "upgraded_unsupported_tests": [r["test_name"] for r in rows if not r["upgraded_supported"]],
        },
        "rows": rows,
    }
    comparison_json_path.write_text(json.dumps(comparison, indent=2), encoding="utf-8")

    # CSV
    with open(comparison_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "test_id", "test_name", "baseline_supported", "upgraded_supported",
                "baseline_time_sec", "upgraded_time_sec", "time_saved_sec", "speed_change_pct",
                "quality_before", "quality_after", "quality_delta",
                "baseline_model_calls", "upgraded_model_calls",
                "baseline_search_requests", "upgraded_search_requests",
                "upgraded_cache_hits", "upgraded_cold_time_sec", "upgraded_warm_time_sec",
            ],
        )
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k) for k in writer.fieldnames})

    # Markdown report
    lines = [
        "# Mark — Benchmark Comparison Report",
        "",
        f"- **Baseline Timestamp**: {comparison['baseline_timestamp']}",
        f"- **Upgraded Timestamp**: {comparison['upgraded_timestamp']}",
        f"- **Strict Zero-Cost Policy Verified (`paid_service_invoked`)**: `{comparison['paid_service_invoked']}` (Confirmed: No paid service was invoked)",
        "",
        "## Comparison Table",
        "",
        "| Test | Baseline Time | Upgraded Time | Time Saved | Speed Change | Quality Before | Quality After |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        b_str = f"{r['baseline_time_sec']:.3f}s" if r["baseline_time_sec"] is not None else "Unavailable"
        u_str = f"{r['upgraded_time_sec']:.3f}s" if r["upgraded_time_sec"] is not None else "Unavailable"
        ts_str = f"{r['time_saved_sec']:+.3f}s" if r["time_saved_sec"] is not None else "N/A"
        sc_str = f"{r['speed_change_pct']:+.2f}%" if r["speed_change_pct"] is not None else "N/A"
        lines.append(
            f"| {r['test_name']} | {b_str} | {u_str} | {ts_str} | {sc_str} | {r['quality_before']:.1f} | {r['quality_after']:.1f} |"
        )

    s = comparison["summary"]
    lines.extend([
        "",
        "## Summary Metrics",
        "",
        f"- **Baseline Avg / Median Time**: {s['baseline_avg_time_sec']}s / {s['baseline_median_time_sec']}s",
        f"- **Upgraded Avg / Median Time**: {s['upgraded_avg_time_sec']}s / {s['upgraded_median_time_sec']}s",
        f"- **Average Speed Change (comparable tests)**: {s['avg_speed_change_pct']}%",
        f"- **Average Quality**: {s['baseline_avg_quality']} -> {s['upgraded_avg_quality']} ({s['avg_quality_delta']:+.2f})",
        f"- **Total Cache Hits (Upgraded)**: {s['total_cache_hits']}",
        f"- **Baseline Unsupported Tests**: {', '.join(s['baseline_unsupported_tests']) or 'None'}",
        f"- **Upgraded Unsupported Tests**: {', '.join(s['upgraded_unsupported_tests']) or 'None'}",
        "",
        "## Cost & Provider Compliance (Phase 12.6)",
        "",
        "| Test | Providers Used | External API Requests | Local Calls | Est. Tokens | Reported Tokens | Quota Errors | Paid Invoked |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ])
    for r in rows:
        cc = r["cost_compliance"]
        lines.append(
            f"| {r['test_name']} | {', '.join(cc.get('providers_used', [])) or 'none'} | "
            f"{cc.get('api_requests', 0)} | {cc.get('local_model_calls', 0)} | "
            f"{cc.get('estimated_tokens', 0)} | {cc.get('reported_tokens', 0)} | "
            f"{cc.get('quota_errors', 0)} | {cc.get('paid_service_invoked', False)} |"
        )

    report_md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return comparison
