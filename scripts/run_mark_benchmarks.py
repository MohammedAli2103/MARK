"""
CLI Entrypoint for running Mark's 10-Test Benchmark Suite and generating comparison reports.
Usage:
  python scripts/run_mark_benchmarks.py --mode baseline --iterations 2
  python scripts/run_mark_benchmarks.py --mode upgraded --iterations 2 --compare
"""

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.benchmarks.suite import BenchmarkRunner
from backend.benchmarks.reporter import generate_comparison_reports


def main():
    parser = argparse.ArgumentParser(description="Run Mark 10-test benchmark suite")
    parser.add_argument("--mode", choices=["baseline", "upgraded"], required=True)
    parser.add_argument("--iterations", type=int, default=2)
    parser.add_argument("--no-external-judge", action="store_true")
    parser.add_argument("--tests", nargs="*", default=None)
    parser.add_argument("--compare", action="store_true")
    args = parser.parse_args()

    out_file = PROJECT_ROOT / (f"{args.mode}_results.json")
    runner = BenchmarkRunner(
        mode=args.mode,
        iterations=args.iterations,
        use_external_judge=not args.no_external_judge,
    )
    runner.run(output_path=out_file, test_filter=args.tests)

    if args.compare:
        b_path = PROJECT_ROOT / "baseline_results.json"
        u_path = PROJECT_ROOT / "upgraded_results.json"
        if b_path.is_file() and u_path.is_file():
            generate_comparison_reports(
                baseline_path=b_path,
                upgraded_path=u_path,
                comparison_json_path=PROJECT_ROOT / "benchmark_comparison.json",
                report_md_path=PROJECT_ROOT / "benchmark_report.md",
                comparison_csv_path=PROJECT_ROOT / "benchmark_comparison.csv",
            )
            print("[Benchmark] Comparison artifacts generated successfully.")


if __name__ == "__main__":
    main()
