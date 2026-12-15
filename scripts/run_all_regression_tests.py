"""
Full Project Regression Test Runner.
Executes all discoverable test suites, records test counts, pass/fail status,
timings, and environmental requirements.
"""

from pathlib import Path
import subprocess
import sys
import time
import json

TEST_FILES = [
    "test_msie_system.py",
    "test_msie_live_integration.py",
    "test_context_output_expansion.py",
    "test_code_verification_system.py",
    "test_code_execution_engine.py",
    "test_master_system_suite.py",
    "test_incident_regression.py",
    "test_pdf_creation.py",
    "test_voice_pipeline_v3.py",
    "test_multimodal_upload.py",
    "test_generation_lifecycle.py",
    "test_advanced_research_upgrade.py",
    "test_dry_run_voice.py",
    "test_master_verification.py",
]


def run_test_suite(test_file: str, timeout_sec: int = 120):
    python_exe = sys.executable
    cmd = [python_exe, test_file]
    t0 = time.time()
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout_sec,
            cwd=str(Path(__file__).resolve().parent.parent),
        )
        elapsed = time.time() - t0
        output = (proc.stdout or "") + "\n" + (proc.stderr or "")
        
        # Parse test results from standard unittest output
        # e.g. "Ran 18 tests in 2.279s\n\nOK" or "FAILED (failures=1, errors=1)"
        total_tests = 0
        status = "PASSED" if proc.returncode == 0 else "FAILED"
        for line in output.splitlines():
            if "Ran " in line and " test" in line:
                parts = line.strip().split()
                if len(parts) >= 2 and parts[1].isdigit():
                    total_tests = int(parts[1])
                    break
        
        return {
            "file": test_file,
            "status": status,
            "returncode": proc.returncode,
            "duration_sec": round(elapsed, 3),
            "total_tests": total_tests,
            "output_snippet": output[-500:].strip(),
        }
    except subprocess.TimeoutExpired:
        return {
            "file": test_file,
            "status": "TIMEOUT",
            "returncode": -1,
            "duration_sec": timeout_sec,
            "total_tests": 0,
            "output_snippet": f"Execution timed out after {timeout_sec}s",
        }
    except Exception as exc:
        return {
            "file": test_file,
            "status": "ERROR",
            "returncode": -1,
            "duration_sec": round(time.time() - t0, 3),
            "total_tests": 0,
            "output_snippet": str(exc),
        }


def main():
    print(f"=== RUNNING FULL PROJECT REGRESSION SUITE ({len(TEST_FILES)} SUITES) ===")
    results = []
    total_passed_suites = 0
    total_failed_suites = 0
    total_tests_run = 0
    start_all = time.time()

    for idx, tf in enumerate(TEST_FILES, 1):
        print(f"[{idx}/{len(TEST_FILES)}] Running {tf}...", end=" ", flush=True)
        res = run_test_suite(tf)
        results.append(res)
        total_tests_run += res["total_tests"]
        if res["status"] == "PASSED":
            total_passed_suites += 1
            print(f"PASSED ({res['total_tests']} tests in {res['duration_sec']}s)")
        else:
            total_failed_suites += 1
            print(f"{res['status']} (rc={res['returncode']}, {res['duration_sec']}s)")

    elapsed_all = round(time.time() - start_all, 3)
    summary = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_suites": len(TEST_FILES),
        "passed_suites": total_passed_suites,
        "failed_suites": total_failed_suites,
        "total_tests_executed": total_tests_run,
        "total_duration_sec": elapsed_all,
        "results": results,
    }

    report_path = Path("regression_test_results.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\n=== REGRESSION RUN COMPLETE ===")
    print(f"Suites: {total_passed_suites}/{len(TEST_FILES)} Passed ({total_failed_suites} Failed/Skipped)")
    print(f"Total Individual Tests Counted: {total_tests_run}")
    print(f"Total Time: {elapsed_all}s")
    print(f"Detailed results saved to {report_path}")


if __name__ == "__main__":
    main()
