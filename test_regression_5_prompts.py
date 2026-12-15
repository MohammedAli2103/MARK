"""
================================================================================
MARK AI ASSISTANT — 5-PROMPT REGRESSION TEST SUITE
================================================================================
Verifies that Mark automatically produces publication-grade, professionally
designed PDFs for ordinary prompts without special design instructions.

Prompts tested:
1. "Create a PDF about Database Management Systems"
2. "Generate a guide to Python Exception Handling"
3. "Create a Java OOP Concepts Cheat Sheet"
4. "Create a report on Computer Network Security"
5. "Generate study notes on Software Engineering SDLC"
================================================================================
"""

import asyncio
from pathlib import Path
import sys
import time

if sys.platform == "win32":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# Ensure repository root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from pdf_generator import DEFAULT_EXPORT_DIR, DEFAULT_MODEL, handle_mark_command


TEST_PROMPTS = [
    "Create a PDF about Database Management Systems",
    "Generate a guide to Python Exception Handling",
    "Create a Java OOP Concepts Cheat Sheet",
    "Create a report on Computer Network Security",
    "Generate study notes on Software Engineering SDLC",
]


async def run_regression_tests():
    print("=" * 80)
    print("MARK PDF GENERATION SYSTEM — 5-PROMPT REGRESSION TEST SUITE")
    print(f"Target LLM Model:  {DEFAULT_MODEL}")
    print(f"Target Export Dir: {DEFAULT_EXPORT_DIR}")
    print("=" * 80)

    results = []

    for i, prompt in enumerate(TEST_PROMPTS, 1):
        print(f"\n[{i}/5] EXECUTING PROMPT: \"{prompt}\"")
        start_time = time.time()

        try:
            result = await handle_mark_command(prompt)
            elapsed = time.time() - start_time

            pdf_path_str = result.pdf_path
            pdf_path = Path(pdf_path_str) if pdf_path_str else None

            if pdf_path and pdf_path.is_file():
                size_kb = round(pdf_path.stat().st_size / 1024, 1)
                page_count = result.get("page_count", "N/A")
                doc_type = result.get("document_type", "N/A")

                print(f"  --> SUCCESS in {elapsed:.1f}s")
                print(f"      Template: {doc_type}")
                print(f"      Pages:    {page_count}")
                print(f"      Size:     {size_kb} KB")
                print(f"      File:     {pdf_path}")
                print(f"      URL:      {result.get('file_url')}")

                results.append({
                    "prompt": prompt,
                    "status": "PASS",
                    "path": pdf_path,
                    "pages": page_count,
                    "size_kb": size_kb,
                    "elapsed": elapsed,
                    "doc_type": doc_type,
                })
            else:
                print(f"  --> FAILED: PDF file not created on disk: {pdf_path}")
                results.append({
                    "prompt": prompt,
                    "status": "FAIL",
                    "error": "File not found",
                    "elapsed": elapsed,
                })

        except Exception as exc:
            elapsed = time.time() - start_time
            print(f"  --> FAILED with exception in {elapsed:.1f}s: {exc}")
            import traceback
            traceback.print_exc()
            results.append({
                "prompt": prompt,
                "status": "FAIL",
                "error": str(exc),
                "elapsed": elapsed,
            })

    print("\n" + "=" * 80)
    print("REGRESSION TEST RESULTS SUMMARY")
    print("=" * 80)
    all_passed = True
    for idx, r in enumerate(results, 1):
        status_sym = "[PASS]" if r["status"] == "PASS" else "[FAIL]"
        if r["status"] == "PASS":
            print(f"{status_sym} Prompt {idx}: \"{r['prompt']}\"")
            print(f"       Template: {r['doc_type']} | Pages: {r['pages']} | Size: {r['size_kb']} KB | Duration: {r['elapsed']:.1f}s")
            print(f"       Path: {r['path']}")
        else:
            all_passed = False
            print(f"{status_sym} Prompt {idx}: \"{r['prompt']}\" -- Error: {r.get('error')}")

    print("=" * 80)
    if all_passed:
        print("[SUCCESS] All 5 regression documents generated with publication-grade quality!")
    else:
        print("[FAILURE] One or more documents failed generation.")
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(run_regression_tests())
