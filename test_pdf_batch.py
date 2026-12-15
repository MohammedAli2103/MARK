"""
================================================================================
MARK ASSISTANT — BATCH PDF GENERATION VERIFICATION TEST
================================================================================
Script: test_pdf_batch.py
Purpose: Sequentially generates sample PDFs using the Qwen 3.5 model via
         Mark's PDF generation pipeline to verify end-to-end functionality.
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

from pdf_generator import DEFAULT_EXPORT_DIR, DEFAULT_MODEL, generate_pdf_document


async def main():
    print("=" * 80)
    print("MARK PDF PIPELINE TEST — QWEN 3.5 BATCH VERIFICATION")
    print(f"Target Model: {DEFAULT_MODEL}")
    print(f"Target Directory: {DEFAULT_EXPORT_DIR}")
    print("=" * 80)

    test_jobs = [
        {
            "topic": "C++ Memory Management and Pointers",
            "doc_type": "Cheat Sheet",
        },
        {
            "topic": "Game Engine Architecture and Pathfinding Algorithms",
            "doc_type": "Technical Report",
        },
    ]

    generated_files = []

    for i, job in enumerate(test_jobs, 1):
        topic = job["topic"]
        doc_type = job["doc_type"]
        print(f"\n[JOB {i}/2] Starting generation for: '{topic}' [{doc_type}]...")
        start_time = time.time()

        try:
            pdf_path_str = await generate_pdf_document(
                topic=topic,
                document_type=doc_type,
            )
            elapsed = time.time() - start_time
            pdf_path = Path(pdf_path_str)

            if pdf_path.exists():
                file_size_kb = pdf_path.stat().st_size / 1024
                print(f"[JOB {i}/2 SUCCESS] Generated in {elapsed:.2f}s: {pdf_path} ({file_size_kb:.1f} KB)")
                generated_files.append(pdf_path)
            else:
                print(f"[JOB {i}/2 ERROR] File does not exist at reported path: {pdf_path}")
                sys.exit(1)

        except Exception as exc:
            print(f"[JOB {i}/2 FAILURE] Exception during generation: {exc}")
            import traceback
            traceback.print_exc()
            sys.exit(1)

    print("\n" + "=" * 80)
    print("VERIFICATION COMPLETE — ALL DOCUMENTS GENERATED SUCCESSFULLY")
    print("=" * 80)
    for idx, path in enumerate(generated_files, 1):
        print(f"  {idx}. {path.name} -> {path} ({path.stat().st_size} bytes)")

    print("\n[SUCCESS] All batch test PDFs have been physically created in:")
    print(f"          {DEFAULT_EXPORT_DIR}")
    print("[READY] The Mark PDF generation pipeline is verified with Qwen 3.5")
    print("        and is ready to accept any dynamic prompt.")


if __name__ == "__main__":
    asyncio.run(main())
