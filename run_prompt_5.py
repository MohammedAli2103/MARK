"""
================================================================================
MARK AI ASSISTANT — PROMPT 5 COMPLETION SCRIPT
================================================================================
Completes Document 5 from the 5-prompt regression suite that was interrupted:
Prompt 5: "Generate study notes on Software Engineering SDLC"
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

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pdf_generator import DEFAULT_EXPORT_DIR, DEFAULT_MODEL, handle_mark_command


async def run_prompt_5():
    prompt = "Generate study notes on Software Engineering SDLC"
    print("=" * 80)
    print("RESUMING INTERRUPTED PDF GENERATION: PROMPT 5")
    print(f"Prompt:            \"{prompt}\"")
    print(f"Target LLM Model:  {DEFAULT_MODEL}")
    print(f"Target Export Dir: {DEFAULT_EXPORT_DIR}")
    print("=" * 80)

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

            print("\n" + "=" * 80)
            print(f"[SUCCESS] Document 5 generated in {elapsed:.1f}s")
            print(f"  Template:   {doc_type}")
            print(f"  Pages:      {page_count}")
            print(f"  Size:       {size_kb} KB")
            print(f"  File Path:  {pdf_path}")
            print(f"  File URL:   {result.get('file_url')}")
            print("=" * 80)
            return True
        else:
            print(f"[FAILED] PDF file not found at {pdf_path}")
            return False

    except Exception as exc:
        elapsed = time.time() - start_time
        print(f"[FAILED] Exception during generation in {elapsed:.1f}s: {exc}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = asyncio.run(run_prompt_5())
    sys.exit(0 if success else 1)
