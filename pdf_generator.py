"""
================================================================================
MARK ASSISTANT — CHUNKED HIGH-FIDELITY LOCAL PDF GENERATION PIPELINE
================================================================================
Module: pdf_generator.py
Purpose: Generates professionally typeset, publication-grade PDF documents
         (cheat sheets, aptitude papers, technical reports, manuals) locally
         using Ollama (Qwen 3.5), Python-Markdown, and WeasyPrint.

Chunked Architecture:
  Step 1: Outliner — Model generates a structured JSON outline of section titles.
  Step 2: Section Generator — Iterates through outline array, authoring sections
          one at a time to bypass the 4B model output token limits and prevent
          JSON truncation crashes.
  Step 3: Document Renderer — Assembles markdown chunks, parses to semantic HTML
          with tables & fenced_code, and compiles to PDF via WeasyPrint.

Live HUD Progress Tracking:
  Provides `generate_pdf_document_stream()` as an async generator that yields
  real-time progress updates ("Section 1 generated...", "Rendering PDF...")
  back to Mark's HUD and chat interfaces.

Robust Prompt Handling:
  Accepts ANY raw user prompt without forcing specific trigger words.
================================================================================
"""

import asyncio
import contextlib
from datetime import datetime
import hashlib
import io
import json
import logging
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, AsyncGenerator, Callable, Dict, List, Optional, Tuple, Union
import uuid

import markdown
import ollama

# Attempt to import pypdf for exact page counts
try:
    import pypdf
except ImportError:
    pypdf = None

# Configure UTF-8 Safe Console Streams on Windows
if sys.platform == "win32":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# Configure Mark Logging
logger = logging.getLogger("Mark.PDFGenerator")
if not logger.handlers:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("[%(levelname)s] [%(name)s]: %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)

# ==============================================================================
# WINDOWS GTK3 & WEASYPRINT RUNTIME ENVIRONMENT CONFIGURATION
# ==============================================================================

class WeasyPrintDependencyError(RuntimeError):
    """Raised when WeasyPrint or its required external C libraries (GTK3/Pango) are missing."""
    pass


def _configure_windows_dll_search_paths() -> None:
    """
    On Windows, WeasyPrint relies on external native libraries (GObject, Pango, Cairo).
    Registers standard installation directories into Python's DLL loader and PATH.
    """
    if sys.platform != "win32":
        return

    candidate_paths = [
        os.environ.get("GTK_PATH", ""),
        r"C:\GTK3-Runtime Win64\bin",
        r"C:\Program Files\GTK3-Runtime Win64\bin",
        r"C:\msys64\mingw64\bin",
        r"C:\tools\gtk3\bin",
    ]

    valid_dirs = []
    for path_str in candidate_paths:
        if path_str and os.path.isdir(path_str):
            valid_dirs.append(path_str)
            try:
                os.add_dll_directory(path_str)
                logger.debug(f"Registered Windows DLL directory: {path_str}")
            except (AttributeError, OSError):
                pass
            if path_str not in os.environ.get("PATH", ""):
                os.environ["PATH"] = path_str + os.pathsep + os.environ.get("PATH", "")

    if valid_dirs:
        existing = os.environ.get("WEASYPRINT_DLL_DIRECTORIES", "")
        all_dirs = valid_dirs + ([existing] if existing else [])
        os.environ["WEASYPRINT_DLL_DIRECTORIES"] = ";".join(all_dirs)


_configure_windows_dll_search_paths()

from backend.pdf.weasy_renderer import (
    compile_markdown_to_pdf,
    is_weasyprint_available,
    HTML,
    CSS,
    WeasyPrintDependencyError,
)
from backend.pdf.design_system import (
    detect_document_type,
    build_template_css,
    DOC_TYPE_TECHNICAL_REPORT,
    DOC_TYPE_CHEAT_SHEET,
    DOC_TYPE_PROGRAMMING_GUIDE,
    DOC_TYPE_ACADEMIC_NOTES,
    DOC_TYPE_RESEARCH_DOCUMENT,
    DOC_TYPE_TUTORIAL,
)
from backend.pdf.preprocessor import transpile_markdown_to_html
from backend.pdf.quality_inspector import inspect_compiled_pdf, pre_render_lint_markdown


def _check_weasyprint_readiness() -> None:
    """
    Validates WeasyPrint runtime readiness. Outputs an actionable diagnostic
    if native GTK3/Pango libraries are missing.
    """
    if is_weasyprint_available():
        return

    err_box = (
        "\n"
        "================================================================================\n"
        "[MARK SYSTEM ALERT] WEASYPRINT NATIVE DEPENDENCY FAILURE\n"
        "--------------------------------------------------------------------------------\n"
        "WeasyPrint could not initialize because required native libraries (GTK3 / Pango\n"
        "/ Cairo / GObject) are not installed or cannot be located on this Windows host.\n\n"
        "HOW TO RESOLVE (Windows):\n"
        "1. Download and run the GTK3 Runtime Installer for Windows (64-bit):\n"
        "   https://github.com/tschoonj/GTK-for-Windows-Runtime-Environment-Installer/releases\n"
        "2. Ensure the installer sets C:\\GTK3-Runtime Win64\\bin in PATH.\n"
        "================================================================================\n"
    )
    print(err_box, file=sys.stderr)
    raise WeasyPrintDependencyError(
        "WeasyPrint missing GTK3/Pango system libraries. "
        "Install the GTK3 runtime from https://github.com/tschoonj/GTK-for-Windows-Runtime-Environment-Installer/releases"
    )


# ==============================================================================
# DATA MODELS & PROTOCOLS FOR LIVE HUD PROGRESS
# ==============================================================================

class GenerationProgress(dict):
    """
    Structured progress event yielded during chunked PDF generation.
    Inherits from dict for JSON/API serialization, while __str__ returns
    a clean human-readable status for terminal & HUD display.
    """

    def __init__(
        self,
        stage: str,
        message: str,
        payload: Optional[Dict[str, Any]] = None,
        section_index: Optional[int] = None,
        total_sections: Optional[int] = None,
    ):
        super().__init__(
            stage=stage,
            message=message,
            payload=payload,
            section_index=section_index,
            total_sections=total_sections,
        )

    @property
    def stage(self) -> str:
        return self["stage"]

    @property
    def message(self) -> str:
        return self["message"]

    @property
    def payload(self) -> Optional[Dict[str, Any]]:
        return self["payload"]

    def __str__(self) -> str:
        return self["message"]


class CommandResult(dict):
    """
    Final result dictionary returned by handle_mark_command.
    Contains artifact metadata, paths, file URLs, and human-readable reply.
    Implements __str__ to return the markdown reply string for chat/voice output.
    """

    @property
    def reply(self) -> str:
        return self.get("reply", "")

    @property
    def pdf_path(self) -> Optional[str]:
        return self.get("pdf_path")

    @property
    def artifact(self) -> Optional[Dict[str, Any]]:
        return self.get("artifact")

    def __str__(self) -> str:
        return self.reply or str(self.get("pdf_path", ""))


# ==============================================================================
# CONFIGURATION & CSS TEMPLATE
# ==============================================================================

DEFAULT_MODEL = os.environ.get("MARK_MODEL", "qwen3.5:4b")
DEFAULT_EXPORT_DIR = Path.home() / "Documents" / "Mark_Exports"

# Try importing Mark's central Artifacts directory if configured
try:
    from config.pdf_config import ARTIFACTS_DIR as _CONFIG_ARTIFACTS_DIR
    DEFAULT_ARTIFACTS_DIR = _CONFIG_ARTIFACTS_DIR
except Exception:
    DEFAULT_ARTIFACTS_DIR = Path(__file__).resolve().parent / "data" / "artifacts"

DOCUMENT_CSS_TEMPLATE = """
@import url('https://fonts.googleapis.com/css2?family=Fira+Code:wght@400;500;600&family=Inter:wght@400;600;700;800&family=Roboto:ital,wght@0,300;0,400;0,500;0,700;1,400&display=swap');

@page {
    size: A4 portrait;
    margin: 1in;
    
    @top-left {
        content: "MARK AI ASSISTANT // LOCAL DOCUMENT ENGINE";
        font-family: 'Inter', sans-serif;
        font-size: 7pt;
        letter-spacing: 0.08em;
        font-weight: 600;
        color: #94a3b8;
    }
    
    @top-right {
        content: "CONFIDENTIAL / TECHNICAL SPECIFICATION";
        font-family: 'Inter', sans-serif;
        font-size: 7pt;
        letter-spacing: 0.08em;
        font-weight: 600;
        color: #94a3b8;
    }

    @bottom-left {
        content: "POWERED BY QWEN 3.5 & WEASYPRINT";
        font-family: 'Inter', sans-serif;
        font-size: 7pt;
        color: #94a3b8;
    }

    @bottom-right {
        content: "Page " counter(page) " of " counter(pages);
        font-family: 'Inter', sans-serif;
        font-size: 7.5pt;
        font-weight: 600;
        color: #64748b;
    }
}

body {
    font-family: 'Roboto', -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
    font-size: 9.5pt;
    line-height: 1.55;
    color: #1e293b;
    margin: 0;
    padding: 0;
}

h1, h2, h3, h4 {
    font-family: 'Inter', -apple-system, sans-serif;
    page-break-after: avoid;
    break-after: avoid;
}

h1 {
    font-size: 20pt;
    font-weight: 800;
    letter-spacing: -0.025em;
    color: #0f172a;
    border-bottom: 2px solid #0f172a;
    padding-bottom: 6pt;
    margin-top: 0;
    margin-bottom: 14pt;
}

h2 {
    font-size: 13pt;
    font-weight: 700;
    letter-spacing: -0.015em;
    margin-top: 20pt;
    margin-bottom: 8pt;
    padding-bottom: 4pt;
    border-bottom: 1px solid #e2e8f0;
    color: #0f172a;
}

h3 {
    font-size: 11pt;
    font-weight: 600;
    margin-top: 14pt;
    margin-bottom: 6pt;
    color: #1e293b;
}

h4 {
    font-size: 10pt;
    font-weight: 600;
    margin-top: 10pt;
    margin-bottom: 4pt;
    color: #334155;
}

p {
    margin-top: 0;
    margin-bottom: 8pt;
    text-align: justify;
}

table {
    width: 100%;
    border-collapse: collapse;
    margin: 12pt 0;
    font-size: 8.5pt;
    page-break-inside: avoid;
    break-inside: avoid;
    border: 1px solid #cbd5e1;
}

thead {
    display: table-header-group;
}

thead th {
    background-color: #0f172a;
    color: #ffffff;
    font-family: 'Inter', sans-serif;
    font-weight: 600;
    font-size: 8pt;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    padding: 7pt 9pt;
    text-align: left;
    border: 1px solid #0f172a;
}

tbody tr {
    page-break-inside: avoid;
    break-inside: avoid;
}

tbody tr:nth-child(even) {
    background-color: #f8fafc;
}

tbody tr:nth-child(odd) {
    background-color: #ffffff;
}

td {
    padding: 6pt 9pt;
    border: 1px solid #e2e8f0;
    vertical-align: top;
    color: #334155;
}

code {
    font-family: 'Fira Code', Consolas, Monaco, monospace;
    font-size: 8pt;
    background-color: #f1f5f9;
    color: #0f172a;
    padding: 1.5pt 3.5pt;
    border-radius: 3px;
    border: 1px solid #e2e8f0;
}

pre {
    font-family: 'Fira Code', Consolas, Monaco, monospace;
    font-size: 8pt;
    line-height: 1.45;
    background-color: #0f172a;
    color: #f8fafc;
    padding: 10pt 12pt;
    border-radius: 4px;
    margin: 10pt 0;
    page-break-inside: avoid;
    break-inside: avoid;
    overflow-x: hidden;
    white-space: pre-wrap;
    word-break: break-all;
}

pre code {
    background-color: transparent;
    color: inherit;
    padding: 0;
    border: none;
    font-size: inherit;
}

ul, ol {
    margin-top: 0;
    margin-bottom: 8pt;
    padding-left: 18pt;
}

li {
    margin-bottom: 3pt;
}

blockquote {
    margin: 10pt 0;
    padding: 6pt 12pt;
    background-color: #f0f9ff;
    border-left: 3px solid #38bdf8;
    color: #0369a1;
    font-style: italic;
    page-break-inside: avoid;
    break-inside: avoid;
}

blockquote p {
    margin: 0;
}

hr {
    border: none;
    border-top: 1px solid #e2e8f0;
    margin: 16pt 0;
}
"""

# ==============================================================================
# PROMPT HANDLING & PARSING UTILITIES
# ==============================================================================

def _slugify(text: str) -> str:
    """Generates a clean filesystem-safe slug from text."""
    slug = re.sub(r"[^\w\s-]", "", text).strip().lower()
    return re.sub(r"[-\s]+", "_", slug)[:40]


def extract_topic_and_doc_type(user_command: str) -> Tuple[str, str]:
    """
    Accepts ANY raw user prompt without forcing specific trigger words.
    Extracts the subject matter and infers an optimal document type.

    :param user_command: Any raw input (e.g. "C++ Memory Management", "Explain ray tracing").
    :return: (clean_topic, document_type)
    """
    clean_command = user_command.strip()
    cmd_lower = clean_command.lower()

    # 1. Determine document type based on semantic hints
    if "cheat sheet" in cmd_lower or "cheatsheet" in cmd_lower:
        doc_type = "Cheat Sheet"
    elif "report" in cmd_lower or "technical report" in cmd_lower:
        doc_type = "Technical Report"
    elif "aptitude" in cmd_lower or "paper" in cmd_lower or "exam" in cmd_lower:
        doc_type = "Aptitude Paper"
    elif "guide" in cmd_lower or "tutorial" in cmd_lower or "manual" in cmd_lower:
        doc_type = "Technical Guide"
    else:
        doc_type = "Technical Document"

    # 2. Strip leading command trigger packaging if present, but preserve raw intent
    trigger_patterns = [
        r"^(?:please\s+)?(?:could\s+you\s+)?(?:can\s+you\s+)?(?:generate|create|make|build|export|draft|write)\s+(?:me\s+)?(?:a|an)?\s*(?:new\s+)?(?:pdf|document|cheat\s*sheet|technical\s+report|report|paper|guide)?\s*(?:about|on|for|of|regarding)\s+",
        r"^(?:please\s+)?(?:could\s+you\s+)?(?:can\s+you\s+)?(?:generate|create|make|build|export|draft|write)\s+(?:me\s+)?(?:a|an)?\s*(?:new\s+)?(?:pdf|document|cheat\s*sheet|technical\s+report|report|paper|guide)\s+",
        r"^(?:pdf|document|cheat\s*sheet|report)\s+(?:about|on|for|of|regarding)\s+",
        r"^(?:please\s+)?(?:could\s+you\s+)?(?:can\s+you\s+)?(?:generate|create|make|build|export|draft|write)\s+(?:me\s+)?",
    ]

    topic = clean_command
    for pattern in trigger_patterns:
        match = re.match(pattern, topic, flags=re.IGNORECASE)
        if match:
            topic = topic[match.end():]
            break

    # Strip residual leading/trailing prepositions or packaging
    topic = re.sub(r"^(?:about|on|for|of|regarding)\s+", "", topic, flags=re.IGNORECASE)
    topic = re.sub(
        r"\s+(?:in|as|into)\s+(?:a|an)?\s*(?:pdf|document|cheat\s*sheet|report|guide)$",
        "",
        topic,
        flags=re.IGNORECASE,
    ).strip(" \t\n\r\"'`:;,.?!")

    if not topic:
        topic = clean_command

    return topic, doc_type


def _sanitize_llm_markdown(raw_text: str) -> str:
    """
    Cleans raw LLM output, stripping reasoning tags (<think>...</think>),
    conversational leading preambles, and unwrapping redundant top-level code fences.
    """
    if not raw_text:
        return ""

    # 1. Strip reasoning tags from thinking-enabled models (e.g. Qwen 3.5 / DeepSeek)
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", raw_text, flags=re.IGNORECASE).strip()

    # 2. If the LLM incorrectly wrapped the entire document in a single markdown code fence, unwrap it
    fence_pattern = re.compile(r"^```(?:markdown)?\s*\n([\s\S]*?)\n```$", re.IGNORECASE)
    fence_match = fence_pattern.match(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    # 3. Strip accidental leading conversational chatter before the first Markdown header
    header_idx = cleaned.find("# ")
    if header_idx > 0:
        preamble = cleaned[:header_idx].strip()
        if len(preamble) < 250 and (
            "here is" in preamble.lower() or "certainly" in preamble.lower() or "sure" in preamble.lower()
        ):
            cleaned = cleaned[header_idx:].strip()

    return cleaned


def _extract_json_outline(text: str) -> List[str]:
    """
    Extracts and parses a JSON array of section titles from the model output.
    Cleans thinking tags and markdown code blocks, with robust fallbacks.
    """
    if not text:
        return []

    # Strip thinking tags
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", text, flags=re.IGNORECASE).strip()

    # Search for JSON array [ ... ]
    match = re.search(r"\[\s*\"[\s\S]*?\"\s*\]", cleaned)
    if not match:
        match = re.search(r"\[[\s\S]*?\]", cleaned)

    if match:
        json_str = match.group(0).strip()
        try:
            parsed = json.loads(json_str)
            if isinstance(parsed, list):
                sections = [str(item).strip() for item in parsed if str(item).strip()]
                if len(sections) >= 2:
                    return sections
        except Exception:
            pass

    # Line-by-line fallback if model returned a numbered or bullet list
    lines = [l.strip() for l in cleaned.splitlines() if l.strip()]
    extracted = []
    for line in lines:
        cleaned_line = re.sub(r"^(?:[-*•]|\d+[\.)])\s*", "", line).strip(' "[],\'')
        if cleaned_line and len(cleaned_line) > 3 and not cleaned_line.startswith(("<", "```", "Here", "Sure")):
            extracted.append(cleaned_line)
        if len(extracted) >= 6:
            break

    if len(extracted) >= 2:
        return extracted

    return []


# ==============================================================================
# STAGE 1: THE OUTLINER (STEP 1 OF CHUNKED GENERATION)
# ==============================================================================

OUTLINE_SYSTEM_PROMPT = """You are Mark's Document Architect.
Your task is to analyze the user's prompt and construct a logical, high-impact document outline as a JSON array of section title strings.

CRITICAL RULES:
1. Return ONLY a valid JSON array of strings containing the section titles.
   Example format:
   ["Section 1: Architectural Foundations", "Section 2: Memory Representations", "Section 3: Practical Implementation", "Section 4: Production Best Practices"]
2. Provide between 3 and 6 logically ordered, comprehensive section titles.
3. Absolutely NO conversational preambles, greetings, markdown explanations, or trailing commentary.
4. Output raw JSON only.
"""

async def generate_document_outline_async(
    prompt: str,
    doc_type: str = "Technical Document",
    model: str = DEFAULT_MODEL,
    temperature: float = 0.1,
) -> List[str]:
    """
    Step 1: Uses Ollama to generate a structured JSON outline of the document.
    Bypasses output token limits and guarantees structural integrity.
    """
    user_prompt = (
        f"Generate a document outline for a {doc_type} based on this prompt:\n"
        f"Prompt: \"{prompt}\"\n\n"
        f"Return ONLY a JSON array of 3 to 6 section titles (e.g. [\"Section 1: ...\", \"Section 2: ...\"])."
    )

    logger.info(f"[Step 1: Outline] Requesting JSON outline from Ollama ({model}) for '{prompt[:60]}'...")
    client = ollama.AsyncClient()

    try:
        response = await client.chat(
            model=model,
            messages=[
                {"role": "system", "content": OUTLINE_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            options={"temperature": temperature, "top_p": 0.9},
        )
        raw_content = response.get("message", {}).get("content", "")
        sections = _extract_json_outline(raw_content)
    except Exception as exc:
        logger.warning(f"[Step 1: Outline] Outline query failed ({exc}), activating fallback outline.")
        sections = []

    if not sections or len(sections) < 2:
        logger.info("[Step 1: Outline] Using dynamic fallback outline.")
        short_prompt = prompt[:50].strip()
        sections = [
            f"1. Executive Overview & Foundations: {short_prompt}",
            f"2. Core Architecture & Mechanical Breakdown",
            f"3. Practical Implementation, Syntax & Code Reference",
            f"4. Production Best Practices, Pitfalls & Optimization",
        ]

    logger.info(f"[Step 1: Outline] Outline resolved ({len(sections)} sections): {sections}")
    return sections


# ==============================================================================
# STAGE 2: THE SECTION GENERATOR (STEP 2 OF CHUNKED GENERATION)
# ==============================================================================

SECTION_SYSTEM_PROMPT = """You are Mark's specialized Document Generation Engine, an elite technical author and typesetter.
Your role is to author comprehensive, highly accurate, publication-grade technical document sections.

CRITICAL GENERATION RULES:
1. Output ONLY valid, raw Markdown.
2. ABSOLUTELY NO conversational filler, greetings, pleasantries, preambles, or postscripts.
   (e.g., NEVER write "Here is the section", "Certainly, sir", "Below is the section", or "Hope this helps!").
3. Do NOT wrap your output in an outer ```markdown ... ``` fence. Output raw markdown directly.
4. Begin directly with the section header (## Section Title). If this is Section 1 of the document, first include the Document Title (# Title) followed by the Section 1 header (## Section 1).
5. TABLES: Whenever comparing technologies, presenting parameters, or summarizing syntaxes, ALWAYS include clean, well-aligned Markdown tables (| Feature | Description |).
6. CODE BLOCKS: For all code snippets, scripts, or implementations, ALWAYS use fenced code blocks with explicit language identifiers (e.g. ```python, ```java, ```cpp, ```c, ```sql, ```bash). When the prompt or section promises code, algorithms, or implementations, you MUST author complete, runnable code blocks. Never use empty blocks or placeholders.
7. MATHEMATICS: When writing mathematical equations, complexity formulas, or statistical expressions, use standard LaTeX math notation:
   - Inline math: `$O(V + E)$`, `$E = mc^2$`
   - Display math: `$$\\sum_{i=1}^{n} X_i$$`
8. DIAGRAMS: If a section discusses workflows, architectures, pipelines, or state transitions, include a clean Mermaid flowchart or sequence diagram:
   ```mermaid
   graph TD
     A[Input / Request] --> B[Processing Layer]
     B --> C[Data Store / Result]
   ```
9. CALLOUTS & NOTES: Highlight key principles, optimization tips, or critical warnings using callouts:
   > [!NOTE]
   > Essential concept details...
   > [!TIP]
   > Performance optimization recommendation...
   > [!WARNING]
   > Important caveat or pitfall to avoid...
10. PRACTICE QUESTIONS & WORKED EXAMPLES: When problems, practice questions, or exercises are covered, provide BOTH the problem description AND the complete worked solution or code. Never leave questions unsolved.
11. FORBIDDEN PLACEHOLDERS: NEVER output '[figure]', '[code]', '[insert code]', '[diagram]', or '[placeholder]'. All numbers (e.g. O(1)), steps, and code must be fully and accurately written out.
12. LISTS: Write standard markdown list bullets. In ordered lists, do NOT repeat numbers inside the item text.
13. Maintain extreme technical depth, accurate syntax, and crisp professional typesetting.
"""

async def generate_section_content_async(
    prompt: str,
    doc_type: str,
    section_title: str,
    section_index: int,
    total_sections: int,
    all_sections: List[str],
    model: str = DEFAULT_MODEL,
    temperature: float = 0.1,
) -> str:
    """
    Step 2: Authors a single section of the document in isolation.
    Bypasses the 4B model's output token limits and prevents truncation crashes.
    """
    first_section_instruction = ""
    if section_index == 1:
        first_section_instruction = (
            f"Because this is Section 1, start with the Level 1 Document Title (# {prompt}), "
            f"followed by an Executive Summary, then the Section header (## {section_title}).\n"
        )

    user_msg = (
        f"Document Topic / User Prompt: \"{prompt}\"\n"
        f"Document Type: {doc_type}\n"
        f"Full Document Outline: {all_sections}\n\n"
        f"YOUR ASSIGNMENT: Author Section {section_index} of {total_sections}: \"{section_title}\".\n"
        f"{first_section_instruction}"
        f"Provide deep, publication-grade technical content, tables, and fenced code blocks.\n"
        f"Begin immediately with the markdown header."
    )

    client = ollama.AsyncClient()
    logger.info(f"[Step 2: Section {section_index}/{total_sections}] Generating content for: '{section_title}'...")

    try:
        response = await client.chat(
            model=model,
            messages=[
                {"role": "system", "content": SECTION_SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            options={"temperature": temperature, "top_p": 0.9},
        )
        raw_content = response.get("message", {}).get("content", "")
        cleaned_markdown = _sanitize_llm_markdown(raw_content)

        # Quality check: detect placeholders or missing promised elements
        from backend.pdf.quality_inspector import detect_unresolved_placeholders, detect_missing_promised_elements
        placeholders = detect_unresolved_placeholders(cleaned_markdown)
        missing_code = detect_missing_promised_elements(cleaned_markdown, prompt=prompt, title=section_title)

        if (placeholders or missing_code) and model:
            retry_reasons = placeholders + missing_code
            logger.warning(f"[QualityInspector] Section {section_index} '{section_title}' defective ({retry_reasons}). Retrying once...")
            retry_msg = (
                f"CORRECTION REQUIRED for Section {section_index}: '{section_title}'.\n"
                f"Defects in previous draft:\n"
                + "\n".join(f"- {d}" for d in retry_reasons) + "\n\n"
                "Regenerate this section completely in raw Markdown. Obey:\n"
                "- NEVER output '[figure]', '[code]', or any placeholder.\n"
                "- If code was promised, you MUST include complete, fenced code blocks (```c, ```python, etc.).\n"
                "- If questions/solutions were promised, you MUST include full worked solutions.\n\n"
                + user_msg
            )
            try:
                retry_resp = await client.chat(
                    model=model,
                    messages=[
                        {"role": "system", "content": SECTION_SYSTEM_PROMPT},
                        {"role": "user", "content": retry_msg},
                    ],
                    options={"temperature": temperature, "top_p": 0.9},
                )
                retry_raw = retry_resp.get("message", {}).get("content", "")
                retry_cleaned = _sanitize_llm_markdown(retry_raw)
                retry_p = detect_unresolved_placeholders(retry_cleaned)
                if len(retry_p) < len(placeholders):
                    cleaned_markdown = retry_cleaned
            except Exception as retry_err:
                logger.debug(f"Section retry failed: {retry_err}")

        if not cleaned_markdown:
            raise RuntimeError(f"Section {section_index} '{section_title}' produced empty content.")

        return cleaned_markdown
    except Exception as exc:
        logger.error(f"[Step 2: Section {section_index}] Generation failed: {exc}")
        raise


# ==============================================================================
# STAGE 3: SEMANTIC PARSER & WEASYPRINT COMPILER
# ==============================================================================

def parse_to_html(markdown_text: str) -> str:
    """
    Converts Markdown text into semantic HTML with tables and fenced_code.
    """
    if not markdown_text:
        return ""

    extensions = [
        "tables",
        "fenced_code",
        "sane_lists",
        "nl2br",
    ]

    return markdown.markdown(
        markdown_text,
        extensions=extensions,
        output_format="html5",
    )


def _wrap_in_html_document(html_body: str, title: str = "Mark Document") -> str:
    """Wraps an HTML fragment inside a complete HTML5 document with embedded styling."""
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{title}</title>
    <style>
{DOCUMENT_CSS_TEMPLATE}
    </style>
</head>
<body>
{html_body}
</body>
</html>
"""


def render_pdf(
    html_content: str,
    output_filename: Union[str, Path],
    save_html_preview: bool = True,
) -> str:
    """
    Stage 3: Compiles HTML into an A4 PDF using WeasyPrint.
    """
    target_path = Path(output_filename).resolve()
    target_path.parent.mkdir(parents=True, exist_ok=True)

    if not html_content.strip().lower().startswith("<!doctype html"):
        full_html = _wrap_in_html_document(html_content)
    else:
        full_html = html_content

    if save_html_preview:
        html_preview_path = target_path.with_suffix(".html")
        try:
            html_preview_path.write_text(full_html, encoding="utf-8")
            logger.info(f"[Stage 3] Saved HTML preview to: {html_preview_path}")
        except Exception as html_err:
            logger.warning(f"[Stage 3] Failed to write HTML preview: {html_err}")

    _check_weasyprint_readiness()

    logger.info(f"[Stage 3] Rendering PDF with WeasyPrint to: {target_path}...")
    try:
        document = HTML(string=full_html)
        document.write_pdf(target=str(target_path))
    except Exception as exc:
        logger.error(f"[Stage 3] WeasyPrint rendering failed: {exc}")
        raise RuntimeError(f"WeasyPrint failed to compile PDF: {exc}") from exc

    logger.info(f"[Stage 3] PDF successfully compiled ({target_path.stat().st_size} bytes).")
    return str(target_path)


# ==============================================================================
# ASYNC STREAMING GENERATOR FOR LIVE HUD UPDATES
# ==============================================================================

async def generate_pdf_document_stream(
    prompt: str,
    document_type: Optional[str] = None,
    output_filename: Optional[str] = None,
    export_dir: Optional[Union[str, Path]] = None,
    model: str = DEFAULT_MODEL,
    temperature: float = 0.1,
    save_html_preview: bool = True,
) -> AsyncGenerator[GenerationProgress, None]:
    """
    Primary chunked PDF generation pipeline with live async yielding.
    Accepts ANY raw user prompt without forcing trigger words.

    Yields real-time GenerationProgress events at each milestone:
      - Outline generation and structure confirmation
      - Individual section authoring ("Section 1 generated...", "Working on Section 2...")
      - Markdown parsing and HTML transpilation
      - WeasyPrint PDF compilation
      - Final artifact registration and delivery payload
    """
    # 1. Parse prompt into topic and doc_type
    topic, inferred_type = extract_topic_and_doc_type(prompt)
    doc_type = document_type or inferred_type

    dest_dir = Path(export_dir) if export_dir else DEFAULT_EXPORT_DIR
    dest_dir.mkdir(parents=True, exist_ok=True)

    if not output_filename:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        type_slug = _slugify(doc_type)
        topic_slug = _slugify(topic)
        filename = f"{type_slug}_{topic_slug}_{timestamp}.pdf"
    else:
        filename = output_filename if output_filename.endswith(".pdf") else f"{output_filename}.pdf"

    target_pdf_path = (dest_dir / filename).resolve()

    yield GenerationProgress(
        stage="init",
        message=f"Initiating chunked PDF pipeline for: '{topic}' [{doc_type}]",
    )

    # Step 1: Generate Document Outline
    yield GenerationProgress(
        stage="outline",
        message=f"Structuring document outline with {model}...",
    )

    outline = await generate_document_outline_async(
        prompt=prompt,
        doc_type=doc_type,
        model=model,
        temperature=temperature,
    )

    total_sections = len(outline)
    outline_summary = " -> ".join([s.split(":")[-1].strip() for s in outline[:3]])
    yield GenerationProgress(
        stage="outline_ready",
        message=f"Document blueprint locked ({total_sections} sections): {outline_summary}...",
        payload={"outline": outline},
    )

    # Step 2: Iterate through outline and author each section in isolation
    section_chunks = []
    for idx, section_title in enumerate(outline, 1):
        yield GenerationProgress(
            stage="section_start",
            message=f"Authoring Section {idx}/{total_sections}: '{section_title}'...",
            section_index=idx,
            total_sections=total_sections,
        )

        chunk_markdown = await generate_section_content_async(
            prompt=prompt,
            doc_type=doc_type,
            section_title=section_title,
            section_index=idx,
            total_sections=total_sections,
            all_sections=outline,
            model=model,
            temperature=temperature,
        )
        section_chunks.append(chunk_markdown)

        yield GenerationProgress(
            stage="section_complete",
            message=f"Section {idx}/{total_sections} generated ({len(chunk_markdown)} characters).",
            section_index=idx,
            total_sections=total_sections,
        )

    # Step 3: Markdown Assembly & Quality Inspection
    full_markdown = "\n\n".join(section_chunks)

    from backend.pdf.quality_inspector import (
        detect_unresolved_placeholders,
        detect_missing_promised_elements,
        pre_render_lint_markdown,
    )
    full_markdown, lint_warnings = pre_render_lint_markdown(full_markdown)
    placeholders_found = detect_unresolved_placeholders(full_markdown)
    missing_promised = detect_missing_promised_elements(full_markdown, prompt=prompt, title=topic, section_titles=outline)

    if placeholders_found or missing_promised:
        err_details = "; ".join(placeholders_found + missing_promised)
        yield GenerationProgress(
            stage="error",
            message=f"Document quality validation failed: {err_details}",
        )
        raise RuntimeError(f"Document content quality inspection failed: {err_details}")

    # Step 4: WeasyPrint PDF Rendering with Intelligent Design System (Worker Thread)
    yield GenerationProgress(
        stage="rendering",
        message=f"Compiling publication-grade {doc_type} via WeasyPrint master engine...",
    )

    resolved_path, inspection = await asyncio.to_thread(
        compile_markdown_to_pdf,
        markdown_content=full_markdown,
        output_pdf_path=target_pdf_path,
        doc_type=doc_type,
        title=topic,
        save_html_preview=save_html_preview,
        render_preview_image=True,
        user_prompt=prompt,
    )

    page_count = inspection.get("page_count", 1)
    pdf_size_bytes = inspection.get("size_bytes", target_pdf_path.stat().st_size if target_pdf_path.exists() else 0)
    pdf_size_kb = round(pdf_size_bytes / 1024, 1)

    # Optional: Register in Mark's central Artifact Storage
    artifact_id = str(uuid.uuid4())
    artifact_record = None
    try:
        from backend.pdf.storage import storage as central_storage
        central_storage.root_dir.mkdir(parents=True, exist_ok=True)
        art_pdf_target = central_storage.root_dir / f"{artifact_id}.pdf"
        art_pdf_target.write_bytes(target_pdf_path.read_bytes())

        with central_storage._lock:
            reg = central_storage._read_registry()
            cur = {
                "artifact_id": artifact_id,
                "kind": "pdf",
                "display_name": target_pdf_path.name,
                "version": 1,
                "status": "ready",
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "pdf_file": f"{artifact_id}.pdf",
                "size_bytes": pdf_size_bytes,
                "page_count": page_count,
                "sha256": hashlib.sha256(target_pdf_path.read_bytes()).hexdigest(),
                "warnings": [],
            }
            reg[artifact_id] = cur
            central_storage._write_registry(reg)
            artifact_record = cur
    except Exception as storage_err:
        logger.debug(f"Central artifact storage registration skipped: {storage_err}")
        artifact_record = {
            "artifact_id": artifact_id,
            "status": "ready",
            "display_name": target_pdf_path.name,
            "page_count": page_count,
            "size_bytes": pdf_size_bytes,
        }

    file_url = f"file:///{str(target_pdf_path).replace(os.sep, '/')}"
    download_url = f"/api/artifacts/{artifact_id}?download=1"

    final_payload = {
        "status": "ready",
        "artifact_id": artifact_id,
        "display_name": target_pdf_path.name,
        "pdf_path": str(target_pdf_path),
        "file_url": file_url,
        "download_url": download_url,
        "html_preview_path": str(target_pdf_path.with_suffix(".html")) if save_html_preview else None,
        "page_count": page_count,
        "size_bytes": pdf_size_bytes,
        "topic": topic,
        "document_type": doc_type,
        "sections": outline,
        "artifact": artifact_record,
        "reply": (
            f"Right away, sir. Your {doc_type} on '{topic}' is ready ({page_count} pages, {pdf_size_kb} KB).\n\n"
            f"[PDF Document] [{target_pdf_path.name}]({file_url})\n\n"
            f"*(Saved to `{target_pdf_path}`)*"
        ),
    }

    yield GenerationProgress(
        stage="complete",
        message=f"PDF generation complete: {target_pdf_path.name} ({pdf_size_kb} KB)",
        payload=final_payload,
    )


# ==============================================================================
# CONVENIENCE INTERFACE (BACKWARD COMPATIBILITY)
# ==============================================================================

async def generate_pdf_document(
    topic: str,
    document_type: Optional[str] = None,
    output_filename: Optional[str] = None,
    export_dir: Optional[Union[str, Path]] = None,
    model: str = DEFAULT_MODEL,
    temperature: float = 0.1,
    save_html_preview: bool = True,
    progress_callback: Optional[Callable[[str], Any]] = None,
) -> str:
    """
    Main asynchronous entrypoint preserving full backward compatibility.
    Executes generate_pdf_document_stream and returns the absolute PDF path.
    """
    resolved_path = None
    async for progress in generate_pdf_document_stream(
        prompt=topic,
        document_type=document_type,
        output_filename=output_filename,
        export_dir=export_dir,
        model=model,
        temperature=temperature,
        save_html_preview=save_html_preview,
    ):
        if progress_callback:
            progress_callback(progress.message)
        if progress.payload and "pdf_path" in progress.payload:
            resolved_path = progress.payload["pdf_path"]

    if not resolved_path:
        raise RuntimeError("PDF generation completed without producing a valid file path.")

    return resolved_path


# ==============================================================================
# HUD COMMAND ROUTER & CHAT INTERFACE INTEGRATION
# ==============================================================================

async def handle_mark_command(
    user_command: str,
    progress_callback: Optional[Callable[[str, str], Any]] = None,
    hud: Optional[Any] = None,
) -> CommandResult:
    """
    HUD interaction loop command handler & tool router.
    Accepts ANY raw user prompt without forcing specific trigger keywords.
    Consumes the chunked async generator and pushes live status updates
    to Mark's HUD / chat interface, returning a rich final payload.

    :param user_command: Any raw prompt or instruction from the user.
    :param progress_callback: Optional callback func(stage, message) for SSE or live UI updates.
    :param hud: Optional HUD controller instance.
    :return: CommandResult (dict-like with .reply, .pdf_path, .artifact).
    """
    logger.info(f"[HUD Router] Received prompt: '{user_command}'")
    final_payload = None

    try:
        async for progress in generate_pdf_document_stream(prompt=user_command):
            # 1. Dispatch to custom progress callback if provided (e.g. SSE stream)
            if progress_callback:
                try:
                    progress_callback(progress.stage, progress.message)
                except Exception as cb_err:
                    logger.debug(f"[Progress Callback Error] {cb_err}")

            # 2. Dispatch to HUD controller if available
            if hud and hasattr(hud, "display_hud_status"):
                level = "INFO"
                if progress.stage == "complete":
                    level = "SUCCESS"
                elif "error" in progress.stage:
                    level = "ERROR"
                hud.display_hud_status(progress.message, level=level)
            else:
                logger.info(f"[Mark HUD Live] {progress.message}")

            if progress.payload:
                final_payload = progress.payload

        if not final_payload:
            raise RuntimeError("PDF generation pipeline ended without returning a payload.")

        return CommandResult(final_payload)

    except WeasyPrintDependencyError as dep_err:
        err_msg = f"Sir, WeasyPrint GTK3 runtime libraries are required: {dep_err}"
        if progress_callback:
            progress_callback("error", err_msg)
        return CommandResult({
            "status": "failed",
            "error": err_msg,
            "reply": err_msg,
        })

    except Exception as exc:
        err_msg = f"I apologize, sir. PDF generation encountered an error: {exc}"
        logger.error(f"[HUD Router Error] {exc}", exc_info=True)
        if progress_callback:
            progress_callback("error", err_msg)
        return CommandResult({
            "status": "failed",
            "error": str(exc),
            "reply": err_msg,
        })


# Alias for backward compatibility
handle_user_command = handle_mark_command


# ==============================================================================
# STANDALONE CLI TEST / SELF-VERIFICATION
# ==============================================================================

if __name__ == "__main__":
    async def _cli_test():
        print("\n--- Mark PDF Generator (Chunked Architecture) Self-Test ---")
        test_prompt = "C++ Memory Management and Pointers"
        print(f"Testing raw prompt: '{test_prompt}'\n")

        async for event in generate_pdf_document_stream(test_prompt):
            print(f"[HUD Stream] [{event.stage.upper()}] {event.message}")
            if event.payload:
                print(f"\nFinal Result Delivered:")
                print(f"  Path: {event.payload.get('pdf_path')}")
                print(f"  Pages: {event.payload.get('page_count')}")
                print(f"  Reply:\n{event.payload.get('reply')}")

    asyncio.run(_cli_test())
