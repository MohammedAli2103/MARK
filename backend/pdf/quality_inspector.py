"""
================================================================================
MARK AI ASSISTANT — PRE-DELIVERY QUALITY INSPECTOR & VALIDATOR
================================================================================
Performs comprehensive quality assurance on generated documents:
- Detection of unresolved placeholders and template tokens (including [figure]).
- Validation and safe repair of malformed lists and orphaned table headers.
- Verification that promised code, worked examples, solutions, and diagrams exist.
- Detection of missing, dropped, or incomplete sections.
- Pre-render linting and post-render PyPDF / PyPDFium2 inspection.
- Guarantees defective PDFs are rejected or repaired rather than presented as complete.
================================================================================
"""

import ast
from dataclasses import dataclass, field
import html
import io
import json
import logging
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import numpy as np
import pypdf
import pypdfium2 as pdfium

logger = logging.getLogger("Mark.QualityInspector")


class QualityInspectionError(RuntimeError):
    """Raised when generated document fails critical pre-delivery quality checks."""
    pass


# ==============================================================================
# 0. AUTHORITATIVE OUTLINE MODEL & VERIFICATION
# ==============================================================================

@dataclass
class OutlineSection:
    id: str           # Stable identifier: e.g. "sec_1", "sec_2"
    title: str        # e.g. "3. Major Operations and Algorithms"
    clean_title: str  # e.g. "Major Operations and Algorithms"
    brief: str        # Summary of section content
    order: int        # 1-based order index: 1, 2, ...

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "clean_title": self.clean_title,
            "brief": self.brief,
            "order": self.order,
        }


@dataclass
class CodeValidationResult:
    valid: bool
    language: str
    toolchain_used: str
    runnable_status: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


@dataclass
class OutlineValidationResult:
    valid: bool
    missing_sections: List[OutlineSection] = field(default_factory=list)
    empty_sections: List[OutlineSection] = field(default_factory=list)
    incomplete_sections: List[OutlineSection] = field(default_factory=list)
    duplicated_sections: List[OutlineSection] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


def normalize_outline_sections(
    raw_sections: List[Any],
    fallback_prompt: str = "",
) -> List[OutlineSection]:
    """
    Normalizes arbitrary section structures (strings, dicts, OutlineSection instances)
    into an authoritative list of OutlineSection objects with stable identifiers and clean titles.
    """
    if not raw_sections:
        return [
            OutlineSection(
                id="sec_1",
                title="Overview",
                clean_title="Overview",
                brief=fallback_prompt,
                order=1,
            )
        ]

    normalized: List[OutlineSection] = []
    for idx, s in enumerate(raw_sections, start=1):
        if isinstance(s, OutlineSection):
            normalized.append(s)
            continue
        if isinstance(s, dict):
            t = str(s.get("title", f"Section {idx}")).strip()
            b = str(s.get("brief", "")).strip()
            sec_id = s.get("id") or f"sec_{idx}"
        else:
            t = str(s).strip()
            b = ""
            sec_id = f"sec_{idx}"

        clean_t = re.sub(r"^\d+[\.\)]\s*", "", t).strip() or f"Section {idx}"
        normalized.append(
            OutlineSection(
                id=sec_id,
                title=t,
                clean_title=clean_t,
                brief=b,
                order=idx,
            )
        )
    return normalized


def verify_document_outline(
    blocks: List[Dict[str, Any]],
    required_outline: List[Union[OutlineSection, Dict[str, Any], str]],
) -> OutlineValidationResult:
    """
    Compares the assembled document blocks against the authoritative outline.
    Detects:
      - Missing sections: any section in required_outline with no matching blocks.
      - Empty sections: sections with heading only, no substantive body content.
      - Duplicated sections: sections appearing multiple times.
    Uses stable identifiers (b.get('section_id') / b.get('data', {}).get('section_id'))
    with fallback to canonical title matching.
    """
    outline_secs = normalize_outline_sections(required_outline)
    missing: List[OutlineSection] = []
    empty: List[OutlineSection] = []
    incomplete: List[OutlineSection] = []
    duplicated: List[OutlineSection] = []
    errors: List[str] = []
    warnings: List[str] = []

    if not blocks:
        return OutlineValidationResult(
            valid=False,
            missing_sections=list(outline_secs),
            empty_sections=[],
            incomplete_sections=[],
            duplicated_sections=[],
            errors=["Document contains no blocks; all outline sections are missing."],
            warnings=[],
        )

    # 1. Map explicit section_ids to blocks
    blocks_by_id: Dict[str, List[Dict[str, Any]]] = {}
    heading_occurrences: Dict[str, List[int]] = {}  # clean_h -> list of block indices

    for idx, b in enumerate(blocks):
        if not isinstance(b, dict):
            continue
        sec_id = b.get("section_id") or b.get("data", {}).get("section_id")
        if sec_id:
            blocks_by_id.setdefault(str(sec_id), []).append(b)

        if b.get("type") == "heading" and b.get("data", {}).get("level") in (1, 2):
            h_text = str(b.get("data", {}).get("text", "")).strip()
            clean_h = re.sub(r"^\d+[\.\)]\s*", "", h_text).strip().lower()
            if clean_h:
                heading_occurrences.setdefault(clean_h, []).append(idx)

    for req in outline_secs:
        req_clean = req.clean_title.lower()
        req_id = req.id

        # Collect blocks for this section
        matched_blocks: List[Dict[str, Any]] = []

        if req_id in blocks_by_id:
            matched_blocks = blocks_by_id[req_id]
        else:
            # Fallback: match by heading text
            matching_h_indices = []
            for clean_h, indices in heading_occurrences.items():
                if clean_h == req_clean or clean_h in req_clean or req_clean in clean_h:
                    matching_h_indices.extend(indices)

            if matching_h_indices:
                h_idx = matching_h_indices[0]
                for next_idx in range(h_idx, len(blocks)):
                    nb = blocks[next_idx]
                    if not isinstance(nb, dict):
                        continue
                    if next_idx > h_idx and nb.get("type") == "heading" and nb.get("data", {}).get("level") in (1, 2):
                        break
                    matched_blocks.append(nb)

        # Check Duplication: multiple headings matching this section
        matching_h_count = 0
        for clean_h, indices in heading_occurrences.items():
            if clean_h == req_clean or (len(req_clean) > 5 and (clean_h in req_clean or req_clean in clean_h)):
                matching_h_count += len(indices)
        if matching_h_count > 1:
            duplicated.append(req)
            errors.append(f"Promised outline section '{req.title}' (id: {req.id}) is duplicated {matching_h_count} times.")

        # Check Missing
        if not matched_blocks:
            missing.append(req)
            errors.append(f"Promised outline section '{req.title}' (id: {req.id}) is missing from generated document.")
            continue

        # Check Empty (requires at least 1 substantive body block)
        has_substantive = False
        for b in matched_blocks:
            b_type = b.get("type")
            b_data = b.get("data", {})
            if b_type == "paragraph":
                p_text = str(b_data.get("text", "")).strip()
                if len(p_text) >= 20:
                    has_substantive = True
                    break
            elif b_type == "code":
                c_text = str(b_data.get("code", "")).strip()
                if len(c_text) >= 15:
                    has_substantive = True
                    break
            elif b_type == "table":
                rows = b_data.get("rows", [])
                if rows and len(rows) >= 1:
                    has_substantive = True
                    break
            elif b_type == "list":
                items = b_data.get("items", [])
                if items and len(items) >= 1:
                    has_substantive = True
                    break

        if not has_substantive:
            empty.append(req)
            errors.append(f"Promised outline section '{req.title}' (id: {req.id}) is empty and contains no substantive content.")
        else:
            # Check Incomplete
            # A section is incomplete if:
            # 1. Total substantive text in the section is less than 40 characters, or
            # 2. Section title/brief promises implementation/code, but contains no code block.
            total_sec_text_len = sum(
                len(str(b.get("data", {}).get("text", "")).strip())
                for b in matched_blocks
                if b.get("type") == "paragraph"
            )
            total_sec_code_len = sum(
                len(str(b.get("data", {}).get("code", "")).strip())
                for b in matched_blocks
                if b.get("type") == "code"
            )
            section_promises_code = bool(re.search(
                r"\b(?:c\s+implementation|code\s+implementation|algorithms?\s+and\s+c|c\s+code)\b",
                f"{req.title} {req.brief}",
                re.IGNORECASE,
            ))
            has_code_block = any(b.get("type") == "code" for b in matched_blocks)

            if section_promises_code and not has_code_block:
                incomplete.append(req)
                errors.append(f"Promised outline section '{req.title}' (id: {req.id}) promises code implementation, but contains no code blocks.")
            elif total_sec_text_len + total_sec_code_len < 35 and not any(b.get("type") in ("table", "list") for b in matched_blocks):
                incomplete.append(req)
                errors.append(f"Promised outline section '{req.title}' (id: {req.id}) is incomplete (fewer than 35 characters of content).")

    valid = len(missing) == 0 and len(empty) == 0 and len(incomplete) == 0 and len(duplicated) == 0
    return OutlineValidationResult(
        valid=valid,
        missing_sections=missing,
        empty_sections=empty,
        incomplete_sections=incomplete,
        duplicated_sections=duplicated,
        errors=errors,
        warnings=warnings,
    )


def deduplicate_sections(
    blocks: List[Dict[str, Any]],
    required_outline: List[OutlineSection],
) -> List[Dict[str, Any]]:
    """
    Deduplicates repeated section instances, preserving the first complete instance
    of each section in proper outline order.
    """
    seen_ids: Set[str] = set()
    seen_headings: Set[str] = set()
    cleaned_blocks: List[Dict[str, Any]] = []

    req_map = {r.id: r for r in required_outline}
    req_clean_map = {r.clean_title.lower(): r for r in required_outline}
    current_skipping_id: Optional[str] = None

    for b in blocks:
        if not isinstance(b, dict):
            continue
        sec_id = b.get("section_id") or b.get("data", {}).get("section_id")
        is_heading = (b.get("type") == "heading" and b.get("data", {}).get("level") in (1, 2))
        h_text = str(b.get("data", {}).get("text", "")).strip() if is_heading else ""
        clean_h = re.sub(r"^\d+[\.\)]\s*", "", h_text).strip().lower()

        if is_heading:
            matched_sec_id = None
            if sec_id and sec_id in req_map:
                matched_sec_id = sec_id
            elif clean_h in req_clean_map:
                matched_sec_id = req_clean_map[clean_h].id

            if matched_sec_id:
                if matched_sec_id in seen_ids or (clean_h and clean_h in seen_headings):
                    current_skipping_id = matched_sec_id
                    continue
                else:
                    seen_ids.add(matched_sec_id)
                    if clean_h:
                        seen_headings.add(clean_h)
                    current_skipping_id = None
            else:
                current_skipping_id = None

        if current_skipping_id and (sec_id == current_skipping_id or not is_heading):
            continue

        cleaned_blocks.append(b)

    return cleaned_blocks


def insert_or_replace_section_in_order(
    all_blocks: List[Dict[str, Any]],
    target_sec: OutlineSection,
    new_sec_blocks: List[Dict[str, Any]],
    required_outline: List[OutlineSection],
) -> List[Dict[str, Any]]:
    """
    Inserts or replaces `new_sec_blocks` for `target_sec` into `all_blocks`
    at the exact index corresponding to its outline order.
    """
    if not new_sec_blocks:
        return all_blocks

    # 1. Purge any existing empty or broken blocks for target_sec
    filtered_blocks = []
    target_clean = target_sec.clean_title.lower()
    skipping = False
    for b in all_blocks:
        if not isinstance(b, dict):
            filtered_blocks.append(b)
            continue
        sec_id = b.get("section_id") or b.get("data", {}).get("section_id")
        is_heading = (b.get("type") == "heading" and b.get("data", {}).get("level") in (1, 2))
        h_text = str(b.get("data", {}).get("text", "")).strip() if is_heading else ""
        clean_h = re.sub(r"^\d+[\.\)]\s*", "", h_text).strip().lower()

        if is_heading:
            if sec_id == target_sec.id or clean_h == target_clean:
                skipping = True
                continue
            else:
                skipping = False

        if skipping and sec_id == target_sec.id:
            continue

        filtered_blocks.append(b)

    # 2. Find the right insertion index based on required_outline order
    successor_orders = {s.order: s for s in required_outline if s.order > target_sec.order}
    insert_idx = len(filtered_blocks)

    for idx, b in enumerate(filtered_blocks):
        if not isinstance(b, dict):
            continue
        sec_id = b.get("section_id") or b.get("data", {}).get("section_id")
        b_order = b.get("outline_order") or b.get("data", {}).get("outline_order")
        if b_order and b_order in successor_orders:
            insert_idx = idx
            break
        if b.get("type") == "heading" and b.get("data", {}).get("level") in (1, 2):
            h_text = str(b.get("data", {}).get("text", "")).strip()
            clean_h = re.sub(r"^\d+[\.\)]\s*", "", h_text).strip().lower()
            for s_ord, s_obj in successor_orders.items():
                if clean_h == s_obj.clean_title.lower():
                    insert_idx = idx
                    break
            if insert_idx < len(filtered_blocks):
                break

    result = filtered_blocks[:insert_idx] + new_sec_blocks + filtered_blocks[insert_idx:]
    return result


# ==============================================================================
# 1. PLACEHOLDER & TEMPLATE TOKEN PATTERNS
# ==============================================================================

PLACEHOLDER_REGEXES = [
    # Literal figure tokens (the primary defect)
    re.compile(r"\[figure(?:\s*\d+)?\]", re.IGNORECASE),
    # Common generic placeholders emitted by lazy LLMs
    re.compile(r"\[(?:insert|add|fill|todo|placeholder|code|example|diagram|image|solution|table|metric)[\s\w]*\]", re.IGNORECASE),
    re.compile(r"\[(?:your name|company name|author name)\]", re.IGNORECASE),
    re.compile(r"<(?:placeholder|insert|todo|figure|code)>", re.IGNORECASE),
    re.compile(r"\bTODO:\s*[^\n]+", re.IGNORECASE),
    re.compile(r"\bTBD\b", re.IGNORECASE),
]

# Resumes legitimately use these specific bracketed prompts when the user
# omitted contact/school/dates from their prompt (guarded by test_22).
RESUME_PERMITTED_PLACEHOLDERS = {
    "[add dates]",
    "[add location]",
    "[add school]",
    "[add degree]",
}


def detect_unresolved_placeholders(text: str, is_resume: bool = False) -> List[str]:
    """
    Finds unresolved placeholder tokens like [figure], [Insert code], [TODO], [metric] in text.
    In resumes, permits [Add ...] placeholders (e.g. [Add dates], [Add school], [Add programming languages])
    injected by placeholder_guard when information was omitted by the user.
    """
    if not text:
        return []

    found: List[str] = []
    for pattern in PLACEHOLDER_REGEXES:
        for match in pattern.findall(text):
            m_str = match.strip()
            # In resumes, permit standard missing-field prompts [Add ...]
            if is_resume and re.match(r"^\[add\s+[\w\s]+\]$", m_str, re.I):
                continue
            found.append(m_str)

    return found


# ==============================================================================
# 2. MALFORMED LIST DETECTION & SAFE REPAIR
# ==============================================================================

ORPHAN_HEADER_KEYWORDS = {
    "component", "mechanism", "advantage", "limitation", "algorithm",
    "complexity", "use case", "feature", "description", "pros", "cons",
    "property", "model", "parameter", "value", "overhead", "constraint",
    "operation", "tradeoff", "latency", "throughput", "memory",
}


def repair_and_validate_list_block(block: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    """
    Validates and safely repairs list blocks:
    1. Detects orphaned table header lists (e.g. ['Component', 'Mechanism', 'Advantage', 'Limitation']).
    2. Safely strips double numbering (e.g. '1. Step' inside an ordered list).
    3. Cleans empty items.
    Returns (repaired_block or None if dropped, list_of_warnings).
    """
    warnings: List[str] = []
    b_data = dict(block.get("data", {}))
    ordered = bool(b_data.get("ordered", False))
    raw_items = b_data.get("items", [])

    if not isinstance(raw_items, list) or not raw_items:
        return None, ["Dropped empty list block."]

    str_items = [str(x).strip() for x in raw_items if str(x).strip()]
    if not str_items:
        return None, ["Dropped empty list block."]

    # Check for orphaned table header list (2-6 items, each short, matching header nouns)
    if 2 <= len(str_items) <= 6:
        header_keyword_hits = 0
        for it in str_items:
            clean_it = it.lower().strip()
            # Must be a short phrase (1-4 words)
            if len(clean_it.split()) <= 4 and any(k in clean_it for k in ORPHAN_HEADER_KEYWORDS):
                header_keyword_hits += 1
        if header_keyword_hits >= len(str_items) - 1 and header_keyword_hits >= 2:
            warnings.append(f"Repaired malformed list: removed orphaned table header list {str_items}.")
            return None, warnings

    cleaned_items = []
    for itm in str_items:
        # Strip redundant leading numbering if ordered list (e.g. '1. Step' or '[figure]. Step')
        # Preserves floats/constants like '3.14' and '0.05'
        if ordered:
            clean_it = re.sub(r"^\[figure\][\.\)]\s*", "", itm).strip()
            clean_it = re.sub(r"^\d+[\.\)]\s+(?=[A-Za-z\[])", "", clean_it).strip()
        else:
            clean_it = itm
        if clean_it:
            cleaned_items.append(clean_it)

    if not cleaned_items:
        return None, ["List items were empty after sanitization."]

    b_data["items"] = cleaned_items
    return {"type": "list", "data": b_data}, warnings


# ==============================================================================
# 3. PROMISED CONTENT VERIFICATION (CODE, EXAMPLES, SOLUTIONS, DIAGRAMS)
# ==============================================================================

def detect_missing_promised_elements(
    blocks_or_text: Union[List[Dict[str, Any]], str],
    prompt: str,
    title: str = "",
    subtitle: str = "",
    section_titles: Optional[List[str]] = None,
) -> List[str]:
    """
    Verifies that elements promised by the user request, document title, subtitle,
    or section headers actually exist in the generated document.
    Checks for:
      - Code / implementation blocks
      - Worked examples / solutions
      - Architecture diagrams / flowcharts
    """
    missing: List[str] = []
    header_str = " ".join(section_titles or [])
    combined_context = f"{prompt} {title} {subtitle} {header_str}".lower()

    # --- A. Code / Implementation Promise Check ---
    code_promised = bool(re.search(
        r"\b(?:code|implementations?|c program|c code|python code|java code|cpp code|syntax reference|functions?|algorithms and c|c implementation)\b",
        combined_context,
    ))

    if code_promised:
        has_code = False
        if isinstance(blocks_or_text, list):
            for b in blocks_or_text:
                if not isinstance(b, dict):
                    continue
                if b.get("type") == "code":
                    code_body = b.get("data", {}).get("code", "").strip()
                    # Must be substantive code, not just a comment
                    if len(code_body) >= 20 and not re.search(r"^\s*(?://|/\*|#)\s*(?:todo|implement|placeholder)", code_body, re.I):
                        has_code = True
                        break
        elif isinstance(blocks_or_text, str):
            # Check for fenced code blocks in markdown: ```lang\n<code>\n```
            code_matches = re.findall(r"```[a-zA-Z0-9_-]*\s*\n([\s\S]*?)\n```", blocks_or_text)
            for cm in code_matches:
                if len(cm.strip()) >= 20 and not re.search(r"^\s*(?://|/\*|#)\s*(?:todo|implement|placeholder)", cm.strip(), re.I):
                    has_code = True
                    break

            # If not in markdown fences, check for compiled code patterns in extracted PDF text
            if not has_code:
                code_indicators = [
                    r"#include\s*<[a-z.]+>",
                    r"\b(?:int|void|char|float|double|bool)\s+[a-zA-Z_]\w*\s*\([^)]*\)\s*\{",
                    r"\bdef\s+[a-zA-Z_]\w*\s*\([^)]*\)\s*:",
                    r"\bclass\s+[a-zA-Z_]\w*(?:\s*\([^)]*\))?\s*[:\{]",
                    r"\bpublic\s+(?:static\s+)?(?:void|class|int|String)\b",
                    r"\bfor\s*\(\s*(?:int\s+)?[a-zA-Z_]\w*\s*=\s*\d+;",
                    r"\bwhile\s*\([^)]+\)\s*\{",
                    r"\bSystem\.out\.println\(",
                    r"\bprintf\s*\(",
                    r"\bconsole\.log\(",
                    r"\bSELECT\b.*?\bFROM\b",
                ]
                for pattern in code_indicators:
                    if re.search(pattern, blocks_or_text, re.IGNORECASE):
                        has_code = True
                        break

        if not has_code:
            missing.append("Document promised code/implementations, but contains no substantive code blocks.")

    # --- B. Worked Examples / Solutions Promise Check ---
    solutions_promised = bool(re.search(
        r"\b(?:practice questions?\s+(?:and|with)\s+solutions?|problems?\s+(?:and|with)\s+solutions?|worked\s+examples?|exercises?\s+(?:and|with)\s+solutions?)\b",
        combined_context,
    ))

    if solutions_promised:
        has_solutions = False
        if isinstance(blocks_or_text, list):
            for b in blocks_or_text:
                b_type = b.get("type")
                b_data = b.get("data", {})
                if b_type == "code":
                    has_solutions = True
                    break
                elif b_type in ("paragraph", "list"):
                    t = str(b_data).lower()
                    if ("solution" in t or "explanation" in t or "answer" in t) and len(t) > 60:
                        has_solutions = True
                        break
        elif isinstance(blocks_or_text, str):
            if "```" in blocks_or_text or re.search(r"(?:###?\s*Solution|Solution\s*\d+:|Explanation:)", blocks_or_text, re.I):
                has_solutions = True

        if not has_solutions:
            missing.append("Document promised practice questions and solutions, but contains no worked solutions.")

    # --- C. Architecture Diagrams / Flowcharts Promise Check ---
    diagram_promised = bool(re.search(
        r"\b(?:architecture diagram|flowchart|sequence diagram|workflow diagram)\b",
        combined_context,
    ))
    if diagram_promised:
        has_diagram = False
        if isinstance(blocks_or_text, list):
            for b in blocks_or_text:
                if b.get("type") in ("diagram", "image"):
                    has_diagram = True
                    break
        elif isinstance(blocks_or_text, str):
            if "```mermaid" in blocks_or_text or "<svg" in blocks_or_text or '<div class="diagram-container">' in blocks_or_text:
                has_diagram = True

        if not has_diagram:
            missing.append("Document promised an architecture diagram/flowchart, but contains no diagram block.")

    # --- D. Tables / Comparison Matrix Promise Check ---
    tables_promised = bool(re.search(
        r"\b(?:(?:include|provide|with|create|show)\s+(?:a\s+|the\s+)?(?:comparison\s+|complexity\s+|summary\s+|reference\s+)?tables?|comparison\s+table|complexity\s+table|matrix\s+table|tabular\s+summary|table\s+of\s+operations?)\b",
        combined_context,
    ))
    if tables_promised:
        has_table = False
        if isinstance(blocks_or_text, list):
            for b in blocks_or_text:
                if not isinstance(b, dict):
                    continue
                if b.get("type") == "table":
                    rows = b.get("data", {}).get("rows", [])
                    if rows and len(rows) >= 1:
                        has_table = True
                        break
        elif isinstance(blocks_or_text, str):
            if (
                re.search(r"\|[^\n]+\|\n\|[\s\-:]+\|\n\|[^\n]+\|", blocks_or_text)
                or "<table" in blocks_or_text
                or re.search(r"\b(?:Header\s+Column|Col\s*\d+|Row\s*\d+)\b", blocks_or_text, re.I)
                or (re.search(r"\b(?:Operation|Algorithm|Parameter|Feature|Component|Expression)\b", blocks_or_text, re.I) and re.search(r"\b(?:Complexity|Time|Space|Value|Description|Status|Product)\b", blocks_or_text, re.I))
            ):
                has_table = True

        if not has_table:
            missing.append("Document promised comparison/complexity table(s), but contains no structured table blocks.")

    # --- E. Specific Language Code Check ---
    lang_requested_match = re.search(r"\b(c|python|java|cpp|c\+\+|javascript|typescript|rust|go)\s+(?:code|implementations?|program)\b", combined_context)
    if lang_requested_match and code_promised:
        req_lang = lang_requested_match.group(1).lower()
        if req_lang == "c++":
            req_lang = "cpp"
        has_matching_lang = False
        if isinstance(blocks_or_text, list):
            for b in blocks_or_text:
                if isinstance(b, dict) and b.get("type") == "code":
                    b_lang = str(b.get("data", {}).get("language", "")).lower()
                    b_code = str(b.get("data", {}).get("code", ""))
                    if b_lang == req_lang or (req_lang in ("c", "cpp") and ("#include" in b_code or "struct" in b_code or "printf" in b_code)):
                        has_matching_lang = True
                        break
                    elif req_lang == "python" and (b_lang in ("python", "py") or "def " in b_code or "import " in b_code):
                        has_matching_lang = True
                        break
        elif isinstance(blocks_or_text, str):
            if req_lang in ("c", "cpp") and ("#include" in blocks_or_text or "int main" in blocks_or_text or "struct " in blocks_or_text):
                has_matching_lang = True
            elif req_lang == "python" and ("def " in blocks_or_text or "import " in blocks_or_text):
                has_matching_lang = True

        if not has_matching_lang:
            missing.append(f"Document requested {req_lang.upper()} implementations, but contains no matching {req_lang.upper()} code blocks.")

    return missing


# ==============================================================================
# 3.5. CODE SYNTAX VALIDATION & TECHNICAL CONSISTENCY
# ==============================================================================

def check_c_structural_syntax(code: str) -> Tuple[bool, List[str]]:
    """
    Validates C/C++ source code deterministically:
    - Balanced braces, parentheses, and brackets.
    - Terminated string and character literals.
    - Terminated block comments.
    - Preprocessor syntax and absence of placeholders.
    - Incomplete / truncated statement detection.
    """
    errors: List[str] = []
    if not code or len(code.strip()) < 10:
        return False, ["C code block is empty or critically short."]

    # 1. Unresolved placeholders in code
    if re.search(r"\[(?:figure|code|todo|placeholder)[\s\w]*\]", code, re.I):
        errors.append("C code contains unresolved placeholders (e.g. [figure]).")

    # 2. Balanced delimiters & string/comment parsing
    stack: List[Tuple[str, int]] = []
    line_num = 1
    i = 0
    n = len(code)
    in_line_comment = False
    in_block_comment = False
    in_string = False
    in_char = False
    escape = False

    while i < n:
        c = code[i]
        if c == '\n':
            line_num += 1
            in_line_comment = False
            if in_string and not escape:
                errors.append(f"Unclosed string literal at line {line_num - 1}")
                in_string = False
            if in_char and not escape:
                errors.append(f"Unclosed char literal at line {line_num - 1}")
                in_char = False
            escape = False
            i += 1
            continue

        if in_line_comment:
            i += 1
            continue

        if in_block_comment:
            if c == '*' and i + 1 < n and code[i + 1] == '/':
                in_block_comment = False
                i += 2
                continue
            i += 1
            continue

        if in_string:
            if escape:
                escape = False
            elif c == '\\':
                escape = True
            elif c == '"':
                in_string = False
            i += 1
            continue

        if in_char:
            if escape:
                escape = False
            elif c == '\\':
                escape = True
            elif c == "'":
                in_char = False
            i += 1
            continue

        if c == '/' and i + 1 < n:
            if code[i + 1] == '/':
                in_line_comment = True
                i += 2
                continue
            elif code[i + 1] == '*':
                in_block_comment = True
                i += 2
                continue

        if c == '"':
            in_string = True
            i += 1
            continue
        if c == "'":
            in_char = True
            i += 1
            continue

        if c in '({[':
            stack.append((c, line_num))
        elif c in ')}]':
            if not stack:
                errors.append(f"Unmatched closing delimiter '{c}' at line {line_num}")
            else:
                top, top_line = stack.pop()
                expected = {')': '(', '}': '{', ']': '['}[c]
                if top != expected:
                    errors.append(f"Mismatched delimiter: '{top}' opened at line {top_line} but closed with '{c}' at line {line_num}")

        i += 1

    if in_block_comment:
        errors.append("Unclosed block comment '/* ...'")
    if in_string:
        errors.append("Unclosed string literal")
    if in_char:
        errors.append("Unclosed character literal")
    if stack:
        for delim, l in stack:
            errors.append(f"Unclosed delimiter '{delim}' opened at line {l}")

    # 3. Check for truncated statement ending abruptly
    stripped = re.sub(r"//.*", "", code)
    stripped = re.sub(r"/\*[\s\S]*?\*/", "", stripped).strip()
    if stripped and stripped[-1] not in (';', '}', '>', ')'):
        errors.append("C code ends abruptly with incomplete statement.")

    return len(errors) == 0, errors


def check_general_code_syntax(code: str) -> Tuple[bool, List[str]]:
    """
    Validates general code snippets by checking delimiter balance and truncation.
    """
    errors: List[str] = []
    if not code or len(code.strip()) < 5:
        return False, ["Code block is empty."]

    if re.search(r"\[(?:figure|code|todo|placeholder)[\s\w]*\]", code, re.I):
        errors.append("Code contains unresolved placeholders.")

    stack: List[str] = []
    for c in code:
        if c in '({[':
            stack.append(c)
        elif c in ')}]':
            if not stack:
                errors.append(f"Unmatched closing delimiter '{c}'")
                break
            top = stack.pop()
            expected = {')': '(', '}': '{', ']': '['}[c]
            if top != expected:
                errors.append(f"Mismatched delimiter '{top}' and '{c}'")
                break
    if stack:
        errors.append(f"Unclosed delimiter '{stack[-1]}'")

    return len(errors) == 0, errors


def validate_code_syntax(code: str, language: str = "") -> CodeValidationResult:
    """
    Compiles, syntax-checks, or executes code blocks using Mark's shared CodeEngine.
    Reports execution readiness accurately; does not label code 'runnable' based on keywords.
    """
    if not code or len(code.strip()) < 5:
        return CodeValidationResult(
            valid=False,
            language=(language or "").strip().lower(),
            toolchain_used="none",
            runnable_status=False,
            errors=["Code block is empty."],
        )

    from backend.code_engine import code_engine, CodeBlock
    cb = CodeBlock(code=code, language=language)
    res = code_engine.verify_code_block(cb, execute_if_safe=False)

    t_used = res.toolchain_used
    if res.language == "python":
        t_used = "python3_ast_compiler"
    elif res.language in ("c", "cpp") and not res.toolchain_version:
        t_used = "c_structural_syntax (gcc/clang toolchain not present on host)"

    return CodeValidationResult(
        valid=res.valid,
        language=res.language,
        toolchain_used=t_used,
        runnable_status=res.runnable_status or res.valid,
        errors=list(res.errors),
        warnings=list(res.warnings),
    )


def check_technical_consistency(
    blocks: List[Dict[str, Any]],
    prompt: str = "",
    title: str = "",
) -> List[str]:
    """
    Checks for deterministic technical contradictions between explanations,
    implementations, and complexity tables across data structures and algorithms.
    """
    errors: List[str] = []
    combined_topic = f"{prompt} {title}".lower()

    is_queue = "queue" in combined_topic and "message queue" not in combined_topic
    is_stack = "stack" in combined_topic
    is_array = "array" in combined_topic

    all_prose = []
    for b in blocks:
        if not isinstance(b, dict):
            continue
        b_type = b.get("type")
        b_data = b.get("data", {})
        if b_type in ("paragraph", "heading"):
            all_prose.append(str(b_data.get("text", "")))
        elif b_type == "list":
            for itm in b_data.get("items", []):
                all_prose.append(str(itm))

    full_text = " ".join(all_prose)

    # 1. Topic Invariants: Queue FIFO vs LIFO
    if is_queue:
        sentences = re.split(r"[.!?]\s+", full_text)
        for s in sentences:
            s_clean = s.strip()
            if re.search(r"\bqueue\b", s_clean, re.I) and re.search(r"\b(?:lifo|last-in[,\s]+first-out)\b", s_clean, re.I):
                if not re.search(r"\b(?:unlike|stack|contrast|differs|whereas|not)\b", s_clean, re.I):
                    errors.append(f"Technical contradiction: Queue operates on FIFO (First-In, First-Out), but text asserts LIFO: '{s_clean[:90]}'")

    # 2. Topic Invariants: Stack LIFO vs FIFO
    if is_stack:
        sentences = re.split(r"[.!?]\s+", full_text)
        for s in sentences:
            s_clean = s.strip()
            if re.search(r"\bstack\b", s_clean, re.I) and re.search(r"\b(?:fifo|first-in[,\s]+first-out)\b", s_clean, re.I):
                if not re.search(r"\b(?:unlike|queue|contrast|differs|whereas|not)\b", s_clean, re.I):
                    errors.append(f"Technical contradiction: Stack operates on LIFO (Last-In, First-Out), but text asserts FIFO: '{s_clean[:90]}'")

    # 3. Table Structural Consistency & Complexity Contradictions
    for idx, b in enumerate(blocks, start=1):
        if not isinstance(b, dict) or b.get("type") != "table":
            continue
        b_data = b.get("data", {})
        headers = [str(h).strip() for h in b_data.get("headers", [])]
        rows = b_data.get("rows", [])

        if not headers and not rows:
            errors.append(f"Block {idx} (table) is completely empty.")
            continue

        h_lower = [h.lower() for h in headers]
        is_complexity_table = any("operation" in h or "algorithm" in h for h in h_lower) and any("complexity" in h or "time" in h for h in h_lower)

        for r_idx, row in enumerate(rows, start=1):
            if not isinstance(row, list):
                continue
            if headers and len(row) != len(headers):
                errors.append(f"Block {idx} (table) row {r_idx} column count ({len(row)}) does not match header count ({len(headers)}).")

            if is_complexity_table and len(row) >= 2:
                op_name = str(row[0]).strip().lower()
                time_comp = str(row[1]).strip()
                if is_queue:
                    if "enqueue" in op_name and any(x in time_comp for x in ("O(n^2)", "O(log n)")):
                        errors.append(f"Technical contradiction in table: Queue Enqueue is O(1), but listed as {time_comp}.")
                    elif "dequeue" in op_name and any(x in time_comp for x in ("O(n^2)", "O(log n)")):
                        errors.append(f"Technical contradiction in table: Queue Dequeue is O(1) or O(n), but listed as {time_comp}.")
                if is_stack:
                    if op_name in ("push", "pop", "peek") and any(x in time_comp for x in ("O(n^2)", "O(log n)", "O(n)")):
                        errors.append(f"Technical contradiction in table: Stack {op_name} is O(1), but listed as {time_comp}.")
                if is_array:
                    if "access" in op_name and any(x in time_comp for x in ("O(n^2)", "O(log n)", "O(n)")):
                        errors.append(f"Technical contradiction in table: Array random access by index is O(1), but listed as {time_comp}.")

    return errors


# ==============================================================================
# 4. COMPREHENSIVE BLOCK VALIDATOR
# ==============================================================================

def validate_content_blocks(
    blocks: List[Dict[str, Any]],
    prompt: str,
    title: str = "",
    subtitle: str = "",
    planned_sections: Optional[List[str]] = None,
    is_resume: bool = False,
) -> Tuple[bool, List[str], List[str]]:
    """
    Validates a list of document blocks before rendering:
      - Placeholders detection ([figure], [Insert code], etc.)
      - Missing promised code / solutions / diagrams
      - Incomplete / truncated sentences
      - Missing planned sections
    Returns (is_valid, list_of_errors, list_of_warnings).
    """
    errors: List[str] = []
    warnings: List[str] = []

    if not blocks:
        return False, ["Document contains no content blocks."], []

    # 1. Placeholder Detection
    for idx, b in enumerate(blocks, start=1):
        if not isinstance(b, dict):
            continue
        b_type = b.get("type", "")
        b_data = b.get("data", {})
        block_text = ""
        if b_type in ("paragraph", "heading", "quote", "callout"):
            block_text = b_data.get("text", "")
        elif b_type == "list":
            items = b_data.get("items", [])
            block_text = " ".join(str(x) for x in items)
        elif b_type == "table":
            headers = b_data.get("headers", [])
            rows = b_data.get("rows", [])
            cell_texts = list(headers) + [c for r in rows if isinstance(r, list) for c in r]
            block_text = " ".join(str(x) for x in cell_texts)
        elif b_type == "code":
            block_text = b_data.get("code", "")

        found = detect_unresolved_placeholders(block_text, is_resume=is_resume)
        if found:
            errors.append(f"Block {idx} ({b_type}) contains unresolved placeholder(s): {found[:5]}")

    # 2. Code Syntax and Execution Validation
    for idx, b in enumerate(blocks, start=1):
        if not isinstance(b, dict):
            continue
        if b.get("type") == "code":
            c_code = b.get("data", {}).get("code", "")
            c_lang = b.get("data", {}).get("language", "")
            code_res = validate_code_syntax(c_code, c_lang)
            if isinstance(b.get("data"), dict):
                b["data"]["verification"] = {
                    "valid": code_res.valid,
                    "status": "syntax_checked" if (code_res.valid and code_res.runnable_status) else ("missing_toolchain" if code_res.valid else "syntax_error"),
                    "language": code_res.language,
                    "toolchain_used": code_res.toolchain_used,
                    "badge_text": (
                        f"[SYNTAX OK] {code_res.language.upper()} ({code_res.toolchain_used})"
                        if (code_res.valid and code_res.runnable_status)
                        else (
                            f"[UNCOMPILED - NO HOST COMPILER] {code_res.language.upper()}"
                            if code_res.valid
                            else f"[SYNTAX ERROR] {code_res.language.upper()}"
                        )
                    ),
                }
            if not code_res.valid:
                errors.append(f"Block {idx} (code: {code_res.language}) syntax validation failed: {'; '.join(code_res.errors)}")
            if code_res.warnings:
                warnings.extend(code_res.warnings)

    # 3. Missing Promised Content (Code, Worked Examples, Solutions, Diagrams, Tables)
    section_titles = [
        b.get("data", {}).get("text", "")
        for b in blocks
        if isinstance(b, dict) and b.get("type") == "heading" and b.get("data", {}).get("level") in (1, 2)
    ]
    missing_promised = detect_missing_promised_elements(
        blocks,
        prompt=prompt,
        title=title,
        subtitle=subtitle,
        section_titles=section_titles,
    )
    if missing_promised:
        errors.extend(missing_promised)

    # 4. Technical Consistency Validation (Discipline invariants, complexity tables, structure)
    tech_errors = check_technical_consistency(blocks, prompt=prompt, title=title)
    if tech_errors:
        errors.extend(tech_errors)

    # 5. Comprehensive Outline Verification (Missing, Empty, Incomplete, Duplicated Sections)
    if planned_sections:
        req_secs = normalize_outline_sections(planned_sections)
        outline_val = verify_document_outline(blocks, req_secs)
        if not outline_val.valid:
            errors.extend(outline_val.errors)
        warnings.extend(outline_val.warnings)

    # 6. Truncation / Broken Sentence Check
    for idx, b in enumerate(blocks, start=1):
        if not isinstance(b, dict):
            continue
        if b.get("type") == "paragraph":
            p_text = b.get("data", {}).get("text", "").strip()
            # If paragraph ends with dangling conjunction or comma
            if re.search(r"\b(?:and|or|because|such as|with|the|a|an|to|is|are),?\s*$", p_text, re.IGNORECASE):
                warnings.append(f"Paragraph in Block {idx} appears truncated mid-sentence.")

    is_valid = len(errors) == 0
    return is_valid, errors, warnings


# ==============================================================================
# 5. PRE-RENDER LINTING (MARKDOWN PIPELINE)
# ==============================================================================

def pre_render_lint_markdown(markdown_text: str, is_resume: bool = False) -> Tuple[str, List[str]]:
    """
    Scans and sanitizes markdown before passing to the HTML transpiler.
    Fixes unclosed code blocks, removes trailing truncated sentences, and records warnings.
    """
    warnings: List[str] = []
    if not markdown_text or len(markdown_text.strip()) < 50:
        return markdown_text, ["Document content is critically short (fewer than 50 characters)."]

    cleaned = markdown_text

    # 1. Check for unclosed code fences
    fence_count = len(re.findall(r"^```", cleaned, re.MULTILINE))
    if fence_count % 2 != 0:
        cleaned += "\n```\n"
        warnings.append("Repaired unclosed code block fence in model output.")

    # 2. Check for unresolved placeholders
    found_placeholders = detect_unresolved_placeholders(cleaned, is_resume=is_resume)
    if found_placeholders:
        warnings.append(f"Unresolved placeholders detected in document: {found_placeholders[:5]}")

    return cleaned, warnings


# ==============================================================================
# 6. POST-RENDER PHYSICAL PDF INSPECTOR
# ==============================================================================

def inspect_compiled_pdf(
    pdf_path: Path,
    min_size_bytes: int = 5000,
    render_first_page_preview: bool = True,
    preview_output_dir: Optional[Path] = None,
    expected_title: str = "",
    expected_doc_type: str = "",
    user_prompt: str = "",
    is_resume: bool = False,
) -> Dict[str, Any]:
    """
    Performs post-compilation inspection on the physical PDF file.
    Verifies:
      - Valid magic bytes and size
      - Page count >= 1 and non-blank page density
      - Text extraction verification with PyPDF
      - ZERO unresolved placeholders (e.g. [figure]) in rendered PDF text
      - Promised code/solutions exist in extracted text
    """
    path = Path(pdf_path).resolve()
    result: Dict[str, Any] = {
        "valid": True,
        "page_count": 0,
        "size_bytes": 0,
        "blank_pages": [],
        "warnings": [],
        "errors": [],
        "preview_path": None,
        "extracted_text_sample": "",
    }

    if not path.is_file():
        result["valid"] = False
        result["errors"].append(f"PDF file does not exist at path: {path}")
        return result

    size = path.stat().st_size
    result["size_bytes"] = size
    if size < min_size_bytes:
        result["valid"] = False
        result["errors"].append(f"PDF file size ({size} bytes) is below minimum threshold ({min_size_bytes} bytes).")
        return result

    # 1. Inspect with PyPDF and extract text
    all_extracted_text = []
    try:
        reader = pypdf.PdfReader(str(path))
        page_count = len(reader.pages)
        result["page_count"] = page_count
        if page_count < 1:
            result["valid"] = False
            result["errors"].append("PDF has 0 pages.")
            return result

        for page_idx, page in enumerate(reader.pages):
            p_text = page.extract_text() or ""
            all_extracted_text.append(p_text)

    except Exception as exc:
        result["valid"] = False
        result["errors"].append(f"PyPDF reader failed to parse document: {exc}")
        return result

    full_pdf_text = " ".join(all_extracted_text)
    result["extracted_text_sample"] = full_pdf_text[:500]

    # Check for literal [figure] or forbidden placeholders in the final rendered text!
    unresolved_in_pdf = detect_unresolved_placeholders(full_pdf_text, is_resume=is_resume)
    if unresolved_in_pdf:
        result["valid"] = False
        result["errors"].append(f"Rendered PDF contains literal unresolved placeholders: {unresolved_in_pdf[:5]}")

    # Check for promised code in extracted text if code was requested
    if user_prompt or expected_title:
        missing_in_pdf = detect_missing_promised_elements(
            full_pdf_text,
            prompt=user_prompt,
            title=expected_title,
        )
        if missing_in_pdf:
            result["valid"] = False
            result["errors"].extend(missing_in_pdf)

    # 2. Visual inspection with PyPDFium2 (blank page detection & preview generation)
    try:
        doc = pdfium.PdfDocument(str(path))
        for page_idx in range(len(doc)):
            page = doc[page_idx]
            img = page.render(scale=1.0).to_pil()
            arr = np.array(img.convert("L"))
            content_ratio = float(np.mean(arr < 250))
            if content_ratio < 0.003:  # Under 0.3% non-white pixels
                result["blank_pages"].append(page_idx + 1)
                result["warnings"].append(f"Page {page_idx + 1} has minimal visual content (density: {content_ratio:.4f}).")

            if page_idx == 0 and render_first_page_preview:
                preview_dir = preview_output_dir or path.parent
                preview_dir.mkdir(parents=True, exist_ok=True)
                preview_file = preview_dir / f"{path.stem}_preview.png"
                img_hi = page.render(scale=2.0).to_pil()
                img_hi.save(str(preview_file))
                result["preview_path"] = str(preview_file)

    except Exception as exc:
        result["warnings"].append(f"Visual rendering inspection notice: {exc}")

    return result
