"""
================================================================================
MARK AI ASSISTANT — MARKDOWN, MATH & DIAGRAM PREPROCESSOR
================================================================================
Preprocesses raw Markdown into high-fidelity semantic HTML:
- Transpiles LaTeX math ($...$ and $$...$$) into native MathML via latex2mathml.
- Transpiles Mermaid flowchart and sequence diagrams into crisp, vector SVGs.
- Formats code blocks with Pygments syntax highlighting.
- Transforms blockquotes into professional styled callout cards.
- Cleans and resolves stray placeholders before typesetting.
================================================================================
"""

import html
import re
from typing import Dict, List, Optional, Tuple
import uuid

import markdown
import latex2mathml.converter


# ==============================================================================
# 1. MATHEMATICAL RENDERING (LATEX -> MATHML)
# ==============================================================================

def render_math_to_mathml(text: str) -> str:
    """
    Finds LaTeX math expressions in markdown and converts them into native MathML.
    Handles block equations ($$ ... $$ and \\[ ... \\]) and inline math ($ ... $ and \\( ... \\)).
    """
    if not text:
        return ""

    # 1. Block math: $$ ... $$
    def replace_block_math(match):
        latex = match.group(1).strip()
        try:
            mathml = latex2mathml.converter.convert(latex)
            return f'\n\n<div class="math-block">{mathml}</div>\n\n'
        except Exception:
            return f'\n\n<div class="math-block"><code>{html.escape(latex)}</code></div>\n\n'

    text = re.sub(r"\$\$([\s\S]*?)\$\$", replace_block_math, text)
    text = re.sub(r"\\\[([\s\S]*?)\\\]", replace_block_math, text)

    # 2. Inline math: $ ... $
    def replace_inline_math(match):
        latex = match.group(1).strip()
        # Avoid matching common currency amounts like $50 or $100.00
        if re.match(r"^\d+(?:\.\d+)?$", latex):
            return f"${latex}$"
        try:
            mathml = latex2mathml.converter.convert(latex)
            return f'<span class="math-inline">{mathml}</span>'
        except Exception:
            return f'<span class="math-inline"><code>{html.escape(latex)}</code></span>'

    text = re.sub(r"(?<!\\)\$([^\$\n]+?)(?<!\\)\$", replace_inline_math, text)
    text = re.sub(r"\\\(([^\n]+?)\\\)", replace_inline_math, text)

    return text


# ==============================================================================
# 2. DIAGRAM ENGINE (MERMAID -> VECTOR SVG)
# ==============================================================================

def mermaid_to_svg(mermaid_code: str) -> str:
    """
    Converts common Mermaid diagram syntax (flowcharts and sequence diagrams)
    into high-resolution, resolution-independent vector SVG graphics.
    """
    lines = [l.strip() for l in mermaid_code.strip().splitlines() if l.strip() and not l.strip().startswith("%%")]
    if not lines:
        return ""

    first_line = lines[0].lower()

    # Case A: Sequence Diagram
    if "sequencediagram" in first_line:
        participants = []
        messages = []
        for line in lines[1:]:
            part_match = re.match(r"^participant\s+([A-Za-z0-9_]+)(?:\s+as\s+(.+))?", line, re.I)
            if part_match:
                p_id = part_match.group(1)
                p_label = part_match.group(2) or p_id
                if p_id not in [p["id"] for p in participants]:
                    participants.append({"id": p_id, "label": p_label.strip('"\'')})
                continue

            msg_match = re.match(r"^([A-Za-z0-9_]+)\s*(->>|-->>|->|-->)\s*([A-Za-z0-9_]+)\s*:\s*(.+)$", line)
            if msg_match:
                src, arrow, dst, text = msg_match.groups()
                for p in (src, dst):
                    if p not in [x["id"] for x in participants]:
                        participants.append({"id": p, "label": p})
                messages.append({"src": src, "dst": dst, "arrow": arrow, "text": text.strip()})

        if not participants:
            participants = [{"id": "Client", "label": "Client App"}, {"id": "Server", "label": "Mark AI Server"}]

        p_count = len(participants)
        col_width = 150
        width = max(480, p_count * col_width + 50)
        row_height = 42
        height = 75 + len(messages) * row_height + 35

        svg = [f'<svg width="{width}" height="{height}" xmlns="http://www.w3.org/2000/svg" style="font-family: \'Inter\', sans-serif;">']
        svg.append('''<defs>
          <marker id="m_arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="#2563eb" />
          </marker>
        </defs>''')

        x_map = {}
        for idx, p in enumerate(participants):
            cx = 35 + idx * col_width + col_width // 2
            x_map[p["id"]] = cx
            # Participant box
            svg.append(f'<rect x="{cx - 55}" y="12" width="110" height="30" rx="6" fill="#0f172a" />')
            svg.append(f'<text x="{cx}" y="31" fill="#ffffff" font-size="10" font-weight="600" text-anchor="middle">{html.escape(p["label"])}</text>')
            # Lifeline
            svg.append(f'<line x1="{cx}" y1="42" x2="{cx}" y2="{height - 15}" stroke="#cbd5e1" stroke-width="1.5" stroke-dasharray="4 4" />')

        y = 70
        for m in messages:
            x1 = x_map.get(m["src"], 50)
            x2 = x_map.get(m["dst"], 200)
            is_dotted = "--" in m["arrow"]
            dash = ' stroke-dasharray="4 4"' if is_dotted else ''
            svg.append(f'<line x1="{x1}" y1="{y}" x2="{x2}" y2="{y}" stroke="#2563eb" stroke-width="1.5"{dash} marker-end="url(#m_arrow)" />')
            mid_x = (x1 + x2) // 2
            label_len = len(m["text"])
            svg.append(f'<rect x="{mid_x - label_len*3.2 - 5}" y="{y - 14}" width="{label_len*6.4 + 10}" height="13" fill="#ffffff" rx="3"/>')
            svg.append(f'<text x="{mid_x}" y="{y - 4}" fill="#1e293b" font-size="9" font-weight="500" text-anchor="middle">{html.escape(m["text"])}</text>')
            y += row_height

        svg.append('</svg>')
        return "\n".join(svg)

    # Case B: Flowchart / Architecture Graph
    is_horizontal = " lr" in first_line
    nodes = {}
    edges = []

    node_pattern = re.compile(r'([A-Za-z0-9_]+)\s*(?:\[([^\]]+)\]|\(([^\)]+)\)|\{([^\}]+)\})')
    edge_pattern = re.compile(r'([A-Za-z0-9_]+)\s*(?:-->|---|==>|-\.->)\s*(?:\|([^\|]+)\|)?\s*([A-Za-z0-9_]+)')

    for line in lines[1:]:
        ematch = edge_pattern.search(line)
        if ematch:
            src, elabel, dst = ematch.groups()
            edges.append({"src": src, "dst": dst, "label": (elabel or "").strip()})
            if src not in nodes: nodes[src] = src
            if dst not in nodes: nodes[dst] = dst

        for nmatch in node_pattern.finditer(line):
            nid = nmatch.group(1)
            nlabel = nmatch.group(2) or nmatch.group(3) or nmatch.group(4) or nid
            nodes[nid] = nlabel.strip()

    if not nodes:
        nodes = {"A": "Entry Point", "B": "Processing Pipeline", "C": "Output"}
        edges = [{"src": "A", "dst": "B", "label": ""}, {"src": "B", "dst": "C", "label": ""}]

    node_list = list(nodes.keys())
    if is_horizontal:
        col_w = 160
        width = max(500, len(node_list) * col_w + 40)
        height = 120
        pos = {nid: (25 + idx * col_w, 35) for idx, nid in enumerate(node_list)}
    else:
        row_h = 70
        width = 460
        height = max(160, len(node_list) * row_h + 35)
        pos = {nid: (155, 20 + idx * row_h) for idx, nid in enumerate(node_list)}

    svg = [f'<svg width="{width}" height="{height}" xmlns="http://www.w3.org/2000/svg" style="font-family: \'Inter\', sans-serif;">']
    svg.append('''<defs>
      <marker id="f_arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#475569" />
      </marker>
    </defs>''')

    for e in edges:
        p1 = pos.get(e["src"])
        p2 = pos.get(e["dst"])
        if p1 and p2:
            if is_horizontal:
                x1, y1 = p1[0] + 120, p1[1] + 18
                x2, y2 = p2[0], p2[1] + 18
            else:
                x1, y1 = p1[0] + 75, p1[1] + 36
                x2, y2 = p2[0] + 75, p2[1]
            svg.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#64748b" stroke-width="1.8" marker-end="url(#f_arrow)"/>')
            if e["label"]:
                mx, my = (x1 + x2) // 2, (y1 + y2) // 2 - 3
                svg.append(f'<text x="{mx}" y="{my}" fill="#64748b" font-size="8" font-weight="600" text-anchor="middle">{html.escape(e["label"])}</text>')

    for nid, (x, y) in pos.items():
        label = nodes.get(nid, nid)
        nw, nh = (120, 38) if is_horizontal else (150, 36)
        svg.append(f'<rect x="{x}" y="{y}" width="{nw}" height="{nh}" rx="6" fill="#0f172a" stroke="#334155" stroke-width="1"/>')
        svg.append(f'<text x="{x + nw//2}" y="{y + 23}" fill="#ffffff" font-size="10" font-weight="600" text-anchor="middle">{html.escape(label[:26])}</text>')

    svg.append('</svg>')
    return "\n".join(svg)


def render_diagrams_to_svg(markdown_text: str) -> str:
    """
    Extracts ```mermaid code blocks and replaces them with clean vector SVG containers.
    """
    if not markdown_text:
        return ""

    def replace_mermaid(match):
        code = match.group(1).strip()
        svg = mermaid_to_svg(code)
        if svg:
            return f'\n\n<div class="diagram-container">\n{svg}\n</div>\n\n'
        return f'\n\n<pre><code>{html.escape(code)}</code></pre>\n\n'

    pattern = re.compile(r"```mermaid\s*\n([\s\S]*?)\n```", re.IGNORECASE)
    return pattern.sub(replace_mermaid, markdown_text)


# ==============================================================================
# 3. CALLOUTS & PLACEHOLDERS PREPROCESSOR
# ==============================================================================

def render_styled_callouts(markdown_text: str) -> str:
    """
    Transforms markdown blockquotes into styled callout cards (Tip, Warning, Important).
    """
    if not markdown_text:
        return ""

    def transform_callout(match):
        kind = match.group(1).upper()
        content = match.group(2).strip()
        css_class = "callout"
        if "TIP" in kind:
            css_class = "callout callout-tip"
        elif "WARN" in kind:
            css_class = "callout callout-warning"
        elif "IMPORTANT" in kind:
            css_class = "callout callout-important"

        return f'\n\n<blockquote class="{css_class}"><strong>{kind.title()}:</strong> {content}</blockquote>\n\n'

    # Matches > [!NOTE] text or > Tip: text
    pattern = re.compile(r"^>\s*\[!(NOTE|TIP|WARNING|IMPORTANT)\]\s*([\s\S]*?)(?=\n\n|\n[^\>]|$)", re.MULTILINE | re.IGNORECASE)
    result = pattern.sub(transform_callout, markdown_text)

    pattern_simple = re.compile(r"^>\s*(Note|Tip|Warning|Important):\s*([\s\S]*?)(?=\n\n|\n[^\>]|$)", re.MULTILINE | re.IGNORECASE)
    result = pattern_simple.sub(transform_callout, result)

    return result


def mask_code_blocks(markdown_text: str) -> Tuple[str, Dict[str, str]]:
    """
    Protects fenced code blocks and inline code spans from generic text rewriting,
    math transpilation, placeholder cleaning, or callout transformations.
    Replaces each code block with an inert unique marker: @@@CODE_BLOCK_xyz@@@.
    """
    code_map: Dict[str, str] = {}
    counter = 0

    # 1. Mask fenced code blocks: ```lang ... ``` or ~~~lang ... ~~~
    def replace_fenced(match):
        nonlocal counter
        counter += 1
        key = f"@@@CODE_BLOCK_{counter}_{uuid.uuid4().hex[:8]}@@@"
        code_map[key] = match.group(0)
        return key

    fenced_pattern = re.compile(r"(```[^\n]*\n[\s\S]*?\n```|~~~[^\n]*\n[\s\S]*?\n~~~)", re.MULTILINE)
    masked_text = fenced_pattern.sub(replace_fenced, markdown_text)

    # 2. Mask inline code: `...`
    def replace_inline(match):
        nonlocal counter
        counter += 1
        key = f"@@@INLINE_CODE_{counter}_{uuid.uuid4().hex[:8]}@@@"
        code_map[key] = match.group(0)
        return key

    inline_pattern = re.compile(r"(`[^`\n]+`)")
    masked_text = inline_pattern.sub(replace_inline, masked_text)

    return masked_text, code_map


def unmask_code_blocks(text: str, code_map: Dict[str, str]) -> str:
    """
    Restores masked code blocks to their exact original representation.
    """
    if not code_map or not text:
        return text
    for key, original in code_map.items():
        text = text.replace(key, original)
    return text


def clean_unresolved_placeholders(markdown_text: str) -> str:
    """
    Sanitizes markdown whitespace without silently stripping placeholders,
    ensuring unresolved placeholders are caught by quality inspection.
    """
    if not markdown_text:
        return ""
    # Clean harmless HTML comments or empty markers, but preserve text tokens for inspection
    cleaned = re.sub(r"<!--\s*(?:placeholder|todo|metric)\s*-->", "", markdown_text, flags=re.IGNORECASE)
    return cleaned


# ==============================================================================
# 4. MASTER TRANSPILER: MARKDOWN -> HIGH-FIDELITY HTML5
# ==============================================================================

def transpile_markdown_to_html(markdown_text: str) -> str:
    """
    Full pipeline converting raw markdown to semantic HTML with:
      - Pygments syntax highlighted code blocks
      - MathML rendered LaTeX equations
      - Vector SVG rendered Mermaid diagrams
      - Styled callouts
    Protects all code blocks and inline technical notation from generic
    math and placeholder transformations.
    """
    if not markdown_text:
        return ""

    # Step 1: Render Mermaid diagrams before masking generic code blocks
    text = render_diagrams_to_svg(markdown_text)

    # Step 2: Protect code blocks and inline code from text/math transformations
    masked_text, code_map = mask_code_blocks(text)

    # Step 3: Clean raw placeholders in prose
    text = clean_unresolved_placeholders(masked_text)

    # Step 4: Render LaTeX math to MathML (only in prose, code is protected)
    text = render_math_to_mathml(text)

    # Step 5: Render callouts
    text = render_styled_callouts(text)

    # Step 6: Restore pristine code blocks before markdown compilation
    text = unmask_code_blocks(text, code_map)

    # Step 7: Convert with Python-Markdown using Pygments CodeHilite
    extensions = [
        "tables",
        "fenced_code",
        "codehilite",
        "sane_lists",
        "nl2br",
    ]
    extension_configs = {
        "codehilite": {
            "guess_lang": False,
            "linenums": False,
            "css_class": "codehilite",
        }
    }

    html_output = markdown.markdown(
        text,
        extensions=extensions,
        extension_configs=extension_configs,
        output_format="html5",
    )

    return html_output
