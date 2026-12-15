"""
================================================================================
MARK AI ASSISTANT — REUSABLE DOCUMENT DESIGN SYSTEM & TEMPLATES
================================================================================
Defines professional typography, color palettes, CSS Paged Media layouts,
and document-type tailored templates:
  - Technical Report
  - Cheat Sheet
  - Programming Guide
  - Academic Notes
  - Research Document
  - Tutorial
================================================================================
"""

import re
from typing import Dict, Any, Optional, Tuple
from pygments.formatters import HtmlFormatter

# ==============================================================================
# DOCUMENT TYPES
# ==============================================================================

DOC_TYPE_TECHNICAL_REPORT = "Technical Report"
DOC_TYPE_CHEAT_SHEET = "Cheat Sheet"
DOC_TYPE_PROGRAMMING_GUIDE = "Programming Guide"
DOC_TYPE_ACADEMIC_NOTES = "Academic Notes"
DOC_TYPE_RESEARCH_DOCUMENT = "Research Document"
DOC_TYPE_TUTORIAL = "Tutorial"
DOC_TYPE_TECHNICAL_DOCUMENT = "Technical Document"

ALL_DOC_TYPES = [
    DOC_TYPE_TECHNICAL_REPORT,
    DOC_TYPE_CHEAT_SHEET,
    DOC_TYPE_PROGRAMMING_GUIDE,
    DOC_TYPE_ACADEMIC_NOTES,
    DOC_TYPE_RESEARCH_DOCUMENT,
    DOC_TYPE_TUTORIAL,
    DOC_TYPE_TECHNICAL_DOCUMENT,
]


def detect_document_type(prompt: str, explicit_type: Optional[str] = None) -> str:
    """
    Infers the optimal document type from prompt keywords or explicit type argument.
    """
    if explicit_type and explicit_type.strip():
        req = explicit_type.strip().lower()
        for dt in ALL_DOC_TYPES:
            if req in dt.lower():
                return dt

    text = prompt.lower()

    if any(k in text for k in ["cheat sheet", "cheatsheet", "quick reference", "summary sheet", "cheat-sheet"]):
        return DOC_TYPE_CHEAT_SHEET
    elif any(k in text for k in ["guide", "programming guide", "handbook", "manual", "exception handling", "api reference"]):
        return DOC_TYPE_PROGRAMMING_GUIDE
    elif any(k in text for k in ["notes", "study notes", "lecture notes", "exam prep", "revision notes", "academic"]):
        return DOC_TYPE_ACADEMIC_NOTES
    elif any(k in text for k in ["research", "investigation", "case study", "whitepaper"]):
        return DOC_TYPE_RESEARCH_DOCUMENT
    elif any(k in text for k in ["tutorial", "walkthrough", "how-to", "how to", "step-by-step", "step by step"]):
        return DOC_TYPE_TUTORIAL
    elif any(k in text for k in ["report", "technical report", "specification", "security report", "audit"]):
        return DOC_TYPE_TECHNICAL_REPORT
    else:
        return DOC_TYPE_TECHNICAL_REPORT


# ==============================================================================
# PYGMENTS SYNTAX HIGHLIGHTING CSS GENERATOR
# ==============================================================================

def get_pygments_css(style_name: str = "one-dark") -> str:
    """Returns Pygments CSS rules scoped to .codehilite."""
    try:
        formatter = HtmlFormatter(style=style_name)
        return formatter.get_style_defs(".codehilite")
    except Exception:
        formatter = HtmlFormatter(style="default")
        return formatter.get_style_defs(".codehilite")


# ==============================================================================
# CSS STYLESHEET BUILDER PER TEMPLATE
# ==============================================================================

FONT_IMPORTS = """
@import url('https://fonts.googleapis.com/css2?family=Fira+Code:wght@400;500;600&family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600;700&family=Montserrat:wght@500;600;700;800&family=Merriweather:ital,wght@0,300;0,400;0,700;1,300&display=swap');
"""

BASE_RESET_AND_TYPOGRAPHY = """
*, *::before, *::after {
    box-sizing: border-box;
}

body {
    margin: 0;
    padding: 0;
    font-size: 9.5pt;
    line-height: 1.6;
    color: #1e293b;
    -webkit-font-smoothing: antialiased;
}

h1, h2, h3, h4, h5, h6 {
    page-break-after: avoid;
    break-after: avoid;
    line-height: 1.25;
}

p {
    margin-top: 0;
    margin-bottom: 9pt;
    text-align: justify;
    text-justify: inter-word;
}

/* Intelligent Page Breaks */
h1, h2, h3 {
    break-after: avoid-page;
    page-break-after: avoid;
}

table, .codehilite, pre, blockquote, .card, .callout, .diagram-container, .math-block {
    break-inside: avoid;
    page-break-inside: avoid;
}

/* Beautiful Comparison Tables */
table {
    width: 100%;
    border-collapse: separate;
    border-spacing: 0;
    margin: 14pt 0;
    font-size: 8.5pt;
    border-radius: 6px;
    overflow: hidden;
    border: 1px solid #cbd5e1;
    background-color: #ffffff;
}

thead {
    display: table-header-group;
}

thead th {
    font-family: 'Inter', sans-serif;
    font-weight: 700;
    font-size: 8pt;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    padding: 8pt 10pt;
    text-align: left;
    border-bottom: 2px solid #0f172a;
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
    padding: 6.5pt 10pt;
    border-bottom: 1px solid #e2e8f0;
    border-right: 1px solid #e2e8f0;
    vertical-align: top;
    color: #334155;
}

td:last-child {
    border-right: none;
}

tbody tr:last-child td {
    border-bottom: none;
}

/* Syntax-Highlighted Code Blocks */
.codehilite {
    background-color: #0d1117 !important;
    border: 1px solid #30363d;
    border-radius: 6px;
    margin: 12pt 0;
    overflow-x: hidden;
    position: relative;
    box-shadow: 0 1px 3px rgba(0,0,0,0.08);
}

.codehilite pre {
    font-family: 'JetBrains Mono', 'Fira Code', Consolas, Monaco, monospace;
    font-size: 8pt;
    line-height: 1.5;
    padding: 10pt 12pt;
    margin: 0;
    background: transparent !important;
    color: #e6edf3;
    white-space: pre-wrap;
    word-break: break-all;
}

.codehilite code {
    background-color: transparent !important;
    color: inherit;
    padding: 0;
    border: none;
    font-family: inherit;
    font-size: inherit;
}

/* Code Verification Pill for PDF */
.codehilite + p > em:first-child {
    display: inline-block;
    font-family: 'JetBrains Mono', 'Fira Code', monospace;
    font-size: 7pt;
    font-style: normal;
    font-weight: 500;
    color: #0369a1;
    background: #f0f9ff;
    border: 1px solid #bae6fd;
    border-radius: 3px;
    padding: 1.5pt 5pt;
    margin-top: -6pt;
    margin-bottom: 6pt;
    letter-spacing: 0.02em;
}

/* Inline Code */
code {
    font-family: 'JetBrains Mono', 'Fira Code', Consolas, monospace;
    font-size: 8pt;
    background-color: #f1f5f9;
    color: #0f172a;
    padding: 1.5pt 4pt;
    border-radius: 4px;
    border: 1px solid #e2e8f0;
}

/* Lists */
ul, ol {
    margin-top: 0;
    margin-bottom: 9pt;
    padding-left: 18pt;
}

li {
    margin-bottom: 3.5pt;
}

/* Styled Callout Blocks */
blockquote, .callout {
    margin: 12pt 0;
    padding: 8pt 14pt;
    border-radius: 0 6px 6px 0;
    border-left: 4px solid #3b82f6;
    background-color: #f0f7ff;
    color: #1e3a8a;
    font-size: 9pt;
}

blockquote p {
    margin: 0;
    text-align: left;
}

.callout-tip {
    border-left-color: #10b981;
    background-color: #f0fdf4;
    color: #064e3b;
}

.callout-warning {
    border-left-color: #f59e0b;
    background-color: #fffbeb;
    color: #78350f;
}

.callout-important {
    border-left-color: #8b5cf6;
    background-color: #f5f3ff;
    color: #4c1d95;
}

/* Mathematical Rendering */
.math-block {
    margin: 14pt 0;
    padding: 8pt;
    text-align: center;
    background-color: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 6px;
}

.math-inline {
    display: inline-block;
    vertical-align: middle;
}

/* Vector Diagrams */
.diagram-container {
    margin: 16pt 0;
    padding: 12pt;
    background-color: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    text-align: center;
}

.diagram-container svg {
    max-width: 100%;
    height: auto;
    display: inline-block;
}

hr {
    border: none;
    border-top: 1px solid #e2e8f0;
    margin: 18pt 0;
}
"""


def build_template_css(doc_type: str) -> str:
    """
    Constructs a customized, publication-grade CSS stylesheet adapted to the specific document type.
    """
    clean_type = detect_document_type(doc_type)
    pygments_css = get_pygments_css("one-dark")

    # 1. Technical Report
    if clean_type == DOC_TYPE_TECHNICAL_REPORT:
        template_specific = f"""
        @page {{
            size: A4 portrait;
            margin: 0.9in 0.85in 0.85in 0.85in;
            
            @top-left {{
                content: "MARK AI // TECHNICAL REPORT";
                font-family: 'Inter', sans-serif;
                font-size: 7pt;
                font-weight: 700;
                letter-spacing: 0.08em;
                color: #64748b;
                border-bottom: 1px solid #e2e8f0;
                padding-bottom: 4pt;
            }}
            @top-right {{
                content: "CONFIDENTIAL / VERIFIED";
                font-family: 'Inter', sans-serif;
                font-size: 7pt;
                font-weight: 600;
                color: #94a3b8;
                border-bottom: 1px solid #e2e8f0;
                padding-bottom: 4pt;
            }}
            @bottom-left {{
                content: "AUTONOMOUS LOCAL ENGINE · QWEN 3.5";
                font-family: 'Inter', sans-serif;
                font-size: 7pt;
                color: #94a3b8;
            }}
            @bottom-right {{
                content: "Page " counter(page) " of " counter(pages);
                font-family: 'Inter', sans-serif;
                font-size: 7.5pt;
                font-weight: 700;
                color: #0f172a;
            }}
        }}

        @page:first {{
            margin-top: 0.8in;
            @top-left {{ content: none; border: none; }}
            @top-right {{ content: none; border: none; }}
        }}

        body {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
        }}

        h1 {{
            font-family: 'Montserrat', 'Inter', sans-serif;
            font-size: 21pt;
            font-weight: 800;
            color: #0f172a;
            border-bottom: 2.5px solid #0f172a;
            padding-bottom: 8pt;
            margin-top: 0;
            margin-bottom: 16pt;
            letter-spacing: -0.025em;
        }}

        h2 {{
            font-family: 'Montserrat', 'Inter', sans-serif;
            font-size: 13.5pt;
            font-weight: 700;
            color: #1e293b;
            border-bottom: 1px solid #cbd5e1;
            padding-bottom: 4pt;
            margin-top: 22pt;
            margin-bottom: 10pt;
            letter-spacing: -0.015em;
        }}

        h3 {{
            font-family: 'Inter', sans-serif;
            font-size: 11pt;
            font-weight: 600;
            color: #2563eb;
            margin-top: 14pt;
            margin-bottom: 6pt;
        }}

        thead th {{
            background-color: #0f172a;
            color: #ffffff;
        }}
        """

    # 2. Cheat Sheet
    elif clean_type == DOC_TYPE_CHEAT_SHEET:
        template_specific = f"""
        @page {{
            size: A4 portrait;
            margin: 0.45in 0.5in;
            
            @top-left {{
                content: "QUICK REFERENCE // CHEAT SHEET";
                font-family: 'Inter', sans-serif;
                font-size: 6.5pt;
                font-weight: 700;
                letter-spacing: 0.08em;
                color: #0f766e;
            }}
            @top-right {{
                content: "MARK HIGH-DENSITY SYNTAX CARD";
                font-family: 'Inter', sans-serif;
                font-size: 6.5pt;
                font-weight: 600;
                color: #64748b;
            }}
            @bottom-right {{
                content: "Page " counter(page) " of " counter(pages);
                font-family: 'Inter', sans-serif;
                font-size: 7pt;
                font-weight: 700;
                color: #0f766e;
            }}
            @bottom-left {{
                content: "PRESERVE ACCURACY · PRODUCTION READY";
                font-family: 'Inter', sans-serif;
                font-size: 6.5pt;
                color: #94a3b8;
            }}
        }}

        body {{
            font-family: 'Inter', -apple-system, sans-serif;
            font-size: 8.5pt;
            line-height: 1.45;
        }}

        h1 {{
            font-family: 'Montserrat', sans-serif;
            font-size: 16pt;
            font-weight: 800;
            color: #0f766e;
            border-bottom: 2px solid #0f766e;
            padding-bottom: 4pt;
            margin-top: 0;
            margin-bottom: 10pt;
            text-transform: uppercase;
            letter-spacing: -0.01em;
        }}

        h2 {{
            font-family: 'Montserrat', sans-serif;
            font-size: 11pt;
            font-weight: 700;
            color: #134e4a;
            background-color: #ccfbf1;
            padding: 3pt 6pt;
            border-radius: 4px;
            border-left: 3px solid #0d9488;
            margin-top: 14pt;
            margin-bottom: 6pt;
        }}

        h3 {{
            font-family: 'Inter', sans-serif;
            font-size: 9.5pt;
            font-weight: 700;
            color: #0f766e;
            margin-top: 8pt;
            margin-bottom: 4pt;
        }}

        table {{
            margin: 6pt 0 10pt 0;
            font-size: 8pt;
        }}

        thead th {{
            background-color: #134e4a;
            color: #ffffff;
            padding: 4.5pt 6pt;
            font-size: 7.5pt;
        }}

        td {{
            padding: 4pt 6pt;
        }}

        .codehilite {{
            margin: 6pt 0;
        }}

        .codehilite pre {{
            padding: 6pt 8pt;
            font-size: 7.5pt;
            line-height: 1.35;
        }}

        p {{
            margin-bottom: 5pt;
        }}
        """

    # 3. Programming Guide
    elif clean_type == DOC_TYPE_PROGRAMMING_GUIDE:
        template_specific = f"""
        @page {{
            size: A4 portrait;
            margin: 0.85in 0.8in;
            
            @top-left {{
                content: "DEVELOPER GUIDE // SPECIFICATION";
                font-family: 'Inter', sans-serif;
                font-size: 7pt;
                font-weight: 700;
                letter-spacing: 0.08em;
                color: #4338ca;
            }}
            @top-right {{
                content: "SYNTAX-HIGHLIGHTED ARCHITECTURE";
                font-family: 'Inter', sans-serif;
                font-size: 7pt;
                font-weight: 600;
                color: #94a3b8;
            }}
            @bottom-left {{
                content: "ENGINEERED BY MARK";
                font-family: 'Inter', sans-serif;
                font-size: 7pt;
                color: #94a3b8;
            }}
            @bottom-right {{
                content: "Page " counter(page) " of " counter(pages);
                font-family: 'Inter', sans-serif;
                font-size: 7.5pt;
                font-weight: 700;
                color: #4338ca;
            }}
        }}

        body {{
            font-family: 'Inter', -apple-system, sans-serif;
        }}

        h1 {{
            font-family: 'Montserrat', sans-serif;
            font-size: 20pt;
            font-weight: 800;
            color: #1e1b4b;
            border-bottom: 2px solid #4338ca;
            padding-bottom: 6pt;
            margin-top: 0;
            margin-bottom: 14pt;
        }}

        h2 {{
            font-family: 'Montserrat', sans-serif;
            font-size: 13pt;
            font-weight: 700;
            color: #312e81;
            margin-top: 20pt;
            margin-bottom: 8pt;
            border-bottom: 1px solid #e0e7ff;
            padding-bottom: 4pt;
        }}

        h3 {{
            font-family: 'Inter', sans-serif;
            font-size: 10.5pt;
            font-weight: 600;
            color: #4338ca;
            margin-top: 12pt;
            margin-bottom: 5pt;
        }}

        thead th {{
            background-color: #1e1b4b;
            color: #ffffff;
        }}

        .codehilite {{
            border-color: #3730a3;
        }}
        """

    # 4. Academic Notes
    elif clean_type == DOC_TYPE_ACADEMIC_NOTES:
        template_specific = f"""
        @page {{
            size: A4 portrait;
            margin: 0.9in 0.85in;
            
            @top-left {{
                content: "ACADEMIC STUDY NOTES // REFERENCE";
                font-family: 'Inter', sans-serif;
                font-size: 7pt;
                font-weight: 700;
                letter-spacing: 0.08em;
                color: #831843;
            }}
            @top-right {{
                content: "THEORY & PRINCIPLES";
                font-family: 'Inter', sans-serif;
                font-size: 7pt;
                font-weight: 600;
                color: #94a3b8;
            }}
            @bottom-left {{
                content: "SCHOLARLY COMPILATION";
                font-family: 'Inter', sans-serif;
                font-size: 7pt;
                color: #94a3b8;
            }}
            @bottom-right {{
                content: "Page " counter(page) " of " counter(pages);
                font-family: 'Inter', sans-serif;
                font-size: 7.5pt;
                font-weight: 700;
                color: #831843;
            }}
        }}

        body {{
            font-family: 'Inter', -apple-system, sans-serif;
        }}

        h1 {{
            font-family: 'Montserrat', serif;
            font-size: 19pt;
            font-weight: 800;
            color: #831843;
            border-bottom: 2px solid #9d174d;
            padding-bottom: 6pt;
            margin-top: 0;
            margin-bottom: 14pt;
        }}

        h2 {{
            font-family: 'Montserrat', sans-serif;
            font-size: 13pt;
            font-weight: 700;
            color: #9d174d;
            border-bottom: 1px solid #fbcfe8;
            padding-bottom: 3pt;
            margin-top: 18pt;
            margin-bottom: 8pt;
        }}

        h3 {{
            font-family: 'Inter', sans-serif;
            font-size: 10.5pt;
            font-weight: 600;
            color: #b45309;
            margin-top: 12pt;
            margin-bottom: 4pt;
        }}

        thead th {{
            background-color: #831843;
            color: #ffffff;
        }}

        blockquote {{
            border-left-color: #be185d;
            background-color: #fdf2f8;
            color: #831843;
        }}
        """

    # 5. Default / Fallback
    else:
        template_specific = f"""
        @page {{
            size: A4 portrait;
            margin: 0.9in 0.85in;
            @top-left {{
                content: "MARK DOCUMENT ENGINE";
                font-family: 'Inter', sans-serif;
                font-size: 7pt;
                font-weight: 700;
                color: #64748b;
            }}
            @bottom-right {{
                content: "Page " counter(page) " of " counter(pages);
                font-family: 'Inter', sans-serif;
                font-size: 7.5pt;
                font-weight: 700;
                color: #0f172a;
            }}
        }}

        body {{
            font-family: 'Inter', sans-serif;
        }}

        h1 {{
            font-family: 'Montserrat', sans-serif;
            font-size: 20pt;
            font-weight: 800;
            color: #0f172a;
            border-bottom: 2px solid #0f172a;
            padding-bottom: 6pt;
        }}

        h2 {{
            font-family: 'Montserrat', sans-serif;
            font-size: 13pt;
            font-weight: 700;
            color: #1e293b;
        }}

        thead th {{
            background-color: #0f172a;
            color: #ffffff;
        }}
        """

    return f"""
    {FONT_IMPORTS}
    {BASE_RESET_AND_TYPOGRAPHY}
    {pygments_css}
    {template_specific}
    """
