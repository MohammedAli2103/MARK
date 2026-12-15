"""
================================================================================
MARK AI ASSISTANT — MASTER WEASYPRINT RENDERING ENGINE
================================================================================
Combines the Intelligent Design System, Markdown/Math/Diagram Transpiler,
and Quality Inspector into a single deterministic, publication-grade compiler.
================================================================================
"""

import contextlib
import io
import logging
import os
from pathlib import Path
import sys
from typing import Any, Dict, Optional, Tuple, Union

from backend.pdf.design_system import build_template_css, detect_document_type
from backend.pdf.preprocessor import transpile_markdown_to_html
from backend.pdf.quality_inspector import (
    pre_render_lint_markdown,
    inspect_compiled_pdf,
    detect_unresolved_placeholders,
    QualityInspectionError,
)

logger = logging.getLogger("Mark.WeasyRenderer")

# Windows GTK3 configuration
def _configure_windows_dll_search_paths() -> None:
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
            except (AttributeError, OSError):
                pass
            if path_str not in os.environ.get("PATH", ""):
                os.environ["PATH"] = path_str + os.pathsep + os.environ.get("PATH", "")

    if valid_dirs:
        existing = os.environ.get("WEASYPRINT_DLL_DIRECTORIES", "")
        all_dirs = valid_dirs + ([existing] if existing else [])
        os.environ["WEASYPRINT_DLL_DIRECTORIES"] = ";".join(all_dirs)


_configure_windows_dll_search_paths()

# Lazy load WeasyPrint
class WeasyPrintDependencyError(RuntimeError):
    """Raised when WeasyPrint or its required external C libraries (GTK3/Pango) are missing."""
    pass


_weasyprint_available = False
_weasyprint_import_error: Optional[str] = None
HTML = None
CSS = None

try:
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        from weasyprint import HTML as _HTML, CSS as _CSS
    HTML = _HTML
    CSS = _CSS
    _weasyprint_available = True
except (ImportError, OSError) as _exc:
    _weasyprint_available = False
    _weasyprint_import_error = str(_exc)


def is_weasyprint_available() -> bool:
    return _weasyprint_available and HTML is not None


def compile_markdown_to_pdf(
    markdown_content: str,
    output_pdf_path: Union[str, Path],
    doc_type: str = "Technical Document",
    title: str = "Mark Document",
    save_html_preview: bool = True,
    render_preview_image: bool = True,
    user_prompt: str = "",
    is_resume: bool = False,
) -> Tuple[str, Dict[str, Any]]:
    """
    Compiles raw markdown content into a publication-grade PDF using WeasyPrint,
    customized according to the requested document template.
    """
    if not is_weasyprint_available():
        raise RuntimeError(
            f"WeasyPrint is unavailable on this system: {_weasyprint_import_error}. "
            "Please install the GTK3 runtime from https://github.com/tschoonj/GTK-for-Windows-Runtime-Environment-Installer/releases"
        )

    target_path = Path(output_pdf_path).resolve()
    target_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Pre-render placeholder check & linting
    unresolved_before = detect_unresolved_placeholders(markdown_content, is_resume=is_resume)
    if unresolved_before:
        raise QualityInspectionError(
            f"Cannot compile PDF: document contains unresolved placeholders: {unresolved_before[:5]}"
        )

    linted_markdown, pre_warnings = pre_render_lint_markdown(markdown_content, is_resume=is_resume)

    # 2. Transpile to semantic HTML with MathML, Pygments, and SVGs
    html_body = transpile_markdown_to_html(linted_markdown)

    # 3. Build document-specific CSS styling
    template_css = build_template_css(doc_type)

    # 4. Wrap into full HTML5 document
    full_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{title}</title>
    <style>
{template_css}
    </style>
</head>
<body>
{html_body}
</body>
</html>"""

    # 5. Save HTML preview alongside the PDF
    if save_html_preview:
        html_preview = target_path.with_suffix(".html")
        try:
            html_preview.write_text(full_html, encoding="utf-8")
        except Exception as e:
            logger.debug(f"Failed to write HTML preview: {e}")

    # 6. Render PDF via WeasyPrint
    try:
        doc = HTML(string=full_html)
        doc.write_pdf(target=str(target_path))
    except Exception as exc:
        logger.error(f"WeasyPrint compilation failed: {exc}")
        raise RuntimeError(f"WeasyPrint failed to compile PDF: {exc}") from exc

    # 7. Post-render Quality Assurance Inspection
    inspection = inspect_compiled_pdf(
        target_path,
        render_first_page_preview=render_preview_image,
        expected_title=title,
        expected_doc_type=doc_type,
        user_prompt=user_prompt,
        is_resume=is_resume,
    )
    if pre_warnings:
        inspection["warnings"].extend(pre_warnings)

    if not inspection.get("valid", True):
        err_msg = "; ".join(inspection.get("errors", ["Compiled PDF failed quality inspection"]))
        logger.error(f"Compiled PDF quality inspection failed: {err_msg}")
        raise QualityInspectionError(f"Compiled PDF failed quality inspection: {err_msg}")

    logger.info(f"PDF successfully compiled: '{target_path.name}' ({inspection.get('page_count')} pages, {inspection.get('size_bytes')} bytes)")
    return str(target_path), inspection
