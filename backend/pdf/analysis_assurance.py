"""
Mark PDF Output Assurance - Analysis & Document Audit Assurance.
Manages extraction validation, multi-page boundary tracking, and guarantees
that PDF extraction failures are tracked and diagnosed independently from LLM response truncation.
"""

from dataclasses import dataclass, field
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("Mark.PDF.AnalysisAssurance")


@dataclass
class PDFExtractionAudit:
    file_id: str
    filename: str
    is_valid_pdf: bool
    page_count: int = 0
    word_count: int = 0
    extracted_chars: int = 0
    extraction_successful: bool = True
    extraction_error: Optional[str] = None
    has_text: bool = True
    has_images: bool = False
    section_headings: List[str] = field(default_factory=list)
    extraction_truncated: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "file_id": self.file_id,
            "filename": self.filename,
            "is_valid_pdf": self.is_valid_pdf,
            "page_count": self.page_count,
            "word_count": self.word_count,
            "extracted_chars": self.extracted_chars,
            "extraction_successful": self.extraction_successful,
            "extraction_error": self.extraction_error,
            "has_text": self.has_text,
            "section_headings": self.section_headings,
            "extraction_truncated": self.extraction_truncated,
        }


class PDFAnalysisAssurance:
    """Guarantees PDF analysis integrity and separates extraction errors from truncation."""

    @classmethod
    def audit_pdf_file(cls, file_path: Path, file_id: str, original_filename: str) -> PDFExtractionAudit:
        """Audits an uploaded PDF file and verifies extraction integrity."""
        if not file_path.is_file():
            return PDFExtractionAudit(
                file_id=file_id,
                filename=original_filename,
                is_valid_pdf=False,
                extraction_successful=False,
                extraction_error="File does not exist on disk.",
            )

        try:
            from pypdf import PdfReader
            reader = PdfReader(str(file_path))
            page_count = len(reader.pages)
            if page_count == 0:
                return PDFExtractionAudit(
                    file_id=file_id,
                    filename=original_filename,
                    is_valid_pdf=False,
                    page_count=0,
                    extraction_successful=False,
                    extraction_error="PDF has 0 pages.",
                )

            extracted_text = []
            headings = []
            has_images = False
            import re

            for idx, page in enumerate(reader.pages, start=1):
                try:
                    txt = page.extract_text() or ""
                    extracted_text.append(txt)
                    if len(page.images) > 0:
                        has_images = True
                    for line in txt.splitlines():
                        s_line = line.strip()
                        if s_line and (
                            re.match(r"^Section\s+[0-9]+[:\s\-]", s_line, re.IGNORECASE)
                            or re.match(r"^Chapter\s+[0-9]+[:\s\-]", s_line, re.IGNORECASE)
                            or re.match(r"^(?:[0-9]+[\.\)]|#{1,3})\s+[A-Za-z]", s_line)
                        ) and len(s_line) < 100:
                            if s_line not in headings:
                                headings.append(s_line)
                except Exception as pe:
                    logger.warning(f"[PDF.AnalysisAssurance] Page {idx} extraction warning: {pe}")

            full_text = "\n".join(extracted_text).strip()
            words = full_text.split()

            return PDFExtractionAudit(
                file_id=file_id,
                filename=original_filename,
                is_valid_pdf=True,
                page_count=page_count,
                word_count=len(words),
                extracted_chars=len(full_text),
                extraction_successful=len(full_text) > 0 or has_images,
                has_text=len(full_text) > 0,
                has_images=has_images,
                section_headings=headings[:10],
            )

        except Exception as exc:
            return PDFExtractionAudit(
                file_id=file_id,
                filename=original_filename,
                is_valid_pdf=False,
                extraction_successful=False,
                extraction_error=f"Failed to parse PDF: {exc}",
            )


pdf_analysis_assurance = PDFAnalysisAssurance()
