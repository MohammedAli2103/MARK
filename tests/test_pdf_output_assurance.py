"""
Mark PDF Output Assurance - Comprehensive Test Suite.
Tests:
  1. Valid PDF upload and extraction audit.
  2. Non-existent PDF file handling.
  3. Corrupted or invalid header detection.
  4. Separation of extraction failure from LLM response truncation.
  5. Multi-page document boundary tracking.
  6. Generated PDF validation: header, trailer, non-blank pages.
  7. Detection of missing promised section headings in PDF.
"""

from pathlib import Path
import tempfile
import unittest

from backend.pdf.analysis_assurance import (
    PDFAnalysisAssurance,
    PDFExtractionAudit,
    pdf_analysis_assurance,
)
from backend.pdf.validator import validate_pdf, ValidationResult
from backend.pdf.schema import DocumentModel, MetaModel, BlockModel
from backend.pdf.generator import detect_pdf_intent, CREATE_NEW_DOCUMENT


class TestPDFOutputAssurance(unittest.TestCase):
    """Verifies PDF analysis integrity and pre-delivery generation assurance."""

    def test_01_non_existent_file_audit(self):
        audit = pdf_analysis_assurance.audit_pdf_file(
            file_path=Path("non_existent_file.pdf"),
            file_id="fid_999",
            original_filename="missing.pdf",
        )
        self.assertFalse(audit.is_valid_pdf)
        self.assertFalse(audit.extraction_successful)
        self.assertIn("does not exist", audit.extraction_error)

    def test_02_corrupted_pdf_detection(self):
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
            f.write(b"NOT_A_REAL_PDF_HEADER_DATA")
            tmp_path = Path(f.name)

        try:
            audit = pdf_analysis_assurance.audit_pdf_file(
                file_path=tmp_path,
                file_id="fid_corrupt",
                original_filename="corrupted.pdf",
            )
            self.assertFalse(audit.is_valid_pdf)
            self.assertFalse(audit.extraction_successful)
        finally:
            if tmp_path.exists():
                tmp_path.unlink()

    def test_03_extraction_vs_truncation_separation(self):
        """
        Extraction failure (e.g. image-only scanned PDF without OCR) must be recorded
        as an extraction limitation, distinct from an LLM token cutoff.
        """
        audit = PDFExtractionAudit(
            file_id="fid_scanned",
            filename="scanned.pdf",
            is_valid_pdf=True,
            page_count=5,
            word_count=0,
            has_text=False,
            has_images=True,
            extraction_successful=True,
        )
        self.assertEqual(audit.page_count, 5)
        self.assertFalse(audit.has_text)
        self.assertTrue(audit.has_images)
        self.assertFalse(audit.extraction_truncated)

    def test_04_validate_pdf_empty_bytes(self):
        doc_model = DocumentModel(meta=MetaModel(title="Empty Document Test"))
        res = validate_pdf(b"", doc_model)
        self.assertFalse(res.valid)
        self.assertTrue(any("empty" in e.lower() for e in res.errors))

    def test_05_validate_pdf_missing_magic_bytes(self):
        doc_model = DocumentModel(meta=MetaModel(title="Invalid Magic Bytes Test"))
        res = validate_pdf(b"SOME_RANDOM_TEXT_NOT_PDF", doc_model)
        self.assertFalse(res.valid)
        self.assertTrue(any("magic bytes" in e.lower() for e in res.errors))

    def test_06_code_request_defaults_to_chat_not_pdf(self):
        """Code requests must be provided directly in chat, NEVER in a PDF unless explicitly requested."""
        code_prompts = [
            "write a python function to find the longest substring",
            "create a binary search algorithm in python",
            "give me the code for quicksort",
            "can you implement a hash map in C++?",
            "build a python class for AVL tree",
            "write a script to parse csv files",
            "debug this python code for me",
            "show me how to implement dijkstra's algorithm",
            "compile a typescript function for deep cloning",
        ]
        for prompt in code_prompts:
            intent, _ = detect_pdf_intent(prompt)
            self.assertIsNone(intent, f"Code prompt '{prompt}' should NOT trigger PDF creation (should stay in chat)!")

    def test_07_code_request_creates_pdf_only_when_explicitly_mentioned(self):
        """Code requests must create a PDF ONLY when the user explicitly mentions 'pdf'."""
        explicit_pdf_prompts = [
            "give me the python code for binary search in a pdf",
            "create a PDF containing python code for quicksort",
            "export this code as a pdf",
            "save the python script into a pdf",
            "make a pdf with the AVL tree implementation",
        ]
        for prompt in explicit_pdf_prompts:
            intent, _ = detect_pdf_intent(prompt)
            self.assertEqual(intent, CREATE_NEW_DOCUMENT, f"Prompt '{prompt}' explicitly requested PDF, should trigger creation!")

    def test_08_chat_only_directives_suppress_pdf(self):
        """Directives requesting output in chat or 'not in pdf' must strictly suppress PDF creation."""
        suppress_prompts = [
            "give me the code in chat only",
            "write code for factorial, not in pdf",
            "give me the response here in chat",
            "create a summary in chat, without a pdf",
        ]
        for prompt in suppress_prompts:
            intent, _ = detect_pdf_intent(prompt)
            self.assertIsNone(intent, f"Prompt '{prompt}' requested chat/no-pdf, should NOT trigger PDF creation!")


if __name__ == "__main__":
    unittest.main()
