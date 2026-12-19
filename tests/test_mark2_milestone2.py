"""
Milestone 2 Test Suite for Mark 2.0:
- Desktop Operator (app resolution, window listing, screen inspection, real app open/close, screenshot)
- File Manager (search, organize_folder, duplicate detection, rename, move, read_document)
- Document Generator (PDF, DOCX, XLSX generation & read-back verification)
"""

import sys
import tempfile
import time
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.desktop.operator import desktop_operator
from backend.files.manager import file_manager
from backend.files.doc_generator import DocumentGenerator
from backend.operator_core.engine import OperatorEngine
from backend.operator_core.permissions import PermissionManager
from backend.operator_core.tool_registry import OperatorToolRegistry
from backend.persistence.database import MarkDatabase


class TestMark2Milestone2(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_01_desktop_operator_resolve_windows_and_notepad(self):
        active, _ = desktop_operator.is_session_active()
        self.assertTrue(active)
        notepad_exe = desktop_operator.resolve_executable("notepad")
        self.assertIsNotNone(notepad_exe)
        wins = desktop_operator.list_windows()
        self.assertIsInstance(wins, list)

        # Launch notepad, verify window/process, then close cleanly
        open_res = desktop_operator.open_app("notepad")
        self.assertTrue(open_res["success"], f"open_app failed: {open_res}")
        self.assertTrue(open_res["verified"])
        time.sleep(0.5)
        close_res = desktop_operator.window_action("Notepad", "close")
        self.assertTrue(close_res["success"])

    def test_02_desktop_inspect_and_screenshot(self):
        scr = desktop_operator.inspect_screen()
        self.assertTrue(scr["success"])
        shot_path = self.tmp_dir / "shot.png"
        shot = desktop_operator.capture_screenshot(str(shot_path))
        self.assertTrue(shot["success"])
        self.assertTrue(shot["verified"])
        self.assertTrue(shot_path.is_file())

    def test_03_file_organize_search_duplicates_move_rename(self):
        folder = self.tmp_dir / "downloads_sim"
        folder.mkdir()
        (folder / "notes.pdf").write_bytes(b"%PDF-1.4 fake pdf content")
        (folder / "photo.png").write_bytes(b"png-bytes-123")
        (folder / "archive.zip").write_bytes(b"zip-bytes")
        (folder / "dup1.txt").write_text("identical content here", encoding="utf-8")
        (folder / "dup2.txt").write_text("identical content here", encoding="utf-8")

        dups = file_manager.find_duplicates(str(folder))
        self.assertTrue(dups["success"])
        self.assertEqual(dups["duplicate_groups_count"], 1)

        org = file_manager.organize_folder(str(folder))
        self.assertTrue(org["success"])
        self.assertTrue(org["verified"])
        self.assertEqual(org["moved_count"], 5)
        self.assertTrue((folder / "PDFs" / "notes.pdf").is_file())
        self.assertTrue((folder / "Images" / "photo.png").is_file())
        self.assertTrue((folder / "Archives" / "archive.zip").is_file())
        self.assertTrue((folder / "Documents" / "dup1.txt").is_file())

        search_pdf = file_manager.search_files(directory=str(folder), extension=".pdf")
        self.assertTrue(search_pdf["success"])
        self.assertEqual(search_pdf["count"], 1)

        ren = file_manager.rename_file(str(folder / "Documents" / "dup1.txt"), "renamed_dup.txt")
        self.assertTrue(ren["success"])
        self.assertTrue((folder / "Documents" / "renamed_dup.txt").is_file())

    def test_04_generate_and_read_pdf_docx_xlsx(self):
        gen = DocumentGenerator(output_dir=self.tmp_dir / "reports")

        pdf_res = gen.generate_pdf_report(
            title="Test Deadlines Report",
            output_path=str(self.tmp_dir / "reports" / "test.pdf"),
            include_tasks=True,
            sections=[{"heading": "Notes", "content": "Prepared autonomously by Mark 2.0."}],
        )
        self.assertTrue(pdf_res["success"], f"PDF failed: {pdf_res}")
        self.assertTrue(pdf_res["verified"])
        self.assertGreaterEqual(pdf_res["pages"], 1)
        read_pdf = file_manager.read_document(pdf_res["output_path"])
        self.assertTrue(read_pdf["success"])
        self.assertIn("Test Deadlines Report", read_pdf["content"])

        docx_res = gen.generate_docx_report(
            title="Test Word Report",
            output_path=str(self.tmp_dir / "reports" / "test.docx"),
            include_tasks=True,
            sections=[{"heading": "Scope", "content": "DOCX verification content."}],
        )
        self.assertTrue(docx_res["success"], f"DOCX failed: {docx_res}")
        self.assertTrue(docx_res["verified"])
        read_docx = file_manager.read_document(docx_res["output_path"])
        self.assertTrue(read_docx["success"])
        self.assertIn("DOCX verification content", read_docx["content"])

        xlsx_res = gen.generate_xlsx_report(
            title="Test Excel Workbook",
            output_path=str(self.tmp_dir / "reports" / "test.xlsx"),
            include_tasks=True,
        )
        self.assertTrue(xlsx_res["success"], f"XLSX failed: {xlsx_res}")
        self.assertTrue(xlsx_res["verified"])
        read_xlsx = file_manager.read_document(xlsx_res["output_path"])
        self.assertTrue(read_xlsx["success"])
        self.assertIn("Tasks", read_xlsx["content"])


if __name__ == "__main__":
    unittest.main()
