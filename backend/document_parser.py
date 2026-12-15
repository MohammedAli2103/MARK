"""
Multimodal Document Parser for Mark.
Extracts structured text, layout, and metadata from:
- PDFs (PyMuPDF / fitz, pypdf fallback)
- Presentations (python-pptx with slide titles, shapes, tables, speaker notes)
- Images (PNG/JPG/WEBP via pytesseract OCR, Ollama vision, and PIL metadata)
- Plain Text & Code (UTF-8 / Latin-1 decoded source files)
"""

import base64
import json
import os
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.request import Request, urlopen

try:
    import pymupdf
except ImportError:
    try:
        import fitz as pymupdf
    except ImportError:
        pymupdf = None

try:
    import pptx
except ImportError:
    pptx = None

try:
    import pytesseract
    from PIL import Image
except ImportError:
    pytesseract = None
    Image = None

try:
    import pypdf
except ImportError:
    pypdf = None


@dataclass
class ExtractedDocument:
    filename: str
    file_type: str
    text: str
    page_count: int = 1
    metadata: Dict[str, Any] = field(default_factory=dict)
    word_count: int = 0
    char_count: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "filename": self.filename,
            "file_type": self.file_type,
            "text": self.text,
            "page_count": self.page_count,
            "metadata": self.metadata,
            "word_count": self.word_count,
            "char_count": self.char_count,
        }


class DocumentParser:
    OLLAMA_TAGS_URL = "http://127.0.0.1:11434/api/tags"
    OLLAMA_CHAT_URL = "http://127.0.0.1:11434/api/chat"

    def __init__(self):
        self._tesseract_available = self._detect_tesseract()

    def _detect_tesseract(self) -> bool:
        if pytesseract is None:
            return False
        if shutil.which("tesseract"):
            return True
        candidates = [
            r"C:\Program Files\Tesseract-OCR\tesseract.exe",
            r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
            Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Tesseract-OCR" / "tesseract.exe",
        ]
        for c in candidates:
            if Path(c).is_file():
                pytesseract.pytesseract.tesseract_cmd = str(c)
                return True
        return False

    def parse_file(self, file_path: Path, original_filename: Optional[str] = None) -> ExtractedDocument:
        """
        Detects file type and extracts comprehensive text and metadata.
        """
        p = Path(file_path)
        if not p.is_file():
            raise FileNotFoundError(f"File not found: {file_path}")

        fname = original_filename or p.name
        ext = p.suffix.lower().lstrip(".")

        if ext == "pdf":
            return self._parse_pdf(p, fname)
        elif ext in ("pptx", "ppt"):
            return self._parse_pptx(p, fname)
        elif ext in ("png", "jpg", "jpeg", "webp", "bmp", "gif"):
            return self._parse_image(p, fname, ext)
        else:
            return self._parse_text_or_code(p, fname, ext)

    def _parse_pdf(self, path: Path, filename: str) -> ExtractedDocument:
        pages_text: List[str] = []
        meta: Dict[str, Any] = {}

        # 1. Primary: PyMuPDF
        if pymupdf is not None:
            try:
                doc = pymupdf.open(str(path))
                meta = {
                    "title": doc.metadata.get("title", ""),
                    "author": doc.metadata.get("author", ""),
                    "subject": doc.metadata.get("subject", ""),
                    "creator": doc.metadata.get("creator", ""),
                }
                for i, page in enumerate(doc, start=1):
                    p_txt = page.get_text("text").strip()
                    if p_txt:
                        pages_text.append(f"--- [Page {i}] ---\n{p_txt}")
                doc.close()
            except Exception as exc:
                pages_text.clear()

        # 2. Fallback: pypdf
        if not pages_text and pypdf is not None:
            try:
                reader = pypdf.PdfReader(str(path))
                for i, p in enumerate(reader.pages, start=1):
                    p_txt = (p.extract_text() or "").strip()
                    if p_txt:
                        pages_text.append(f"--- [Page {i}] ---\n{p_txt}")
            except Exception:
                pass

        full_text = "\n\n".join(pages_text).strip()
        if not full_text:
            full_text = f"[PDF Document: {filename} contained no extractable textual content.]"

        words = len(full_text.split())
        return ExtractedDocument(
            filename=filename,
            file_type="pdf",
            text=full_text,
            page_count=len(pages_text) or 1,
            metadata=meta,
            word_count=words,
            char_count=len(full_text),
        )

    def _parse_pptx(self, path: Path, filename: str) -> ExtractedDocument:
        if pptx is None:
            return ExtractedDocument(
                filename=filename,
                file_type="pptx",
                text=f"[Presentation: {filename} - python-pptx library not installed.]",
                page_count=1,
            )

        slides_text: List[str] = []
        try:
            prs = pptx.Presentation(str(path))
            for i, slide in enumerate(prs.slides, start=1):
                slide_parts: List[str] = []

                # Extract slide title if available
                title = ""
                if slide.shapes.title and slide.shapes.title.text.strip():
                    title = slide.shapes.title.text.strip()
                    slide_parts.append(f"Title: {title}")

                # Extract text from shapes and tables
                for shape in slide.shapes:
                    if shape == slide.shapes.title:
                        continue
                    if shape.has_text_frame:
                        s_txt = shape.text.strip()
                        if s_txt:
                            slide_parts.append(s_txt)
                    elif shape.has_table:
                        table = shape.table
                        rows = []
                        for row in table.rows:
                            r_cells = [cell.text.strip() for cell in row.cells]
                            if any(r_cells):
                                rows.append(" | ".join(r_cells))
                        if rows:
                            slide_parts.append("Table:\n" + "\n".join(rows))

                # Extract speaker notes
                if slide.has_notes_slide:
                    notes_txt = slide.notes_slide.notes_text_frame.text.strip()
                    if notes_txt:
                        slide_parts.append(f"Speaker Notes: {notes_txt}")

                if slide_parts:
                    content = "\n".join(slide_parts)
                    slides_text.append(f"--- [Slide {i}{(': ' + title) if title else ''}] ---\n{content}")
                else:
                    slides_text.append(f"--- [Slide {i}] --- (Empty or Graphic Only)")

        except Exception as exc:
            slides_text.append(f"[Error extracting PPTX presentation: {exc}]")

        full_text = "\n\n".join(slides_text).strip()
        words = len(full_text.split())
        return ExtractedDocument(
            filename=filename,
            file_type="pptx",
            text=full_text,
            page_count=len(slides_text) or 1,
            metadata={"total_slides": len(slides_text)},
            word_count=words,
            char_count=len(full_text),
        )

    def _parse_image(self, path: Path, filename: str, ext: str) -> ExtractedDocument:
        img_info = {}
        ocr_text = ""
        vision_description = ""

        # 1. PIL metadata
        if Image is not None:
            try:
                with Image.open(path) as img:
                    img_info = {
                        "width": img.width,
                        "height": img.height,
                        "format": img.format or ext.upper(),
                        "mode": img.mode,
                    }
                    # 2. Check pytesseract OCR
                    if self._tesseract_available:
                        try:
                            raw_ocr = pytesseract.image_to_string(img)
                            if raw_ocr and raw_ocr.strip():
                                ocr_text = raw_ocr.strip()
                        except Exception:
                            pass
            except Exception as e:
                img_info["error"] = str(e)

        # 3. Vision Model Route via Ollama (e.g. llava, qwen-vl)
        vision_model = self._find_ollama_vision_model()
        if vision_model:
            vision_description = self._query_ollama_vision(path, vision_model)

        # Assemble summary
        parts = [
            f"[Image File: {filename} ({img_info.get('width', '?')}x{img_info.get('height', '?')} {ext.upper()}, mode: {img_info.get('mode', '?')})]"
        ]
        if ocr_text:
            parts.append(f"Extracted OCR Text:\n{ocr_text}")
        if vision_description:
            parts.append(f"Visual Analysis ({vision_model}):\n{vision_description}")

        if not ocr_text and not vision_description:
            parts.append(
                "Image ingested. (Local OCR binary and multimodal vision models are not currently configured; metadata extracted.)"
            )

        full_text = "\n\n".join(parts)
        words = len(full_text.split())
        return ExtractedDocument(
            filename=filename,
            file_type="image",
            text=full_text,
            page_count=1,
            metadata=img_info,
            word_count=words,
            char_count=len(full_text),
        )

    def _find_ollama_vision_model(self) -> Optional[str]:
        """Detects if any vision-capable models are loaded in Ollama."""
        try:
            req = Request(self.OLLAMA_TAGS_URL, headers={"Accept": "application/json"})
            with urlopen(req, timeout=2.0) as resp:
                data = json.loads(resp.read().decode())
                models = [m.get("name", "") for m in data.get("models", [])]
                vision_keywords = ("llava", "qwen-vl", "qwen2.5-vl", "moondream", "minicpm-v", "bakllava")
                for m in models:
                    if any(vk in m.lower() for vk in vision_keywords):
                        return m
        except Exception:
            pass
        return None

    def _query_ollama_vision(self, path: Path, model_name: str) -> str:
        """Sends base64-encoded image to local vision model."""
        try:
            img_bytes = path.read_bytes()
            b64_str = base64.b64encode(img_bytes).decode("utf-8")
            payload = json.dumps({
                "model": model_name,
                "messages": [
                    {
                        "role": "user",
                        "content": "Describe this image in detail, including all visible text, diagrams, labels, and data values.",
                        "images": [b64_str],
                    }
                ],
                "stream": False,
                "options": {"temperature": 0.2},
            }).encode("utf-8")

            req = Request(self.OLLAMA_CHAT_URL, data=payload, headers={"Content-Type": "application/json"}, method="POST")
            with urlopen(req, timeout=30.0) as resp:
                data = json.loads(resp.read().decode())
                return data.get("message", {}).get("content", "").strip()
        except Exception as exc:
            return f"[Vision analysis error: {exc}]"

    def _parse_text_or_code(self, path: Path, filename: str, ext: str) -> ExtractedDocument:
        raw_bytes = path.read_bytes()

        # Attempt UTF-8, then fallback to Latin-1
        try:
            content = raw_bytes.decode("utf-8")
        except UnicodeDecodeError:
            try:
                content = raw_bytes.decode("latin-1")
            except Exception:
                content = raw_bytes.decode("utf-8", errors="replace")

        line_count = len(content.splitlines())
        words = len(content.split())
        return ExtractedDocument(
            filename=filename,
            file_type=ext or "text",
            text=content,
            page_count=max(1, line_count // 50),
            metadata={"lines": line_count, "encoding": "utf-8"},
            word_count=words,
            char_count=len(content),
        )


# Global singleton
document_parser = DocumentParser()
