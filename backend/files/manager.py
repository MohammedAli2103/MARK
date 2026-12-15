"""
Module F — Local File & Document Management Controller for Mark 2.0.
Supports file search, reading (PDF/DOCX/XLSX/Text), directory organization,
duplicate detection (SHA-256), renaming, moving, and folder creation with verification.
"""

from collections import defaultdict
from datetime import datetime
import hashlib
import logging
import os
from pathlib import Path
import shutil
from typing import Any, Dict, List, Optional

try:
    import pymupdf
except ImportError:
    pymupdf = None

try:
    import docx
except ImportError:
    docx = None

try:
    import openpyxl
except ImportError:
    openpyxl = None

from backend.desktop.operator import KNOWN_FOLDERS, resolve_user_folder

logger = logging.getLogger("Mark.Files.Manager")

SKIP_DIRS = {".git", "node_modules", ".venv", "venv", "__pycache__", ".pytest_cache", "$RECYCLE.BIN", "System Volume Information"}

CATEGORY_EXT_MAP: Dict[str, str] = {
    ".pdf": "PDFs",
    ".doc": "Documents",
    ".docx": "Documents",
    ".txt": "Documents",
    ".md": "Documents",
    ".rtf": "Documents",
    ".odt": "Documents",
    ".xls": "Spreadsheets",
    ".xlsx": "Spreadsheets",
    ".csv": "Spreadsheets",
    ".ods": "Spreadsheets",
    ".ppt": "Presentations",
    ".pptx": "Presentations",
    ".jpg": "Images",
    ".jpeg": "Images",
    ".png": "Images",
    ".gif": "Images",
    ".webp": "Images",
    ".svg": "Images",
    ".bmp": "Images",
    ".mp3": "Audio",
    ".wav": "Audio",
    ".flac": "Audio",
    ".m4a": "Audio",
    ".mp4": "Video",
    ".mkv": "Video",
    ".mov": "Video",
    ".avi": "Video",
    ".zip": "Archives",
    ".rar": "Archives",
    ".7z": "Archives",
    ".tar": "Archives",
    ".gz": "Archives",
    ".exe": "Installers",
    ".msi": "Installers",
    ".msix": "Installers",
    ".py": "Code",
    ".js": "Code",
    ".ts": "Code",
    ".html": "Code",
    ".css": "Code",
    ".json": "Code",
    ".yaml": "Code",
    ".yml": "Code",
}


class FileManager:
    """Handles local file discovery, reading, organization, and deduplication."""

    @staticmethod
    def _resolve_search_roots(directory: Optional[str]) -> List[Path]:
        if directory and directory.strip():
            p = resolve_user_folder(directory)
            return [p] if p.exists() else []
        roots = []
        for key in ("downloads", "documents", "desktop"):
            p = KNOWN_FOLDERS[key]
            if p.is_dir():
                roots.append(p)
        return roots

    def search_files(
        self,
        query: str = "",
        directory: Optional[str] = None,
        extension: str = "",
        sort_by: str = "mtime",
        limit: int = 20,
        max_depth: int = 4,
    ) -> Dict[str, Any]:
        roots = self._resolve_search_roots(directory)
        if not roots:
            return {"success": False, "verified": False, "error": f"Directory not found: {directory}"}

        q_low = (query or "").strip().lower()
        ext_norm = extension.strip().lower()
        if ext_norm and not ext_norm.startswith("."):
            ext_norm = f".{ext_norm}"

        matches: List[Dict[str, Any]] = []
        for root in roots:
            root_depth = len(root.parts)
            for cur_root, dirs, files in os.walk(root):
                cur_path = Path(cur_root)
                dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not d.startswith(".")]
                if len(cur_path.parts) - root_depth >= max_depth:
                    dirs[:] = []
                for fname in files:
                    fpath = cur_path / fname
                    if ext_norm and fpath.suffix.lower() != ext_norm:
                        continue
                    if q_low and q_low not in fname.lower():
                        continue
                    try:
                        st = fpath.stat()
                        matches.append({
                            "name": fname,
                            "path": str(fpath),
                            "size_bytes": st.st_size,
                            "mtime": st.st_mtime,
                            "modified": datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M"),
                            "extension": fpath.suffix.lower(),
                        })
                    except OSError:
                        continue

        if sort_by == "size":
            matches.sort(key=lambda x: -x["size_bytes"])
        elif sort_by == "name":
            matches.sort(key=lambda x: x["name"].lower())
        else:
            matches.sort(key=lambda x: -x["mtime"])

        top = matches[:limit]
        return {
            "success": True,
            "verified": True,
            "count": len(top),
            "total_found": len(matches),
            "files": top,
            "summary": (
                f"Found {len(matches)} matching file(s). Latest: `{top[0]['path']}` ({top[0]['modified']})."
                if top
                else "No matching files found."
            ),
        }

    def read_document(self, path: str, max_chars: int = 12000) -> Dict[str, Any]:
        target = resolve_user_folder(path)
        if not target.is_file():
            return {"success": False, "verified": False, "error": f"File not found: {target}"}

        ext = target.suffix.lower()
        text = ""
        meta: Dict[str, Any] = {"path": str(target), "extension": ext, "size_bytes": target.stat().st_size}

        try:
            if ext == ".pdf":
                if pymupdf is None:
                    return {"success": False, "verified": False, "error": "pymupdf is not installed."}
                with pymupdf.open(str(target)) as doc:
                    meta["pages"] = len(doc)
                    pages_txt = []
                    for idx, page in enumerate(doc):
                        pages_txt.append(f"--- Page {idx + 1} ---\n{page.get_text('text')}")
                        if sum(len(x) for x in pages_txt) >= max_chars:
                            break
                    text = "\n".join(pages_txt)
            elif ext == ".docx":
                if docx is None:
                    return {"success": False, "verified": False, "error": "python-docx is not installed."}
                d = docx.Document(str(target))
                parts = [p.text for p in d.paragraphs if p.text.strip()]
                for tbl in d.tables:
                    for row in tbl.rows:
                        parts.append(" | ".join(c.text.strip() for c in row.cells))
                text = "\n".join(parts)
            elif ext in (".xlsx", ".xlsm"):
                if openpyxl is None:
                    return {"success": False, "verified": False, "error": "openpyxl is not installed."}
                wb = openpyxl.load_workbook(str(target), read_only=True, data_only=True)
                meta["sheets"] = wb.sheetnames
                lines = []
                for sname in wb.sheetnames[:5]:
                    ws = wb[sname]
                    lines.append(f"=== Sheet: {sname} ===")
                    for r_idx, row in enumerate(ws.iter_rows(values_only=True)):
                        if r_idx >= 100:
                            break
                        lines.append(" | ".join("" if v is None else str(v) for v in row))
                wb.close()
                text = "\n".join(lines)
            else:
                text = target.read_text(encoding="utf-8", errors="replace")
        except Exception as exc:
            return {"success": False, "verified": False, "error": f"Failed reading '{target.name}': {exc}"}

        clipped = text[:max_chars]
        return {
            "success": True,
            "verified": True,
            "meta": meta,
            "content": clipped,
            "truncated": len(text) > max_chars,
            "summary": f"Read `{target.name}` ({len(clipped)} chars extracted).",
        }

    def create_folder(self, folder: str) -> Dict[str, Any]:
        target = resolve_user_folder(folder)
        target.mkdir(parents=True, exist_ok=True)
        ok = target.is_dir()
        return {"success": ok, "verified": ok, "path": str(target), "summary": f"Folder ready: `{target}`."}

    def move_file(self, src_path: str, dest_path: str) -> Dict[str, Any]:
        src = resolve_user_folder(src_path)
        dst = resolve_user_folder(dest_path)
        if not src.exists():
            return {"success": False, "verified": False, "error": f"Source does not exist: {src}"}
        if dst.is_dir() or str(dest_path).endswith(("\\", "/")):
            dst.mkdir(parents=True, exist_ok=True)
            dst = dst / src.name
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
        final_dst = self._unique_dest(dst)
        shutil.move(str(src), str(final_dst))
        ok = final_dst.exists() and not src.exists()
        return {
            "success": ok,
            "verified": ok,
            "source": str(src),
            "destination": str(final_dst),
            "summary": f"Moved `{src.name}` to `{final_dst}`.",
        }

    def rename_file(self, path: str, new_name: str) -> Dict[str, Any]:
        src = resolve_user_folder(path)
        if not src.exists():
            return {"success": False, "verified": False, "error": f"Path not found: {src}"}
        clean_name = Path(new_name).name
        if not clean_name:
            return {"success": False, "verified": False, "error": "Invalid new_name"}
        dst = self._unique_dest(src.parent / clean_name)
        src.rename(dst)
        ok = dst.exists() and not src.exists()
        return {
            "success": ok,
            "verified": ok,
            "old_path": str(src),
            "new_path": str(dst),
            "summary": f"Renamed `{src.name}` to `{dst.name}`.",
        }

    @staticmethod
    def _unique_dest(dst: Path) -> Path:
        if not dst.exists():
            return dst
        stem = dst.stem
        suffix = dst.suffix
        parent = dst.parent
        idx = 1
        while True:
            cand = parent / f"{stem}_{idx}{suffix}"
            if not cand.exists():
                return cand
            idx += 1

    def organize_folder(self, folder: str, dry_run: bool = False) -> Dict[str, Any]:
        target = resolve_user_folder(folder)
        if not target.is_dir():
            return {"success": False, "verified": False, "error": f"Target folder does not exist: {target}"}

        moved: List[Dict[str, str]] = []
        skipped: List[str] = []
        errors: List[str] = []
        category_counts: Dict[str, int] = defaultdict(int)

        entries = [p for p in target.iterdir() if p.is_file() and not p.name.startswith(".") and p.name.lower() != "desktop.ini"]
        for fpath in entries:
            cat = CATEGORY_EXT_MAP.get(fpath.suffix.lower(), "Other")
            dest_dir = target / cat
            dest_file = self._unique_dest(dest_dir / fpath.name)
            if dry_run:
                category_counts[cat] += 1
                moved.append({"file": fpath.name, "category": cat, "destination": str(dest_file)})
                continue
            try:
                dest_dir.mkdir(parents=True, exist_ok=True)
                shutil.move(str(fpath), str(dest_file))
                if dest_file.is_file() and not fpath.exists():
                    category_counts[cat] += 1
                    moved.append({"file": fpath.name, "category": cat, "destination": str(dest_file)})
                else:
                    errors.append(f"Verification failed after moving {fpath.name}")
            except Exception as exc:
                errors.append(f"{fpath.name}: {exc}")

        verified = (len(errors) == 0)
        return {
            "success": verified,
            "verified": verified,
            "folder": str(target),
            "dry_run": dry_run,
            "moved_count": len(moved),
            "categories": dict(category_counts),
            "moved": moved[:50],
            "skipped": skipped,
            "errors": errors,
            "summary": (
                f"{'Planned organization of' if dry_run else 'Organized'} {len(moved)} file(s) in `{target}` across {len(category_counts)} folder(s)."
                + (f" ({len(errors)} error(s))" if errors else "")
            ),
        }

    def find_duplicates(self, folder: str, recursive: bool = True) -> Dict[str, Any]:
        target = resolve_user_folder(folder)
        if not target.is_dir():
            return {"success": False, "verified": False, "error": f"Folder not found: {target}"}

        by_size: Dict[int, List[Path]] = defaultdict(list)
        iterator = target.rglob("*") if recursive else target.glob("*")
        for p in iterator:
            try:
                if any(part in SKIP_DIRS for part in p.parts):
                    continue
                if p.is_file():
                    sz = p.stat().st_size
                    if sz > 0:
                        by_size[sz].append(p)
            except OSError:
                continue

        by_hash: Dict[str, List[str]] = defaultdict(list)
        for sz, paths in by_size.items():
            if len(paths) < 2:
                continue
            for p in paths:
                try:
                    h = hashlib.sha256()
                    with open(p, "rb") as f:
                        while True:
                            chunk = f.read(65536)
                            if not chunk:
                                break
                            h.update(chunk)
                    by_hash[h.hexdigest()].append(str(p))
                except OSError:
                    continue

        dup_groups = [
            {"sha256": digest, "count": len(paths), "files": paths}
            for digest, paths in by_hash.items()
            if len(paths) > 1
        ]
        return {
            "success": True,
            "verified": True,
            "folder": str(target),
            "duplicate_groups_count": len(dup_groups),
            "duplicate_groups": dup_groups[:30],
            "summary": f"Scanned `{target}` and found {len(dup_groups)} duplicate file group(s).",
        }


file_manager = FileManager()
