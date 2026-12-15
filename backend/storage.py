"""
Mark Upload & Temporary Storage Service.
Manages sandboxed uploaded files in /data/temp_uploads with TTL tracking,
filename sanitization, and session-end cleanup.
"""

import os
import re
import shutil
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Root directory for sandboxed temporary uploads
BASE_DIR = Path(__file__).resolve().parent.parent
TEMP_UPLOADS_DIR = BASE_DIR / "temp_uploads"
TEMP_UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

MAX_UPLOAD_SIZE = 50 * 1024 * 1024  # 50 MB limit per file


@dataclass
class UploadedFileRecord:
    file_id: str
    original_filename: str
    clean_filename: str
    file_type: str
    size_bytes: int
    saved_path: Path
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "file_id": self.file_id,
            "filename": self.original_filename,
            "clean_filename": self.clean_filename,
            "file_type": self.file_type,
            "size_bytes": self.size_bytes,
            "path": str(self.saved_path),
            "created_at": self.created_at,
        }


def sanitize_filename(filename: str) -> str:
    """Sanitizes filename against path traversal and forbidden characters."""
    if not filename:
        return f"unnamed_{uuid.uuid4().hex[:8]}.dat"

    # Strip directory separators and traversal patterns
    base = Path(filename).name
    base = re.sub(r"[\x00-\x1f\\/:\*\?\"<>\|]+", "_", base)
    base = re.sub(r"^\.+", "", base).strip()
    return base or f"unnamed_{uuid.uuid4().hex[:8]}.dat"


def parse_multipart_upload(content_type_header: str, raw_body: bytes) -> Tuple[Optional[bytes], Optional[str]]:
    """
    Parses multipart/form-data body from an HTTP request.
    Extracts the binary payload and original filename.
    """
    if not content_type_header or "multipart/form-data" not in content_type_header:
        return None, None

    m = re.search(r"boundary=([^;]+)", content_type_header, re.IGNORECASE)
    if not m:
        return None, None
    boundary_str = m.group(1).strip().strip('"')
    delimiter = b"--" + boundary_str.encode("ascii", errors="replace")

    parts = raw_body.split(delimiter)
    for part in parts:
        if not part or part.startswith(b"--"):
            continue
        # Split headers and body
        if b"\r\n\r\n" in part:
            header_chunk, body_chunk = part.split(b"\r\n\r\n", 1)
        elif b"\n\n" in part:
            header_chunk, body_chunk = part.split(b"\n\n", 1)
        else:
            continue

        header_str = header_chunk.decode("utf-8", errors="replace")
        fn_match = re.search(r'filename=["\']?([^"\';\r\n]+)["\']?', header_str)
        if fn_match:
            filename = fn_match.group(1).strip()
            # Trim trailing boundary delimiters \r\n
            if body_chunk.endswith(b"\r\n"):
                body_chunk = body_chunk[:-2]
            elif body_chunk.endswith(b"\n"):
                body_chunk = body_chunk[:-1]
            return body_chunk, filename

    return None, None


class UploadManager:
    def __init__(self, upload_dir: Optional[Path] = None):
        self.upload_dir = upload_dir or TEMP_UPLOADS_DIR
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self._records: Dict[str, UploadedFileRecord] = {}

    def save_upload(self, file_bytes: bytes, filename: str) -> UploadedFileRecord:
        """
        Saves uploaded file bytes into the temporary sandboxed folder with a unique UUID.
        """
        if len(file_bytes) > MAX_UPLOAD_SIZE:
            raise ValueError(f"Uploaded file exceeds maximum limit of {MAX_UPLOAD_SIZE // (1024 * 1024)} MB.")

        clean_name = sanitize_filename(filename)
        file_id = str(uuid.uuid4())
        ext = Path(clean_name).suffix.lower().lstrip(".") or "txt"

        stored_filename = f"{file_id}_{clean_name}"
        saved_path = self.upload_dir / stored_filename

        saved_path.write_bytes(file_bytes)

        record = UploadedFileRecord(
            file_id=file_id,
            original_filename=filename,
            clean_filename=clean_name,
            file_type=ext,
            size_bytes=len(file_bytes),
            saved_path=saved_path,
        )
        self._records[file_id] = record
        return record

    def get_upload(self, file_id: str) -> Optional[UploadedFileRecord]:
        if file_id in self._records:
            rec = self._records[file_id]
            if rec.saved_path.exists():
                return rec
            else:
                del self._records[file_id]
                return None

        # Check disk if server restarted
        matching = list(self.upload_dir.glob(f"{file_id}_*"))
        if matching:
            p = matching[0]
            clean_name = p.name[len(file_id) + 1 :]
            ext = p.suffix.lower().lstrip(".") or "txt"
            rec = UploadedFileRecord(
                file_id=file_id,
                original_filename=clean_name,
                clean_filename=clean_name,
                file_type=ext,
                size_bytes=p.stat().st_size,
                saved_path=p,
                created_at=p.stat().st_mtime,
            )
            self._records[file_id] = rec
            return rec

        return None

    def list_uploads(self) -> List[UploadedFileRecord]:
        # Refresh from disk
        active = []
        for file_id in list(self._records.keys()):
            rec = self.get_upload(file_id)
            if rec:
                active.append(rec)
        return active

    def delete_upload(self, file_id: str) -> bool:
        rec = self._records.pop(file_id, None)
        deleted = False
        if rec and rec.saved_path.exists():
            try:
                rec.saved_path.unlink()
                deleted = True
            except OSError:
                pass

        matching = list(self.upload_dir.glob(f"{file_id}_*"))
        for p in matching:
            try:
                p.unlink()
                deleted = True
            except OSError:
                pass

        return deleted

    def cleanup_all(self):
        """Purges all files in the temporary uploads sandbox."""
        self._records.clear()
        dirs_to_clean = [self.upload_dir, BASE_DIR / "data" / "temp_uploads"]
        for d in dirs_to_clean:
            if d.exists():
                for p in d.glob("*"):
                    try:
                        if p.is_file():
                            p.unlink()
                        elif p.is_dir():
                            shutil.rmtree(p)
                    except Exception:
                        pass

    def cleanup_stale(self, max_age_seconds: float = 3600.0):
        """Cleans up files older than max_age_seconds."""
        now = time.time()
        for p in self.upload_dir.glob("*"):
            try:
                if p.is_file() and (now - p.stat().st_mtime) > max_age_seconds:
                    p.unlink()
            except Exception:
                pass


# Global singleton
upload_manager = UploadManager()
