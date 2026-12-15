"""
Content-Addressable Verified Code Artifact Store for Mark.
Guarantees source code immutability, cryptographic versioning (SHA-256),
and invalidates verification state whenever code content is altered.
"""

from datetime import datetime
import hashlib
import json
import logging
import os
from pathlib import Path
import threading
from typing import Any, Dict, List, Optional

from backend.code_engine.models import CodeArtifact, VerificationStatus

logger = logging.getLogger("Mark.CodeArtifactStore")
DEFAULT_ARTIFACT_STORE_DIR = Path("data/code_artifacts").resolve()


class CodeArtifactStore:
    """Thread-safe, content-addressable storage for verified code artifacts."""

    def __init__(self, storage_dir: Optional[Path] = None):
        target = storage_dir or DEFAULT_ARTIFACT_STORE_DIR
        try:
            target.mkdir(parents=True, exist_ok=True)
            self.storage_dir = target
        except Exception:
            self.storage_dir = target
        self._lock = threading.Lock()
        self._cache: Dict[str, CodeArtifact] = {}
        self._load_persisted()

    @staticmethod
    def compute_hash(code: str) -> str:
        """Computes deterministic SHA-256 hash over normalized code content."""
        if not code:
            return hashlib.sha256(b"").hexdigest()
        normalized = "\n".join(line.rstrip() for line in code.strip().splitlines())
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()

    def _load_persisted(self):
        """Loads metadata for previously verified artifacts from disk."""
        with self._lock:
            try:
                for json_file in self.storage_dir.glob("*.json"):
                    try:
                        data = json.loads(json_file.read_text(encoding="utf-8"))
                        art = CodeArtifact(
                            artifact_id=data.get("artifact_id", json_file.stem),
                            source_hash=data.get("source_hash", ""),
                            language=data.get("language", "text"),
                            code=data.get("code", ""),
                            version=data.get("version", 1),
                            test_suite=data.get("test_suite", []),
                            static_analysis=data.get("static_analysis", {}),
                            doc_references=data.get("doc_references", []),
                            verification_report=data.get("verification_report"),
                            toolchain_info=data.get("toolchain_info", ""),
                            final_status=VerificationStatus(data.get("final_status", VerificationStatus.UNVERIFIED.value)),
                            created_at=data.get("created_at", ""),
                            modified_at=data.get("modified_at", ""),
                        )
                        if art.source_hash:
                            self._cache[art.source_hash] = art
                    except Exception as err:
                        logger.warning(f"Could not load artifact file {json_file}: {err}")
            except Exception as exc:
                logger.warning(f"Error initializing CodeArtifactStore: {exc}")

    def register_artifact(
        self,
        code: str,
        language: str,
        artifact_id: Optional[str] = None,
        test_suite: Optional[List[Dict[str, Any]]] = None,
        static_analysis: Optional[Dict[str, Any]] = None,
        doc_references: Optional[List[Dict[str, str]]] = None,
        verification_report: Optional[Dict[str, Any]] = None,
        toolchain_info: str = "",
        final_status: VerificationStatus = VerificationStatus.UNVERIFIED,
        version: int = 1,
    ) -> CodeArtifact:
        """
        Stores an immutable code artifact keyed by its SHA-256 hash.
        If the code is modified, a new unique hash is produced, preventing state pollution.
        """
        source_hash = self.compute_hash(code)
        now_str = datetime.now().isoformat()
        art_id = artifact_id or f"code_{source_hash[:12]}"

        artifact = CodeArtifact(
            artifact_id=art_id,
            source_hash=source_hash,
            language=language.lower(),
            code=code,
            version=version,
            test_suite=test_suite or [],
            static_analysis=static_analysis or {},
            doc_references=doc_references or [],
            verification_report=verification_report,
            toolchain_info=toolchain_info,
            final_status=final_status,
            created_at=now_str,
            modified_at=now_str,
        )

        with self._lock:
            self._cache[source_hash] = artifact
            # Persist to disk
            try:
                self.storage_dir.mkdir(parents=True, exist_ok=True)
                target_file = self.storage_dir / f"{art_id}.json"
                target_file.write_text(json.dumps(artifact.to_dict(), indent=2), encoding="utf-8")
            except Exception as exc:
                logger.warning(f"Failed to persist code artifact {art_id} to disk: {exc}")

        return artifact

    def get_by_hash(self, source_hash: str) -> Optional[CodeArtifact]:
        """Retrieves verified artifact by exact SHA-256 hash."""
        with self._lock:
            return self._cache.get(source_hash)

    def get_by_code(self, code: str) -> Optional[CodeArtifact]:
        """Retrieves verified artifact matching exact code content."""
        h = self.compute_hash(code)
        return self.get_by_hash(h)

    def invalidate(self, source_hash: str):
        """Invalidates an artifact if code was tampered or modified outside the engine."""
        with self._lock:
            if source_hash in self._cache:
                art = self._cache[source_hash]
                art.final_status = VerificationStatus.UNVERIFIED
                art.verification_report = None
                try:
                    target_file = self.storage_dir / f"{art.artifact_id}.json"
                    if target_file.is_file():
                        target_file.write_text(json.dumps(art.to_dict(), indent=2), encoding="utf-8")
                except Exception:
                    pass


# Global singleton instance
code_artifact_store = CodeArtifactStore()
