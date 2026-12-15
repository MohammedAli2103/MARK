"""
Project Intelligence: Tree Builder, Incremental Symbol Indexer, Targeted Context Retrieval,
and Per-Workspace Persistent Memory Verified Against Live Disk State (Phases 2, 6, 10 & 11).
"""

import ast
import hashlib
import json
import os
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional, Set, Tuple

from backend.persistence.database import mark_db
from backend.workspace.security import resolve_workspace_path

SKIP_DIRS = {".git", "node_modules", ".venv", "venv", "__pycache__", ".pytest_cache", "dist", "build", ".mypy_cache"}

LANG_BY_EXT = {
    ".py": "python",
    ".js": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".jsx": "javascript",
    ".html": "html",
    ".htm": "html",
    ".css": "css",
    ".json": "json",
    ".md": "markdown",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".sql": "sql",
    ".c": "c",
    ".cpp": "cpp",
    ".h": "c",
    ".rs": "rust",
    ".go": "go",
    ".dart": "dart",
    ".sh": "shell",
    ".ps1": "powershell",
}


class ProjectScanner:
    """Scans workspace files into tree structures and maintains an incremental SQLite symbol index."""

    def __init__(self, db=None):
        self._db = db or mark_db

    def build_tree(self, workspace_root: Path, max_depth: int = 5, max_entries: int = 800) -> Dict[str, Any]:
        root_real = Path(os.path.realpath(str(workspace_root)))
        count = 0

        def _walk(dir_path: Path, rel_base: str, depth: int) -> List[Dict[str, Any]]:
            nonlocal count
            if depth > max_depth or count >= max_entries:
                return []
            nodes: List[Dict[str, Any]] = []
            try:
                entries = sorted(dir_path.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
            except OSError:
                return []

            for ent in entries:
                if count >= max_entries:
                    break
                if ent.name in SKIP_DIRS:
                    continue
                rel = f"{rel_base}/{ent.name}" if rel_base else ent.name
                try:
                    resolve_workspace_path(root_real, rel, allow_root=True)
                except Exception:
                    continue
                count += 1
                if ent.is_dir():
                    nodes.append({
                        "name": ent.name,
                        "path": rel,
                        "type": "dir",
                        "children": _walk(ent, rel, depth + 1),
                    })
                else:
                    ext = ent.suffix.lower()
                    nodes.append({
                        "name": ent.name,
                        "path": rel,
                        "type": "file",
                        "language": LANG_BY_EXT.get(ext, "text"),
                        "size": ent.stat().st_size,
                    })
            return nodes

        return {
            "name": root_real.name,
            "path": ".",
            "type": "dir",
            "children": _walk(root_real, "", 1),
            "truncated": count >= max_entries,
        }

    @staticmethod
    def _extract_symbols_and_imports(rel_path: str, content: str, language: str) -> Tuple[List[str], List[str]]:
        symbols: List[str] = []
        imports: List[str] = []
        if language == "python":
            try:
                tree = ast.parse(content)
                for node in ast.walk(tree):
                    if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                        symbols.append(node.name)
                    elif isinstance(node, ast.Import):
                        for a in node.names:
                            imports.append(a.name)
                    elif isinstance(node, ast.ImportFrom) and node.module:
                        imports.append(node.module)
            except SyntaxError:
                symbols = re.findall(r"^(?:def|class|async\s+def)\s+([A-Za-z_]\w*)", content, re.M)
        elif language in ("javascript", "typescript"):
            symbols = re.findall(
                r"(?:export\s+(?:async\s+)?)?(?:function|class|const|let)\s+([A-Za-z_$][\w$]*)", content
            )[:40]
            imports = re.findall(r"""from\s+['"]([^'"]+)['"]|require\(\s*['"]([^'"]+)['"]\s*\)""", content)
            imports = [a or b for a, b in imports if (a or b)][:30]
        return list(dict.fromkeys(symbols))[:40], list(dict.fromkeys(imports))[:30]

    def scan_and_index(self, workspace_id: str, workspace_root: Path, max_files: int = 400) -> Dict[str, Any]:
        """Incrementally indexes source files, manifests, entry points, and tech stack."""
        root_real = Path(os.path.realpath(str(workspace_root)))
        now = time.time()

        existing_rows: Dict[str, Tuple[float, int]] = {}
        with self._db.connection() as conn:
            for r in conn.execute(
                "SELECT rel_path, mtime, size_bytes FROM workspace_index WHERE workspace_id = ?", (workspace_id,)
            ).fetchall():
                existing_rows[r["rel_path"]] = (float(r["mtime"]), int(r["size_bytes"]))

        seen_paths: Set[str] = set()
        tech_stack: Set[str] = set()
        manifests: List[str] = []
        entry_points: List[str] = []
        tests: List[str] = []
        languages: Dict[str, int] = {}

        scanned = 0
        for p in root_real.rglob("*"):
            if scanned >= max_files:
                break
            try:
                rel_p = p.relative_to(root_real)
            except ValueError:
                continue
            if any(part in SKIP_DIRS for part in rel_p.parts):
                continue
            if not p.is_file():
                continue

            rel_str = str(rel_p).replace("\\", "/")
            try:
                resolve_workspace_path(root_real, rel_str)
            except Exception:
                continue

            scanned += 1
            seen_paths.add(rel_str)
            st = p.stat()
            ext = p.suffix.lower()
            lang = LANG_BY_EXT.get(ext, "text")
            languages[lang] = languages.get(lang, 0) + 1

            low_name = p.name.lower()
            if low_name in ("package.json", "pyproject.toml", "requirements.txt", "pubspec.yaml", "cargo.toml", "go.mod"):
                manifests.append(rel_str)
            if low_name in ("app.py", "main.py", "server.py", "index.js", "server.js", "index.ts", "main.ts", "index.html", "manage.py"):
                entry_points.append(rel_str)
            if low_name.startswith("test_") or low_name.endswith(("_test.py", ".test.js", ".spec.js", ".test.ts")):
                tests.append(rel_str)

            if lang == "python":
                tech_stack.add("Python")
            elif lang in ("javascript", "typescript"):
                tech_stack.add("Node.js/JS")
            elif lang == "html":
                tech_stack.add("HTML/CSS")
            elif lang == "dart":
                tech_stack.add("Dart/Flutter")

            prev = existing_rows.get(rel_str)
            if prev and abs(prev[0] - st.st_mtime) < 1e-4 and prev[1] == st.st_size:
                continue

            content = ""
            sha = ""
            symbols: List[str] = []
            imports: List[str] = []
            if st.st_size <= 250_000 and lang != "text" or ext in (".txt", ".json", ".toml", ".yaml", ".yml", ".md", ".py", ".js", ".ts", ".html", ".css"):
                try:
                    raw_bytes = p.read_bytes()
                    sha = hashlib.sha256(raw_bytes).hexdigest()[:16]
                    content = raw_bytes.decode("utf-8", errors="ignore")
                    symbols, imports = self._extract_symbols_and_imports(rel_str, content, lang)
                except Exception:
                    pass

            with self._db.connection() as conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO workspace_index
                    (workspace_id, rel_path, size_bytes, mtime, sha256, language, symbols_json, imports_json, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (workspace_id, rel_str, st.st_size, st.st_mtime, sha, lang, json.dumps(symbols), json.dumps(imports), now),
                )

        # Prune deleted files from index
        stale = [k for k in existing_rows if k not in seen_paths]
        if stale:
            with self._db.connection() as conn:
                conn.executemany(
                    "DELETE FROM workspace_index WHERE workspace_id = ? AND rel_path = ?",
                    [(workspace_id, s) for s in stale],
                )

        return {
            "file_count": scanned,
            "languages": languages,
            "tech_stack": sorted(tech_stack),
            "manifests": manifests,
            "entry_points": entry_points,
            "tests": tests,
        }

    def search_workspace(self, workspace_id: str, workspace_root: Path, query: str, limit: int = 50) -> Dict[str, Any]:
        """Searches filenames, indexed symbols/imports, and text contents."""
        q = (query or "").strip().lower()
        file_matches: List[Dict[str, Any]] = []
        symbol_matches: List[Dict[str, Any]] = []
        text_matches: List[Dict[str, Any]] = []

        with self._db.connection() as conn:
            rows = conn.execute(
                "SELECT rel_path, language, symbols_json, imports_json FROM workspace_index WHERE workspace_id = ?",
                (workspace_id,),
            ).fetchall()

        for r in rows:
            rel = r["rel_path"]
            if not q or q in rel.lower():
                file_matches.append({"path": rel, "language": r["language"]})
            syms = json.loads(r["symbols_json"] or "[]")
            for sym in syms:
                if q and q in sym.lower():
                    symbol_matches.append({"path": rel, "symbol": sym, "language": r["language"]})

        if q:
            pat = re.compile(re.escape(query), re.IGNORECASE)
            for r in rows:
                if len(text_matches) >= limit:
                    break
                try:
                    fp = resolve_workspace_path(workspace_root, r["rel_path"])
                    if fp.is_file() and fp.stat().st_size <= 250_000:
                        txt = fp.read_text(encoding="utf-8", errors="ignore")
                        for ln, line in enumerate(txt.splitlines(), 1):
                            if pat.search(line):
                                text_matches.append({"path": r["rel_path"], "line": ln, "text": line.strip()[:220]})
                                if len(text_matches) >= limit:
                                    break
                except Exception:
                    continue

        return {
            "files": file_matches[:limit],
            "symbols": symbol_matches[:limit],
            "text": text_matches[:limit],
        }

    def get_targeted_context(self, workspace_id: str, workspace_root: Path, query: str, max_chars: int = 6000) -> str:
        """Selects only the most relevant indexed files and snippets rather than loading the entire repo."""
        scan_summary = self.scan_and_index(workspace_id, workspace_root)
        terms = set(re.findall(r"[a-zA-Z_]\w{2,}", (query or "").lower()))

        with self._db.connection() as conn:
            rows = conn.execute(
                "SELECT rel_path, language, symbols_json, imports_json FROM workspace_index WHERE workspace_id = ?",
                (workspace_id,),
            ).fetchall()

        scored: List[Tuple[int, str, str, List[str]]] = []
        for r in rows:
            rel = r["rel_path"]
            syms = json.loads(r["symbols_json"] or "[]")
            imps = json.loads(r["imports_json"] or "[]")
            score = 0
            low_rel = rel.lower()
            for t in terms:
                if t in low_rel:
                    score += 5
                if any(t in s.lower() for s in syms):
                    score += 4
                if any(t in imp.lower() for imp in imps):
                    score += 2
            if rel in scan_summary.get("manifests", []) or rel in scan_summary.get("entry_points", []):
                score += 3
            scored.append((score, rel, r["language"], syms))

        scored.sort(key=lambda x: (-x[0], x[1]))
        parts = [
            f"Workspace Summary: {scan_summary['file_count']} files | Stack: {', '.join(scan_summary['tech_stack']) or 'Unknown'}",
            f"Manifests: {', '.join(scan_summary['manifests']) or 'None'}",
            f"Entry Points: {', '.join(scan_summary['entry_points']) or 'None'}",
            f"Tests: {', '.join(scan_summary['tests']) or 'None'}",
            "",
            "Relevant Files:",
        ]
        used_chars = sum(len(p) for p in parts)
        for score, rel, lang, syms in scored[:8]:
            if used_chars >= max_chars:
                break
            try:
                fp = resolve_workspace_path(workspace_root, rel)
                snippet = fp.read_text(encoding="utf-8", errors="ignore")[:900]
                block = f"--- {rel} ({lang}; symbols={', '.join(syms[:8])}) ---\n{snippet}\n"
                if used_chars + len(block) > max_chars:
                    break
                parts.append(block)
                used_chars += len(block)
            except Exception:
                continue
        return "\n".join(parts)


class WorkspaceMemoryManager:
    """Maintains persistent per-workspace architectural knowledge verified against disk files."""

    def __init__(self, scanner: Optional[ProjectScanner] = None, db=None):
        self.scanner = scanner or ProjectScanner()
        self._db = db or mark_db

    def get_memory(self, workspace_id: str, workspace_root: Optional[Path] = None) -> Dict[str, Any]:
        with self._db.connection() as conn:
            r = conn.execute(
                "SELECT * FROM workspace_memory WHERE workspace_id = ?", (workspace_id,)
            ).fetchone()
        mem = {
            "workspace_id": workspace_id,
            "summary": json.loads(r["summary_json"]) if r else {},
            "decisions": json.loads(r["decisions_json"]) if r else [],
            "modified_files": json.loads(r["modified_files_json"]) if r else [],
            "known_bugs": json.loads(r["known_bugs_json"]) if r else [],
            "pending_tasks": json.loads(r["pending_tasks_json"]) if r else [],
            "verified_at": r["verified_at"] if r else 0.0,
        }
        if workspace_root and workspace_root.is_dir():
            mem = self.reconcile_with_disk(workspace_id, workspace_root, mem)
        return mem

    def reconcile_with_disk(self, workspace_id: str, workspace_root: Path, mem: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Verifies saved knowledge against live disk files before resuming work."""
        mem = mem or self.get_memory(workspace_id, None)
        scan = self.scanner.scan_and_index(workspace_id, workspace_root)
        valid_files = [
            f for f in mem.get("modified_files", [])
            if (workspace_root / f).exists()
        ]
        summary = dict(mem.get("summary") or {})
        summary.update({
            "file_count": scan["file_count"],
            "tech_stack": scan["tech_stack"],
            "manifests": scan["manifests"],
            "entry_points": scan["entry_points"],
            "tests": scan["tests"],
        })
        mem["summary"] = summary
        mem["modified_files"] = valid_files
        mem["verified_at"] = time.time()
        self.save_memory(workspace_id, mem)
        return mem

    def save_memory(self, workspace_id: str, mem: Dict[str, Any]) -> None:
        with self._db.connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO workspace_memory
                (workspace_id, summary_json, decisions_json, modified_files_json, known_bugs_json, pending_tasks_json, verified_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    workspace_id,
                    json.dumps(mem.get("summary", {})),
                    json.dumps(mem.get("decisions", [])[-30:]),
                    json.dumps(mem.get("modified_files", [])[-60:]),
                    json.dumps(mem.get("known_bugs", [])[-20:]),
                    json.dumps(mem.get("pending_tasks", [])[:20]),
                    float(mem.get("verified_at", time.time())),
                ),
            )

    def record_workflow_outcome(
        self,
        workspace_id: str,
        workspace_root: Path,
        objective: str,
        files_touched: List[str],
        decisions: List[str],
        pending_tasks: Optional[List[str]] = None,
        bugs: Optional[List[str]] = None,
    ) -> None:
        mem = self.get_memory(workspace_id, workspace_root)
        mem["summary"]["last_objective"] = objective[:300]
        for f in files_touched:
            if f not in mem["modified_files"]:
                mem["modified_files"].append(f)
        for d in decisions:
            if d and d not in mem["decisions"]:
                mem["decisions"].append(d)
        if pending_tasks is not None:
            mem["pending_tasks"] = list(pending_tasks)
        if bugs is not None:
            mem["known_bugs"] = list(bugs)
        mem["verified_at"] = time.time()
        self.save_memory(workspace_id, mem)


project_scanner = ProjectScanner()
workspace_memory_mgr = WorkspaceMemoryManager(project_scanner)
