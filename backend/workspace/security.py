"""
Workspace Security Enforcement:
- Canonical path validation and path traversal blocking
- Symlink and Windows NTFS junction / reparse-point escape protection
- Restricted system root blocking (Desktop, Documents, Downloads, Windows, etc. not auto-exposed)
- Command safety inspection with elevated approval detection for out-of-workspace operations
"""

from dataclasses import dataclass
import os
from pathlib import Path
import re
import shlex
import stat
from typing import Any, Dict, List, Optional, Tuple


FILE_ATTRIBUTE_REPARSE_POINT = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)


class WorkspaceSecurityError(Exception):
    """Raised when an operation violates workspace confinement or safety rules."""

    def __init__(self, message: str, requires_approval: bool = False):
        super().__init__(message)
        self.requires_approval = requires_approval


_DESTRUCTIVE_PATTERNS = (
    re.compile(r"\b(?:format|diskpart|bcdedit|cipher\s+/w|vssadmin|wbadmin)\b", re.I),
    re.compile(r"\breg\s+(?:add|delete|import|export)\b", re.I),
    re.compile(r"\bnet\s+(?:user|localgroup|share)\b", re.I),
    re.compile(r"\b(?:shutdown|logoff|restart-computer|stop-computer)\b", re.I),
    re.compile(r"\b(?:takeown|icacls)\b", re.I),
    re.compile(r"\brm\s+-[a-z]*[rf][a-z]*\s+(?:/|C:\\)", re.I),
    re.compile(r"\b(?:del|rmdir|rd|erase)\s+.*(?:C:\\Windows|C:\\Program|\\\\|\.\.)", re.I),
)

_WINDOWS_ABS_PATH_RE = re.compile(r"(?<![A-Za-z0-9_+.-])([A-Za-z]:[\\/][^\s\"']*)", re.I)
_UNIX_SYS_PATH_RE = re.compile(r"(?:^|\s)(/(?:etc|usr|var|root|home|mnt|System|Windows)/[^\s\"']*)", re.I)


def is_reparse_or_symlink(p: Path) -> bool:
    """Detects POSIX symlinks and Windows junctions/symlinks (reparse points)."""
    try:
        st = os.lstat(str(p))
    except OSError:
        return False
    if stat.S_ISLNK(st.st_mode):
        return True
    attrs = getattr(st, "st_file_attributes", 0)
    if attrs & FILE_ATTRIBUTE_REPARSE_POINT:
        return True
    return False


def is_within_root(candidate_real: str, root_real: str) -> bool:
    cand_norm = os.path.normcase(os.path.normpath(candidate_real))
    root_norm = os.path.normcase(os.path.normpath(root_real))
    if cand_norm == root_norm:
        return True
    return cand_norm.startswith(root_norm + os.sep)


def resolve_workspace_path(
    workspace_root: Path,
    rel_or_subpath: str,
    allow_root: bool = False,
) -> Path:
    """
    Resolves a relative path inside `workspace_root` with full traversal, symlink,
    and Windows junction/reparse-point escape protection.
    """
    root_real = Path(os.path.realpath(str(workspace_root)))
    raw = (rel_or_subpath or "").strip()
    if not raw or raw in (".", "./", ".\\"):
        if allow_root:
            return root_real
        raise WorkspaceSecurityError("Empty workspace path")

    # Reject drive-qualified paths or UNC paths explicitly unless identical prefix inside root
    if re.match(r"^[A-Za-z]:", raw) or raw.startswith("\\\\") or raw.startswith("//"):
        cand_probe = Path(os.path.realpath(raw))
        if not is_within_root(str(cand_probe), str(root_real)):
            raise WorkspaceSecurityError(f"Absolute path outside workspace blocked: '{raw}'")
        rel_part = cand_probe.relative_to(root_real)
    else:
        clean = raw.lstrip("/\\")
        rel_part = Path(clean)

    # Reject explicit '..' traversal components before resolving
    if ".." in rel_part.parts:
        raise WorkspaceSecurityError(f"Path traversal blocked: '{raw}' escapes workspace '{root_real}'")

    # Walk each component checking for symlinks / Windows junctions
    cur = root_real
    for part in rel_part.parts:
        if not part or part == ".":
            continue
        cur = cur / part
        if cur.exists() or is_reparse_or_symlink(cur):
            if is_reparse_or_symlink(cur):
                real_comp = os.path.realpath(str(cur))
                if not is_within_root(real_comp, str(root_real)):
                    raise WorkspaceSecurityError(
                        f"Symlink/reparse-point escape blocked at '{cur}' -> '{real_comp}'"
                    )

    final_real = Path(os.path.realpath(str(cur)))
    if not is_within_root(str(final_real), str(root_real)):
        raise WorkspaceSecurityError(
            f"Resolved path escapes workspace boundary: '{raw}' -> '{final_real}'"
        )
    return final_real


def is_restricted_system_root(folder: Path) -> Tuple[bool, str]:
    """
    Blocks registering broad OS directories or sensitive user-profile locations automatically
    (Windows, Program Files, root drive, or raw home root). Specific subdirectories inside a user's
    projects folder are allowed.
    """
    real = os.path.normcase(os.path.realpath(str(folder)))
    drive, tail = os.path.splitdrive(real)
    if tail in ("", "\\", "/"):
        return True, f"Cannot register entire drive root '{folder}' as a workspace."

    blocked_exact = {
        os.path.normcase(os.path.realpath(os.path.expanduser("~"))),
        os.path.normcase(os.path.realpath(os.path.expanduser("~/Desktop"))),
        os.path.normcase(os.path.realpath(os.path.expanduser("~/Documents"))),
        os.path.normcase(os.path.realpath(os.path.expanduser("~/Downloads"))),
    }
    for env_var in ("WINDIR", "SYSTEMROOT", "PROGRAMFILES", "PROGRAMFILES(X86)", "APPDATA", "LOCALAPPDATA"):
        val = os.environ.get(env_var)
        if val:
            blocked_exact.add(os.path.normcase(os.path.realpath(val)))

    if real in blocked_exact:
        return True, f"Directory '{folder}' is protected against direct workspace registration; select a specific project subfolder instead."

    # Block any path inside Windows system folders or browser profile dirs
    lowered = real.replace("/", "\\")
    for prefix in ("\\windows\\", "\\program files", "\\appdata\\local\\google\\chrome\\user data", "\\appdata\\roaming\\mozilla\\firefox"):
        if prefix in lowered:
            return True, f"Protected OS/browser directory cannot be registered as workspace: '{folder}'"

    return False, ""


@dataclass
class CommandSafetyVerdict:
    allowed: bool
    requires_approval: bool = False
    reason: str = "OK"
    executable: str = ""


_NL_PROSE_LEADERS = {
    "build", "create", "develop", "design", "explain", "fix", "generate",
    "help", "implement", "make", "plan", "please", "refactor", "research",
    "tell", "update", "write", "can", "could", "would", "how", "what", "why",
}
_NL_STOPWORDS = {
    "a", "an", "and", "app", "application", "component", "components", "for",
    "from", "in", "into", "me", "of", "on", "please", "project", "should",
    "that", "the", "this", "to", "using", "web", "website", "with",
}


def is_natural_language_task_instruction(cmd_args: List[str], raw_command: str = "") -> Tuple[bool, str]:
    """
    Detects natural-language task instructions so they NEVER execute in the raw shell
    and are routed cleanly through Orchestrator -> Planner -> Execution.
    Allows genuine CLI invocations (including quoted commit messages or `python -c`/`node -e`).
    """
    if not cmd_args:
        return False, ""
    head = str(cmd_args[0]).strip().lower().removesuffix(".exe").removesuffix(".cmd").removesuffix(".bat")

    # Strip quoted literals when analyzing conversational structure
    raw = raw_command or " ".join(str(a) for a in cmd_args)
    unquoted = re.sub(r"""(['"]).*?\1""", " ", raw).strip()
    words = [w.strip(",.?!:;").lower() for w in unquoted.split() if w.strip(",.?!:;")]

    # Common CLI invocations with flags or 1-word commands are shell commands
    has_cli_flags = any(str(a).startswith("-") for a in cmd_args[1:])
    if head in ("python", "python3", "node") and any(str(a) in ("-c", "-e", "-m", "--version", "-v") for a in cmd_args[1:]):
        return False, ""
    if head == "git" and len(cmd_args) >= 2 and cmd_args[1].lower() in (
        "status", "diff", "log", "branch", "checkout", "switch", "add", "commit", "pull", "push", "init", "clone", "fetch", "show"
    ):
        return False, ""
    if head in ("npm", "pnpm", "npx", "pip", "pip3", "pytest", "uv", "flutter", "dart", "cargo", "go") and (
        len(words) <= 5 or has_cli_flags or (len(cmd_args) >= 2 and cmd_args[1].lower() in ("install", "i", "ci", "run", "test", "build", "start", "dev", "preview", "exec", "create", "--version", "-v"))
    ):
        # Reject if someone wrote a long prose sentence after npm/python like "npm create a full react app with dark mode..."
        if sum(1 for w in words[1:] if w in _NL_STOPWORDS) < 3 and len(words) <= 6:
            return False, ""

    if head in _NL_PROSE_LEADERS and len(words) >= 2:
        return True, (
            "Natural-language task instructions cannot be executed directly in the shell terminal; "
            "submit tasks through Mark Workspace Agent (Orchestrator -> Planner -> Execution)."
        )

    prose_hits = sum(1 for w in words if w in _NL_STOPWORDS)
    if len(words) >= 5 and prose_hits >= 2 and not has_cli_flags:
        return True, (
            "Input looks like a natural-language task prompt rather than a shell command; "
            "use Mark Workspace Agent instead of the terminal."
        )

    return False, ""


def analyze_command_safety(
    cmd_args: List[str],
    workspace_root: Path,
    allowed_prefixes: Tuple[str, ...],
    executable_paths_ok: Tuple[str, ...] = (),
) -> CommandSafetyVerdict:
    """Validates workspace command arguments against destructive patterns and out-of-workspace paths."""
    if not cmd_args:
        return CommandSafetyVerdict(False, False, "Empty command")

    exe_raw = str(cmd_args[0]).strip()
    exe_name = Path(exe_raw).name.lower().removesuffix(".exe").removesuffix(".cmd").removesuffix(".bat")
    full_cmd = " ".join(str(a) for a in cmd_args)

    for pat in _DESTRUCTIVE_PATTERNS:
        if pat.search(full_cmd):
            return CommandSafetyVerdict(
                False, True, f"Destructive or system-wide command pattern requires explicit approval: {pat.pattern}", exe_name
            )

    root_real = os.path.realpath(str(workspace_root))
    exe_real = os.path.realpath(exe_raw) if (os.path.sep in exe_raw or "/" in exe_raw) else ""

    if exe_name not in allowed_prefixes and exe_raw not in executable_paths_ok and exe_real not in executable_paths_ok:
        return CommandSafetyVerdict(
            False, True, f"Executable '{exe_name}' is outside routine workspace allowlist", exe_name
        )

    # Check every argument (except argv[0] itself if known runtime interpreter/tool) for paths escaping workspace
    for idx, arg in enumerate(cmd_args):
        s_arg = str(arg).strip()
        if idx == 0:
            continue
        if ".." in Path(s_arg).parts:
            try:
                resolve_workspace_path(workspace_root, s_arg, allow_root=True)
            except WorkspaceSecurityError as exc:
                return CommandSafetyVerdict(False, True, str(exc), exe_name)
        for m in _WINDOWS_ABS_PATH_RE.findall(s_arg):
            m_real = os.path.realpath(m)
            # Allow references to runtime python executable / workspace venv binaries ONLY when not write-targets
            if not is_within_root(m_real, root_real):
                return CommandSafetyVerdict(
                    False,
                    True,
                    f"Command references path outside workspace '{root_real}': '{m}'",
                    exe_name,
                )
        for m in _UNIX_SYS_PATH_RE.findall(s_arg):
            return CommandSafetyVerdict(
                False,
                True,
                f"Command references protected system path '{m}'",
                exe_name,
            )

    return CommandSafetyVerdict(True, False, "OK", exe_name)
