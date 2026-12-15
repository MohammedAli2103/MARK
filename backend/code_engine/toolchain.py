"""
Toolchain detection, version tracking, and consent-based installation manager.
Enforces strict policy: Never silently install software or change system settings.
Only installs toolchains when explicit user approval is granted.
"""

import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class ToolchainInfo:
    name: str
    language: str
    binary_path: Optional[str] = None
    version: str = ""
    is_available: bool = False
    install_proposals: List[Dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "language": self.language,
            "binary_path": self.binary_path,
            "version": self.version,
            "is_available": self.is_available,
            "install_proposals": self.install_proposals,
        }


# Canonical language to toolchain mappings and installation options
TOOLCHAIN_CATALOG: Dict[str, Dict[str, Any]] = {
    "python": {
        "binary_names": ["python", "python3"],
        "version_flag": "--version",
        "proposals": [
            {"manager": "winget", "command": "winget install Python.Python.3.12"},
            {"manager": "choco", "command": "choco install python3"},
        ],
    },
    "javascript": {
        "binary_names": ["node"],
        "version_flag": "--version",
        "proposals": [
            {"manager": "winget", "command": "winget install OpenJS.NodeJS.LTS"},
            {"manager": "choco", "command": "choco install nodejs-lts"},
        ],
    },
    "c": {
        "binary_names": ["gcc", "clang", "cl", "tcc"],
        "version_flag": "--version",
        "proposals": [
            {"manager": "winget", "command": "winget install MSYS2.MSYS2"},
            {"manager": "choco", "command": "choco install mingw"},
        ],
    },
    "cpp": {
        "binary_names": ["g++", "clang++", "cl"],
        "version_flag": "--version",
        "proposals": [
            {"manager": "winget", "command": "winget install MSYS2.MSYS2"},
            {"manager": "choco", "command": "choco install mingw"},
        ],
    },
    "rust": {
        "binary_names": ["rustc"],
        "version_flag": "--version",
        "proposals": [
            {"manager": "winget", "command": "winget install Rustlang.Rustup"},
            {"manager": "choco", "command": "choco install rust"},
        ],
    },
    "go": {
        "binary_names": ["go"],
        "version_flag": "version",
        "proposals": [
            {"manager": "winget", "command": "winget install GoLang.Go"},
            {"manager": "choco", "command": "choco install golang"},
        ],
    },
}


class ToolchainManager:
    def __init__(self):
        self._cache: Dict[str, ToolchainInfo] = {}
        self.refresh()

    def refresh(self):
        """Scans host system for available toolchains and queries active versions."""
        self._cache.clear()

        # Python priority: check active python interpreter first
        py_path = sys.executable
        py_ver = f"Python {sys.version.split()[0]}"
        self._cache["python"] = ToolchainInfo(
            name="python",
            language="python",
            binary_path=py_path,
            version=py_ver,
            is_available=True,
            install_proposals=TOOLCHAIN_CATALOG["python"]["proposals"],
        )

        for lang, config in TOOLCHAIN_CATALOG.items():
            if lang == "python":
                continue
            bin_path = None
            detected_name = config["binary_names"][0]
            for b_name in config["binary_names"]:
                p = shutil.which(b_name)
                if p:
                    bin_path = p
                    detected_name = b_name
                    break

            version_str = ""
            if bin_path:
                try:
                    res = subprocess.run(
                        [bin_path, config["version_flag"]],
                        capture_output=True,
                        text=True,
                        timeout=2.0,
                    )
                    v_raw = (res.stdout or res.stderr or "").strip().splitlines()
                    version_str = v_raw[0] if v_raw else "installed"
                except Exception:
                    version_str = "installed"

            self._cache[lang] = ToolchainInfo(
                name=detected_name,
                language=lang,
                binary_path=bin_path,
                version=version_str,
                is_available=bool(bin_path),
                install_proposals=config["proposals"],
            )

    def get_toolchain(self, language: str) -> ToolchainInfo:
        """Retrieves toolchain details for a normalized language."""
        lang_norm = self.normalize_language(language)
        if lang_norm in self._cache:
            return self._cache[lang_norm]

        # Generic / unknown
        return ToolchainInfo(
            name="unknown",
            language=lang_norm,
            binary_path=None,
            version="",
            is_available=False,
            install_proposals=[],
        )

    @staticmethod
    def normalize_language(raw_lang: str) -> str:
        l = (raw_lang or "").strip().lower()
        if l in ("py", "python", "python3"):
            return "python"
        elif l in ("js", "javascript", "node"):
            return "javascript"
        elif l in ("c", "h"):
            return "c"
        elif l in ("cpp", "c++", "cxx", "hpp"):
            return "cpp"
        elif l in ("rs", "rust"):
            return "rust"
        elif l in ("go", "golang"):
            return "go"
        elif l in ("json",):
            return "json"
        elif l in ("bash", "sh", "shell", "powershell", "ps1"):
            return "shell"
        return l or "text"

    def propose_installation(self, language: str) -> Dict[str, Any]:
        """Provides non-destructive installation command proposals for missing toolchains."""
        tc = self.get_toolchain(language)
        if tc.is_available:
            return {
                "installed": True,
                "language": tc.language,
                "toolchain": tc.name,
                "version": tc.version,
                "message": f"Toolchain '{tc.name}' is already installed ({tc.version}).",
            }

        return {
            "installed": False,
            "language": tc.language,
            "toolchain": tc.name,
            "proposals": tc.install_proposals,
            "requires_consent": True,
            "message": (
                f"Toolchain for '{tc.language}' is not installed on this host. "
                f"Mark requires explicit user consent before running any package manager. "
                f"Proposed installation options: {', '.join(p['command'] for p in tc.install_proposals)}."
            ),
        }

    def install_toolchain(
        self,
        language: str,
        user_consented: bool = False,
        preferred_manager: Optional[str] = None,
    ) -> Tuple[bool, str]:
        """
        Installs a missing toolchain ONLY if user_consented is True.
        Rejects and halts if user consent has not been explicitly provided.
        """
        if not user_consented:
            return (
                False,
                "Installation declined: Mark will never silently install packages or alter host "
                "environment without explicit user authorization.",
            )

        tc = self.get_toolchain(language)
        if tc.is_available:
            return True, f"Toolchain '{tc.name}' is already present ({tc.version})."

        available_managers = []
        for p in tc.install_proposals:
            mgr = p["manager"]
            if shutil.which(mgr):
                available_managers.append(p)

        if not available_managers:
            return (
                False,
                f"Cannot install '{language}' toolchain: Neither winget nor choco package manager "
                "was found on host PATH.",
            )

        chosen = available_managers[0]
        if preferred_manager:
            for p in available_managers:
                if p["manager"].lower() == preferred_manager.lower():
                    chosen = p
                    break

        cmd_parts = chosen["command"].split()
        try:
            res = subprocess.run(
                cmd_parts,
                capture_output=True,
                text=True,
                timeout=180.0,
            )
            self.refresh()
            new_tc = self.get_toolchain(language)
            if new_tc.is_available:
                return True, f"Successfully installed {new_tc.name} ({new_tc.version})."
            else:
                return (
                    False,
                    f"Installation command finished (exit {res.returncode}), but toolchain '{tc.name}' "
                    f"is not yet available on PATH: {res.stderr[:200]}",
                )
        except Exception as exc:
            return False, f"Installation failed with error: {exc}"
