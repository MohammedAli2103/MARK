"""
Mark Execution Environment (MEE) - Toolchain & Runtime Registry.
Scans the host system at startup to detect available compilers and runtimes.
Never claims a language toolchain or compiler is available when it is not.
"""

from dataclasses import dataclass, field
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any, Dict, List, Optional

logger = logging.getLogger("Mark.MEE.Registry")


@dataclass
class ToolchainDescriptor:
    language: str
    canonical_name: str
    compiler_bin: Optional[str] = None
    runtime_bin: Optional[str] = None
    version_str: str = ""
    is_available: bool = False
    compile_template: Optional[List[str]] = None
    run_template: List[str] = field(default_factory=list)
    supports_docker: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "language": self.language,
            "canonical_name": self.canonical_name,
            "version": self.version_str,
            "is_available": self.is_available,
            "compiler_bin": self.compiler_bin,
            "runtime_bin": self.runtime_bin,
        }


class LanguageToolchainRegistry:
    """
    Detects and manages compilers, interpreters, and container engines.
    Initially supports: Python, C, C++, Java, JavaScript, TypeScript.
    """

    SUPPORTED_LANGUAGES = ("python", "c", "cpp", "java", "javascript", "typescript")

    def __init__(self):
        self._toolchains: Dict[str, ToolchainDescriptor] = {}
        self._docker_available: bool = False
        self._docker_version: str = ""
        self.refresh()

    @property
    def is_docker_available(self) -> bool:
        return self._docker_available

    def is_language_supported(self, language: str) -> bool:
        """True if the host has an installed, verified runtime/compiler for this language."""
        lang_norm = self.normalize_language(language)
        tc = self._toolchains.get(lang_norm)
        return bool(tc and tc.is_available)

    def get_toolchain(self, language: str) -> Optional[ToolchainDescriptor]:
        """Retrieves verified toolchain descriptor."""
        lang_norm = self.normalize_language(language)
        return self._toolchains.get(lang_norm)

    def normalize_language(self, raw_lang: str) -> str:
        """Normalizes language aliases into canonical names."""
        l = (raw_lang or "").lower().strip()
        if l in ("py", "python", "python3"):
            return "python"
        if l in ("c", "clang", "gcc"):
            return "c"
        if l in ("cpp", "c++", "cxx", "g++"):
            return "cpp"
        if l in ("java",):
            return "java"
        if l in ("js", "javascript", "node"):
            return "javascript"
        if l in ("ts", "typescript", "tsx"):
            return "typescript"
        return l

    def refresh(self):
        """Scans the host system and discovers available compilers, interpreters, and Docker."""
        self._toolchains.clear()

        # 0. Check Docker availability
        docker_bin = shutil.which("docker")
        if docker_bin:
            try:
                res = subprocess.run([docker_bin, "--version"], capture_output=True, text=True, timeout=2.0)
                if res.returncode == 0:
                    self._docker_available = True
                    self._docker_version = (res.stdout or "").strip()
            except Exception:
                self._docker_available = False
        else:
            self._docker_available = False

        # 1. Python
        py_path = sys.executable
        py_ver = f"Python {sys.version.split()[0]}"
        self._toolchains["python"] = ToolchainDescriptor(
            language="python",
            canonical_name="python",
            compiler_bin=py_path,
            runtime_bin=py_path,
            version_str=py_ver,
            is_available=True,
            run_template=[py_path, "-u", "{file}"],
            supports_docker=self._docker_available,
        )

        # 2. JavaScript (Node.js)
        node_bin = shutil.which("node")
        node_ver = ""
        if node_bin:
            try:
                res = subprocess.run([node_bin, "--version"], capture_output=True, text=True, timeout=2.0)
                node_ver = (res.stdout or "").strip()
            except Exception:
                pass
        self._toolchains["javascript"] = ToolchainDescriptor(
            language="javascript",
            canonical_name="node",
            runtime_bin=node_bin,
            version_str=node_ver,
            is_available=bool(node_bin),
            run_template=[node_bin or "node", "{file}"],
            supports_docker=self._docker_available,
        )

        # 3. TypeScript
        tsc_bin = shutil.which("tsc") or shutil.which("ts-node") or shutil.which("tsx")
        ts_ver = ""
        if tsc_bin:
            try:
                res = subprocess.run([tsc_bin, "--version"], capture_output=True, text=True, timeout=2.0)
                ts_ver = (res.stdout or "").strip()
            except Exception:
                pass
        self._toolchains["typescript"] = ToolchainDescriptor(
            language="typescript",
            canonical_name="typescript",
            compiler_bin=tsc_bin,
            runtime_bin=node_bin,
            version_str=ts_ver,
            is_available=bool(tsc_bin and node_bin),
            compile_template=[tsc_bin or "tsc", "{file}", "--outDir", "{out_dir}"] if tsc_bin else None,
            run_template=[node_bin or "node", "{out_file}"],
            supports_docker=self._docker_available,
        )

        # 4. C (GCC, Clang, or MSVC)
        c_bin = shutil.which("gcc") or shutil.which("clang") or shutil.which("cl")
        c_ver = ""
        if c_bin:
            try:
                flag = "--version" if "cl" not in os.path.basename(c_bin).lower() else "/?"
                res = subprocess.run([c_bin, flag], capture_output=True, text=True, timeout=2.0)
                lines = (res.stdout or res.stderr or "").strip().splitlines()
                c_ver = lines[0] if lines else "installed"
            except Exception:
                pass
        self._toolchains["c"] = ToolchainDescriptor(
            language="c",
            canonical_name=os.path.basename(c_bin) if c_bin else "c_compiler",
            compiler_bin=c_bin,
            runtime_bin="{binary}",
            version_str=c_ver,
            is_available=bool(c_bin),
            compile_template=[c_bin or "gcc", "-O2", "{file}", "-o", "{binary}"] if c_bin else None,
            run_template=["{binary}"],
            supports_docker=self._docker_available,
        )

        # 5. C++ (G++, Clang++, or MSVC)
        cpp_bin = shutil.which("g++") or shutil.which("clang++") or (shutil.which("cl") if c_bin else None)
        cpp_ver = ""
        if cpp_bin:
            try:
                flag = "--version" if "cl" not in os.path.basename(cpp_bin).lower() else "/?"
                res = subprocess.run([cpp_bin, flag], capture_output=True, text=True, timeout=2.0)
                lines = (res.stdout or res.stderr or "").strip().splitlines()
                cpp_ver = lines[0] if lines else "installed"
            except Exception:
                pass
        self._toolchains["cpp"] = ToolchainDescriptor(
            language="cpp",
            canonical_name=os.path.basename(cpp_bin) if cpp_bin else "cpp_compiler",
            compiler_bin=cpp_bin,
            runtime_bin="{binary}",
            version_str=cpp_ver,
            is_available=bool(cpp_bin),
            compile_template=[cpp_bin or "g++", "-std=c++17", "-O2", "{file}", "-o", "{binary}"] if cpp_bin else None,
            run_template=["{binary}"],
            supports_docker=self._docker_available,
        )

        # 6. Java (javac & java)
        javac_bin = shutil.which("javac")
        java_bin = shutil.which("java")
        java_ver = ""
        if java_bin:
            try:
                res = subprocess.run([java_bin, "-version"], capture_output=True, text=True, timeout=2.0)
                lines = (res.stderr or res.stdout or "").strip().splitlines()
                java_ver = lines[0] if lines else "installed"
            except Exception:
                pass
        self._toolchains["java"] = ToolchainDescriptor(
            language="java",
            canonical_name="java",
            compiler_bin=javac_bin,
            runtime_bin=java_bin,
            version_str=java_ver,
            is_available=bool(javac_bin and java_bin),
            compile_template=[javac_bin or "javac", "{file}"] if javac_bin else None,
            run_template=[java_bin or "java", "-cp", "{work_dir}", "{main_class}"],
            supports_docker=self._docker_available,
        )

        logger.info(
            f"[MEE.Registry] Initialized toolchains: "
            + ", ".join(f"{k}={'yes' if v.is_available else 'no'}" for k, v in self._toolchains.items())
            + f" | docker={'yes' if self._docker_available else 'no'}"
        )


toolchain_registry = LanguageToolchainRegistry()
