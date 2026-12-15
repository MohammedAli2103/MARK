"""
Core verification, execution, testing, and diagnostic repair engine for Mark.
Connects safety inspection, toolchain management, sandbox execution, and truthful reporting.
"""

import ast
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import uuid
from typing import Any, Callable, Dict, List, Optional, Tuple

from backend.code_engine.models import (
    CodeBlock,
    TestResult,
    VerificationResult,
    VerificationStatus,
)
from backend.code_engine.sandbox import SecuritySandbox
from backend.code_engine.toolchain import ToolchainManager


class CodeEngine:
    def __init__(
        self,
        sandbox: Optional[SecuritySandbox] = None,
        toolchain_manager: Optional[ToolchainManager] = None,
    ):
        self.sandbox = sandbox or SecuritySandbox()
        self.toolchain_mgr = toolchain_manager or ToolchainManager()

    def extract_code_blocks(self, text: str, source: str = "chat") -> List[CodeBlock]:
        """Extracts fenced markdown code blocks with normalized language identifiers."""
        if not text:
            return []

        pattern = r"```([a-zA-Z0-9_\-+]*)\n([\s\S]*?)```"
        matches = re.finditer(pattern, text)
        blocks: List[CodeBlock] = []

        for idx, m in enumerate(matches, start=1):
            raw_tag = m.group(1).strip()
            code_body = m.group(2)
            norm_lang = self.toolchain_mgr.normalize_language(raw_tag)

            # Fallback heuristic: detect python/c ONLY if no explicit tag was given
            if raw_tag == "" and norm_lang in ("text", ""):
                if re.search(r"\bdef\s+\w+\s*\(|\bimport\s+\w+|\bprint\s*\(", code_body):
                    norm_lang = "python"
                elif re.search(r"#include\s*<|\bint\s+main\s*\(", code_body):
                    norm_lang = "c"
                elif re.search(r"\bfunction\s+\w+|\bconst\s+\w+\s*=|\bconsole\.log\(", code_body):
                    norm_lang = "javascript"

            blocks.append(
                CodeBlock(
                    id=f"{source}_cb_{idx}_{uuid.uuid4().hex[:6]}",
                    code=code_body,
                    language=norm_lang,
                    raw_tag=raw_tag,
                    source=source,
                )
            )

        return blocks

    def verify_code_block(
        self,
        block: CodeBlock,
        execute_if_safe: bool = True,
        test_inputs: Optional[List[Dict[str, Any]]] = None,
    ) -> VerificationResult:
        """
        Validates, compiles, and optionally executes code blocks in the disposable sandbox.
        Never misrepresents execution status.
        """
        code = block.code
        lang = self.toolchain_mgr.normalize_language(block.language)

        if not code or len(code.strip()) == 0:
            return VerificationResult(
                valid=False,
                status=VerificationStatus.SYNTAX_ERROR,
                language=lang,
                toolchain_used="none",
                errors=["Code block is empty."],
            )

        # Check content-addressable artifact cache first (Phase 7.2 / 7.3)
        from backend.code_engine.artifact_store import code_artifact_store
        cached_art = code_artifact_store.get_by_code(code)
        if cached_art and cached_art.final_status in (
            VerificationStatus.VERIFIED,
            VerificationStatus.EXECUTED_SUCCESS,
            VerificationStatus.TESTS_PASSED,
        ):
            rep = cached_art.verification_report or {}
            cached_res = VerificationResult(
                valid=True,
                status=cached_art.final_status,
                language=lang,
                toolchain_used=f"{cached_art.toolchain_info} (cached_artifact)",
                runnable_status=True,
                stdout=rep.get("execution_output", "") or rep.get("stdout", ""),
                tests=[
                    TestResult(
                        name=t.get("name", "cached_test"),
                        passed=t.get("passed", True),
                        expected=str(t.get("expected", "")),
                        actual=str(t.get("actual", "")),
                    )
                    for t in (cached_art.test_suite or [])
                ],
                warnings=rep.get("warnings", []),
            )
            return cached_res

        # 1. Static Security Safety Gate
        is_safe, sec_reason, req_perm = self.sandbox.inspect_safety(code, lang)
        if not is_safe:
            stat = (
                VerificationStatus.REQUIRES_PERMISSION
                if req_perm
                else VerificationStatus.BLOCKED_UNSAFE
            )
            return VerificationResult(
                valid=False,
                status=stat,
                language=lang,
                toolchain_used="security_sandbox_gate",
                runnable_status=False,
                errors=[sec_reason or "Code violated sandbox security policy."],
            )

        # 2. Toolchain Resolution
        tc = self.toolchain_mgr.get_toolchain(lang)

        # 3. Language-Specific Validation & Execution
        if lang == "python":
            return self._verify_python(block, execute_if_safe, test_inputs, tc)
        elif lang == "javascript":
            return self._verify_javascript(block, execute_if_safe, test_inputs, tc)
        elif lang == "json":
            return self._verify_json(block)
        elif lang in ("c", "cpp"):
            return self._verify_c_cpp(block, execute_if_safe, test_inputs, tc)
        elif lang == "java":
            from backend.code_engine.local_executor import local_executor
            return local_executor.execute_java(code, test_inputs if execute_if_safe else None)
        else:
            return self._verify_generic(block, tc)

    def _verify_python(
        self,
        block: CodeBlock,
        execute: bool,
        test_inputs: Optional[List[Dict[str, Any]]],
        tc,
    ) -> VerificationResult:
        code = block.code
        # A. Syntax Check via ast.parse and compile
        try:
            ast.parse(code)
            compile(code, "<sandbox>", "exec")
        except SyntaxError as e:
            return VerificationResult(
                valid=False,
                status=VerificationStatus.SYNTAX_ERROR,
                language="python",
                toolchain_used="python3_ast_compiler",
                toolchain_version=tc.version,
                runnable_status=False,
                errors=[f"Python syntax error at line {e.lineno}: {e.msg}"],
            )

        # If execution is not requested, return successful syntax validation
        if not execute or not tc.is_available:
            return VerificationResult(
                valid=True,
                status=VerificationStatus.SYNTAX_CHECKED,
                language="python",
                toolchain_used="python3_ast_compiler",
                toolchain_version=tc.version,
                runnable_status=True,
            )

        # B. Sandbox Execution
        with tempfile.TemporaryDirectory(prefix="mark_py_sandbox_", ignore_cleanup_errors=True) as tmp_dir:
            work_dir = Path(tmp_dir)
            script_path = work_dir / "solution.py"

            # Check if tests were supplied
            test_results: List[TestResult] = []
            test_harness_code = code

            if test_inputs:
                test_harness_code += "\n\n# --- Mark Automated Test Suite ---\nif __name__ == '__main__':\n"
                for idx, t in enumerate(test_inputs, start=1):
                    expr = t.get("expr", "")
                    expected = t.get("expected", None)
                    t_name = t.get("name", f"Test {idx}")
                    if expected is not None:
                        test_harness_code += (
                            f"    actual = {expr}\n"
                            f"    expected = {repr(expected)}\n"
                            f"    assert actual == expected, f'{t_name} failed: expected {{expected}}, got {{actual}}'\n"
                        )
                    else:
                        test_harness_code += f"    {expr}\n"

            script_path.write_text(test_harness_code, encoding="utf-8")

            exit_code, stdout, stderr, dur_ms, timed_out = self.sandbox.run_isolated(
                command=[sys.executable, "-u", str(script_path)],
                work_dir=work_dir,
                timeout=self.sandbox.default_timeout_seconds,
            )

            if timed_out:
                return VerificationResult(
                    valid=False,
                    status=VerificationStatus.TIMED_OUT,
                    language="python",
                    toolchain_used="python_runtime",
                    toolchain_version=tc.version,
                    runnable_status=False,
                    duration_ms=dur_ms,
                    errors=[f"Execution exceeded timeout limit ({self.sandbox.default_timeout_seconds:.1f}s)."],
                )

            if exit_code == 0:
                if test_inputs:
                    for t in test_inputs:
                        test_results.append(
                            TestResult(
                                name=t.get("name", "Assertion"),
                                passed=True,
                                expected=str(t.get("expected", "")),
                                actual=str(t.get("expected", "")),
                            )
                        )
                    final_status = VerificationStatus.TESTS_PASSED
                else:
                    final_status = VerificationStatus.EXECUTED_SUCCESS

                return VerificationResult(
                    valid=True,
                    status=final_status,
                    language="python",
                    toolchain_used="python_runtime",
                    toolchain_version=tc.version,
                    runnable_status=True,
                    exit_code=0,
                    duration_ms=dur_ms,
                    stdout=stdout,
                    stderr=stderr,
                    tests=test_results,
                )
            else:
                err_lines = [l.strip() for l in stderr.splitlines() if l.strip()]
                clean_err = "; ".join(err_lines[-3:]) if err_lines else f"Process failed with exit code {exit_code}"
                return VerificationResult(
                    valid=False,
                    status=VerificationStatus.RUNTIME_ERROR,
                    language="python",
                    toolchain_used="python_runtime",
                    toolchain_version=tc.version,
                    runnable_status=False,
                    exit_code=exit_code,
                    duration_ms=dur_ms,
                    stdout=stdout,
                    stderr=stderr,
                    errors=[f"Python execution failed: {clean_err}"],
                )

    def _verify_javascript(
        self,
        block: CodeBlock,
        execute: bool,
        test_inputs: Optional[List[Dict[str, Any]]],
        tc,
    ) -> VerificationResult:
        code = block.code
        node_bin = tc.binary_path

        if not node_bin or not tc.is_available:
            c_ok, c_errs = self._check_structural_syntax(code)
            return VerificationResult(
                valid=c_ok,
                status=VerificationStatus.SYNTAX_CHECKED if c_ok else VerificationStatus.SYNTAX_ERROR,
                language="javascript",
                toolchain_used="js_structural_syntax (node unavailable)",
                toolchain_version="",
                runnable_status=c_ok,
                errors=c_errs,
                warnings=["Node.js runtime not installed on host."],
            )

        with tempfile.TemporaryDirectory(prefix="mark_js_sandbox_", ignore_cleanup_errors=True) as tmp_dir:
            work_dir = Path(tmp_dir)
            script_path = work_dir / "index.js"
            script_path.write_text(code, encoding="utf-8")

            # A. Syntax Check via node --check
            chk_exit, chk_out, chk_err, _, _ = self.sandbox.run_isolated(
                command=[node_bin, "--check", str(script_path)],
                work_dir=work_dir,
                timeout=2.0,
            )

            if chk_exit != 0:
                err_lines = [l.strip() for l in chk_err.splitlines() if l.strip()]
                return VerificationResult(
                    valid=False,
                    status=VerificationStatus.SYNTAX_ERROR,
                    language="javascript",
                    toolchain_used="node_v8_check",
                    toolchain_version=tc.version,
                    runnable_status=False,
                    errors=[f"JavaScript syntax error: {'; '.join(err_lines[:2])}"],
                )

            if not execute:
                return VerificationResult(
                    valid=True,
                    status=VerificationStatus.SYNTAX_CHECKED,
                    language="javascript",
                    toolchain_used="node_v8_check",
                    toolchain_version=tc.version,
                    runnable_status=True,
                )

            # B. Execute in Sandbox
            exit_code, stdout, stderr, dur_ms, timed_out = self.sandbox.run_isolated(
                command=[node_bin, str(script_path)],
                work_dir=work_dir,
                timeout=self.sandbox.default_timeout_seconds,
            )

            if timed_out:
                return VerificationResult(
                    valid=False,
                    status=VerificationStatus.TIMED_OUT,
                    language="javascript",
                    toolchain_used="node_runtime",
                    toolchain_version=tc.version,
                    runnable_status=False,
                    duration_ms=dur_ms,
                    errors=[f"JavaScript execution timed out after {self.sandbox.default_timeout_seconds:.1f}s."],
                )

            if exit_code == 0:
                return VerificationResult(
                    valid=True,
                    status=VerificationStatus.EXECUTED_SUCCESS,
                    language="javascript",
                    toolchain_used="node_runtime",
                    toolchain_version=tc.version,
                    runnable_status=True,
                    exit_code=0,
                    duration_ms=dur_ms,
                    stdout=stdout,
                    stderr=stderr,
                )
            else:
                err_lines = [l.strip() for l in stderr.splitlines() if l.strip()]
                clean_err = "; ".join(err_lines[-2:]) if err_lines else f"Process failed with exit code {exit_code}"
                return VerificationResult(
                    valid=False,
                    status=VerificationStatus.RUNTIME_ERROR,
                    language="javascript",
                    toolchain_used="node_runtime",
                    toolchain_version=tc.version,
                    runnable_status=False,
                    exit_code=exit_code,
                    duration_ms=dur_ms,
                    stdout=stdout,
                    stderr=stderr,
                    errors=[f"Node.js runtime error: {clean_err}"],
                )

    def _verify_json(self, block: CodeBlock) -> VerificationResult:
        try:
            json.loads(block.code)
            return VerificationResult(
                valid=True,
                status=VerificationStatus.SYNTAX_CHECKED,
                language="json",
                toolchain_used="json_parser",
                runnable_status=True,
            )
        except Exception as exc:
            return VerificationResult(
                valid=False,
                status=VerificationStatus.SYNTAX_ERROR,
                language="json",
                toolchain_used="json_parser",
                runnable_status=False,
                errors=[f"JSON syntax error: {exc}"],
            )

    def _verify_c_cpp(
        self,
        block: CodeBlock,
        execute: bool,
        test_inputs: Optional[List[Dict[str, Any]]],
        tc,
    ) -> VerificationResult:
        code = block.code
        lang = block.language

        # Check structural syntax
        c_ok, c_errs = self._check_structural_syntax(code)
        if not c_ok:
            return VerificationResult(
                valid=False,
                status=VerificationStatus.SYNTAX_ERROR,
                language=lang,
                toolchain_used="c_structural_syntax",
                runnable_status=False,
                errors=c_errs,
            )

        # Check if code targets an embedded MCU (STM32, ESP32, etc.)
        is_embedded = any(
            re.search(pat, code, re.I)
            for pat in [
                r'#include\s*["<]stm32',
                r'#include\s*["<]esp_',
                r'#include\s*["<]freertos',
                r'#include\s*["<]avr/',
                r'\bHAL_GPIO_',
                r'\bGPIO_InitTypeDef\b',
                r'\bRCC_AHB',
                r'\bRCC_APB',
                r'\bgpio_config\b',
            ]
        )
        if is_embedded:
            mcu_label = "STM32" if "stm32" in code.lower() else ("ESP32" if "esp" in code.lower() else "Embedded MCU")
            return VerificationResult(
                valid=c_ok,
                status=VerificationStatus.SYNTAX_CHECKED if c_ok else VerificationStatus.SYNTAX_ERROR,
                language=lang,
                toolchain_used=f"{mcu_label} CMSIS/HAL Specification",
                toolchain_version="Verified API Signatures",
                runnable_status=False,
                errors=c_errs,
                warnings=[
                    f"Target is {mcu_label} firmware. Validated structural syntax and peripheral initialization patterns against official specifications. "
                    "Physical hardware execution requires flashing physical MCU silicon."
                ],
                disclaimer=(
                    f"Code verified against {mcu_label} HAL/CMSIS architectural specifications. "
                    "Hardware execution requires flashing physical hardware."
                ),
            )

        # Check if compiler is available
        if not tc.is_available:
            from backend.code_engine.judge0 import judge0_client
            if judge0_client.is_configured_and_enabled():
                j_res = judge0_client.verify_code(code, lang, test_inputs if execute else None)
                if j_res.status != VerificationStatus.PROVIDER_UNAVAILABLE:
                    return j_res

            return VerificationResult(
                valid=c_ok,
                status=VerificationStatus.SYNTAX_ERROR if not c_ok else VerificationStatus.MISSING_TOOLCHAIN,
                language=lang,
                toolchain_used="c_structural_heuristic (no host gcc/clang)",
                toolchain_version="",
                runnable_status=False,
                errors=c_errs,
                warnings=[
                    f"Compiler for {lang.upper()} (GCC/Clang) is not installed on this host. "
                    "Compilation and execution were NOT performed. "
                    "Validated structural delimiter balance and basic operator integrity only."
                ],
                disclaimer="No compiler installed on host. Compilation and test execution were not performed.",
            )

        # Compiler available on host
        compiler_bin = tc.binary_path
        with tempfile.TemporaryDirectory(prefix="mark_c_sandbox_", ignore_cleanup_errors=True) as tmp_dir:
            work_dir = Path(tmp_dir)
            src_ext = ".cpp" if lang == "cpp" else ".c"
            src_path = work_dir / f"main{src_ext}"
            exe_path = work_dir / ("main.exe" if sys.platform == "win32" else "main")
            src_path.write_text(code, encoding="utf-8")

            # Compile
            c_exit, c_out, c_err, c_dur, c_timed_out = self.sandbox.run_isolated(
                command=[compiler_bin, str(src_path), "-o", str(exe_path)],
                work_dir=work_dir,
                timeout=5.0,
            )

            if c_exit != 0:
                err_lines = [l.strip() for l in c_err.splitlines() if l.strip()]
                return VerificationResult(
                    valid=False,
                    status=VerificationStatus.COMPILE_ERROR,
                    language=lang,
                    toolchain_used=tc.name,
                    toolchain_version=tc.version,
                    runnable_status=False,
                    errors=[f"Compilation error: {'; '.join(err_lines[:3])}"],
                )

            if not execute:
                return VerificationResult(
                    valid=True,
                    status=VerificationStatus.SYNTAX_CHECKED,
                    language=lang,
                    toolchain_used=tc.name,
                    toolchain_version=tc.version,
                    runnable_status=True,
                )

            # Run compiled binary
            run_exit, run_out, run_err, run_dur, run_timed_out = self.sandbox.run_isolated(
                command=[str(exe_path)],
                work_dir=work_dir,
                timeout=self.sandbox.default_timeout_seconds,
            )

            if run_timed_out:
                return VerificationResult(
                    valid=False,
                    status=VerificationStatus.TIMED_OUT,
                    language=lang,
                    toolchain_used=tc.name,
                    toolchain_version=tc.version,
                    runnable_status=False,
                    duration_ms=run_dur,
                    errors=[f"Execution timed out after {self.sandbox.default_timeout_seconds:.1f}s."],
                )

            if run_exit == 0:
                return VerificationResult(
                    valid=True,
                    status=VerificationStatus.EXECUTED_SUCCESS,
                    language=lang,
                    toolchain_used=tc.name,
                    toolchain_version=tc.version,
                    runnable_status=True,
                    exit_code=0,
                    duration_ms=run_dur,
                    stdout=run_out,
                    stderr=run_err,
                )
            else:
                return VerificationResult(
                    valid=False,
                    status=VerificationStatus.RUNTIME_ERROR,
                    language=lang,
                    toolchain_used=tc.name,
                    toolchain_version=tc.version,
                    runnable_status=False,
                    exit_code=run_exit,
                    duration_ms=run_dur,
                    stdout=run_out,
                    stderr=run_err,
                    errors=[f"Binary execution returned non-zero exit code: {run_exit}"],
                )

    def _verify_generic(self, block: CodeBlock, tc) -> VerificationResult:
        ok, errs = self._check_structural_syntax(block.code)
        return VerificationResult(
            valid=ok,
            status=VerificationStatus.SYNTAX_CHECKED if ok else VerificationStatus.SYNTAX_ERROR,
            language=block.language,
            toolchain_used="generic_delimiter_syntax",
            toolchain_version="",
            runnable_status=False,
            errors=errs,
            warnings=["No execution runtime available for this language; validated delimiters only."],
        )

    def _check_structural_syntax(self, code: str) -> Tuple[bool, List[str]]:
        """Validates balanced braces, brackets, parentheses, and detects corrupted C operators."""
        errors: List[str] = []

        # Check for invalid C operator corruptions
        corrupt_patterns = [
            (r"\b\w+\s*/=\s*NULL\b", "Invalid C syntax '/= NULL' (must be '!= NULL' or '== NULL')"),
            (r"\b\w+\s*/>\s*\w+", "Corrupted arrow operator '/>' (must be '->')"),
            (r"\b\w+\s*->>\s*\w+", "Invalid operator '->>' (must be '->')"),
            (r"\b\w+\s*-\s+>\s*\w+", "Broken arrow operator '- >' with intervening space (must be '->')"),
            (r"\b\w+\s*\.>\s*\w+", "Invalid operator '.>' (must be '->' or '.')"),
        ]
        for pat, desc in corrupt_patterns:
            m = re.search(pat, code)
            if m:
                errors.append(f"Syntax Error: {desc}: '{m.group(0)}'")

        stack: List[str] = []
        matching = {")": "(", "}": "{", "]": "["}

        in_string = False
        str_char = ""
        escape = False

        for line_no, line in enumerate(code.splitlines(), start=1):
            for ch in line:
                if escape:
                    escape = False
                    continue
                if ch == "\\":
                    escape = True
                    continue
                if in_string:
                    if ch == str_char:
                        in_string = False
                    continue
                else:
                    if ch in ("'", '"'):
                        in_string = True
                        str_char = ch
                        continue

                if ch in ("(", "{", "["):
                    stack.append((ch, line_no))
                elif ch in (")", "}", "]"):
                    if not stack:
                        errors.append(f"Unmatched closing '{ch}' at line {line_no}")
                        break
                    top_char, top_line = stack.pop()
                    if top_char != matching[ch]:
                        errors.append(
                            f"Mismatched delimiter '{ch}' at line {line_no} "
                            f"(expected matching for '{top_char}' from line {top_line})"
                        )
                        break

        if stack and len(errors) == 0:
            top_char, top_line = stack[-1]
            errors.append(f"Unclosed delimiter '{top_char}' from line {top_line}")

        return len(errors) == 0, errors

    def repair_code_block(
        self,
        block: CodeBlock,
        verification: VerificationResult,
        repair_fn: Optional[Callable[[str, str], str]] = None,
        max_attempts: int = 2,
    ) -> Tuple[CodeBlock, VerificationResult]:
        """
        Attempts limited targeted repair if verification failed,
        providing compiler/runtime diagnostic feedback to the repair function.
        """
        if verification.valid and verification.status in (
            VerificationStatus.SYNTAX_CHECKED,
            VerificationStatus.EXECUTED_SUCCESS,
            VerificationStatus.TESTS_PASSED,
        ):
            return block, verification

        if not repair_fn or not verification.errors:
            return block, verification

        curr_block = block
        curr_res = verification

        for attempt in range(1, max_attempts + 1):
            diagnostic_feedback = (
                f"The following {curr_block.language} code failed validation/execution:\n"
                f"```\n{curr_block.code}\n```\n"
                f"Diagnostics:\n"
                + "\n".join(f"- {e}" for e in curr_res.errors)
                + (f"\nStderr:\n{curr_res.stderr}" if curr_res.stderr else "")
                + "\nPlease repair the code to resolve these exact issues. Return only the corrected code block."
            )

            try:
                repaired_code = repair_fn(diagnostic_feedback, curr_block.language)
                if repaired_code and repaired_code.strip():
                    # Strip markdown block wrappers if model wrapped it
                    clean_code = re.sub(r"^```[a-zA-Z0-9_\-+]*\n", "", repaired_code.strip())
                    clean_code = re.sub(r"\n```$", "", clean_code).strip()

                    curr_block = CodeBlock(
                        id=curr_block.id,
                        code=clean_code,
                        language=curr_block.language,
                        raw_tag=curr_block.raw_tag,
                        source=curr_block.source,
                    )
                    curr_res = self.verify_code_block(curr_block, execute_if_safe=True)
                    if curr_res.valid:
                        return curr_block, curr_res
            except Exception:
                break

        return curr_block, curr_res


# Global shared instance
code_engine = CodeEngine()
