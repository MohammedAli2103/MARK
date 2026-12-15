"""
Mark Execution Environment (MEE) - Master Coordinator.
Implements the full execution lifecycle:
REQUEST -> REQUIREMENTS_EXTRACTION -> CODE_GENERATION -> FILE_CREATION ->
STATIC_ANALYSIS -> COMPILATION -> EXECUTION -> TESTING -> OUTPUT_COMPARISON ->
REPAIR_IF_REQUIRED -> REEXECUTION -> VERIFICATION -> FINAL_PRESENTATION.
"""

from dataclasses import dataclass
import logging
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time
import uuid
from typing import Any, Callable, Dict, List, Optional, Tuple

from backend.execution.registry import LanguageToolchainRegistry, ToolchainDescriptor, toolchain_registry
from backend.execution.sandbox import IsolatedSandbox, SandboxRunResult, isolated_sandbox
from backend.execution.output_validator import ExpectedOutputValidator, ValidationOutcome, output_validator
from backend.execution.repair import AutonomousRepair, autonomous_repair
from backend.execution.schemas import (
    ExecutionRecord,
    ExpectedSourceType,
    MEETestCase,
    MEEVerificationStatus,
)

logger = logging.getLogger("Mark.MEE.Manager")


class MEEManager:
    """Master coordinator for Mark Execution Environment."""

    def __init__(
        self,
        registry: Optional[LanguageToolchainRegistry] = None,
        sandbox: Optional[IsolatedSandbox] = None,
        validator: Optional[ExpectedOutputValidator] = None,
        repairer: Optional[AutonomousRepair] = None,
    ):
        self.registry = registry or toolchain_registry
        self.sandbox = sandbox or isolated_sandbox
        self.validator = validator or output_validator
        self.repairer = repairer or autonomous_repair
        self._history: Dict[str, ExecutionRecord] = {}

    def extract_code_blocks(self, text: str) -> List[Dict[str, str]]:
        """Extracts fenced code blocks with language tags."""
        if not text:
            return []
        pattern = r"```([a-zA-Z0-9_\-+]*)\n([\s\S]*?)```"
        matches = re.finditer(pattern, text)
        blocks = []
        for idx, m in enumerate(matches, 1):
            raw_tag = m.group(1).strip()
            code_body = m.group(2)
            norm_lang = self.registry.normalize_language(raw_tag)

            # Heuristics if tag is omitted
            if not norm_lang or norm_lang == "text":
                if re.search(r"\bdef\s+\w+\s*\(|\bimport\s+\w+|\bprint\s*\(", code_body):
                    norm_lang = "python"
                elif re.search(r"#include\s*<|\bint\s+main\s*\(", code_body):
                    norm_lang = "c"
                elif re.search(r"\bpublic\s+class\s+\w+", code_body):
                    norm_lang = "java"
                elif re.search(r"\bfunction\s+\w+|\bconst\s+\w+\s*=|\bconsole\.log\(", code_body):
                    norm_lang = "javascript"

            blocks.append({
                "id": f"cb_{idx}_{uuid.uuid4().hex[:6]}",
                "language": norm_lang,
                "raw_tag": raw_tag,
                "code": code_body,
            })
        return blocks

    def execute_and_verify(
        self,
        language: str,
        code: str,
        test_cases: Optional[List[MEETestCase]] = None,
        max_repairs: int = 2,
        timeout_seconds: float = 5.0,
        repair_fn: Optional[Callable[[str, str], str]] = None,
        allow_host_fallback: bool = False,
    ) -> ExecutionRecord:
        """
        Executes code through the full MEE lifecycle with compilation,
        testing, output comparison, and bounded autonomous repair.
        Strict Security Policy: Untrusted code requires Docker. If Docker is unavailable
        and allow_host_fallback is False, execution is rejected with SANDBOX_UNAVAILABLE.
        """
        run_id = f"mee_run_{int(time.time()*1000)}_{uuid.uuid4().hex[:4]}"
        norm_lang = self.registry.normalize_language(language)
        t_start = time.time()

        record = ExecutionRecord(
            run_id=run_id,
            language=norm_lang,
            source_code=code,
            test_cases=test_cases or [],
        )
        self._history[run_id] = record

        # 1. Static Security Safety Gate
        is_safe, sec_reason = self.sandbox.inspect_static_safety(code, norm_lang)
        if not is_safe:
            record.verification_status = MEEVerificationStatus.BLOCKED_UNSAFE
            record.errors.append(sec_reason or "Code violated sandbox security policy.")
            record.disclaimer = "Execution was blocked for safety reasons."
            return record

        # 2. Toolchain Resolution
        tc = self.registry.get_toolchain(norm_lang)
        if not tc or not tc.is_available:
            record.verification_status = MEEVerificationStatus.TOOLCHAIN_UNAVAILABLE
            record.compiler_or_runtime_version = "not_installed"
            record.errors.append(f"Compiler or runtime for '{norm_lang}' is not installed on this host.")
            record.disclaimer = f"Execution could not proceed because the '{norm_lang}' toolchain is not available."
            return record

        record.compiler_or_runtime_version = tc.version_str

        # 3. Execution & Autonomous Repair Loop
        current_code = code
        repair_count = 0

        while True:
            exec_res, compile_cmd, run_cmd = self._run_in_workspace(
                tc=tc,
                code=current_code,
                timeout=timeout_seconds,
                allow_host_fallback=allow_host_fallback,
            )

            record.compile_command = compile_cmd
            record.execute_command = run_cmd
            record.exit_code = exec_res.exit_code
            record.stdout = exec_res.stdout
            record.stderr = exec_res.stderr
            record.duration_ms = exec_res.duration_ms
            record.timed_out = exec_res.timed_out
            record.isolation_mode = exec_res.isolation_mode

            if exec_res.error == "SANDBOX_UNAVAILABLE" or exec_res.isolation_mode == "rejected":
                record.verification_status = MEEVerificationStatus.SANDBOX_UNAVAILABLE
                record.errors.append("Execution rejected: Docker container isolation is unavailable. Host execution of untrusted code is blocked for security.")
                record.disclaimer = "Execution rejected: Docker sandbox is unavailable."
                break

            if exec_res.timed_out:
                record.verification_status = MEEVerificationStatus.TIMED_OUT
                record.errors.append(f"Execution timed out after {timeout_seconds:.1f}s.")
                record.disclaimer = "Execution timed out."
                break

            # Check if compilation or runtime failed
            is_error = exec_res.exit_code != 0
            if is_error:
                err_type = MEEVerificationStatus.COMPILE_ERROR if "compile" in (exec_res.error or "").lower() else MEEVerificationStatus.RUNTIME_ERROR
                record.verification_status = err_type
                record.errors.append(exec_res.stderr.strip() or f"Process exited with non-zero code {exec_res.exit_code}")

                # Attempt autonomous repair if budget remains
                if repair_count < max_repairs:
                    repair_count += 1
                    logger.info(f"[MEE.Manager] Attempting autonomous repair {repair_count}/{max_repairs} for {norm_lang}...")
                    repaired_code = self.repairer.request_repair(
                        language=norm_lang,
                        code=current_code,
                        error_message=exec_res.stderr or f"Exit code {exec_res.exit_code}",
                        stdout=exec_res.stdout,
                        stderr=exec_res.stderr,
                        repair_fn=repair_fn,
                    )
                    if repaired_code and repaired_code.strip() != current_code.strip():
                        # Verify static safety of repaired code
                        rep_safe, rep_sec = self.sandbox.inspect_static_safety(repaired_code, norm_lang)
                        if rep_safe:
                            current_code = repaired_code
                            record.source_code = repaired_code
                            record.repair_attempts = repair_count
                            continue

                record.disclaimer = f"Execution failed with exit code {exec_res.exit_code}."
                break

            # Execution succeeded (exit_code == 0): Validate outputs against expected oracles
            val_outcome: ValidationOutcome = self.validator.validate_test_cases(
                actual_stdout=exec_res.stdout,
                test_cases=record.test_cases,
            )

            record.test_cases = val_outcome.test_cases
            if val_outcome.all_passed:
                if val_outcome.has_trustworthy_oracle:
                    record.verification_status = MEEVerificationStatus.VERIFIED_CORRECT
                    record.disclaimer = "Execution verified against expected test oracle."
                else:
                    record.verification_status = MEEVerificationStatus.EXECUTED_SUCCESS
                    record.disclaimer = "Execution succeeded (Exit code 0), but output correctness has not been independently verified."
            else:
                record.verification_status = MEEVerificationStatus.OUTPUT_MISMATCH
                record.errors.append(val_outcome.summary_message)
                if repair_count < max_repairs:
                    repair_count += 1
                    logger.info(f"[MEE.Manager] Attempting repair for output mismatch ({repair_count}/{max_repairs})...")
                    repaired_code = self.repairer.request_repair(
                        language=norm_lang,
                        code=current_code,
                        error_message=val_outcome.summary_message,
                        stdout=exec_res.stdout,
                        stderr=exec_res.stderr,
                        repair_fn=repair_fn,
                    )
                    if repaired_code and repaired_code.strip() != current_code.strip():
                        rep_safe, rep_sec = self.sandbox.inspect_static_safety(repaired_code, norm_lang)
                        if rep_safe:
                            current_code = repaired_code
                            record.source_code = repaired_code
                            record.repair_attempts = repair_count
                            continue
                record.disclaimer = "Output did not match expected oracle results."

            break

        return record

    def _run_in_workspace(
        self,
        tc: ToolchainDescriptor,
        code: str,
        timeout: float,
        allow_host_fallback: bool = False,
    ) -> Tuple[SandboxRunResult, Optional[List[str]], List[str]]:
        """Sets up a disposable workspace, compiles if needed, and runs the program."""
        lang = tc.language

        with tempfile.TemporaryDirectory(prefix=f"mee_{lang}_sandbox_") as tmp_dir:
            work_dir = Path(tmp_dir)

            if lang == "python":
                script_path = work_dir / "solution.py"
                script_path.write_text(code, encoding="utf-8")
                cmd = [sys.executable, "-u", str(script_path)]
                res = self.sandbox.run_isolated(cmd, work_dir, timeout=timeout, allow_host_fallback=allow_host_fallback)
                return res, None, cmd

            elif lang == "javascript":
                script_path = work_dir / "solution.js"
                script_path.write_text(code, encoding="utf-8")
                cmd = [tc.runtime_bin or "node", str(script_path)]
                res = self.sandbox.run_isolated(cmd, work_dir, timeout=timeout, allow_host_fallback=allow_host_fallback)
                return res, None, cmd

            elif lang == "c":
                src_path = work_dir / "solution.c"
                bin_path = work_dir / ("solution.exe" if sys.platform == "win32" else "solution")
                src_path.write_text(code, encoding="utf-8")
                compile_cmd = [tc.compiler_bin, str(src_path), "-o", str(bin_path)]
                c_res = self.sandbox.run_isolated(compile_cmd, work_dir, timeout=timeout, allow_host_fallback=allow_host_fallback)
                if c_res.exit_code != 0:
                    c_res.error = "compile_error"
                    return c_res, compile_cmd, []
                run_cmd = [str(bin_path)]
                r_res = self.sandbox.run_isolated(run_cmd, work_dir, timeout=timeout, allow_host_fallback=allow_host_fallback)
                return r_res, compile_cmd, run_cmd

            elif lang == "cpp":
                src_path = work_dir / "solution.cpp"
                bin_path = work_dir / ("solution.exe" if sys.platform == "win32" else "solution")
                src_path.write_text(code, encoding="utf-8")
                compile_cmd = [tc.compiler_bin, "-std=c++17", str(src_path), "-o", str(bin_path)]
                c_res = self.sandbox.run_isolated(compile_cmd, work_dir, timeout=timeout, allow_host_fallback=allow_host_fallback)
                if c_res.exit_code != 0:
                    c_res.error = "compile_error"
                    return c_res, compile_cmd, []
                run_cmd = [str(bin_path)]
                r_res = self.sandbox.run_isolated(run_cmd, work_dir, timeout=timeout, allow_host_fallback=allow_host_fallback)
                return r_res, compile_cmd, run_cmd

            elif lang == "java":
                # Find class name or default to Solution
                m = re.search(r"\bpublic\s+class\s+(\w+)", code)
                class_name = m.group(1) if m else "Solution"
                src_path = work_dir / f"{class_name}.java"
                src_path.write_text(code, encoding="utf-8")
                compile_cmd = [tc.compiler_bin, str(src_path)]
                c_res = self.sandbox.run_isolated(compile_cmd, work_dir, timeout=timeout, allow_host_fallback=allow_host_fallback)
                if c_res.exit_code != 0:
                    c_res.error = "compile_error"
                    return c_res, compile_cmd, []
                run_cmd = [tc.runtime_bin, "-cp", str(work_dir), class_name]
                r_res = self.sandbox.run_isolated(run_cmd, work_dir, timeout=timeout, allow_host_fallback=allow_host_fallback)
                return r_res, compile_cmd, run_cmd

            elif lang == "typescript":
                src_path = work_dir / "solution.ts"
                src_path.write_text(code, encoding="utf-8")
                compile_cmd = [tc.compiler_bin, str(src_path), "--outDir", str(work_dir)]
                c_res = self.sandbox.run_isolated(compile_cmd, work_dir, timeout=timeout, allow_host_fallback=allow_host_fallback)
                if c_res.exit_code != 0:
                    c_res.error = "compile_error"
                    return c_res, compile_cmd, []
                out_js = work_dir / "solution.js"
                run_cmd = [tc.runtime_bin or "node", str(out_js)]
                r_res = self.sandbox.run_isolated(run_cmd, work_dir, timeout=timeout, allow_host_fallback=allow_host_fallback)
                return r_res, compile_cmd, run_cmd
                r_res = self.sandbox.run_isolated(run_cmd, work_dir, timeout=timeout)
                return r_res, compile_cmd, run_cmd

            # Generic fallback
            return SandboxRunResult(-1, "", f"Unsupported language '{lang}'", 0.0, False, "none"), None, []

    def get_record(self, run_id: str) -> Optional[ExecutionRecord]:
        """Retrieves an execution record by run ID."""
        return self._history.get(run_id)


mee_manager = MEEManager()
