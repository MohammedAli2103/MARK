"""
Master Code Verification Orchestrator for Mark.
Coordinates static analysis, official documentation validation, local sandboxed execution,
Judge0 online compilation, automated test generation, error classification, AI repair,
and immutable artifact registration.
"""

from datetime import datetime
import hashlib
import json
import logging
import os
import time
import uuid
from typing import Any, Callable, Dict, List, Optional, Tuple

from backend.code_engine.artifact_store import code_artifact_store
from backend.code_engine.classifier import error_classifier
from backend.code_engine.doc_verifier import doc_verifier
from backend.code_engine.judge0 import judge0_client
from backend.code_engine.local_executor import local_executor
from backend.code_engine.models import (
    CodeArtifact,
    CodeBlock,
    TestCase,
    TestResult,
    VerificationJob,
    VerificationResult,
    VerificationStatus,
)
from backend.code_engine.repair import repair_coordinator
from backend.code_engine.sandbox import SecuritySandbox
from backend.code_engine.static_analyzer import static_analyzer
from backend.code_engine.test_runner import test_runner
from backend.code_engine.toolchain import ToolchainManager

logger = logging.getLogger("Mark.CodeVerificationEngine")


class CodeVerificationEngine:
    """The authoritative code verification subsystem for Mark."""

    def __init__(
        self,
        sandbox: Optional[SecuritySandbox] = None,
        toolchain_manager: Optional[ToolchainManager] = None,
    ):
        self.sandbox = sandbox or SecuritySandbox()
        self.toolchain_mgr = toolchain_manager or ToolchainManager()

    def normalize_code(self, raw_code: str) -> str:
        """Normalizes source code by removing carriage returns, trailing whitespace, and BOM headers."""
        if not raw_code:
            return ""
        clean = raw_code.replace("\r\n", "\n").replace("\r", "\n")
        if clean.startswith("\ufeff"):
            clean = clean[1:]
        lines = [l.rstrip() for l in clean.splitlines()]
        return "\n".join(lines).strip()

    def verify_code(
        self,
        code: str,
        language: str,
        user_prompt: str = "",
        allow_repair: bool = True,
        execute: bool = True,
        test_cases: Optional[List[TestCase]] = None,
    ) -> Tuple[VerificationResult, CodeArtifact]:
        """
        Runs comprehensive multi-stage verification on source code:
        1. Normalization & Content Hashing
        2. Documentation & Hardware Spec Cross-Check
        3. Static Analysis & Corrupted Operator Detection
        4. Toolchain & Provider Selection (Local Sandbox vs Judge0)
        5. Automated Unit & Edge-Case Testing
        6. AI Repair Loop if defects detected (up to 3 attempts)
        7. Immutable Artifact Registration
        """
        job_id = f"vjob_{uuid.uuid4().hex[:8]}"
        t_start = time.time()
        norm_code = self.normalize_code(code)
        lang = self.toolchain_mgr.normalize_language(language)

        job = VerificationJob(
            job_id=job_id,
            language=lang,
            original_code=code,
            normalized_code=norm_code,
            source_hash=code_artifact_store.compute_hash(norm_code),
            start_time=t_start,
        )

        logger.info(f"[CodeVerificationEngine] Starting job {job_id} for {lang.upper()} (hash: {job.source_hash[:10]})")

        # 1. Pre-Execution Static Analysis
        sa_report = static_analyzer.analyze(norm_code, lang)
        job.static_analysis = sa_report

        if not sa_report["is_valid"]:
            # Hard static defect (e.g. corrupted operator or unbalanced delimiter)
            res = VerificationResult(
                valid=False,
                status=VerificationStatus.SYNTAX_ERROR,
                language=lang,
                toolchain_used="static_analyzer",
                source_hash=job.source_hash,
                errors=sa_report["errors"],
                warnings=sa_report["warnings"],
                duration_ms=(time.time() - t_start) * 1000,
            )
            return self._handle_repair_and_artifact(job, norm_code, lang, res, user_prompt, allow_repair)

        # 2. Documentation & Hardware Reference Cross-Check
        doc_ok, doc_refs, doc_findings = doc_verifier.cross_check(norm_code, lang)
        job.doc_references = doc_refs
        if not doc_ok:
            res = VerificationResult(
                valid=False,
                status=VerificationStatus.API_MISMATCH,
                language=lang,
                toolchain_used="doc_verifier (RM0090/Standards)",
                source_hash=job.source_hash,
                doc_references=doc_refs,
                errors=doc_findings,
                warnings=sa_report["warnings"],
                duration_ms=(time.time() - t_start) * 1000,
            )
            return self._handle_repair_and_artifact(job, norm_code, lang, res, user_prompt, allow_repair)

        # 3. Static Security Gate Inspection
        is_safe, sec_reason, req_perm = self.sandbox.inspect_safety(norm_code, lang)
        if not is_safe:
            stat = VerificationStatus.REQUIRES_PERMISSION if req_perm else VerificationStatus.BLOCKED_UNSAFE
            res = VerificationResult(
                valid=False,
                status=stat,
                language=lang,
                toolchain_used="security_sandbox_gate",
                source_hash=job.source_hash,
                runnable_status=False,
                doc_references=doc_refs,
                errors=[sec_reason or "Code violated sandbox security policy."],
                warnings=sa_report["warnings"],
                duration_ms=(time.time() - t_start) * 1000,
            )
            artifact = code_artifact_store.register_artifact(
                code=norm_code,
                language=lang,
                doc_references=doc_refs,
                static_analysis=sa_report,
                verification_report=res.to_dict(),
                final_status=stat,
            )
            return res, artifact

        # 4. Derive Automated Test Suite if not provided
        cases = test_cases or test_runner.derive_test_cases(norm_code, lang, user_prompt)
        job.test_cases = cases
        test_inputs = [c.to_dict() for c in cases]

        # 5. Execution Provider Resolution & Execution
        res = self._execute_code_pipeline(norm_code, lang, test_inputs, execute, job)
        res.doc_references = doc_refs
        res.warnings.extend(sa_report["warnings"])
        res.warnings.extend(doc_findings)
        res.source_hash = job.source_hash

        # 6. Repair loop if compilation or test execution failed
        return self._handle_repair_and_artifact(job, norm_code, lang, res, user_prompt, allow_repair)

    def _execute_code_pipeline(
        self,
        code: str,
        language: str,
        test_inputs: List[Dict[str, Any]],
        execute: bool,
        job: VerificationJob,
    ) -> VerificationResult:
        """Determines best execution provider (Local vs Judge0) and executes tests."""
        lang = language.lower()

        # Embedded hardware firmware check: requires physical flashing
        if "stm32" in code.lower() or any(k in code for k in ("GPIO_TypeDef", "RCC->AHB", "HAL_GPIO_")):
            return VerificationResult(
                valid=True,
                status=VerificationStatus.SYNTAX_CHECKED,
                language=lang,
                toolchain_used="STM32 RM0090 Architectural Specification",
                toolchain_version="Verified Register Signatures",
                runnable_status=False,
                disclaimer="Firmware verified against STM32 RM0090 architecture. Physical execution requires target silicon.",
            )

        # Priority 1: Safe Local Execution if host toolchain exists
        if local_executor.is_language_supported_locally(lang):
            job.execution_provider = "local_sandbox"
            if lang == "python":
                return local_executor.execute_python(code, test_inputs if execute else None)
            elif lang == "javascript":
                return local_executor.execute_javascript(code, test_inputs if execute else None)
            elif lang == "java":
                return local_executor.execute_java(code, test_inputs if execute else None)
            elif lang in ("c", "cpp"):
                return local_executor.execute_c_cpp(code, lang, test_inputs if execute else None)

        # Priority 2: Judge0 Online Execution if enabled & configured
        if judge0_client.is_configured_and_enabled():
            job.execution_provider = "judge0_ce"
            return judge0_client.verify_code(code, lang, test_inputs if execute else None)

        # Priority 3: Truthful Toolchain Absence Reporting
        job.execution_provider = "none"
        tc = self.toolchain_mgr.get_toolchain(lang)
        return VerificationResult(
            valid=True,
            status=VerificationStatus.MISSING_TOOLCHAIN,
            language=lang,
            toolchain_used=f"{lang.upper()} (No host compiler, Judge0 unconfigured)",
            runnable_status=False,
            warnings=[
                f"Compiler/interpreter for {lang.upper()} is not installed on this host, and Judge0 online execution is not configured. "
                "Validated static syntax and structural patterns only."
            ],
            disclaimer="No compiler or online execution provider available. Compilation and test execution were not performed.",
        )

    def _handle_repair_and_artifact(
        self,
        job: VerificationJob,
        code: str,
        language: str,
        res: VerificationResult,
        user_prompt: str,
        allow_repair: bool,
    ) -> Tuple[VerificationResult, CodeArtifact]:
        """Runs targeted diagnostic repair if required, then registers the final immutable artifact."""
        final_code = code
        final_res = res
        attempts = 0

        if allow_repair and not res.valid and res.status in (
            VerificationStatus.SYNTAX_ERROR,
            VerificationStatus.COMPILE_ERROR,
            VerificationStatus.RUNTIME_ERROR,
            VerificationStatus.LOGIC_ERROR,
            VerificationStatus.TEST_FAILURE,
            VerificationStatus.TIMED_OUT,
        ):
            logger.info(f"[CodeVerificationEngine] Triggering diagnostic repair for job {job.job_id} ({res.status.value})")
            cb = CodeBlock(id=job.job_id, code=code, language=language)

            repaired_block, repaired_res, attempts = repair_coordinator.repair(
                code_block=cb,
                verification=res,
                verify_fn=lambda b: self.verify_code(b.code, b.language, user_prompt, allow_repair=False)[0],
                user_prompt=user_prompt,
            )

            final_code = repaired_block.code
            final_res = repaired_res
            job.repair_attempts = attempts

        job.end_time = time.time()
        job.final_status = final_res.status

        # Register immutable code artifact
        artifact = code_artifact_store.register_artifact(
            code=final_code,
            language=language,
            test_suite=[t.to_dict() for t in final_res.tests],
            static_analysis=job.static_analysis,
            doc_references=job.doc_references,
            verification_report=final_res.to_dict(),
            toolchain_info=final_res.toolchain_used,
            final_status=final_res.status,
            version=1 + attempts,
        )

        return final_res, artifact


# Global singleton instance
code_verification_engine = CodeVerificationEngine()
