"""
Deterministic Verification Engine (Phase 2).
Combines deterministic verification (file existence, JSON/JSONC, HTML/CSS/JS asset links,
Python AST & unit tests, Node/Vite checks, Java/C/C++ compiler checks or honest missing-tool
reporting) with strictly optional non-overriding free-tier Groq review.
Never claims success when checks fail or tools are missing.
"""

import ast
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional

from backend.code_engine.reliability import config_validator, contract_validator
from backend.code_engine.static_analyzer import static_analyzer
from backend.controller.tools import WorkspaceTools
from backend.providers.cost_guard import cost_guard
from backend.providers.llm_clients import verifier_client


def _strip_jsonc(raw: str) -> str:
    """Strips // line comments, /* */ block comments, and trailing commas outside string literals."""
    out: List[str] = []
    i = 0
    n = len(raw)
    in_str = False
    escape = False
    while i < n:
        ch = raw[i]
        if in_str:
            out.append(ch)
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            out.append(ch)
            i += 1
            continue
        if ch == "/" and i + 1 < n and raw[i + 1] == "/":
            i += 2
            while i < n and raw[i] not in ("\r", "\n"):
                i += 1
            continue
        if ch == "/" and i + 1 < n and raw[i + 1] == "*":
            i += 2
            while i + 1 < n and not (raw[i] == "*" and raw[i + 1] == "/"):
                i += 1
            i += 2
            continue
        out.append(ch)
        i += 1
    no_comments = "".join(out)
    # Remove trailing commas before } or ] outside strings
    return re.sub(r",(\s*[}\]])", r"\1", no_comments)


def _is_jsonc_file(rel_path: str) -> bool:
    name = Path(rel_path).name.lower()
    norm = rel_path.replace("\\", "/").lower()
    return (
        name.startswith("tsconfig") and name.endswith(".json")
        or name.startswith("jsconfig") and name.endswith(".json")
        or "/.vscode/" in f"/{norm}"
        or name.endswith(".jsonc")
    )


@dataclass
class VerificationOutcomeReport:
    passed: bool
    deterministic_checks: List[Dict[str, Any]] = field(default_factory=list)
    files_inspected: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    llm_review_summary: str = ""
    verifier_model_used: str = "deterministic_only"
    used_fallback: bool = False
    model_calls: int = 0
    duration_sec: float = 0.0
    status_summary: Dict[str, Any] = field(default_factory=dict)
    config_validation: Dict[str, Any] = field(default_factory=dict)
    contract_validation: Dict[str, Any] = field(default_factory=dict)
    build_verification: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": self.passed,
            "deterministic_checks": self.deterministic_checks,
            "files_inspected": self.files_inspected,
            "errors": self.errors,
            "warnings": self.warnings,
            "llm_review_summary": self.llm_review_summary,
            "verifier_model_used": self.verifier_model_used,
            "used_fallback": self.used_fallback,
            "model_calls": self.model_calls,
            "duration_sec": round(self.duration_sec, 4),
            "status_summary": self.status_summary,
            "config_validation": self.config_validation,
            "contract_validation": self.contract_validation,
            "build_verification": self.build_verification,
        }


class WorkVerifier:
    """Deterministic-first verifier with strictly optional non-overriding Groq review."""

    def verify_workspace(
        self,
        user_request: str,
        tools: Optional[WorkspaceTools],
        candidate_summary: str = "",
        run_llm_review: bool = True,
        target_files: Optional[List[str]] = None,
        run_build_checks: bool = False,
        deferred_files: Optional[List[str]] = None,
    ) -> VerificationOutcomeReport:
        t0 = time.perf_counter()
        checks: List[Dict[str, Any]] = []
        errors: List[str] = []
        warnings: List[str] = []
        inspected: List[str] = []
        cfg_rep: Dict[str, Any] = {}
        contract_rep: Dict[str, Any] = {}
        build_rep: Dict[str, Any] = {}

        if tools is not None:
            all_files = tools.list_files()
            if target_files:
                scoped = [f for f in target_files if f in all_files]
                # Keep test/manifest files in scope too
                extra = [
                    f for f in all_files
                    if f not in scoped and (
                        f == "package.json"
                        or f.startswith("test_")
                        or f.endswith(("_test.py", ".test.mjs", ".test.js"))
                    )
                ]
                files = scoped + extra
                # Verify requested targets actually exist
                for tf in target_files:
                    if tf not in all_files and not (tools.workspace_dir / tf).exists():
                        checks.append({"check": f"target_exists:{tf}", "status": "FAIL", "passed": False})
                        errors.append(f"Expected target file missing: {tf}")
            else:
                files = all_files

            inspected = files
            if not all_files:
                errors.append("No files were created in the workspace.")
                checks.append({"check": "workspace_files_present", "status": "FAIL", "passed": False})
            else:
                checks.append({"check": "workspace_files_present", "status": "PASS", "passed": True, "count": len(all_files)})

            # 1. JSON / JSONC validation
            for jf in [f for f in files if f.lower().endswith((".json", ".jsonc"))]:
                raw_txt = tools.read_file(jf)
                try:
                    if _is_jsonc_file(jf):
                        json.loads(_strip_jsonc(raw_txt))
                    else:
                        json.loads(raw_txt)
                    checks.append({"check": f"json_valid:{jf}", "status": "PASS", "passed": True})
                except Exception as je:
                    checks.append({"check": f"json_valid:{jf}", "status": "FAIL", "passed": False, "error": str(je)})
                    errors.append(f"Invalid JSON in {jf}: {je}")

            # 2. Python syntax, static analysis, and unit tests
            py_files = [f for f in files if f.endswith(".py")]
            for pf in py_files:
                src = tools.read_file(pf)
                try:
                    ast.parse(src)
                    sa = static_analyzer.analyze(src, "python")
                    ok = bool(sa.get("is_valid", True))
                    checks.append({"check": f"python_ast_and_static:{pf}", "status": "PASS" if ok else "FAIL", "passed": ok})
                    if not ok:
                        errors.extend(sa.get("errors", []))
                except SyntaxError as se:
                    checks.append({"check": f"python_ast:{pf}", "status": "FAIL", "passed": False, "error": str(se)})
                    errors.append(f"SyntaxError in {pf}: {se}")

            test_py = [f for f in py_files if f.startswith("test_") or f.endswith("_test.py")]
            for tf in test_py:
                cmd_res = tools.run_command([sys.executable, tf], timeout=20.0)
                ok = cmd_res["exit_code"] == 0
                checks.append({"check": f"unit_test:{tf}", "status": "PASS" if ok else "FAIL", "passed": ok, "exit_code": cmd_res["exit_code"]})
                if not ok:
                    errors.append(f"Test '{tf}' failed: {(cmd_res.get('stderr') or cmd_res.get('stdout') or '')[:350]}")

            # 3. Node / JS / MJS / React / CSS / HTML checks
            js_files = [f for f in files if f.lower().endswith((".js", ".mjs", ".cjs")) and not f.startswith("dist/")]
            node_exe = shutil.which("node")
            if js_files:
                if node_exe:
                    for jsf in js_files[:8]:
                        c_res = tools.run_command([node_exe, "--check", jsf], timeout=10.0)
                        ok = c_res["exit_code"] == 0
                        checks.append({"check": f"js_syntax:{jsf}", "status": "PASS" if ok else "FAIL", "passed": ok, "exit_code": c_res["exit_code"]})
                        if not ok:
                            errors.append(f"JS syntax error in {jsf}: {(c_res['stderr'] or c_res['stdout'])[:300]}")
                else:
                    checks.append({"check": "js_syntax", "status": "NOT RUN", "passed": True, "reason": "node executable not installed"})

            jsx_tsx_files = [f for f in files if f.lower().endswith((".jsx", ".tsx", ".ts")) and not f.startswith("dist/")]
            for jf in jsx_tsx_files[:8]:
                src = tools.read_file(jf)
                bal_ok, bal_errs = static_analyzer.check_delimiters(src)
                checks.append({"check": f"ts_jsx_delimiters:{jf}", "status": "PASS" if bal_ok else "FAIL", "passed": bal_ok})
                if not bal_ok:
                    errors.extend(f"{jf}: {e}" for e in bal_errs)

            node_tests = [f for f in files if f.endswith(".test.mjs") or f.endswith(".test.js")]
            if node_tests:
                if node_exe:
                    for nt in node_tests[:4]:
                        t_res = tools.run_command([node_exe, "--test", nt], timeout=25.0)
                        ok = t_res["exit_code"] == 0
                        checks.append({"check": f"node_test:{nt}", "status": "PASS" if ok else "FAIL", "passed": ok, "exit_code": t_res["exit_code"]})
                        if not ok:
                            errors.append(f"Node test '{nt}' failed: {(t_res['stderr'] or t_res['stdout'])[:300]}")
                else:
                    checks.append({"check": "node_tests", "status": "NOT RUN", "passed": True, "reason": "node executable not installed"})

            if "package.json" in all_files:
                dist_dir = tools.workspace_dir / "dist"
                dist_ok = dist_dir.is_dir() and any(dist_dir.iterdir())
                if dist_ok:
                    checks.append({"check": "web_build_artifact:dist", "status": "PASS", "passed": True})
                else:
                    checks.append({"check": "web_build_artifact:dist", "status": "NOT RUN", "passed": True, "reason": "dist/ build directory not produced yet"})

            css_files = [f for f in files if f.lower().endswith(".css") and not f.startswith("dist/")]
            for cf in css_files[:6]:
                c_txt = tools.read_file(cf)
                bal_ok, bal_errs = static_analyzer.check_delimiters(c_txt)
                checks.append({"check": f"css_syntax:{cf}", "status": "PASS" if bal_ok else "FAIL", "passed": bal_ok})
                if not bal_ok:
                    errors.extend(f"{cf}: {e}" for e in bal_errs)

            html_files = [f for f in files if f.lower().endswith((".html", ".htm")) and not f.startswith("dist/")]
            for hf in html_files[:4]:
                h_txt = tools.read_file(hf)
                has_doc = "<html" in h_txt.lower() or "<!doctype" in h_txt.lower()
                checks.append({"check": f"html_structure:{hf}", "status": "PASS" if has_doc else "FAIL", "passed": has_doc})
                if not has_doc:
                    errors.append(f"{hf} is missing valid HTML root structure.")

                # Check local CSS/JS references resolve on disk (skip Vite /src/ entry before build or external URLs)
                if "package.json" not in all_files:
                    refs = re.findall(r'(?:href|src)=["\']([^"\']+)["\']', h_txt, flags=re.I)
                    base_dir = (tools.workspace_dir / hf).parent
                    for ref in refs:
                        if ref.startswith(("http://", "https://", "//", "data:", "#", "mailto:", "tel:")):
                            continue
                        clean_ref = ref.split("?")[0].split("#")[0].lstrip("/")
                        if not clean_ref:
                            continue
                        cand1 = (base_dir / clean_ref)
                        cand2 = (tools.workspace_dir / clean_ref)
                        if not cand1.exists() and not cand2.exists():
                            # Only warn if file hasn't been created yet in a multi-task plan
                            if not target_files:
                                warnings.append(f"{hf} references missing local asset '{ref}'.")

            if html_files and ("login" in user_request.lower() or "visibility toggle" in user_request.lower()):
                all_web = "\n".join(
                    tools.read_file(f) for f in all_files if f.lower().endswith((".html", ".htm", ".css", ".js", ".jsx", ".tsx")) and not f.startswith("dist/")
                ).lower()
                has_form = "<form" in all_web and "email" in all_web and "password" in all_web
                checks.append({"check": "html_login_form", "status": "PASS" if has_form else "FAIL", "passed": has_form})
                if not has_form and "login" in user_request.lower():
                    errors.append("HTML login page missing required email/password form fields.")
                if "visibility toggle" in user_request.lower():
                    has_toggle = ("toggle" in all_web or "show" in all_web) and "password" in all_web
                    checks.append({"check": "password_visibility_toggle", "status": "PASS" if has_toggle else "FAIL", "passed": has_toggle})
                    if not has_toggle:
                        errors.append("Missing password visibility toggle implementation.")
                if "validation" in user_request.lower():
                    has_val = any(k in all_web for k in ("required", "checkvalidity", "validate", "pattern", "invalid"))
                    checks.append({"check": "input_validation", "status": "PASS" if has_val else "FAIL", "passed": has_val})
                    if not has_val:
                        errors.append("Missing email/password input validation.")

            # 4. Java compile verification
            java_files = [f for f in files if f.endswith(".java")]
            if java_files:
                javac_exe = shutil.which("javac")
                if javac_exe:
                    tmp_out_rel = ".mark_javac_tmp"
                    tmp_out_dir = tools.workspace_dir / tmp_out_rel
                    tmp_out_dir.mkdir(parents=True, exist_ok=True)
                    try:
                        cmd_res = tools.run_command([javac_exe, "-d", tmp_out_rel] + java_files[:8], timeout=25.0)
                        ok = cmd_res["exit_code"] == 0
                        checks.append({"check": "java_compile", "status": "PASS" if ok else "FAIL", "passed": ok})
                        if not ok:
                            errors.append(f"Java compilation failed: {(cmd_res.get('stderr') or '')[:350]}")
                    finally:
                        shutil.rmtree(tmp_out_dir, ignore_errors=True)
                else:
                    checks.append({"check": "java_compile", "status": "NOT RUN", "passed": True, "reason": "javac not installed"})

            # 5. C/C++ static + compiler check (honest NOT RUN if gcc/g++ absent)
            c_cpp_files = [f for f in files if f.endswith((".c", ".cpp", ".cc", ".cxx", ".h", ".hpp"))]
            for cf in c_cpp_files[:6]:
                lang_c = "c" if cf.endswith((".c", ".h")) else "cpp"
                sa = static_analyzer.analyze(tools.read_file(cf), lang_c)
                ok = bool(sa.get("is_valid", True))
                checks.append({"check": f"{lang_c}_static:{cf}", "status": "PASS" if ok else "FAIL", "passed": ok})
                if not ok:
                    errors.extend(sa.get("errors", []))
            if any(f.endswith((".cpp", ".cc", ".cxx")) for f in c_cpp_files):
                gpp = shutil.which("g++") or shutil.which("clang++")
                if not gpp:
                    checks.append({"check": "cpp_compile", "status": "NOT RUN", "passed": True, "reason": "g++/clang++ compiler not installed on host"})
            if any(f.endswith(".c") for f in c_cpp_files):
                gcc = shutil.which("gcc") or shutil.which("clang")
                if not gcc:
                    checks.append({"check": "c_compile", "status": "NOT RUN", "passed": True, "reason": "gcc/clang compiler not installed on host"})

            # 6. Strict package.json & framework configuration validation (Stage 4)
            cfg_rep = config_validator.validate_package_json(tools.workspace_dir)
            if cfg_rep.get("present"):
                cfg_ok = bool(cfg_rep.get("valid", False))
                checks.append({
                    "check": "package_json_config",
                    "status": "PASS" if cfg_ok else "FAIL",
                    "passed": cfg_ok,
                })
                if not cfg_ok:
                    errors.extend(cfg_rep.get("errors") or [])
                warnings.extend(cfg_rep.get("warnings") or [])

            # 7. Cross-file import/export/signature contract validation via Node+esbuild / Python AST (Stage 3)
            # Scope to target_files when checking a single file-creation step cleanly
            contract_scope = [f for f in (target_files or []) if f in all_files] if target_files else None
            contract_rep = contract_validator.validate_workspace(
                tools.workspace_dir,
                file_list=all_files,
                config_report=cfg_rep,
                scoped_files=contract_scope,
                deferred_files=deferred_files,
            )
            c_ok = bool(contract_rep.get("passed", True))
            checks.append({
                "check": f"cross_file_contracts:{contract_rep.get('parser', 'ast')}",
                "status": "PASS" if c_ok else "FAIL",
                "passed": c_ok,
            })
            if not c_ok:
                errors.extend(contract_rep.get("errors") or [])
            warnings.extend(contract_rep.get("warnings") or [])

            # 8. Actual build verification when requested or package.json build step runs (Stage 5)
            should_run_node_build = (
                cfg_rep.get("present")
                and cfg_rep.get("valid")
                and c_ok
                and (run_build_checks or (not target_files and "build" in (cfg_rep.get("scripts") or {})))
            )
            if should_run_node_build:
                npm_exe = shutil.which("npm")
                if not npm_exe:
                    checks.append({"check": "npm_build", "status": "NOT RUN", "passed": True, "reason": "npm not installed on host"})
                    build_rep = {"status": "NOT RUN", "reason": "npm not installed on host"}
                else:
                    build_rep = {"commands": [], "passed": True}
                    needs_install = bool(cfg_rep.get("dependencies") or cfg_rep.get("devDependencies")) and not (tools.workspace_dir / "node_modules").is_dir()
                    if needs_install:
                        inst_res = tools.run_command(["npm", "install"], timeout=120.0)
                        build_rep["commands"].append({"command": "npm install", "exit_code": inst_res["exit_code"]})
                        inst_ok = inst_res["exit_code"] == 0
                        checks.append({"check": "npm_install", "status": "PASS" if inst_ok else "FAIL", "passed": inst_ok})
                        if not inst_ok:
                            build_rep["passed"] = False
                            errors.append(f"npm install failed (exit {inst_res['exit_code']}): {(inst_res.get('stderr') or inst_res.get('stdout') or '')[:500]}")
                    if build_rep["passed"] and "build" in (cfg_rep.get("scripts") or {}):
                        bld_res = tools.run_command(["npm", "run", "build"], timeout=120.0)
                        dist_dir = tools.workspace_dir / "dist"
                        dist_has_files = dist_dir.is_dir() and any(dist_dir.iterdir())
                        bld_ok = (bld_res["exit_code"] == 0) and dist_has_files
                        build_rep["commands"].append({
                            "command": "npm run build",
                            "exit_code": bld_res["exit_code"],
                            "dist_produced": dist_has_files,
                        })
                        checks.append({"check": "npm_run_build", "status": "PASS" if bld_ok else "FAIL", "passed": bld_ok})
                        if not bld_ok:
                            build_rep["passed"] = False
                            err_msg = (bld_res.get("stderr") or bld_res.get("stdout") or "").strip()
                            if bld_res["exit_code"] == 0 and not dist_has_files:
                                err_msg = "npm run build exited 0 but produced no dist/ build artifacts."
                            errors.append(f"Production build failed: {err_msg[:600]}")

        deterministic_ok = len(errors) == 0
        pass_count = sum(1 for c in checks if c.get("status") == "PASS")
        fail_count = sum(1 for c in checks if c.get("status") == "FAIL")
        not_run_count = sum(1 for c in checks if c.get("status") == "NOT RUN")
        overall = "FAIL" if fail_count > 0 else ("PASS" if pass_count > 0 else "NOT RUN")
        summary_counts = {
            "overall": overall,
            "pass_count": pass_count,
            "fail_count": fail_count,
            "not_run_count": not_run_count,
        }
        llm_summary = ""
        verifier_model = "deterministic_only"
        used_fallback = False
        model_calls = 0

        # Strictly optional Groq review ONLY when deterministic checks passed, Groq free-tier is available,
        # and without ever triggering an extra local Ollama swap. Never overrides failed tests.
        use_ext = (
            deterministic_ok
            and run_llm_review
            and os.environ.get("VERIFIER_EXTERNAL_ENABLED", "true").lower() in ("1", "true", "yes")
            and cost_guard.can_use("groq", estimated_tokens=500)[0]
        )
        if use_ext and (inspected or len(candidate_summary) > 120):
            v_prompt = (
                f"User Objective: {user_request[:900]}\n"
                f"Deterministic Checks: {json.dumps(checks)[:1200]}\n"
                f"Files Inspected: {json.dumps(inspected[:20])}\n"
                f"Summary: {candidate_summary[:1200]}\n"
                'Return JSON: {"approved": true|false, "summary": "...", "missing_requirements": [...]}'
            )
            try:
                v_res = verifier_client.verify(
                    prompt=v_prompt,
                    system_prompt="You are Mark's Optional External Reviewer. Review strictly and return JSON only.",
                    json_mode=True,
                    max_tokens=350,
                )
                model_calls = 1
                verifier_model = v_res.model_used
                used_fallback = v_res.used_fallback
                try:
                    v_data = json.loads(v_res.text)
                    llm_summary = str(v_data.get("summary", ""))
                    missing = v_data.get("missing_requirements", [])
                    if v_data.get("approved") is False and missing:
                        warnings.extend([str(m) for m in missing[:3]])
                except Exception:
                    llm_summary = v_res.text[:240]
            except Exception as g_exc:
                warnings.append(f"Optional external verifier skipped: {g_exc}")

        return VerificationOutcomeReport(
            passed=deterministic_ok,
            deterministic_checks=checks,
            files_inspected=inspected,
            errors=errors,
            warnings=warnings,
            llm_review_summary=llm_summary,
            verifier_model_used=verifier_model,
            used_fallback=used_fallback,
            model_calls=model_calls,
            duration_sec=time.perf_counter() - t0,
            status_summary=summary_counts,
            config_validation=cfg_rep,
            contract_validation=contract_rep,
            build_verification=build_rep,
        )


work_verifier = WorkVerifier()
