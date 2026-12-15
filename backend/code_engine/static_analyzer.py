"""
Language-Specific Static Analysis & Code Quality Inspector for Mark.
Detects syntax defects, corrupted operators, unmatched delimiters, potential resource leaks,
and unsafe memory constructs without executing untrusted code.
"""

import ast
import json
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("Mark.StaticAnalyzer")


class StaticAnalyzer:
    """Performs pre-execution static analysis across supported languages."""

    # Malformed / Corrupted operator patterns (e.g. from LLM token corruption)
    CORRUPTED_OPERATOR_PATTERNS = [
        (r"/=\s*NULL", "Corrupted operator '/= NULL' detected (intended '!= NULL')."),
        (r"/=\s*nullptr", "Corrupted operator '/= nullptr' detected (intended '!= nullptr')."),
        (r"/\s*>", "Malformed operator '/>' detected (intended '->')."),
        (r"->>", "Malformed operator '->>' detected (intended '->')."),
        (r"-\s+>", "Malformed split operator '- >' detected (intended '->')."),
        (r"\.\s*>", "Malformed operator '.>' detected (intended '->' or '.')."),
        (r"\.\.\s*;", "Malformed statement ending '..;' detected."),
        (r"===\s*NULL", "Invalid operator '=== NULL' in C/C++ (strict equality does not exist in C)."),
    ]

    def analyze(self, code: str, language: str) -> Dict[str, Any]:
        """
        Runs full static analysis on code.
        Returns dictionary with:
          - is_valid (bool)
          - errors (List[str])
          - warnings (List[str])
          - metrics (Dict[str, Any])
        """
        lang = (language or "").lower()
        if not code or not code.strip():
            return {
                "is_valid": False,
                "errors": ["Code snippet is empty."],
                "warnings": [],
                "metrics": {"loc": 0},
            }

        loc = len([l for l in code.splitlines() if l.strip()])
        errors: List[str] = []
        warnings: List[str] = []

        # 1. Universal Corrupted Operator Scan
        for pat, desc in self.CORRUPTED_OPERATOR_PATTERNS:
            matches = list(re.finditer(pat, code))
            if matches:
                errors.append(desc)

        # 2. Language-Specific Analysis
        if lang in ("python", "py"):
            self._analyze_python(code, errors, warnings)
        elif lang in ("c", "cpp", "c++"):
            self._analyze_c_cpp(code, errors, warnings)
        elif lang in ("javascript", "js", "typescript", "ts"):
            self._analyze_javascript(code, errors, warnings)
        elif lang in ("java",):
            self._analyze_java(code, errors, warnings)

        return {
            "is_valid": len(errors) == 0,
            "errors": errors,
            "warnings": warnings,
            "metrics": {
                "loc": loc,
                "error_count": len(errors),
                "warning_count": len(warnings),
                "language": lang,
            },
        }

    def _analyze_python(self, code: str, errors: List[str], warnings: List[str]):
        """AST-based inspection for Python code."""
        try:
            tree = ast.parse(code)
            # Detect broad except: pass or bare except
            for node in ast.walk(tree):
                if isinstance(node, ast.ExceptHandler):
                    if node.type is None:
                        warnings.append(f"Line {node.lineno}: Bare 'except:' clause caught (should specify Exception type).")
                    if len(node.body) == 1 and isinstance(node.body[0], ast.Pass):
                        warnings.append(f"Line {node.lineno}: Silent exception suppression ('except ...: pass').")
        except SyntaxError as se:
            errors.append(f"Python SyntaxError at line {se.lineno}: {se.msg}")
        except Exception as exc:
            errors.append(f"Python parse error: {exc}")

    def _analyze_c_cpp(self, code: str, errors: List[str], warnings: List[str]):
        """Delimiter matching, pointer checks, and memory leak heuristics for C/C++."""
        # 1. Delimiter balance check
        bal_ok, bal_errs = self.check_delimiters(code)
        if not bal_ok:
            errors.extend(bal_errs)

        # 2. Basic structural sanity: main function or function definition
        has_func = bool(re.search(r"\b(?:int|void|char|double|float|bool|\w+\*?)\s+\w+\s*\([^)]*\)\s*\{", code))
        if not has_func and "main" not in code:
            warnings.append("Code contains no obvious top-level function or main() entrypoint.")

        # 3. Dynamic memory allocation balance
        malloc_count = len(re.findall(r"\b(?:malloc|calloc|realloc)\s*\(", code))
        free_count = len(re.findall(r"\bfree\s*\(", code))
        if malloc_count > 0 and free_count == 0:
            warnings.append(f"Detected {malloc_count} dynamic allocation(s) (malloc/calloc) without corresponding free() cleanup.")

        # 4. Assignment inside if-condition warning
        if_assign = re.findall(r"\bif\s*\(\s*\w+\s*=\s*[^=]", code)
        if if_assign:
            warnings.append("Assignment '=' inside if condition detected (did you mean '=='?).")

    def _analyze_javascript(self, code: str, errors: List[str], warnings: List[str]):
        """Basic JS delimiter and security checks."""
        bal_ok, bal_errs = self.check_delimiters(code)
        if not bal_ok:
            errors.extend(bal_errs)

        if re.search(r"\beval\s*\(", code):
            warnings.append("Use of 'eval()' is discouraged due to injection security risks.")

    def _analyze_java(self, code: str, errors: List[str], warnings: List[str]):
        """Basic Java class and delimiter check."""
        bal_ok, bal_errs = self.check_delimiters(code)
        if not bal_ok:
            errors.extend(bal_errs)

        if not re.search(r"\bclass\s+\w+", code):
            errors.append("Java source code must contain at least one class declaration.")

    @staticmethod
    def check_delimiters(code: str) -> Tuple[bool, List[str]]:
        """Validates that braces, parentheses, and brackets are properly nested and balanced."""
        errors: List[str] = []
        stack: List[Tuple[str, int]] = []
        pairs = {")": "(", "}": "{", "]": "["}

        in_str: Optional[str] = None
        in_line_comment = False
        in_block_comment = False
        escape = False

        for line_no, line in enumerate(code.splitlines(), start=1):
            in_line_comment = False
            i = 0
            while i < len(line):
                ch = line[i]

                # Comment handling
                if not in_str and not in_block_comment:
                    if ch == "/" and i + 1 < len(line) and line[i + 1] == "/":
                        break
                    if ch == "/" and i + 1 < len(line) and line[i + 1] == "*":
                        in_block_comment = True
                        i += 2
                        continue

                if in_block_comment:
                    if ch == "*" and i + 1 < len(line) and line[i + 1] == "/":
                        in_block_comment = False
                        i += 2
                        continue
                    i += 1
                    continue

                # String literal handling
                if in_str:
                    if escape:
                        escape = False
                    elif ch == "\\":
                        escape = True
                    elif ch == in_str:
                        in_str = None
                    i += 1
                    continue

                if ch in ('"', "'"):
                    in_str = ch
                    escape = False
                    i += 1
                    continue

                # Delimiter evaluation
                if ch in "({[":
                    stack.append((ch, line_no))
                elif ch in ")}]":
                    if not stack:
                        errors.append(f"Unmatched closing delimiter '{ch}' at line {line_no}")
                        break
                    top_char, top_line = stack.pop()
                    if pairs[ch] != top_char:
                        errors.append(
                            f"Mismatched closing delimiter '{ch}' at line {line_no} "
                            f"(expected closing for '{top_char}' from line {top_line})"
                        )
                        break
                i += 1

        if stack and len(errors) == 0:
            top_char, top_line = stack[-1]
            errors.append(f"Unclosed opening delimiter '{top_char}' from line {top_line}")

        return len(errors) == 0, errors


# Global singleton instance
static_analyzer = StaticAnalyzer()
