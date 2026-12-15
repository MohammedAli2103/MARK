"""
Mathematical and Deterministic Calculation Verification Engine for Mark.
Extracts mathematical expressions, arithmetic statements, and equations from text.
Recalculates them deterministically in a safe sandbox to prevent LLM calculation hallucinations.
"""

import ast
from dataclasses import dataclass
from decimal import Decimal, getcontext
import math
import operator
import re
from typing import Any, Dict, List, Optional, Tuple

getcontext().prec = 12

SAFE_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

SAFE_FUNCTIONS = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "pi": math.pi,
    "e": math.e,
}


@dataclass
class MathVerification:
    expression: str
    claimed_result: Optional[float]
    computed_result: Optional[float]
    is_correct: bool
    discrepancy: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "expression": self.expression,
            "claimed_result": self.claimed_result,
            "computed_result": self.computed_result,
            "is_correct": self.is_correct,
            "discrepancy": self.discrepancy,
        }


def _safe_eval_ast(node):
    """Safely evaluates an AST expression node with zero arbitrary code execution."""
    if isinstance(node, ast.Expression):
        return _safe_eval_ast(node.body)
    elif isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError(f"Unsupported constant type: {type(node.value)}")
    elif isinstance(node, ast.BinOp):
        op_type = type(node.op)
        if op_type not in SAFE_OPERATORS:
            raise ValueError(f"Unsupported binary operator: {op_type}")
        left = _safe_eval_ast(node.left)
        right = _safe_eval_ast(node.right)
        # Prevent huge exponents leading to denial of service
        if op_type is ast.Pow and (abs(right) > 100 or abs(left) > 1e10):
            raise ValueError("Exponent bounds exceeded")
        return SAFE_OPERATORS[op_type](left, right)
    elif isinstance(node, ast.UnaryOp):
        op_type = type(node.op)
        if op_type not in SAFE_OPERATORS:
            raise ValueError(f"Unsupported unary operator: {op_type}")
        operand = _safe_eval_ast(node.operand)
        return SAFE_OPERATORS[op_type](operand)
    elif isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name) and node.func.id in SAFE_FUNCTIONS:
            func = SAFE_FUNCTIONS[node.func.id]
            args = [_safe_eval_ast(a) for a in node.args]
            return func(*args)
        raise ValueError("Unsupported function call")
    elif isinstance(node, ast.Name):
        if node.id in SAFE_FUNCTIONS:
            return SAFE_FUNCTIONS[node.id]
        raise ValueError(f"Unknown variable: {node.id}")
    raise ValueError(f"Unsupported AST node: {type(node)}")


class MathVerifier:
    """Verifies arithmetic statements and equations."""

    def evaluate_expression(self, expr_str: str) -> Optional[float]:
        """Safely evaluates a string math expression like '168 * 1024 / 8'."""
        try:
            clean = expr_str.strip().replace("×", "*").replace("÷", "/")
            parsed = ast.parse(clean, mode="eval")
            res = _safe_eval_ast(parsed)
            return float(res)
        except Exception:
            return None

    def verify_arithmetic_statement(self, statement: str) -> Optional[MathVerification]:
        """
        Parses equations like '168 * 4 = 672' or '50 + 25 = 75'.
        Returns MathVerification result.
        """
        m = re.search(r"([0-9\s+\-*/().^×÷]+?)\s*=\s*([0-9.,]+)", statement)
        if not m:
            return None

        lhs = m.group(1).strip()
        rhs_str = m.group(2).replace(",", "").strip()

        try:
            claimed_val = float(rhs_str)
        except ValueError:
            return None

        computed_val = self.evaluate_expression(lhs)
        if computed_val is None:
            return None

        diff = abs(computed_val - claimed_val)
        is_match = diff < 1e-4 or (abs(claimed_val) > 0 and diff / abs(claimed_val) < 1e-3)

        return MathVerification(
            expression=f"{lhs} = {rhs_str}",
            claimed_result=claimed_val,
            computed_result=computed_val,
            is_correct=is_match,
            discrepancy=diff,
        )

    def scan_and_verify_text(self, text: str) -> List[MathVerification]:
        """Scans assistant response for mathematical equations and validates each one."""
        if not text:
            return []

        # Find equation patterns (supporting thousands-separator commas)
        eq_patterns = re.findall(r"(?:^|[^\w])([0-9]+(?:\.[0-9]+)?(?:\s*[\+\-\*\/×÷]\s*[0-9]+(?:\.[0-9]+)?)+\s*=\s*[0-9,]+(?:\.[0-9]+)?)", text)
        results = []
        for eq in eq_patterns:
            verif = self.verify_arithmetic_statement(eq)
            if verif:
                results.append(verif)

        return results


math_verifier = MathVerifier()
