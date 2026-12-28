from __future__ import annotations

import ast
import math
import operator
from typing import Any

# Whitelisted operators for safe numerical/engineering calculations (zero eval() risk)
_BIN_OPS: dict[type[ast.AST], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
}
_UNARY_OPS: dict[type[ast.AST], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_COMPARISONS = {
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
}
_SAFE_FUNCS: dict[str, Any] = {
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "abs": abs,
    "round": round,
    "pi": math.pi,
}


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return float(node.value)
    if isinstance(node, ast.Name) and node.id in _SAFE_FUNCS:
        val = _SAFE_FUNCS[node.id]
        if isinstance(val, (int, float)):
            return float(val)
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        return float(_BIN_OPS[type(node.op)](_finite_value(node.left), _finite_value(node.right)))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return float(_UNARY_OPS[type(node.op)](_finite_value(node.operand)))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        fn = _SAFE_FUNCS.get(node.func.id)
        if callable(fn):
            args = [_finite_value(a) for a in node.args]
            if fn is round and len(args) == 2 and args[1].is_integer():
                return float(round(args[0], int(args[1])))
            return float(fn(*args))
    raise ValueError(f"Unsupported expression node: {type(node).__name__}")


def _finite_value(node: ast.AST) -> float:
    value = _eval_node(node)
    if not math.isfinite(value):
        raise ValueError("Non-finite value")
    return value


def _format_result(node: ast.AST) -> str:
    if isinstance(node, ast.Compare) and len(node.ops) == 1:
        compare = _COMPARISONS.get(type(node.ops[0]))
        if compare:
            return str(compare(_finite_value(node.left), _finite_value(node.comparators[0])))
    return f"{_finite_value(node):.12g}"


def safe_calculate(expression: str) -> str:
    """Evaluate arithmetic, a numeric comparison, or a flat tuple/list of formulas."""
    try:
        node = ast.parse(expression.strip(), mode="eval").body
        if isinstance(node, (ast.Tuple, ast.List)):
            if not node.elts:
                raise ValueError("Empty formula list")
            return "(" + ", ".join(_format_result(item) for item in node.elts) + ")"
        return _format_result(node)
    except Exception as exc:
        return f"CALC_ERROR: {exc}"


def calculate_expressions(expressions: list[str]) -> list[dict[str, str]]:
    """Evaluate independently so a failed formula cannot invalidate its siblings."""
    calculations = []
    for expression in expressions:
        if not isinstance(expression, str) or not expression.strip():
            continue
        value = safe_calculate(expression)
        key = "error" if value.startswith("CALC_ERROR:") else "result"
        calculations.append({"expression": expression, key: value})
    return calculations
