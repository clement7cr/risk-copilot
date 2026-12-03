"""A safe calculator tool.

The model must not do arithmetic in its head: every derived figure it writes (a ratio, a sum,
a difference) has to come from a tool output, and this tool is how it gets one. Expressions
are parsed with `ast` and only numbers, + - * / ** %, parentheses and a few functions are
accepted, so nothing else can be executed.
"""

from __future__ import annotations

import ast
import math
import operator

from .registry import Tool, ToolError

_BIN = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
}
_UN = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUN = {"abs": abs, "min": min, "max": max, "round": round, "sqrt": math.sqrt, "log": math.log, "exp": math.exp}


def safe_eval(expression: str) -> float:
    if len(expression) > 300:
        raise ToolError("expression too long (max 300 characters)")
    try:
        tree = ast.parse(expression.replace("_", ""), mode="eval")
    except SyntaxError as exc:
        raise ToolError(f"cannot parse expression: {exc.msg}") from None

    def ev(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int | float) and not isinstance(node.value, bool):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
            left, right = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 10:
                raise ToolError("exponent too large")
            return _BIN[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UN:
            return _UN[type(node.op)](ev(node.operand))
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in _FUN
            and not node.keywords
        ):
            return float(_FUN[node.func.id](*[ev(a) for a in node.args]))
        raise ToolError(f"unsupported element in expression: {ast.dump(node)[:60]}")

    try:
        value = ev(tree)
    except ZeroDivisionError:
        raise ToolError("division by zero") from None
    if not math.isfinite(value):
        raise ToolError("result is not finite")
    return value


def calculate(expression: str) -> dict:
    value = safe_eval(expression)
    return {"expression": expression, "result": round(value, 6)}


CALC_TOOL = Tool(
    name="calculate",
    description=(
        "Evaluate an arithmetic expression (numbers, + - * / ** %, parentheses, abs, min, max, round, sqrt, "
        "log, exp). Use it for EVERY derived number you write (sums, differences, ratios, percentages): "
        "numbers in your answer must come from tool outputs, and this tool's output counts as one."
    ),
    input_schema={
        "type": "object",
        "properties": {"expression": {"type": "string", "description": "e.g. '(-1234567 + 1201000) / -1234567 * 100'"}},
        "required": ["expression"],
        "additionalProperties": False,
    },
    fn=calculate,
)
