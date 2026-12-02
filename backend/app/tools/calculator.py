"""calculator: safe arithmetic (an AST walk, never eval)."""

import ast
import math
import operator

from langchain.tools import tool

OPS = {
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
NAMES = {k: v for k, v in vars(math).items() if not k.startswith("_")}  # sqrt, log, pi, ...
MAX_EXPONENT = 1000  # stops 9**9**9 from hanging the process


def evaluate(expr: str) -> float | int:
    def ev(n: ast.AST):
        if isinstance(n, ast.Constant) and isinstance(n.value, int | float):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in OPS:
            left, right = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Pow) and abs(right) > MAX_EXPONENT:
                raise ValueError("exponent too large")
            return OPS[type(n.op)](left, right)
        if isinstance(n, ast.UnaryOp) and type(n.op) in OPS:
            return OPS[type(n.op)](ev(n.operand))
        if isinstance(n, ast.Name) and n.id in NAMES and not callable(NAMES[n.id]):
            return NAMES[n.id]
        if (
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and callable(NAMES.get(n.func.id))
            and not n.keywords
        ):
            return NAMES[n.func.id](*map(ev, n.args))
        raise ValueError(f"unsupported expression: {ast.dump(n)[:60]}")

    return ev(ast.parse(expr, mode="eval").body)


@tool
def calculator(expression: str) -> str:
    """Evaluate an arithmetic expression, e.g. "(12.5 - 3) / 4" or "sqrt(2) * log(10)".

    Supports + - * / // % **, parentheses and math-module functions/constants.
    """
    try:
        return str(evaluate(expression))
    except (ValueError, SyntaxError, ArithmeticError, TypeError) as e:
        return f"error: {e}"
