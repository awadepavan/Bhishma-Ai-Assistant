"""Exact arithmetic without `eval`.

The expression comes from the model, which means it is untrusted input. It is
parsed with `ast` and only numbers, arithmetic operators and a short list of
named functions are accepted — no names, attributes, subscripts or calls to
anything else can ever run. Arithmetic is done in `Decimal`, so `0.1 + 0.2` is
`0.3` and a GST figure has no binary-float rounding noise.
"""

from __future__ import annotations

import ast
import re
from decimal import (
    ROUND_CEILING,
    ROUND_FLOOR,
    ROUND_HALF_UP,
    Decimal,
    InvalidOperation,
    localcontext,
)

from pydantic import BaseModel

from app.tools.base import ToolError

MAX_EXPRESSION_CHARS = 200
MAX_EXPONENT = 100
# Past this magnitude the result is not something a person asked to see, and
# refusing it stops an exponent chain from eating CPU.
MAX_MAGNITUDE = Decimal("1e60")
DISPLAY_PLACES = Decimal("1e-10")

# A percent sign is a percentage only when no operand follows it: "18%" and
# "18% * 12000" are percentages, "7 % 3" is modulo.
_PERCENT = re.compile(r"(\d+(?:\.\d+)?)\s*%(?!\s*[\d(.])")
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?:\D|$))")

_CONSTANTS = {
    "pi": Decimal("3.141592653589793238462643383279502884"),
    "e": Decimal("2.718281828459045235360287471352662498"),
}


class CalculationResult(BaseModel):
    expression: str
    result: str
    # True when the exact value had more decimal places than are shown.
    rounded: bool = False


def _floor(value: Decimal) -> Decimal:
    return value.to_integral_value(rounding=ROUND_FLOOR)


def _check(value: Decimal) -> Decimal:
    if not value.is_finite() or abs(value) > MAX_MAGNITUDE:
        raise ToolError("The result is too large to calculate.")
    return value


def _round(value: Decimal, places: Decimal | None = None) -> Decimal:
    digits = 0 if places is None else int(places)
    if places is not None and (places != _floor(places) or not 0 <= digits <= 10):
        raise ToolError("round() takes a whole number of places from 0 to 10.")
    return value.quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP)


_FUNCTIONS = {
    "sqrt": (1, 1, lambda args: args[0].sqrt()),
    "abs": (1, 1, lambda args: abs(args[0])),
    "round": (1, 2, lambda args: _round(*args)),
    "floor": (1, 1, lambda args: _floor(args[0])),
    "ceil": (1, 1, lambda args: args[0].to_integral_value(rounding=ROUND_CEILING)),
    "min": (1, 10, lambda args: min(args)),
    "max": (1, 10, lambda args: max(args)),
}


def _prepare(expression: str) -> str:
    text = (expression or "").strip()
    if not text:
        raise ToolError("The expression is empty.")
    if len(text) > MAX_EXPRESSION_CHARS:
        raise ToolError(f"The expression is longer than {MAX_EXPRESSION_CHARS} characters.")
    text = text.replace("×", "*").replace("÷", "/").replace("^", "**")
    text = _THOUSANDS.sub("", text)
    return _PERCENT.sub(r"(\1/100)", text)


def _evaluate(node: ast.AST) -> Decimal:
    if isinstance(node, ast.Expression):
        return _evaluate(node.body)

    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return Decimal(str(node.value))

    if isinstance(node, ast.Name) and node.id in _CONSTANTS:
        return _CONSTANTS[node.id]

    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _evaluate(node.operand)
        return value if isinstance(node.op, ast.UAdd) else -value

    if isinstance(node, ast.BinOp):
        left = _evaluate(node.left)
        right = _evaluate(node.right)
        op = node.op
        if isinstance(op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
            raise ToolError("Division by zero is undefined.")
        if isinstance(op, ast.Add):
            return _check(left + right)
        if isinstance(op, ast.Sub):
            return _check(left - right)
        if isinstance(op, ast.Mult):
            return _check(left * right)
        if isinstance(op, ast.Div):
            return _check(left / right)
        if isinstance(op, ast.FloorDiv):
            return _check(_floor(left / right))
        if isinstance(op, ast.Mod):
            # Python's sign convention, not Decimal's.
            return _check(left - right * _floor(left / right))
        if isinstance(op, ast.Pow):
            if right != _floor(right) or abs(right) > MAX_EXPONENT:
                raise ToolError(
                    f"Exponents must be whole numbers no larger than {MAX_EXPONENT}; "
                    "use sqrt() for roots."
                )
            if left == 0 and right < 0:
                raise ToolError("Zero cannot be raised to a negative power.")
            if abs(left) > 1 and abs(right) * left.copy_abs().adjusted() > 60:
                raise ToolError("The result is too large to calculate.")
            return _check(left ** int(right))

    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        spec = _FUNCTIONS.get(node.func.id)
        if spec is not None and not node.keywords:
            low, high, function = spec
            if not low <= len(node.args) <= high:
                raise ToolError(f"{node.func.id}() takes {low} to {high} arguments.")
            arguments = [_evaluate(argument) for argument in node.args]
            if node.func.id == "sqrt" and arguments[0] < 0:
                raise ToolError("The square root of a negative number is not a real number.")
            return _check(function(arguments))

    raise ToolError(
        "Only numbers, + - * / // % **, parentheses, percentages and "
        "sqrt, abs, round, floor, ceil, min, max, pi and e are supported."
    )


def calculate(expression: str) -> CalculationResult:
    prepared = _prepare(expression)
    try:
        tree = ast.parse(prepared, mode="eval")
    except SyntaxError as exc:
        raise ToolError("That is not a valid arithmetic expression.") from exc

    with localcontext() as context:
        context.prec = 50
        try:
            value = _evaluate(tree)
        except (InvalidOperation, OverflowError, ValueError) as exc:
            raise ToolError("That calculation could not be completed.") from exc
        shown = value.quantize(DISPLAY_PLACES, rounding=ROUND_HALF_UP)

    rounded = shown != value
    text = format(shown.normalize(), "f")
    if text in {"-0", ""}:
        text = "0"
    return CalculationResult(expression=expression.strip(), result=text, rounded=rounded)
