from __future__ import annotations

import ast
import math
import re
from decimal import Decimal, InvalidOperation
from fractions import Fraction


NUMBER_PATTERN = r"[+-]?(?:\d[\d,]*(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
SCALAR_NUMBER_RE = re.compile(NUMBER_PATTERN)
BOXED_START_RE = re.compile(r"(?:\\)?boxed\s*\{")
ANSWER_CUE_RE = re.compile(r"(?i)(?:final\s+answer\s+is|the\s+answer\s+is|answer\s*:|####)[\s:=]*")
FRACTION_RE = re.compile(r"\\(?:d|t|c)?frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}")
ATOM_PATTERN = rf"(?:\\(?:d|t|c)?frac\s*\{{[^{{}}]+\}}\s*\{{[^{{}}]+\}}|{NUMBER_PATTERN}|\\pi)"
EXPRESSION_RE = re.compile(
    rf"{ATOM_PATTERN}(?:\s*(?:[+*/^=−-]|\\times|\\cdot|\\div)\s*{ATOM_PATTERN})*(?:\\?%)?"
)
UNIT_RE = re.compile(
    r"(?i)^(?:dollars?|cents?|pennies|euros?|pounds?|hours?|minutes?|seconds?|"
    r"days?|weeks?|months?|years?|miles?|meters?|metres?|kilometers?|kilometres?|"
    r"centimeters?|centimetres?|inches|feet|foot|yards?|ounces?|gallons?|liters?|"
    r"litres?|milliliters?|millilitres?|cups?|pages?|flowers?|books?|people|persons?|"
    r"students?|children|kids?|adults?|apples?|oranges?|tickets?|coins?|bolts?|"
    r"items?|units?|times|percent|cm|mm|km|ml|kg|g|lb|lbs)\b"
)


def extract_boxed_answers(text: str) -> list[str]:
    answers: list[str] = []
    for match in BOXED_START_RE.finditer(text):
        depth = 1
        start = match.end()
        for index in range(start, len(text)):
            character = text[index]
            if character == "{":
                depth += 1
            elif character == "}":
                depth -= 1
                if depth == 0:
                    answers.append(text[start:index])
                    break
    return answers


def normalize_scalar(value: object) -> str:
    text = str(value).strip().replace("$", "").replace(",", "")
    text = text.rstrip("./ ")
    if text.startswith("\\boxed{") and text.endswith("}"):
        text = text[7:-1]
    return re.sub(r"\s+", "", text)


def _evaluate_scalar(node: ast.AST, depth: int = 0) -> Fraction:
    if depth > 20:
        raise ValueError("Scalar expression is too deep")
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        value = Fraction(Decimal(str(node.value)))
    elif isinstance(node, ast.Name) and node.id == "pi":
        value = Fraction(Decimal(str(math.pi)))
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        operand = _evaluate_scalar(node.operand, depth + 1)
        value = -operand if isinstance(node.op, ast.USub) else operand
    elif isinstance(node, ast.BinOp):
        left = _evaluate_scalar(node.left, depth + 1)
        right = _evaluate_scalar(node.right, depth + 1)
        if isinstance(node.op, ast.Add):
            value = left + right
        elif isinstance(node.op, ast.Sub):
            value = left - right
        elif isinstance(node.op, ast.Mult):
            value = left * right
        elif isinstance(node.op, ast.Div):
            value = left / right
        elif isinstance(node.op, ast.Pow) and right.denominator == 1 and abs(right) <= 32:
            value = left ** int(right)
        else:
            raise ValueError("Unsupported scalar operator")
    elif (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "sqrt"
        and len(node.args) == 1
        and not node.keywords
    ):
        value = Fraction(Decimal(str(math.sqrt(float(_evaluate_scalar(node.args[0], depth + 1))))))
    else:
        raise ValueError("Unsupported scalar expression")
    if max(value.numerator.bit_length(), value.denominator.bit_length()) > 2048:
        raise ValueError("Scalar expression is too large")
    return value


def parse_scalar_expression(value: object, *, percent_as_points: bool = False) -> Fraction | None:
    text = str(value).strip()
    if not text or len(text) > 2048:
        return None
    unit = re.search(r"\\(?:text|mathrm)\{([A-Za-z ]+)\}\s*$", text)
    if unit:
        if not UNIT_RE.match(unit.group(1).strip()):
            return None
        text = text[: unit.start()].strip()
    for marker in ("\\left", "\\right", "\\(", "\\)", "\\[", "\\]", "\\!", "\\,", "\\;"):
        text = text.replace(marker, "")
    text = text.replace("\\$", "").replace("$", "").replace(",", "")
    text = text.rstrip(". ").replace("−", "-")
    percent = text.endswith(("%", "\\%"))
    if percent:
        text = text.removesuffix("%").removesuffix("\\").strip()
    try:
        if SCALAR_NUMBER_RE.fullmatch(text):
            numeric = Decimal(text)
            if not numeric.is_finite() or abs(numeric.adjusted()) > 500:
                return None
            result = Fraction(numeric)
            return result / 100 if percent and not percent_as_points else result
        for _ in range(20):
            text, changes = FRACTION_RE.subn(r"((\1)/(\2))", text)
            if not changes:
                break
        text = re.sub(r"\\sqrt\s*\{([^{}]+)\}", r"sqrt(\1)", text)
        text = text.replace("\\pi", "pi")
        for marker, operator in (("\\times", "*"), ("\\cdot", "*"), ("\\div", "/")):
            text = text.replace(marker, operator)
        text = text.replace("^", "**").replace("{", "(").replace("}", ")")
        parts = text.split("=")
        if len(parts) > 1 and re.fullmatch(r"\s*[A-Za-z]{1,2}\s*", parts[0]):
            parts = parts[1:]
        values = []
        for part in parts:
            tree = ast.parse(part.strip(), mode="eval")
            if sum(1 for _ in ast.walk(tree)) > 128:
                return None
            values.append(_evaluate_scalar(tree.body))
        if any(value != values[-1] for value in values):
            return None
        result = values[-1]
        return result / 100 if percent and not percent_as_points else result
    except (
        SyntaxError,
        ValueError,
        TypeError,
        ZeroDivisionError,
        OverflowError,
        InvalidOperation,
        RecursionError,
    ):
        return None


def _format_scalar(value: Fraction) -> str:
    if value.denominator == 1:
        return str(value.numerator)
    return format(Decimal(value.numerator) / Decimal(value.denominator), ".15g")


def _percent_answer_requested(question: str) -> bool:
    return bool(
        re.search(
            r"(?i)\bwhat\s+(?:percent|percentage)\b|"
            r"\bwhat\s+is\s+(?:the\s+)?percentage\b|"
            r"\bexpress[^?.!]{0,40}\bas\s+(?:a\s+)?percentage\b",
            question,
        )
    )


def extract_scalar_answer(question: str, reasoning: str) -> tuple[str, str]:
    percent_as_points = _percent_answer_requested(question)
    boxes = list(BOXED_START_RE.finditer(reasoning))
    if boxes:
        boxed = extract_boxed_answers(reasoning[boxes[-1].start() :])
        value = (
            parse_scalar_expression(boxed[-1], percent_as_points=percent_as_points) if boxed else None
        )
        return (
            (_format_scalar(value), "boxed_scalar")
            if value is not None
            else ("", "invalid_boxed_expression")
        )
    cues = list(ANSWER_CUE_RE.finditer(reasoning))
    if cues:
        answer = reasoning[cues[-1].end() :].strip().lstrip("$ ")
        value = parse_scalar_expression(answer, percent_as_points=percent_as_points)
        if value is None:
            answer = answer.replace("\\(", "").replace("\\[", "").lstrip("([ ")
            match = EXPRESSION_RE.match(answer)
            if match:
                tail = answer[match.end() :].strip()
                if (
                    not tail
                    or tail.startswith((".", "$", "\\)", "\\]", ")", "]"))
                    or UNIT_RE.match(tail)
                ):
                    value = parse_scalar_expression(match.group(0), percent_as_points=percent_as_points)
        return (
            (_format_scalar(value), "cued_scalar")
            if value is not None
            else ("", "invalid_cued_expression")
        )
    expressions = list(EXPRESSION_RE.finditer(reasoning))
    value = (
        parse_scalar_expression(expressions[-1].group(0), percent_as_points=percent_as_points)
        if expressions
        else None
    )
    return (
        (_format_scalar(value), "fallback_scalar")
        if value is not None
        else ("", "missing_scalar_answer")
    )


def scalar_equal(prediction: object, answer: object, tolerance: float = 1e-3) -> bool:
    left = parse_scalar_expression(normalize_scalar(prediction))
    right = parse_scalar_expression(normalize_scalar(answer))
    if left is None or right is None:
        return False
    return abs(left - right) <= Fraction(Decimal(str(tolerance)))


def candidate_is_correct(question: str, answer: str, output: str, benchmark="gsm8k"):
    if benchmark == "math":
        from reasoning.math_grading import grade_math_output_detailed

        references = answer if isinstance(answer, list) else [answer]
        prediction, correct, _ = grade_math_output_detailed(question, references, output)
        return prediction, correct
    if benchmark != "gsm8k":
        raise ValueError("Unknown benchmark: " + benchmark)
    prediction, _ = extract_scalar_answer(question, output)
    return prediction, scalar_equal(prediction, answer)
