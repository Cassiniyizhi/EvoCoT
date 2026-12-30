from __future__ import annotations

import re
import signal
import threading
from typing import Any, Sequence

import regex
from sympy import Float, N, Rational, pi, simplify
from sympy.parsing.latex import parse_latex

MATH_GRADING_TIMEOUT_SECONDS = 5.0


class _MathGradingTimedOut(TimeoutError):
    pass


def _raise_math_grading_timeout(signum: int, frame: object) -> None:
    del signum, frame
    raise _MathGradingTimedOut


def _fix_fractions(value: str) -> str:
    pieces = value.split("\\frac")
    rebuilt = pieces[0]
    for piece in pieces[1:]:
        rebuilt += "\\frac"
        if not piece or piece[0] == "{":
            rebuilt += piece
            continue
        if len(piece) < 2:
            return value
        numerator, denominator = piece[0], piece[1]
        if denominator == "{":
            rebuilt += "{" + numerator + "}" + piece[1:]
        else:
            rebuilt += "{" + numerator + "}{" + denominator + "}" + piece[2:]
    return rebuilt


def _fix_simple_slash(value: str) -> str:
    pieces = value.split("/")
    if len(pieces) != 2:
        return value
    try:
        numerator = int(pieces[0])
        denominator = int(pieces[1])
    except ValueError:
        return value
    return f"\\frac{{{numerator}}}{{{denominator}}}"


def _fix_degree_trig(value: str) -> str:
    number = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)"
    degree = r"\^\s*(?:\{\s*\\circ\s*\}|\\circ)"
    pattern = re.compile(
        rf"\\(sin|cos|tan|cot|sec|csc)\s*(?:"
        rf"\(\s*({number})\s*{degree}\s*\)|"
        rf"\{{\s*({number})\s*{degree}\s*\}}|"
        rf"({number})\s*{degree})"
    )

    def convert(match: re.Match) -> str:
        angle = next(part for part in match.groups()[1:] if part is not None)
        return rf"\{match.group(1)}(\frac{{{angle}\pi}}{{180}})"

    return pattern.sub(convert, value)


def normalize_math_answer(value: object) -> str:
    text = str(value).strip().replace("\n", "").rstrip(".")
    text = text.replace("\\!", "")
    if text.startswith("\\text{") and text.endswith("}"):
        text = text.split("{", 1)[1][:-1]
    for command in ("tfrac", "dfrac", "cfrac"):
        text = text.replace(command, "frac")
    text = text.replace("\\left", "").replace("\\right", "")
    without_unit = re.sub(r"\\text{.*?}$", "", text).strip()
    if without_unit:
        text = without_unit
    text = _fix_degree_trig(text)
    if not re.search(r"\\(?:sin|cos|tan|cot|sec|csc)\b", text):
        text = text.replace("^{\\circ}", "").replace("^\\circ", "").strip()
    text = regex.sub(r"\{(c|m)?m\}(\^(2|3))?", "", text).strip()
    text = regex.sub(r"p\.m\.$", "", text).strip()
    text = regex.sub(r"(\d)\s*t$", r"\1", text).strip()
    text = text.replace("\\$", "").replace("$", "")
    text = text.replace("\\%", "%")
    text = text.replace(" .", " 0.").replace("{.", "{0.")
    text = text.replace("\\cdot", "*")
    text = text.replace("infinity", "\\infty")
    if "\\infty" not in text:
        text = text.replace("inf", "\\infty")
    text = text.replace("+\\inity", "\\infty")
    text = text.replace("\\mathbf", "").replace("\\mathrm", "")
    text = re.sub(r"\\mbox{.*?}", "", text)
    if "j" in text and "i" not in text:
        text = text.replace("j", "i")
    text = re.sub(r"(\d+)\.0+([^\d])", r"\1\2", text)
    text = re.sub(r"(\d+)\.0+$", r"\1", text)
    if not text:
        return text
    if text.startswith("."):
        text = "0" + text
    text = re.sub(r"\\sqrt(-?[0-9.a-zA-Z]+)", r"\\sqrt{\1}", text)
    text = re.sub(r"\\tan(-?[0-9.a-zA-Z]+)", r"\\tan{\1}", text)
    text = text.replace(" ", "").replace("x\\in", "")
    text = _fix_fractions(text)
    text = _fix_simple_slash(text)
    return regex.sub(r"(\\|,|\.)+$", "", text)


def extract_boxed_answers(text: str) -> list[str]:
    answers: list[str] = []
    for piece in text.split("boxed{")[1:]:
        depth = 0
        for index, character in enumerate(piece):
            if character == "{":
                depth += 1
            elif character == "}":
                depth -= 1
                if depth < 0:
                    answer = piece[:index]
                    if piece[index + 1 :].startswith(("%", r"\%")):
                        answer += "%"
                    answers.append(answer)
                    break
    return answers


def extract_math_answers(question: str, reasoning: str) -> list[str]:
    if "boxed" in reasoning:
        raw_answers = extract_boxed_answers(reasoning)
    elif "he answer is" in reasoning:
        raw_answers = [reasoning.split("he answer is")[-1].strip()]
    else:
        numbers = re.findall(r"-?\d*\.?\d+", reasoning.replace(",", ""))
        raw_answers = numbers[-1:] if numbers else []

    answers: list[str] = []
    for raw in raw_answers:
        answer = normalize_math_answer(raw.strip().split("\n")[0].lstrip(":").rstrip("./"))
        if "separated by commas" in question and all(ch not in answer for ch in "()[]"):
            for piece in _split_top_level(answer, ","):
                if "\\pm" in piece:
                    answers.extend((piece.replace("\\pm", "+"), piece.replace("\\pm", "-")))
                else:
                    answers.append(piece)
        elif regex.search(r"\\text\{\s*and\s*\}", answer):
            answers.extend(
                piece.strip()
                for piece in regex.sub(r"\\text\{\s*and\s*\}", "[SEP]", answer).split("[SEP]")
            )
        else:
            answers.append(answer)
    return [answer for answer in answers if answer]


def canonical_math_references(question: str, answer: object) -> list[str]:
    values = answer if isinstance(answer, (list, tuple)) else [answer]
    references = [
        reference
        for value in values
        for reference in extract_math_answers(question, f"\\boxed{{{value}}}")
    ]
    if not references:
        raise ValueError("MATH reference did not contain a valid answer")
    return list(dict.fromkeys(references))


def _parse_number(value: object) -> Rational | None:
    text = regex.sub(",", "", str(value)).strip()
    numeric_fraction = regex.fullmatch(
        r"\\(?:d|t|c)?frac\{([+-]?(?:\d+(?:\.\d*)?|\.\d+))\}" r"\{([+-]?(?:\d+(?:\.\d*)?|\.\d+))\}",
        text,
    )
    if numeric_fraction is not None:
        try:
            numerator, denominator = map(Rational, numeric_fraction.groups())
            return numerator / denominator if denominator != 0 else None
        except (TypeError, ValueError, ZeroDivisionError):
            return None
    percentage = text.endswith("%")
    numeric_text = text[:-1].rstrip("\\") if percentage else text
    if regex.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", numeric_text) is None:
        return None
    try:
        number = Rational(numeric_text)
        return number / 100 if percentage else number
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def _symbolic_equal(left: str, right: str) -> bool:
    def parse(value: str) -> Any:
        try:
            parsed = parse_latex(value)
            if "\\pi" in value:
                parsed = parsed.xreplace(
                    {symbol: pi for symbol in parsed.free_symbols if symbol.name == "pi"}
                )
            parsed = parsed.xreplace({number: Rational(str(number)) for number in parsed.atoms(Float)})
            return parsed
        except _MathGradingTimedOut:
            raise
        except ImportError as error:
            raise RuntimeError(
                "MATH LaTeX parser is unavailable; install antlr4-python3-runtime==4.11.* "
                "in the grading environment"
            ) from error
        except Exception:
            return value

    parsed_left, parsed_right = parse(left), parse(right)
    try:
        difference = simplify(parsed_left - parsed_right)
        if difference == 0:
            return True
        if not difference.free_symbols and difference.is_real and difference.is_finite:
            return bool(N(abs(difference), 50) <= Rational(1, 1000))
    except _MathGradingTimedOut:
        raise
    except Exception:
        pass
    return False


def _split_top_level(value: str, delimiter: str) -> list[str]:
    parts: list[str] = []
    start = 0
    depth = 0
    opening = {"(": ")", "[": "]", "{": "}"}
    closing = set(opening.values())
    for index, character in enumerate(value):
        if character in opening:
            depth += 1
        elif character in closing:
            depth -= 1
        elif character == delimiter and depth == 0:
            parts.append(value[start:index].strip())
            start = index + 1
    parts.append(value[start:].strip())
    return parts


def _matrix_rows(value: str) -> list[list[str]] | None:
    match = re.fullmatch(
        r"\\begin\{(pmatrix|bmatrix)\}(.*?)\\end\{(pmatrix|bmatrix)\}",
        value,
        flags=re.DOTALL,
    )
    if match is None or match.group(1) != match.group(3):
        return None
    rows = []
    for row in re.split(r"\\\\", match.group(2)):
        row = row.strip()
        if row:
            rows.append([cell.strip() for cell in row.split("&")])
    return rows


def _container_parts(value: str) -> list[str] | None:
    if len(value) < 2 or value[0] not in "([" or value[-1] not in ")]":
        return None
    if (value[0], value[-1]) not in {("(", ")"), ("[", "]")}:
        return None
    parts = _split_top_level(value[1:-1], ",")
    return parts if len(parts) > 1 else None


def math_equal(prediction: object, reference: object) -> bool:
    left = normalize_math_answer(prediction)
    right = normalize_math_answer(reference)
    if left == right:
        return True
    left_number, right_number = _parse_number(left), _parse_number(right)
    if left_number is not None and right_number is not None:
        return bool(abs(left_number - right_number) <= Rational(1, 1000))
    if not left:
        return False
    left_matrix, right_matrix = _matrix_rows(left), _matrix_rows(right)
    if left_matrix is not None or right_matrix is not None:
        if left_matrix is None or right_matrix is None or len(left_matrix) != len(right_matrix):
            return False
        return all(
            len(left_row) == len(right_row)
            and all(
                math_equal(left_cell, right_cell)
                for left_cell, right_cell in zip(left_row, right_row, strict=True)
            )
            for left_row, right_row in zip(left_matrix, right_matrix, strict=True)
        )
    left_parts, right_parts = _container_parts(left), _container_parts(right)
    if left_parts is not None or right_parts is not None:
        return (
            left_parts is not None
            and right_parts is not None
            and len(left_parts) == len(right_parts)
            and all(
                math_equal(left_item, right_item)
                for left_item, right_item in zip(left_parts, right_parts, strict=True)
            )
        )
    if "\\cup" in left and "\\cup" in right:
        return answers_equivalent(left.split("\\cup"), right.split("\\cup"))
    if left.count("=") == 1 and right.count("=") == 1:
        left_parts, right_parts = left.split("="), right.split("=")
        left_expr = f"{left_parts[0].strip()} - ({left_parts[1].strip()})"
        right_expr = f"{right_parts[0].strip()} - ({right_parts[1].strip()})"
        return _symbolic_equal(left_expr, right_expr) or _symbolic_equal(f"-({left_expr})", right_expr)
    if left.count("=") == 1 and len(left.split("=")[0].strip()) <= 2 and "=" not in right:
        return math_equal(left.split("=")[1], right)
    if right.count("=") == 1 and len(right.split("=")[0].strip()) <= 2 and "=" not in left:
        return math_equal(left, right.split("=")[1])
    return _symbolic_equal(left, right)


def answers_equivalent(predictions: Sequence[Any], references: Sequence[Any]) -> bool:
    predicted = [str(value) for value in predictions]
    expected = list(dict.fromkeys(str(value) for value in references))
    predicted = predicted[-len(expected) :] if expected else predicted
    predicted = list(dict.fromkeys(predicted))
    if len(predicted) != len(expected):
        return False
    unmatched = set(range(len(expected)))
    for prediction in predicted:
        match = next(
            (index for index in sorted(unmatched) if math_equal(prediction, expected[index])),
            None,
        )
        if match is None:
            return False
        unmatched.remove(match)
    return not unmatched


def grade_math_output_detailed(
    question: str,
    references: Sequence[Any],
    output: str,
    *,
    timeout_seconds: float = MATH_GRADING_TIMEOUT_SECONDS,
) -> tuple[list[str], bool, bool]:
    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive")
    prediction = extract_math_answers(question, output)
    references = canonical_math_references(question, references)
    if threading.current_thread() is not threading.main_thread():
        return prediction, answers_equivalent(prediction, references), False
    previous_handler = signal.getsignal(signal.SIGALRM)
    signal.signal(signal.SIGALRM, _raise_math_grading_timeout)
    previous_timer = signal.setitimer(signal.ITIMER_REAL, timeout_seconds)
    try:
        return prediction, answers_equivalent(prediction, references), False
    except _MathGradingTimedOut:
        return prediction, False, True
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)
        if previous_timer[0] > 0:
            signal.setitimer(signal.ITIMER_REAL, *previous_timer)
