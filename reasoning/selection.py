from __future__ import annotations

import ast
import math
import re
from fractions import Fraction

_MATH_SEGMENT = re.compile(r"(?<!\$)\$(?!\$)(.+?)(?<!\$)\$(?!\$)")
_SIMPLE_FRAC = re.compile(
    r"\\(?:d|t|c)?frac\{([+-]?(?:\d+(?:\.\d*)?|\.\d+))\}" r"\{([+-]?(?:\d+(?:\.\d*)?|\.\d+))\}"
)
_ALLOWED = re.compile(r"^[\d\s.,+*/^(){}-]+$")
_PLAIN_NUMERIC_SUFFIX = re.compile(r"(?P<expr>[$]?[+-]?(?:\d|\()[\d\s.,+*/^(){}$xX×÷-]*)\s*$")
_PLAIN_NUMERIC_PREFIX = re.compile(r"^\s*(?P<expr>[$]?[+-]?(?:\d|\()[\d\s.,+*/^(){}$xX×÷-]*)")


def _normalize_expression(value: str) -> str | None:
    text = value.strip()
    if re.search(r"\d\s*\\(?:d|t|c)?frac", text):
        return None
    if re.search(r"(?<!\d),(?!\d{3}(?:\D|$))|(?<=\d),(?!\d{3}(?:\D|$))", text):
        return None
    for _ in range(8):
        replaced = _SIMPLE_FRAC.sub(r"(\1/\2)", text)
        if replaced == text:
            break
        text = replaced
    text = (
        text.replace(r"\left", "")
        .replace(r"\right", "")
        .replace(r"\times", "*")
        .replace(r"\cdot", "*")
        .replace(r"\div", "/")
        .replace(r"\$", "")
        .replace("$", "")
        .replace("×", "*")
        .replace("÷", "/")
        .replace(",", "")
        .replace("{", "(")
        .replace("}", ")")
        .replace("^", "**")
        .strip()
    )
    text = re.sub(r"(?<=\d)\s+[xX]\s+(?=[$\d(])", "*", text)
    if not text or not _ALLOWED.fullmatch(text.replace("**", "^")):
        return None
    text = re.sub(r"(?<=\d)\s*(?=\()", "*", text)
    text = re.sub(r"(?<=\))\s*(?=\d|\()", "*", text)
    return text


def _evaluate_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _evaluate_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _evaluate_node(node.operand)
        return value if isinstance(node.op, ast.UAdd) else -value
    if isinstance(node, ast.BinOp) and isinstance(
        node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)
    ):
        left, right = _evaluate_node(node.left), _evaluate_node(node.right)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right
        if abs(right) > 10 or abs(left) > 1e6:
            raise ValueError("unsafe exponent")
        return left**right
    raise ValueError("unsupported arithmetic syntax")


def evaluate_numeric_expression(value: str) -> float | None:
    normalized = _normalize_expression(value)
    if normalized is None:
        return None
    try:
        result = _evaluate_node(ast.parse(normalized, mode="eval"))
    except (SyntaxError, TypeError, ValueError, ZeroDivisionError, OverflowError):
        return None
    return result if isinstance(result, (int, float)) and math.isfinite(result) else None


def _has_false_equality(text: str) -> bool:
    reasoning = str(text).rsplit("The final answer is:", 1)[0]
    for match in _MATH_SEGMENT.finditer(reasoning):
        segment = match.group(1)
        if "=" not in segment or any(mark in segment for mark in (r"\approx", r"\sim")):
            continue
        if re.search(r"=\s*$", segment):
            continue

        if re.match(r"\s*(?:with\s+)?(?:a\s+)?remainder\b", reasoning[match.end() :], re.I):
            continue
        pieces = [piece.strip() for piece in segment.split("=")]
        values = [evaluate_numeric_expression(piece) for piece in pieces]
        for left, right in zip(values, values[1:]):
            if left is None or right is None:
                continue
            tolerance = max(0.011, 0.011 * max(abs(left), abs(right)))
            if abs(left - right) > tolerance:
                return True

    for raw_line in reasoning.splitlines():
        line = raw_line.strip().rstrip(". ,;")
        if "=" not in line:
            continue

        if _MATH_SEGMENT.search(line):
            continue

        if line.count("=") > 1 and line.count("$") > 1:
            continue

        if "\\" in line:
            continue
        if re.search(r"=\s*[^=]{0,30}\bremainder\b", line, re.I):
            continue
        pieces = line.split("=")
        for left_text, right_text in zip(pieces, pieces[1:]):
            left_match = _PLAIN_NUMERIC_SUFFIX.search(left_text)
            right_match = _PLAIN_NUMERIC_PREFIX.search(right_text)
            if left_match is None or right_match is None:
                continue
            left_prefix = left_text[: left_match.start()].rstrip().lower()
            if re.search(r"(?:[+*/^xX×÷-]|\bof\s*[^A-Za-z0-9]*)\s*$", left_prefix):
                continue
            if left_prefix and not re.search(r"(?:\bis|[:;,])\s*$", left_prefix):
                continue

            right_expr_raw = right_match.group("expr")
            right_numeric_end = right_match.start("expr") + len(right_expr_raw.rstrip())
            if re.match(r"[A-Za-z]", right_text[right_numeric_end:]):
                continue
            right_suffix = right_text[right_numeric_end:]
            if right_suffix.lstrip().startswith("%"):
                continue
            left_expression = left_match.group("expr").strip()
            right_expression = right_match.group("expr").strip()
            left = evaluate_numeric_expression(left_expression)
            right = evaluate_numeric_expression(right_expression)
            if left is None or right is None:
                continue
            if "$" in left_expression and re.match(r"\s*cents?\b", right_suffix, re.IGNORECASE):
                continue
            tolerance = max(0.011, 0.011 * max(abs(left), abs(right)))
            if abs(left - right) > tolerance:
                return True
    return False


_MATH_REFORMULATION_OBJECT = (
    r"\s+(?:(?:the|this|that|our|an?)\s+)?"
    r"(?:(?:given|original|resulting|following)\s+)?"
    r"(?:equations?|expressions?|inequalit(?:y|ies)|fractions?|"
    r"denominators?|numerators?|polynomials?|identit(?:y|ies)|"
    r"triangle\s+inequality|system\s+of\s+equations)\b"
)
_RESPONSE_REFORMULATION = r"(?:rewrite|rephrase)(?!" + _MATH_REFORMULATION_OBJECT + r")\b"
_RESPONSE_CORRECTION = (
    r"(?:to\s+correct(?!\s+for\s+(?:the\s+)?"
    r"(?:double|over|under)[- ]?counting\b)|corrected\s+answer|correction:)"
)


_GENERATION_METADATA_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\btarget\s+ratio\b",
        r"\btarget\s+reasoning[- ]tokens?\b",
        r"\b(?:reasoning[- ]token|token)\s+budget\b",
        r"\b(?:this|given|requested|specified)\s+"
        r"(?:token|reasoning[- ]token|output[- ]token)\s+budget\b",
        r"\bcompression\s+(?:target|instruction|budget)\b",
        r"\baccording\s+to\s+(?:the\s+)?(?:prompt|instructions?)\b",
        r"\b(?:the\s+)?prompt\s+(?:asks?|requested|requires?|says?)\b",
        r"\bsampling\s+(?:process|strategy|parameters?)\b",
        r"\b(?:requested|specified|target|desired)\s+"
        r"(?:token|output|reasoning|response)\s+length\b",
        r"\b(?:token|output|reasoning|response)\s+" r"(?:limit|budget|usage|requirement|constraint)\b",
        r"\b(?:requested|specified|target)\s+"
        r"(?:response|reasoning|solution|answer)?\s*"
        r"(?:length|tokens?|token\s+count|limit)\b",
        r"\b(?:the\s+)?(?:requested|specified)\s+" r"(?:request|instructions?|length|tokens?|limit)\b",
        r"\b(?:the\s+)?original\s+" r"(?:request|instructions?|tokens?|limit)\b",
        r"\boriginal\s+length\s+(?:of\s+(?:the\s+)?"
        r"(?:response|reasoning|solution|answer)|(?:requirement|constraint|limit))\b",
        r"\b(?:approximately|about|around|exactly|under|within|"
        r"exceeds?|short|longer|below|above)\s+(?:the\s+)?"
        r"(?:requested\s+)?\d+\s*(?:tokens?|words?)\b",
        r"\b(?:to|in\s+order\s+to|however,?\s+to|since)\s+"
        r"(?:meet|fit|match|maintain|satisfy)\s+(?:the\s+)?"
        r"(?:requested|original|specified|target|desired)?\s*"
        r"(?:token|length|response|format|request)\b",
        r"\b(?:let\s+me|we\s+can|i\s+will)\s+"
        r"(?:try\s+again|recalculate|redo|start\s+over|revise|"
        + _RESPONSE_REFORMULATION
        + r"|adjust)\b",
        r"\busing\s+\d+\s+(?:reasoning\s+)?tokens?\b",
        r"\b(?:requested|specified|target)\s+(?:solution|answer|response)\s+"
        r"(?:uses?|needs?|requires?)\s+\d+\s+tokens?\b",
        r"\b(?:problem|question|user)\s+request(?:ed|s)\s+" r"(?:more|fewer|less|\d+)\s+tokens?\b",
        r"\b(?:we|i|the\s+solution)\s+(?:still\s+)?need\s+"
        r"(?:more|fewer|less|additional)\s+(?:reasoning\s+)?tokens?\b",
        r"\b(?:you|we|i)\s+(?:requested|used|have)\s+\d+\s+tokens?\b",
        r"\b(?:number\s+of\s+)?tokens?\s+used\s+"
        r"(?:was|were|is|are)\s+(?:not\s+)?(?:near|close\s+to|about|"
        r"approximately)?\s*\d+\b",
        r"\b(?:let['’]s|let\s+us)\s+(?:try|rework|redo|rewrite)\s+"
        r"(?:this\s+one\s+)?(?:with|using|for)\s+"
        r"(?:more|fewer|less|\d+)\s+tokens?\b",
        r"\b(?:attempt|try)\s+to\s+(?:reduce|increase|match)\s+" r"(?:the\s+)?token\s+count\b",
        r"\b(?:solution|response|answer|reasoning|derivation)\b"
        r"[^.!?\n]{0,80}\b(?:one\s+)?(?:more|less|fewer)\s+tokens?\b",
        r"\b(?:closer\s+to|near|about)\s+\d+\s+tokens?\b",
        r"\b(?:solution|answer|response)\s+uses?\s+\d+\s+tokens?\b",
        r"\b\d+\s+tokens?\s+remaining\b",
        r"\b(?:let['’]s|let\s+us)\s+(?:do\s+it|try|work\s+it|start)\s+" r"(?:again|over)\b",
        r"\b(?:let['’]s|let\s+us)\s+(?:redo|recalculate|revise|" + _RESPONSE_REFORMULATION + r")\b",
        r"\b(?:let['’]s|let\s+us)\s+rework\s+this\s+one\b",
        r"\b(?:this\s+)?problem\s+was\s+not\s+requested\b",
        r"\b(?:note|however|therefore),?\s+"
        r"(?:this\s+)?(?:solution|answer|response)\s+"
        r"(?:is\s+)?(?:too\s+long|too\s+short|does\s+not\s+fit)\b",
        r"\b(?:solution|answer|response|derivation)\s+(?:does\s+not\s+meet|"
        r"meets?|fits?|is\s+(?:already\s+)?within)\s+(?:the\s+)?"
        r"(?:requested\s+|specified\s+|target\s+)?(?:length|token)\s+"
        r"(?:requirement|constraint|limit)\b",
        r"\b(?:no\s+solution\s+provided|no\s+further\s+adjustments?)\b",
        r"\b(?:revised|rephrased|corrected|adjusted)\s+" r"(?:solution|answer|response)\b",
        r"\b(?:rephrase|revise|rewrite|adjust|condense|shorten|expand)\s+"
        r"(?:the\s+)?(?:solution|answer|response|reasoning|math)\b",
        r"\b(?:i\s+)?made\s+a\s+mistake\b",
        r"\bon\s+second\s+thought\b",
        r"\b" + _RESPONSE_CORRECTION + r"\b",
        r"\b(?:i(?:'ve|\s+have)?|we(?:'ve|\s+have)?)\s+"
        r"(?:corrected|revised|rewritten|rephrased|adjusted)\s+"
        r"(?:the\s+)?(?:solution|answer|response|reasoning|format)\b",
        r"\b(?:solution|answer|response|reasoning|format)\s+"
        r"(?:was|has\s+been|is)\s+"
        r"(?:corrected|revised|rewritten|rephrased|adjusted)\b",
        r"\bnote\s*:\s*[^\n]{0,120}\b(?:corrected|revised|rewritten|" r"rephrased|adjusted)\b",
        r"\b(?:corrected|revised|rewritten|rephrased|adjusted)\s*:" r"(?=\s|$)",
        r"\blet\s+me\s+know\s+if\s+you\s+(?:need|want|would\s+like)\b",
        r"\b(?:the\s+)?format\s+(?:asks?|requested|requires?)\b",
        r"\b(?:i(?:'ve|\s+have)?|we(?:'ve|\s+have)?)\s+"
        r"(?:added|included)\s+(?:an?\s+)?(?:extra|additional)\s+"
        r"(?:sentence|detail|explanation|context)\b",
        r"\b(?:this|the)\s+(?:solution|answer|response)\s+is\s+"
        r"(?:self[- ]contained|complete)\s+(?:as|because|since)\b",
    )
)

_MALFORMED_ANSWER_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\b(?:the\s+)?answer\s+is\s*\$\$\s*\.?",
        r"\\boxed\s*\{\s*\}",
        r"(?:=|\banswer\s+is|\bfinal\s+answer\s+is)\s*\$\s*(?:\n|$)",
        r"=\s*\$\s*(?:[.,;:]|\n|$)",
        r"=\s*\$\s+(?:[A-Za-z][A-Za-z -]{0,40})" r"(?:[.,;:]|\n|$)",
        r"\$\$\s*\$\$",
    )
)

_REVISION_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\b(?:let\s+me|we\s+can|i\s+will)\s+(?:try\s+again|"
        r"recalculate|redo|start\s+over|revise|" + _RESPONSE_REFORMULATION + r"|adjust)\b",
        r"\b(?:let['’]s|let\s+us)\s+(?:do\s+it|try|work\s+it|start)\s+" r"(?:again|over)\b",
        r"\b(?:let['’]s|let\s+us)\s+(?:redo|recalculate|revise|" + _RESPONSE_REFORMULATION + r")\b",
        r"\b(?:i\s+)?made\s+a\s+mistake\b",
        r"\bon\s+second\s+thought\b",
        r"\b" + _RESPONSE_CORRECTION + r"\b",
        r"\b(?:here\s+is\s+the\s+)?revised\s+(?:solution|answer|response)\b",
        r"\b(?:another|an?\s+alternative|alternative|alternate)\s+"
        r"(?:possible\s+)?(?:solution|answer|approach|method)s?\b",
        r"(?m)^\s*\(?alternatively\s*[, :]",
        r"(?m)^\s*or\s*$",
        r"\b(?:i(?:'ve|\s+have)?|we(?:'ve|\s+have)?)\s+"
        r"(?:corrected|revised|rewritten|rephrased|adjusted)\s+"
        r"(?:the\s+)?(?:solution|answer|response|reasoning|format)\b",
        r"\b(?:solution|answer|response|reasoning|format)\s+"
        r"(?:was|has\s+been|is)\s+"
        r"(?:corrected|revised|rewritten|rephrased|adjusted)\b",
        r"\bnote\s*:\s*[^\n]{0,120}\b(?:corrected|revised|rewritten|" r"rephrased|adjusted)\b",
        r"\b(?:corrected|revised|rewritten|rephrased|adjusted)\s*:" r"(?=\s|$)",
        r"\bthere\s+(?:was|is|has\s+been)\s+(?:an?\s+)?" r"(?:mistake|error)\b",
        r"\b(?:the\s+)?(?:step|calculation|answer|solution|result)\b"
        r"[^\n]{0,100}\b(?:was|is)\s+(?:wrong|incorrect)\b",
        r"\b(?:this|the)\s+(?:solution|answer|derivation)\s+can\s+be\s+"
        r"(?:improved|revised|rewritten|shortened|made\s+(?:shorter|"
        r"clearer|more\s+direct))\b",
        r"(?m)^\s*let(?:'|’)s\s+(?:retry|start\s+over|try\s+again)\b",
        r"(?:^|[\n.!?]\s*)however,?\s+[^\n]{0,100}\b"
        r"(?:does\s+not|doesn't|did\s+not|didn't)\s+"
        r"(?:take\s+into\s+account|account\s+for|consider)\b",
        r"(?:^|[\n.!?]\s*)however,?\s+(?:we|i)\s+"
        r"(?:also\s+)?(?:need|must|should)\s+(?:to\s+)?"
        r"(?:consider|account\s+for|include|recalculate)\b",
        r"(?:^|[\n.!?]\s*)however,?\s+(?:the|this)\s+(?:problem|question)\s+"
        r"(?:asks?|asked|seems\s+to\s+ask)\b",
        r"(?:^|[\n.!?]\s*)however,?\s+(?:we|i)\s+can\s+(?:also\s+)?"
        r"(?:calculate|solve|verify|do\s+this)\b",
        r"(?:^|[\n.!?]\s*)however,?\s+(?:using|with)\s+"
        r"(?:an?\s+|the\s+)?(?:more\s+formal|exact|different|another)\b",
        r"(?m)^\s*to\s+verify\s+(?:this|the)\s+(?:solution|answer)\b",
    )
)

_ANSWER_CUE_PATTERN = re.compile(
    r"\b(?:the\s+)?final\s+answer\s*(?:is\s*:|is|:)\s*"
    r"(?:\$\s*)?(?:\\boxed\s*\{[^{}]+\}|[-+]?\d+(?:\.\d+)?)",
    re.IGNORECASE,
)


def _reasoning_part(text: str) -> str:
    value = str(text)
    marker = "The final answer is:"

    index = value.rfind(marker)
    if index >= 0:
        return value[:index].strip()
    return value.strip()


def _has_repeated_block(text: str) -> bool:
    value = _reasoning_part(text)
    paragraphs = [
        re.sub(r"\s+", " ", part.strip().lower())
        for part in re.split(r"\n\s*\n", value)
        if len(part.strip()) >= 80
    ]
    if len(paragraphs) != len(set(paragraphs)):
        return True
    sentences = [
        re.sub(r"\s+", " ", sentence.strip().lower())
        for sentence in re.split(r"(?<=[.!?])\s+", value)
        if len(sentence.strip()) >= 100
    ]
    return len(sentences) != len(set(sentences))


def _has_incomplete_tail(text: str) -> bool:
    value = _reasoning_part(text).rstrip()
    if not value:
        return True
    if re.search(r"(?:\.\.\.|[,;:+*/=]|\\)\s*$", value):
        return True
    if re.search(
        r"\b(?:therefore|thus|hence|so|because|which\s+gives|then|and|"
        r"however|to\s+find|to\s+determine|to\s+calculate|to\s+compute|"
        r"to\s+get|in\s+order\s+to|next)\s*$",
        value,
        flags=re.IGNORECASE,
    ):
        return True
    if re.search(r"\bstep\s+\d+\s*[:.)-]?\s*$", value, flags=re.IGNORECASE):
        return True

    for opening, closing in (("(", ")"), ("[", "]"), ("{", "}")):
        if value.count(opening) > value.count(closing) + (1 if opening == "{" else 0):
            return True
    return False


def contains_generation_metadata(text: str) -> bool:
    value = str(text)
    return any(pattern.search(value) for pattern in _GENERATION_METADATA_PATTERNS)


def contains_malformed_answer_scaffold(text: str) -> bool:
    value = str(text)
    if any(pattern.search(value) for pattern in _MALFORMED_ANSWER_PATTERNS):
        return True

    return _reasoning_part(value).count("$$") % 2 == 1


def reasoning_integrity_issues(text: str) -> tuple[str, ...]:
    value = str(text)
    issues: list[str] = []

    if len(_ANSWER_CUE_PATTERN.findall(value)) > 1:
        issues.append("multiple_answer_conclusions")
    if contains_generation_metadata(value):
        issues.append("generation_metadata")
    if contains_malformed_answer_scaffold(value):
        issues.append("malformed_answer_scaffold")
    if any(pattern.search(_reasoning_part(value)) for pattern in _REVISION_PATTERNS):
        issues.append("self_revision")
    if _has_repeated_block(value):
        issues.append("repeated_reasoning_block")
    if _has_incomplete_tail(value):
        issues.append("incomplete_reasoning_tail")
    if _has_false_equality(value):
        issues.append("false_numeric_equality")
    return tuple(issues)


def target_token_budget(reference_tokens: int, ratio: float) -> int:
    if reference_tokens <= 0:
        raise ValueError("Reference token count must be positive")
    if not 0.0 < ratio <= 1.0:
        raise ValueError("Ratio must lie in (0, 1]")
    scaled = reference_tokens * Fraction(str(ratio)) + Fraction(1, 2)
    return max(1, scaled.numerator // scaled.denominator)


def in_target_bucket(
    actual_ratio: float,
    target_ratio: float,
    *,
    output_tokens: int | None = None,
    reference_tokens: int | None = None,
) -> bool:
    if output_tokens is None and reference_tokens is None:
        actual = Fraction(str(actual_ratio))
    else:
        if (
            not isinstance(output_tokens, int)
            or isinstance(output_tokens, bool)
            or output_tokens < 0
            or not isinstance(reference_tokens, int)
            or isinstance(reference_tokens, bool)
            or reference_tokens <= 0
        ):
            raise ValueError(
                "Length comparison requires a nonnegative token count and a positive reference count"
            )
        actual = Fraction(output_tokens, reference_tokens)
    target = Fraction(str(target_ratio))
    return target - Fraction(1, 20) <= actual < target + Fraction(1, 20)
