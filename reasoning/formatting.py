from __future__ import annotations

import re

BOXED_START_RE = re.compile(r"\\boxed\s*\{", re.I)
FINAL_ANSWER_CUE_RE = re.compile(
    r"(?im)\b(?:thus|therefore|hence|so|putting\s+(?:the\s+)?final\s+answer|"
    r"the\s+(?:final\s+)?answer|final\s+answer)\b"
)
HASH_ANSWER_RE = re.compile(r"(?im)^\s*####\s*[^\n]*$")
EMPTY_FINAL_SCAFFOLD_RE = re.compile(
    r"(?is)\n*[^\n]*(?:final\s+(?:answer|amount)|putting)[^\n]*"
    r"\\boxed\s*\{\s*\}\s*:?[ \t]*(?:\n*\\\[\s*\\\])?\s*$"
)


EMPTY_ANSWER_SENTENCE_RE = re.compile(
    r"(?is)(?:\*\*)?\b(?:thus|therefore|hence|so)?\s*"
    r"(?:the\s+)?(?:final\s+)?answer\s+is\s*:?[ \t]*\$\$[ \t]*"
    r"(?:\.\s*)?(?:\*\*)?"
)


def _boxed_answers(text: str) -> list[tuple[int, int, str]]:
    boxes = []
    position = 0
    while match := BOXED_START_RE.search(text, position):
        depth = 1
        position = match.end()
        for index in range(match.end(), len(text)):
            if text[index] == "{":
                depth += 1
            elif text[index] == "}":
                depth -= 1
                if depth == 0:
                    boxes.append((match.start(), index + 1, text[match.end() : index]))
                    position = index + 1
                    break
    return boxes


def remove_explicit_final_answer(text: str, expected_answer: object = None) -> str:
    original = str(text or "").strip()
    if not original:
        return original
    cleaned = EMPTY_ANSWER_SENTENCE_RE.sub("", original).strip()
    cleaned = EMPTY_FINAL_SCAFFOLD_RE.sub("", cleaned).strip()
    cleaned = HASH_ANSWER_RE.sub("", cleaned).rstrip()
    boxes = _boxed_answers(cleaned)
    if boxes:
        final_box = boxes[-1]
        cues = [match for match in FINAL_ANSWER_CUE_RE.finditer(cleaned[: final_box[0]])]
        nearby = [match for match in cues if final_box[0] - match.start() <= 800]
        if nearby:
            paragraph_start = cleaned.rfind("\n\n", 0, final_box[0]) + 2
            paragraph_cues = [m for m in nearby if m.start() >= paragraph_start]
            cue = paragraph_cues[0] if paragraph_cues else nearby[-1]
            segment = cleaned[cue.start() : final_box[0]]
            if not re.search(r"(?:=|\\frac|[+*/])", segment):
                cleaned = cleaned[: cue.start()].rstrip()
            else:
                inner = final_box[2]
                cleaned = (cleaned[: final_box[0]] + inner + cleaned[final_box[1] :]).rstrip()
        else:
            prefix = cleaned[: final_box[0]]
            inner = final_box[2]
            cleaned = (
                prefix
                + (inner if re.search(r"(?:=\s*\$?\s*|\\\(\s*|\\\[\s*|\$\s*)$", prefix) else "")
                + cleaned[final_box[1] :]
            ).rstrip()

    for start, end, inner in reversed(_boxed_answers(cleaned)):
        cleaned = cleaned[:start] + inner + cleaned[end:]
    expected = str(expected_answer or "").strip()
    if expected:
        tail_start = max(0, len(cleaned) - 800)
        tail = cleaned[tail_start:]
        cues = list(FINAL_ANSWER_CUE_RE.finditer(tail))
        if cues:
            cue_start = tail_start + cues[-1].start()
            conclusion = cleaned[cue_start:]
            if expected.replace(",", "") in conclusion.replace(",", "") and not re.search(
                r"(?:=|\\frac|[+*/])", conclusion
            ):
                cleaned = cleaned[:cue_start].rstrip()
    return EMPTY_FINAL_SCAFFOLD_RE.sub("", cleaned).strip()


def standardize_output(text: str, answer: str) -> str:
    reasoning = remove_explicit_final_answer(text, answer)
    if not reasoning:
        raise ValueError("Reasoning-only normalization produced an empty output")
    return f"{reasoning}\n\nThe final answer is: $\\boxed{{{answer}}}$"
