import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def recipe(size, task):
    settings = json.loads((ROOT / "recipes" / "main_results.json").read_text(encoding="utf-8"))
    return settings[f"{size.lower()}_{task}"]


def read_rows(path):
    path = Path(path)
    if path.suffix == ".json":
        rows = json.loads(path.read_text(encoding="utf-8"))
    else:
        rows = [
            json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()
        ]
    if not isinstance(rows, list):
        raise ValueError("Input must be a JSON list or JSONL records")
    return rows


def write_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )


def question_rows(path):
    rows = read_rows(path)
    seen = set()
    for i, row in enumerate(rows):
        row.setdefault("id", str(i))
        row["id"] = str(row["id"])
        if row["id"] in seen or not str(row.get("question", "")).strip():
            raise ValueError("Each question needs a distinct id and nonempty question")
        seen.add(row["id"])
        if isinstance(row["answer"], list):
            row["answer"] = [str(answer).strip() for answer in row["answer"]]
        else:
            row["answer"] = str(row["answer"]).split("####")[-1].strip()
    return rows
