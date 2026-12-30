"""EvoCoT: construct aligned Original, Medium and High reasoning targets."""

import argparse
import json
import random
from fractions import Fraction
from pathlib import Path

from reasoning.formatting import standardize_output
from reasoning.answers import candidate_is_correct
from reasoning import ROOT, question_rows, recipe
from reasoning.generation import Generator, load_model, tokens
from reasoning.prompts import (
    INSTRUCTION,
    MODEL_REVISIONS,
    MODES,
    construction_messages,
    inference_messages,
)
from reasoning.selection import (
    contains_generation_metadata,
    in_target_bucket,
    reasoning_integrity_issues,
    target_token_budget,
)


def inspect_candidate(tokenizer, source, text, finish, original=None, ratio=None, benchmark="gsm8k"):
    prediction, correct = candidate_is_correct(source["question"], source["answer"], text, benchmark)
    normalized = ""
    if correct:
        try:
            answer = source["answer"]
            answer = ", ".join(answer) if isinstance(answer, list) else answer
            normalized = standardize_output(text, answer)
        except ValueError:
            pass
    row = {
        "prediction": prediction,
        "correct": correct,
        "finish_reason": finish,
        "output": text,
        "sft_output": normalized,
        "output_tokens": tokens(tokenizer, text),
        "sft_output_tokens": tokens(tokenizer, normalized),
    }
    usable = (
        correct
        and finish == "stop"
        and bool(normalized)
        and not contains_generation_metadata(text)
        and not reasoning_integrity_issues(normalized)
    )
    if original is not None:
        row["actual_ratio"] = row["output_tokens"] / original["output_tokens"]
        row["sft_actual_ratio"] = row["sft_output_tokens"] / original["sft_output_tokens"]
        row["in_target_bucket"] = in_target_bucket(
            row["actual_ratio"],
            ratio,
            output_tokens=row["output_tokens"],
            reference_tokens=original["output_tokens"],
        )
        row["sft_in_target_bucket"] = in_target_bucket(
            row["sft_actual_ratio"],
            ratio,
            output_tokens=row["sft_output_tokens"],
            reference_tokens=original["sft_output_tokens"],
        )
        usable = usable and row["in_target_bucket"] and row["sft_in_target_bucket"]
    row["accepted"] = bool(usable)
    return row


def construct(sources, tokenizer, generate, seed=42, validation_fraction=0.1, benchmark="gsm8k"):
    if not sources:
        raise ValueError("Construction input is empty")
    originals, accepted = {}, {"Medium": {}, "High": {}}
    for source in sources:
        for count, sample in ((1, False), (4, True), (8, True)):
            for text, finish in generate(
                inference_messages(source["question"], "Original"), count, sample
            ):
                row = inspect_candidate(tokenizer, source, text, finish, benchmark=benchmark)
                if row["accepted"] and source["id"] not in originals:
                    originals[source["id"]] = row
            if source["id"] in originals:
                break
    by_id = {s["id"]: s for s in sources}
    for mode, ratios in (("High", (0.4, 0.5, 0.6)), ("Medium", (0.7, 0.8, 0.9))):
        unresolved = set(originals)
        for ratio in ratios:
            initial_pool, first_yield = sorted(unresolved), None
            for batch in range(6):
                if not unresolved and batch >= 2:
                    break

                pool = sorted(unresolved) if unresolved else initial_pool
                new, candidate_count = 0, 0
                for source_id in pool:
                    original, source = originals[source_id], by_id[source_id]
                    budget = target_token_budget(original["output_tokens"], ratio)
                    candidates = []
                    for index, (text, finish) in enumerate(
                        generate(construction_messages(source["question"], budget, benchmark), 4, True)
                    ):
                        row = inspect_candidate(
                            tokenizer, source, text, finish, original, ratio, benchmark
                        )
                        row["candidate_index"] = index
                        candidate_count += 1
                        if row["accepted"]:
                            candidates.append(row)
                    if candidates and source_id in unresolved:
                        accepted[mode][source_id] = min(
                            candidates,
                            key=lambda r: (
                                abs(
                                    Fraction(r["sft_output_tokens"], original["sft_output_tokens"])
                                    - Fraction(str(ratio))
                                ),
                                abs(
                                    Fraction(r["output_tokens"], original["output_tokens"])
                                    - Fraction(str(ratio))
                                ),
                                -r["sft_output_tokens"],
                                r["candidate_index"],
                            ),
                        )
                        unresolved.remove(source_id)
                        new += 1
                source_yield = new / max(1, candidate_count)
                if first_yield is None:
                    first_yield = source_yield
                if batch >= 1 and source_yield < max(0.01, 0.25 * first_yield):
                    break
            if not unresolved:
                break
    ids = sorted(set(originals) & set(accepted["Medium"]) & set(accepted["High"]))
    if not ids:
        raise ValueError("No question has accepted targets in all three modes")
    if len(ids) < 2:
        raise ValueError(
            "At least two aligned questions are needed for disjoint training and validation sets"
        )
    random.Random(seed).shuffle(ids)
    validation_count = min(len(ids) - 1, max(1, int(len(ids) * validation_fraction)))
    validation_ids = set(ids[:validation_count])
    rows = []
    for source_id in ids:
        for mode in MODES:
            row = originals[source_id] if mode == "Original" else accepted[mode][source_id]
            rows.append(
                {
                    "id": source_id,
                    "question": by_id[source_id]["question"],
                    "mode": mode,
                    "output": row["sft_output"],
                    "split": "validation" if source_id in validation_ids else "train",
                }
            )
    return rows


def export(rows, output_dir, dataset_name):
    output_dir.mkdir(parents=True, exist_ok=True)
    partitions = {"train": [], "validation": []}
    for row in rows:
        question = row["question"]
        label = MODES[row["mode"]]
        input_text = question if label is None else question + "<|eot_id|>" + label + "<|eot_id|>"
        partitions[row["split"]].append(
            {"instruction": INSTRUCTION, "input": input_text, "output": row["output"]}
        )
    registry_path = output_dir / "dataset_info.json"
    registry = json.loads(registry_path.read_text(encoding="utf-8")) if registry_path.exists() else {}
    for split, records in partitions.items():
        name = f"{dataset_name}_{split}"
        filename = name + ".json"
        (output_dir / filename).write_text(
            json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        registry[name] = {
            "file_name": filename,
            "formatting": "alpaca",
            "columns": {"prompt": "instruction", "query": "input", "response": "output"},
        }
    registry_path.write_text(json.dumps(registry, indent=2) + "\n", encoding="utf-8")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Construct EvoCoT Original, Medium, and High supervision."
    )
    parser.add_argument("--size", type=str.upper, choices=["3B", "7B"], default="3B")
    parser.add_argument("--task", type=str.lower, choices=["gsm8k", "math"], default="gsm8k")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output-dir", dest="output", type=Path)
    parser.add_argument("--model-path", dest="base")
    parser.add_argument("--revision")
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        help="New tokens per construction attempt. Defaults to 512 for GSM8K or 1024 for MATH.",
    )
    parser.add_argument("--context-limit", type=int, default=4096)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument(
        "--seed", type=int, default=42, help="Sampling and split seed (default: %(default)s)."
    )
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args(argv)
    if not 0 < args.validation_fraction < 1:
        parser.error("validation-fraction must lie in (0, 1) for training and validation export")
    if (args.max_new_tokens is not None and args.max_new_tokens <= 0) or args.context_limit <= 0:
        parser.error("max-new-tokens and context-limit must be positive")
    setting = recipe(args.size, args.task)
    args.base = args.base or setting["base"]
    args.revision = args.revision or MODEL_REVISIONS.get(args.base)
    args.input = args.input or ROOT / "data" / args.task / "train.jsonl"
    args.output = (
        args.output
        or ROOT / "outputs" / f"EvoCoT-Qwen2.5-{args.size}-Instruct-{args.task.upper()}" / "sft"
    )
    args.max_new_tokens = args.max_new_tokens or setting["construction"]["sampling"]["max_new_tokens"]
    return args


def main():
    args = parse_args()
    sources = question_rows(args.input)
    from transformers import set_seed

    set_seed(args.seed)
    model, tokenizer = load_model(args.base, args.revision, cpu=args.cpu)
    rows = construct(
        sources,
        tokenizer,
        Generator(model, tokenizer, args.max_new_tokens, args.context_limit),
        seed=args.seed,
        validation_fraction=args.validation_fraction,
        benchmark=args.task,
    )
    export(rows, args.output, f"evocot_qwen25_{args.size.lower()}_{args.task}")
    print(
        json.dumps(
            {"questions": len(rows) // 3, "rows": len(rows), "output": str(args.output)}, indent=2
        )
    )


if __name__ == "__main__":
    main()
