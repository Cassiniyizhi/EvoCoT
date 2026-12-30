import argparse
import csv
import importlib.metadata as packages
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import venv

from reasoning import ROOT, recipe

MODES = ("Base", "Original", "Medium", "High")
SIZES = ("3B", "7B")
TASKS = ("gsm8k", "math")
FIELDS = (
    "source",
    "model",
    "task",
    "mode",
    "n",
    "correct",
    "total_tokens",
    "accuracy_pct",
    "delta_pp",
    "mean_tokens",
    "ActRatio",
)


def uses_environment(requirements):
    for line in requirements.read_text().splitlines():
        name, pin = line.strip().split("==")
        try:
            if packages.version(name).split("+", 1)[0] != pin:
                return False
        except packages.PackageNotFoundError:
            return False
    return True


def python_for(requirements):
    if uses_environment(requirements):
        return Path(sys.executable)
    version = f"{sys.version_info.major}{sys.version_info.minor}"
    dest = ROOT / ".venvs" / f"{requirements.stem}-{version}"
    python = dest / "bin" / "python"
    stamp = dest / "requirements.txt"
    pins = requirements.read_text(encoding="utf-8")
    if not python.exists() or not stamp.is_file() or stamp.read_text(encoding="utf-8") != pins:
        print(f"Setting up {requirements.name} in {dest.relative_to(ROOT)}", flush=True)
        venv.EnvBuilder(with_pip=True).create(dest)
        subprocess.run(
            [
                str(python),
                "-m",
                "pip",
                "install",
                "--disable-pip-version-check",
                "-q",
                "-r",
                str(requirements),
            ],
            check=True,
        )
        stamp.write_text(pins, encoding="utf-8")
    return python


def metric_row(kind, size, task, mode, output):
    path = output / mode
    with (path / "predictions.jsonl").open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle]
    n = len(rows)
    right = sum(r["correct"] for r in rows)
    tokens = sum(r["output_tokens"] for r in rows)
    metrics = json.loads((path / "summary.json").read_text(encoding="utf-8"))[mode]
    return [
        kind,
        size,
        "GSM8K" if task == "gsm8k" else "MATH-500",
        mode,
        n,
        right,
        tokens,
        f"{metrics['accuracy_percent']:.2f}",
        f"{metrics.get('accuracy_change_pp', 0):.2f}",
        f"{metrics['mean_output_tokens']:.2f}",
        f"{metrics.get('actual_compression_ratio', 1):.2f}",
    ]


def main():
    parser = argparse.ArgumentParser(description="Evaluate Base, Original, Medium and High.")
    parser.add_argument("--size", type=str.upper, choices=SIZES)
    parser.add_argument("--task", type=str.lower, choices=TASKS)
    parser.add_argument(
        "--trained",
        nargs="?",
        const="auto",
        choices=("auto", "fixed", "generated"),
        help="Use adapters trained with the fixed or newly generated targets.",
    )
    parser.add_argument("--model-path", type=Path, help="Local base snapshot for the selected size.")
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 12):
        parser.error("Run GPU inference with Python 3.12.")
    if args.model_path is not None:
        if not (args.size and args.model_path.is_dir()):
            parser.error("--model-path requires --size and an existing model directory.")
        args.model_path = args.model_path.resolve()
    sizes = (args.size,) if args.size else SIZES
    tasks = (args.task,) if args.task else TASKS
    adapters = {
        (size, task): ROOT / recipe(size, task)["evaluation"]["adapters"]["Original"]
        for size in sizes
        for task in tasks
    }
    if args.trained:
        folders = {"fixed": "adapter", "generated": "generated_adapter"}
        if args.trained == "auto":
            found = [
                name
                for name, folder in folders.items()
                if all(
                    (ROOT / "outputs" / p.name / folder / "adapter_model.safetensors").is_file()
                    for p in adapters.values()
                )
            ]
            if len(found) != 1:
                parser.error(
                    "Select a complete set of adapters with --trained fixed or --trained generated."
                )
            args.trained = found[0]
        adapters = {
            job: ROOT / "outputs" / path.name / folders[args.trained] for job, path in adapters.items()
        }
    for adapter in adapters.values():
        if not all(
            (adapter / file).is_file() for file in ("adapter_config.json", "adapter_model.safetensors")
        ):
            parser.error(f"Missing LoRA adapter in {adapter}")
    kind = f"trained-{args.trained}" if args.trained else "generated"
    env = dict(os.environ, PYTHONNOUSERSITE="1", PYTHONPATH="")
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    parent = ROOT / "results"
    parent.mkdir(exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix=kind + "-", dir=parent))
    table = run / "table1.csv"
    print(f"Results in {run}", flush=True)
    with table.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(FIELDS)
        for size in sizes:
            python = python_for(ROOT / recipe(size, tasks[0])["evaluation"]["requirements"])
            for task in tasks:
                output = run / f"{size.lower()}_{task}"
                for mode in MODES:
                    print(f"{size} {task} {mode}", flush=True)
                    command = [
                        str(python),
                        "-B",
                        "-m",
                        "reasoning.inference",
                        "--size",
                        size,
                        "--task",
                        task,
                        "--mode",
                        mode,
                        "--output-root",
                        str(output),
                    ]
                    if mode != "Base":
                        command += ["--adapter-path", str(adapters[size, task])]
                    if args.model_path:
                        command += ["--model-path", str(args.model_path)]
                    subprocess.run(command, cwd=ROOT, check=True, env=env)
                    line = metric_row(kind, size, task, mode, output)
                    print(
                        f"  {line[5]}/{line[4]}   accuracy {line[7]}%   mean tokens {line[9]}   ActRatio {line[10]}",
                        flush=True,
                    )
                    writer.writerow(line)
                    f.flush()
    print(f"Saved {table}", flush=True)


if __name__ == "__main__":
    main()
