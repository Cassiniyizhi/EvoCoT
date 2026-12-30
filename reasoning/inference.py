import argparse
import json
from pathlib import Path

from reasoning import ROOT, question_rows, read_rows, recipe, write_rows
from reasoning.answers import candidate_is_correct
from reasoning.generation import Generator, tokens
from reasoning.prompts import MODES, inference_messages


def evaluate(
    sources,
    tokenizer,
    model,
    adapter,
    max_new_tokens,
    output,
    reference=None,
    modes=None,
    benchmark="gsm8k",
    context_limit=None,
    *,
    decode_batch=None,
):
    if not sources:
        raise ValueError("Evaluation input is empty")
    references = None
    if reference is not None:
        rows = read_rows(reference)
        references = {str(row["id"]): row for row in rows}
        if len(references) != len(rows) or any(row["mode"] != "Base" for row in rows):
            raise ValueError("Reference must contain one Base prediction per question")
        if set(references) != {str(row["id"]) for row in sources}:
            raise ValueError("Reference and evaluation must use the same question IDs")
        if sum(row["output_tokens"] for row in references.values()) <= 0:
            raise ValueError("Reference output length must be positive")
    if decode_batch is None:
        generate = Generator(model, tokenizer, max_new_tokens, context_limit, trim_output=False)
    predictions, summary = [], {}
    selected = modes or list(MODES)
    if not adapter:
        selected = ["Original"]
    for mode in selected:
        mode_name = mode if adapter else "Base"
        measurements = []
        prompts = [inference_messages(source["question"], mode) for source in sources]
        if decode_batch is None:
            outputs = (generate(prompt, 1, False)[0] for prompt in prompts)
        else:
            outputs = decode_batch(prompts)
        for source, (text, finish) in zip(sources, outputs, strict=True):
            prediction, correct = candidate_is_correct(
                source["question"], source["answer"], text, benchmark
            )
            row = {
                "id": str(source["id"]),
                "mode": mode_name,
                "output": text,
                "prediction": prediction,
                "correct": correct,
                "finish_reason": finish,
                "output_tokens": tokens(tokenizer, text),
            }
            predictions.append(row)
            measurements.append(row)
        accuracy = 100 * sum(row["correct"] for row in measurements) / len(measurements)
        metrics = {
            "questions": len(measurements),
            "accuracy_percent": accuracy,
            "mean_output_tokens": sum(row["output_tokens"] for row in measurements) / len(measurements),
        }
        if references is not None:
            metrics["actual_compression_ratio"] = sum(
                row["output_tokens"] for row in measurements
            ) / sum(row["output_tokens"] for row in references.values())
            metrics["accuracy_change_pp"] = accuracy - (
                100 * sum(row["correct"] for row in references.values()) / len(references)
            )
            metrics["reference"] = "Base"
        summary[mode_name] = metrics
    output = Path(output)
    write_rows(output / "predictions.jsonl", predictions)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def vllm_decode(engine, tokenizer, sampling, lora_request, prompts):
    requests = []
    for messages in prompts:
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        ids = tokenizer.encode(text, add_special_tokens=False)
        requests.append({"prompt_token_ids": ids})
    kwargs = {} if lora_request is None else {"lora_request": lora_request}
    replies = engine.generate(requests, sampling, **kwargs)
    replies = sorted(replies, key=lambda r: int(r.request_id))
    results = []
    for request, reply in zip(requests, replies, strict=True):
        if list(reply.prompt_token_ids) != request["prompt_token_ids"]:
            raise ValueError("Decoded prompt IDs differ from the requested chat template")
        (result,) = reply.outputs
        if result.finish_reason not in ("stop", "length"):
            raise ValueError(f"Unexpected finish reason {result.finish_reason}")
        results.append((result.text.strip(), result.finish_reason))
    return results


def load_7b(base, revision, tokenizer, adapter, limit):
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    engine = LLM(
        model=base,
        tokenizer=base,
        revision=revision,
        tokenizer_revision=revision,
        dtype="bfloat16",
        tensor_parallel_size=1,
        enable_lora=adapter is not None,
        enable_prefix_caching=True,
        seed=42,
        max_model_len=8192,
        gpu_memory_utilization=0.85,
    )
    sampling = SamplingParams(
        n=1, temperature=0.0, top_p=1.0, top_k=-1, repetition_penalty=1.0, max_tokens=limit, seed=42
    )
    lora = None if adapter is None else LoRARequest("evocot", 1, str(adapter.resolve()))

    def decode_batch(prompts):
        return vllm_decode(engine, tokenizer, sampling, lora, prompts)

    return decode_batch


def load_3b(base, revision, adapter):
    import torch
    from transformers import AutoModelForCausalLM, set_seed

    set_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    model = AutoModelForCausalLM.from_pretrained(
        base,
        revision=revision,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    if adapter is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter, device_map="auto").merge_and_unload()
    return model.eval()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", required=True, choices=["3B", "7B"])
    parser.add_argument("--task", required=True, choices=["gsm8k", "math"])
    parser.add_argument("--mode", required=True, choices=["Base", *MODES])
    parser.add_argument("--model-path")
    parser.add_argument("--adapter-path", type=Path)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    settings = recipe(args.size, args.task)
    config = settings["evaluation"]
    sources = question_rows(ROOT / config["questions"])
    base = args.model_path or settings["base"]
    revision = None if args.model_path else settings["revision"]
    output = args.output_root / args.mode
    adapter = reference = None
    if args.mode != "Base":
        adapter = args.adapter_path or ROOT / config["adapters"][args.mode]
        reference = args.output_root / "Base" / "predictions.jsonl"
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(base, revision=revision)
    cap = config["max_new_tokens"]
    model = decoder = None
    if args.size == "7B":
        decoder = load_7b(base, revision, tokenizer, adapter, cap)
    else:
        model = load_3b(base, revision, adapter)
    evaluate(
        sources,
        tokenizer,
        model,
        adapter,
        cap,
        output,
        reference=reference,
        modes=[args.mode],
        benchmark=args.task,
        decode_batch=decoder,
    )


if __name__ == "__main__":
    main()
