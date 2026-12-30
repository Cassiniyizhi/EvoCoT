import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = "Qwen/Qwen2.5-3B-Instruct"
REVISION = "aa8e72537993ba99e69dfaafa59ed015b17504d1"
MODEL_REVISIONS = {
    BASE: REVISION,
    "Qwen/Qwen2.5-7B-Instruct": "a09a35458c702b33eeacc393d103063234e8bc28",
}
INSTRUCTION = r"Please reason step by step, and put your final answer within \boxed{}."
MODES = {"Original": None, "Medium": "medium_compression", "High": "high_compression"}
COMPACT_SYSTEM = (
    "Solve the problem correctly and give a self-contained derivation. "
    "The requested reasoning-token budget is a soft target for the derivation before the final answer. "
    "Preserve every fact, equation, and logical dependency needed to verify the result, while removing "
    "repetition, decorative prose, and unnecessary headings. Do not skip a necessary inference merely "
    "to become shorter. Return mathematical reasoning only. Never discuss length, tokens, budgets, "
    "ratios used to control generation, compression, examples, prompts, or sampling. Do not give only "
    r"the final answer. End with the exact final answer in \boxed{} format."
)


def inference_messages(question, mode):
    label = MODES[mode]
    content = INSTRUCTION + "\n" + question
    if label:
        content += f"<|eot_id|>{label}<|eot_id|>"
    return [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": content},
    ]


def construction_messages(question, budget, benchmark="gsm8k"):
    if benchmark not in {"gsm8k", "math"}:
        raise ValueError("Unknown benchmark: " + benchmark)
    if budget <= 0:
        raise ValueError("Construction budget must be positive")
    demos = [
        demo
        for demo in json.loads((ROOT / "examples.json").read_text(encoding="utf-8"))
        if demo.get("dataset") == benchmark
    ]
    if len(demos) != 7 or any(
        not demo["question"].strip() or not demo["solution"].strip() or demo["target_tokens"] <= 0
        for demo in demos
    ):
        raise ValueError("Construction requires seven valid task-specific demonstrations")
    messages = [{"role": "system", "content": COMPACT_SYSTEM}]
    for demo in demos:
        messages += [
            {
                "role": "user",
                "content": f"Question: {demo['question']}\nUse approximately {demo['target_tokens']} tokens for the reasoning.\nSolution:",
            },
            {"role": "assistant", "content": demo["solution"]},
        ]
    messages.append(
        {
            "role": "user",
            "content": f"Question: {question}\nUse approximately {budget} tokens for the reasoning.\nReturn only the self-contained mathematical solution. Do not mention this length request or any generation instructions.\nSolution:",
        }
    )
    return messages
