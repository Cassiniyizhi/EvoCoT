# EvoCoT

**Bootstrapping Chain-of-Thought Evolution from Self-Generated Reasoning**

EvoCoT trains a single LoRA adapter to generate full solutions (**Original**) or shorter solutions with **Medium** or **High** compression.

Improved using Qwen.

![EvoCoT method](figures/evocot.png)

## Quick start

Use Linux, Python 3.12 with `venv` and NVIDIA GPUs with BF16 support.

Place `EvoCoT-artifacts.zip` in the repository root to evaluate the paper's adapters. [evaluate.py](evaluate.py) installs the dependencies automatically.

```bash
unzip -nq EvoCoT-artifacts.zip 'adapters/*'
python3.12 evaluate.py --size 3B --task gsm8k
```

- `--size` selects Qwen2.5-Instruct `3B` or `7B`.
- `--task` selects `gsm8k` (GSM8K) or `math` (MATH-500).

Run `python3.12 evaluate.py` to evaluate all four settings. Results are saved to `results/*/table1.csv`.

## Training

Use Python 3.10 and CUDA 12.4. The [training recipes](recipes) set `seed=42` and `data_seed=42`.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

### Train on the released data

Use the [GSM8K](data/gsm8k/sft) or [MATH](data/math/sft) splits from the paper.

```bash
bash train.sh 3B gsm8k
```

### Generate new data and train

To build a new dataset, run [evocot.py](evocot.py) before training.

```bash
python evocot.py --size 3B --task gsm8k --seed 42
bash train.sh 3B gsm8k --generated
```

### Evaluate your adapter

Run `deactivate` to leave the training environment, then choose the command for your training data.

| Training data | Command |
| --- | --- |
| Released | `python3.12 evaluate.py --trained fixed --size 3B --task gsm8k` |
| Newly generated | `python3.12 evaluate.py --trained generated --size 3B --task gsm8k` |

[Data splits](data/split_ids.csv) · [Experiment settings](recipes/main_results.json)

## Acknowledgments

Fine-tuning uses [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory). Inference uses [Transformers](https://github.com/huggingface/transformers), [PEFT](https://github.com/huggingface/peft) and [vLLM](https://github.com/vllm-project/vllm).

The [MATH-500 split](https://github.com/openai/prm800k#math-splits) comes from OpenAI's PRM800K project.

The EvoCoT code is released under the MIT license. See [LICENSE](LICENSE) for model and dataset terms.
