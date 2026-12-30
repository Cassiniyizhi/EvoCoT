#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ $# -lt 2 || $# -gt 3 || ( $# == 3 && "${3-}" != --generated ) || ! "${1^^}" =~ ^(3B|7B)$ || ! "${2,,}" =~ ^(gsm8k|math)$ ]]; then
    echo "Usage: bash train.sh {3B|7B} {gsm8k|math} [--generated]" >&2
    exit 2
fi
size="${1^^}"
task="${2,,}"
config="recipes/${size,,}_${task}.yaml"
if [[ "${3-}" == --generated ]]; then
    run="outputs/EvoCoT-Qwen2.5-$size-Instruct-${task^^}"
    if [[ ! -f "$run/sft/dataset_info.json" ]]; then
        echo "Run python evocot.py --size $size --task $task first." >&2
        exit 2
    fi
    sed -e "s|^dataset_dir: .*|dataset_dir: $run/sft|" \
        -e "s|^output_dir: .*|output_dir: $run/generated_adapter|" \
        "$config" > "$run/generated.yaml"
    config="$run/generated.yaml"
fi
if [[ "$size" = 3B ]]; then
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0,1}"
    export FORCE_TORCHRUN=1 NPROC_PER_NODE=2
else
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}"
    export NPROC_PER_NODE=1
fi
IFS=, read -ra devices <<< "$CUDA_VISIBLE_DEVICES"
if [[ ${#devices[@]} != "$NPROC_PER_NODE" ]]; then
    echo "For $size set CUDA_VISIBLE_DEVICES to $NPROC_PER_NODE GPU(s)." >&2
    exit 2
fi
exec llamafactory-cli train "$config"
