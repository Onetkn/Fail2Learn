#!/usr/bin/env bash
# Usage: bash arm.sh 0 binary 42 120
set -euo pipefail
export CUDA_VISIBLE_DEVICES="${1:?GPU index}"
mode="${2:?binary, fallback, shuffle or dense}"
seed="${3:-42}"
steps="${4:-120}"
root="runs/${mode}-s${seed}-n${steps}"
mkdir -p runs
python -u run.py "$mode" --model "${MODEL:-Qwen/Qwen2.5-Coder-7B-Instruct}" --seed "$seed" --steps "$steps" --out "$root" 2>&1 | tee "$root.train.log"
python -u run.py eval --model "${MODEL:-Qwen/Qwen2.5-Coder-7B-Instruct}" --seed "$seed" --adapter "$root/adapter" --out "$root-eval" 2>&1 | tee "$root.eval.log"
