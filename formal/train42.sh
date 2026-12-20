#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/Fail2Learn
source .venv/bin/activate
export MODEL="$PWD/Qwen2.5-Coder-7B-Instruct" CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
mkdir -p formal/logs
for arm in binary first_error trace_scalar step step_shuffle; do
    name="${arm}-42"
    date -u
    echo "$name"
    python -u experiment.py "$arm" --prompts 8 --micro 32 --steps 120 --seed 42 --out "formal/$name" >"formal/logs/$name.log" 2>&1
done
date -u
