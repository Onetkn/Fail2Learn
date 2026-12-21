#!/usr/bin/env bash
# From the repository root, after verifying the public snapshot and restoring old adapters.
set -euo pipefail
export MODEL="${MODEL:-$PWD/Qwen2.5-Coder-7B-Instruct}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
python -u snapshot.py --model "$MODEL"
python -m unittest -q stage2.test_stage2
python -u -m stage2.pipeline
