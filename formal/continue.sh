#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/Fail2Learn
source .venv/bin/activate
export MODEL="$PWD/Qwen2.5-Coder-7B-Instruct" CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
mkdir -p formal/logs
if [[ -n "${1:-}" ]]; then
    while kill -0 "$1" 2>/dev/null; do sleep 2; done
fi
run_arm() {
    local mode=$1 seed=$2 entry=experiment.py
    local name="$mode-$seed"
    if [[ -f "formal/$name/summary.json" && -f "formal/$name/adapter/adapter_model.safetensors" ]]; then
        return
    fi
    if [[ "$mode" = sft || "$mode" = trace_numeric ]]; then entry=extra.py; fi
    date -u
    echo "$name"
    python -u "$entry" "$mode" --seed "$seed" --steps 120 --prompts 8 --micro 32 --out "formal/$name" >"formal/logs/$name.log" 2>&1
}
for mode in binary first_error trace_scalar step step_shuffle; do run_arm "$mode" 42; done
for seed in 43 44; do
    for mode in binary first_error trace_scalar; do run_arm "$mode" "$seed"; done
done
run_arm sft 42
run_arm trace_numeric 42
date -u
echo "held-out"
python -u endpoints.py synthetic >formal/logs/synthetic.log 2>&1
date -u
echo "external"
python -u endpoints.py crux >formal/logs/crux.log 2>&1
date -u
echo "finished"
