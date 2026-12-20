#!/usr/bin/env bash
# Usage: bash arm.sh 0 first_error 42 2
set -euo pipefail
export CUDA_VISIBLE_DEVICES="${1:?GPU index}"
mode="${2:?binary, trace_scalar, step, first_error or step_shuffle}"
case "$mode" in
    binary|trace_scalar|step|first_error|step_shuffle) ;;
    *) echo "Unknown training mode" >&2; exit 2 ;;
esac
seed="${3:-42}"
steps="${4:-2}"
root="runs/${mode}-s${seed}-n${steps}"
mkdir -p runs
if [[ -e "$root" || -e "$root.train.log" ]]; then echo "Output already exists" >&2; exit 1; fi
python -u experiment.py "$mode" --model "${MODEL:?local snapshot}" --seed "$seed" --steps "$steps" --out "$root" 2>&1 | tee "$root.train.log"
