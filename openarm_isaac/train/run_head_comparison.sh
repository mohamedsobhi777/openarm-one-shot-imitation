#!/usr/bin/env bash
# Run from openarm_isaac/train on the remote GPU machine.
set -euo pipefail
: "${SLURM_JOB_ID:?Run inside a Slurm GPU allocation}"
if [[ $# -ne 4 ]]; then
  echo "Usage: $0 TRAIN_DIR VAL_DIR TEST_DIR OUTPUT_DIR" >&2
  exit 2
fi
train_dir="$1"
val_dir="$2"
test_dir="$3"
output_dir="$4"
python_bin="${PYTHON_BIN:-python}"
steps="${STEPS:-8000}"
seeds="${SEEDS:-0 1 2}"
for head in pointer regression flow; do
  for seed in $seeds; do
    run_dir="$output_dir/${head}_s${seed}_${steps}"
    if [[ -e "$run_dir" ]]; then
      echo "Output already exists: $run_dir. Choose a fresh OUTPUT_DIR." >&2
      exit 1
    fi
    "$python_bin" -m icl.train "$train_dir" "$val_dir" \
      --out "$run_dir" --tokens-dir tokens_pool2 --demo-pointer \
      --action-head "$head" --steps "$steps" --seed "$seed"
    "$python_bin" -m icl.eval_ckpt "$run_dir/best.pt" "$test_dir" --name test
    "$python_bin" -m icl.benchmark_heads "$run_dir/best.pt" "$test_dir"
  done
done
