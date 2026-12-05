#!/usr/bin/env bash
#SBATCH --job-name=robo-head-train
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err

set -euo pipefail
: "${PROJECT_ROOT:?Export the confirmed project path before sbatch}"
: "${TRAIN_DIR:?Export the existing relational training data directory}"
: "${VAL_DIR:?Export the existing relational validation data directory}"
: "${SLURM_ARRAY_TASK_ID:?Submit the agreed subset of array indices 0-8}"
source "$PROJECT_ROOT/slurm/common.sh"
task="$SLURM_ARRAY_TASK_ID"
if [[ ! "$task" =~ ^[0-8]$ ]]; then
  echo "Array indices 0-2 are pointer, 3-5 regression, 6-8 flow; each uses seeds 0-2" >&2
  exit 1
fi
heads=(pointer regression flow)
head="${heads[$((task / 3))]}"
seed="$((task % 3))"
steps="${STEPS:-8000}"
batch="${BATCH_SIZE:-32}"
workers="${DATA_WORKERS:-0}"
tokens_dir="${TOKENS_DIR:-tokens_pool2}"
for split in "$TRAIN_DIR" "$VAL_DIR"; do
  test -f "$split/index.jsonl"
  test -f "$split/$tokens_dir/meta.json"
done
run_root="${RUN_ROOT:-$PROJECT_ROOT/openarm_isaac/runs/head_comparison}"
mkdir -p "$run_root"
run_dir=$(mktemp -d "$run_root/${head}_s${seed}_${steps}_job${SLURM_JOB_ID}.XXXXXX")
printf 'Head=%s\nSeed=%s\nSteps=%s\nRun=%s\n' "$head" "$seed" "$steps" "$run_dir"
"$PYTHON_BIN" -m icl.train "$TRAIN_DIR" "$VAL_DIR" --out "$run_dir" \
  --device cuda --workers "$workers" --batch "$batch" --steps "$steps" \
  --seed "$seed" --demo-pointer --action-head "$head" --tokens-dir "$tokens_dir"
"$PYTHON_BIN" -m icl.eval_ckpt "$run_dir/best.pt" "$VAL_DIR" --name validation_final
printf 'Training complete. Checkpoint=%s/best.pt\n' "$run_dir"
