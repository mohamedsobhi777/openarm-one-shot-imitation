#!/usr/bin/env bash
#SBATCH --job-name=robo-head-eval
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
: "${PROJECT_ROOT:?Export the confirmed project path before sbatch}"
: "${CHECKPOINT:?Export the selected checkpoint path}"
: "${EVAL_DIR:?Export the existing evaluation data directory}"
source "$PROJECT_ROOT/slurm/common.sh"
test -f "$CHECKPOINT"
test -f "$EVAL_DIR/index.jsonl"
tag="job_${SLURM_JOB_ID}"
flow_steps="${FLOW_STEPS:-10}"
flow_noise="${FLOW_NOISE:-random}"
"$PYTHON_BIN" -m icl.eval_ckpt "$CHECKPOINT" "$EVAL_DIR" --name "$tag" \
  --flow-steps "$flow_steps" --flow-noise "$flow_noise" --seed "${EVAL_SEED:-0}"
"$PYTHON_BIN" -m icl.benchmark_heads "$CHECKPOINT" "$EVAL_DIR" \
  --flow-steps "$flow_steps" --flow-noise "$flow_noise" --seed "${EVAL_SEED:-0}" \
  --out "$(dirname "$CHECKPOINT")/latency_$tag.json"
