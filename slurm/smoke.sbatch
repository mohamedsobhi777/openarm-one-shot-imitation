#!/usr/bin/env bash
#SBATCH --job-name=robo-head-smoke
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
: "${PROJECT_ROOT:?Export the confirmed project path before sbatch}"
source "$PROJECT_ROOT/slurm/common.sh"
run_root="$PROJECT_ROOT/openarm_isaac/runs/smoke"
mkdir -p "$run_root"
run_dir=$(mktemp -d "$run_root/job_${SLURM_JOB_ID}.XXXXXX")
printf 'Smoke outputs=%s\n' "$run_dir"
"$PYTHON_BIN" -m icl.smoke_gpu --out "$run_dir/synthetic.json"
if [[ -n "${SMOKE_DATA_DIR:-}" ]]; then
  "$PYTHON_BIN" -m icl.smoke_gpu --data "$SMOKE_DATA_DIR" \
    --tokens-dir "${TOKENS_DIR:-tokens_pool2}" --out "$run_dir/real_data.json"
fi
