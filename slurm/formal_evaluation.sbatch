#!/usr/bin/env bash
#SBATCH --job-name=robo-head-test
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
: "${PROJECT_ROOT:?Export the confirmed project root}"
source "$PROJECT_ROOT/slurm/common.sh"
"$PYTHON_BIN" "$PROJECT_ROOT/slurm/formal_evaluation.py" --project-root "$PROJECT_ROOT"
