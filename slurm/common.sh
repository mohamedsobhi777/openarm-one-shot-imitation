#!/usr/bin/env bash
# Sourced by allocated Slurm jobs; resource requests are supplied to sbatch.
set -euo pipefail
: "${PROJECT_ROOT:?Export the confirmed remote project directory}"
: "${PYTHON_BIN:?Export the absolute path of the existing project Python}"
: "${SLURM_JOB_ID:?Run this script through a Slurm allocation}"
if [[ "$PROJECT_ROOT" != /* || ! -d "$PROJECT_ROOT/openarm_isaac/train/icl" ]]; then
  echo "PROJECT_ROOT must be an existing absolute project path containing openarm_isaac/train/icl" >&2
  exit 1
fi
if [[ "$PYTHON_BIN" != /* || ! -x "$PYTHON_BIN" ]]; then
  echo "PYTHON_BIN must be the absolute executable path of the selected environment" >&2
  exit 1
fi
if [[ -n "${ENV_SETUP:-}" ]]; then
  source "$ENV_SETUP"
fi
export HF_HOME="${HF_HOME:-$PROJECT_ROOT/.cache/huggingface}"
export TORCH_HOME="${TORCH_HOME:-$HF_HOME/torch}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$PROJECT_ROOT/.cache}"
export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-$PROJECT_ROOT/.cache/cuda}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$PROJECT_ROOT/.cache/triton}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
mkdir -p "$PROJECT_ROOT/logs" "$PROJECT_ROOT/.cache" "$CUDA_CACHE_PATH" "$TRITON_CACHE_DIR"
cd "$PROJECT_ROOT/openarm_isaac/train"
unset PYTHONPATH
printf 'Project=%s\nPython=%s\nJob=%s\n' "$PROJECT_ROOT" "$PYTHON_BIN" "$SLURM_JOB_ID"
"$PYTHON_BIN" - <<'PY'
import sys
import torch

print("Python", sys.version)
print("PyTorch", torch.__version__, "built with CUDA", torch.version.cuda)
if not torch.cuda.is_available():
    raise SystemExit("No CUDA device is available inside this Slurm allocation")
print("Visible CUDA devices", torch.cuda.device_count())
print("GPU", torch.cuda.get_device_name(0))
print("GPU memory GiB", torch.cuda.get_device_properties(0).total_memory / 2**30)
print("BF16 supported", torch.cuda.is_bf16_supported())
if not torch.cuda.is_bf16_supported():
    raise SystemExit("This version uses BF16. Return this log before selecting precision or changing GPU resources.")
PY
