#!/usr/bin/env bash
# Install the selected CUDA build into the existing project environment.
set -euo pipefail
: "${PROJECT_ROOT:?Export the confirmed remote project directory}"
python_bin="$PROJECT_ROOT/.venv/bin/python"
if [[ ! -x "$python_bin" ]]; then
  echo "Run slurm/prepare_python.sh to prepare the project environment first" >&2
  exit 1
fi
export UV_CACHE_DIR="$PROJECT_ROOT/.cache/uv"
export UV_LINK_MODE=copy
mkdir -p "$UV_CACHE_DIR" "$PROJECT_ROOT/logs"
uv pip install --python "$python_bin" \
  "torch==2.10.0+cu126" "torchvision==0.25.0+cu126" \
  --index-url https://download.pytorch.org/whl/cu126
uv pip install --python "$python_bin" "numpy>=2.2" "pillow>=11"
uv pip check --python "$python_bin"
uv pip freeze --python "$python_bin" > "$PROJECT_ROOT/logs/environment-freeze.txt"
"$python_bin" - <<'PY'
from importlib import metadata
import sys

print("Python", sys.version)
for name in ("torch", "torchvision", "numpy", "pillow"):
    print(name, metadata.version(name))
PY
printf 'Installed environment recorded at %s/logs/environment-freeze.txt\n' "$PROJECT_ROOT"
printf 'Run slurm/smoke.sbatch inside a GPU allocation to verify runtime compatibility.\n'
