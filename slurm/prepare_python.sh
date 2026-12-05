#!/usr/bin/env bash
# Create the new project's interpreter and environment on scratch.
set -euo pipefail
: "${PROJECT_ROOT:?Export the confirmed remote project directory}"
if [[ ! -d "$PROJECT_ROOT/openarm_isaac/train" ]]; then
  echo "Upload and extract the project source before preparing Python" >&2
  exit 1
fi
export UV_CACHE_DIR="$PROJECT_ROOT/.cache/uv"
export UV_PYTHON_INSTALL_DIR="$PROJECT_ROOT/.python"
export UV_PYTHON_BIN_DIR="$PROJECT_ROOT/.python-bin"
export UV_LINK_MODE=copy
mkdir -p "$UV_CACHE_DIR" "$UV_PYTHON_INSTALL_DIR" "$UV_PYTHON_BIN_DIR"
if [[ -e "$PROJECT_ROOT/.venv" ]]; then
  if [[ ! -x "$PROJECT_ROOT/.venv/bin/python" ]]; then
    echo "Existing .venv has no executable Python; return this output for inspection" >&2
    exit 1
  fi
  printf 'Reusing existing project environment\n'
else
  command -v uv
  uv python install 3.12
  uv venv --python 3.12 "$PROJECT_ROOT/.venv"
fi
"$PROJECT_ROOT/.venv/bin/python" - <<'PY'
import sys
from importlib import metadata

print("Executable", sys.executable)
print("Python", sys.version)
for package in ("torch", "numpy", "pillow"):
    try:
        print(package, metadata.version(package))
    except metadata.PackageNotFoundError:
        print(package, "not installed")
PY
printf 'Project Python ready: %s/.venv/bin/python\n' "$PROJECT_ROOT"
printf 'Select the CUDA PyTorch build after reading the allocated GPU driver report.\n'
