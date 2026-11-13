#!/usr/bin/env bash
# Launch a script with the project's Isaac Sim 6.1 interpreter (scene/.venv-isaac).
# Drops the ROS 2 PYTHONPATH that breaks Kit, accepts the EULA, keeps Kit caches in scene/extracted/.isaac_home.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PRIVACY_CONSENT=N PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH
cd "$ROOT"
exec "$ROOT/scene/.venv-isaac/bin/python" "$@"
