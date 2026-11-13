#!/usr/bin/env bash
# Fetch the Franka Panda model from MuJoCo Menagerie at the commit used for every reported result.
set -euo pipefail
cd "$(dirname "$0")"
COMMIT=cda5236f98383f6fbaa4820c6b18dba892cd087f
if [ ! -d third_party/mujoco_menagerie ]; then
  mkdir -p third_party
  git clone --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git third_party/mujoco_menagerie
fi
git -C third_party/mujoco_menagerie sparse-checkout set franka_emika_panda
git -C third_party/mujoco_menagerie checkout "$COMMIT"
