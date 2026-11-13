#!/usr/bin/env bash
# Screening runs for the demonstrated-object pathway: 8k steps, seed 0, pooled 16x16 tokens, validation split.
# m0 (the unchanged model at 20k steps) is the control; every run is re-scored with icl.eval_ckpt (swap tests).
set -u
cd "$(dirname "$0")"
D=$(cd ../data && pwd); R=$(cd .. && pwd)/runs
PY="env -u PYTHONPATH $(pwd)/.venv/bin/python"
run() { name=$1; shift; [ -f "$R/$name/last.pt" ] || $PY -m icl.train "$D/rel_train" "$D/rel_val" --out "$R/$name" --tokens-dir tokens_pool2 --seed 0 "$@" 2>&1 | grep -v -i warning > "$R/$name.log"; $PY -m icl.eval_ckpt "$R/$name/best.pt" "$D/rel_val" --name val 2>&1 | grep -v -i warning | tail -1 > "$R/$name.val.json"; }
run gate_m0_linear_s0 --steps 20000
run gate_m1_ptr_s0 --steps 8000 --demo-pointer
run gate_m2_ptr_rgb_s0 --steps 8000 --demo-pointer --rgb
run gate_m2b_rgb_s0 --steps 8000 --rgb
echo GATE_DONE
