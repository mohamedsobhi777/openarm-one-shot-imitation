#!/usr/bin/env bash
# After the datasets exist: token caches, main model x3 seeds, task-diversity sweep, offline test evaluation.
set -u
cd "$(dirname "$0")"
D=/home/mohamed/tries/2026-10-21-ISDN5240/openarm_isaac/data
R=/home/mohamed/tries/2026-10-21-ISDN5240/openarm_isaac/runs
PY="env -u PYTHONPATH $(pwd)/.venv/bin/python"
mkdir -p "$R"
for s in rel_train rel_val rel_test; do
  [ -f "$D/$s/tokens/meta.json" ] || $PY -m icl.cache_tokens "$D/$s" 2>&1 | grep -v -i warning
done
STEPS=${STEPS:-20000}
for seed in 0 1 2; do
  [ -f "$R/main_s$seed/last.pt" ] || $PY -m icl.train "$D/rel_train" "$D/rel_val" --out "$R/main_s$seed" --steps $STEPS --seed $seed 2>&1 | grep -v -i warning > "$R/main_s$seed.log"
done
for n in 250 500 1000; do
  [ -f "$R/sweep_n${n}_s0/last.pt" ] || $PY -m icl.train "$D/rel_train" "$D/rel_val" --out "$R/sweep_n${n}_s0" --steps $STEPS --seed 0 --max-pairs $n 2>&1 | grep -v -i warning > "$R/sweep_n${n}_s0.log"
done
# fixed generated pairs, no re-pairing (the memorising setup) for the data-design ablation
[ -f "$R/fixedpairs_s0/last.pt" ] || $PY -m icl.train "$D/rel_train" "$D/rel_val" --out "$R/fixedpairs_s0" --steps $STEPS --seed 0 --fixed-pairs 2>&1 | grep -v -i warning > "$R/fixedpairs_s0.log"
# external camera only (no wrist tokens): the decision model's dependence on the wrist views
[ -f "$R/extonly_s0/last.pt" ] || $PY -m icl.train "$D/rel_train" "$D/rel_val" --out "$R/extonly_s0" --steps $STEPS --seed 0 --cams overhead 2>&1 | grep -v -i warning > "$R/extonly_s0.log"
$PY -m icl.test_eval "$R" "$D/rel_test" > "$R/test_summary.json" 2>&1
echo EXPERIMENTS_DONE
