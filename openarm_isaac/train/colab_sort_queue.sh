#!/usr/bin/env bash
# Sorting model on a Colab GPU: cache frozen tokens from the uploaded images, then train two schedules in parallel.
set -u
cd /content/openarm_isaac/train
D=/content/openarm_isaac/data; R=/content/openarm_isaac/runs; mkdir -p "$R"
python -c "import timm" 2>/dev/null || pip -q install timm
for s in sort_val sort_test sort_train; do [ -f "$D/$s/tokens/meta.json" ] || python -m icl.cache_sort_tokens "$D/$s" 2>&1 | grep -v -i warn | tail -1; done
run() { name=$1; shift; [ -f "$R/$name/last.pt" ] || python -m icl.train_sort "$D/sort_train" "$D/sort_val" --out "$R/$name" "$@" 2>&1 | grep -v -i --line-buffered warning > "$R/$name.log"; echo "done $name $(date +%H:%M)"; }
run sort_m0_s0 --steps 20000 --seed 0 &
run sort_m0_40k_s0 --steps 40000 --seed 0 &
wait
echo SORT_QUEUE_DONE
