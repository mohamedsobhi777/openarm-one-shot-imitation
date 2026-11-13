#!/usr/bin/env bash
# Offline relational runs on a Colab GPU (token caches copied to /content/openarm_isaac/data). Runs JOBS at a time;
# each job trains, then re-scores its best checkpoint on validation and test with icl.eval_ckpt.
# Usage on the VM: cd /content/openarm_isaac/train && bash colab_queue.sh <jobs file> [parallel jobs]
set -u
cd "$(dirname "$0")"
D=$(cd ../data && pwd); R=$(cd .. && pwd)/runs; mkdir -p "$R"
job() {
  name=$1; shift
  [ -f "$R/$name/last.pt" ] || python -m icl.train "$D/rel_train" "$D/rel_val" --out "$R/$name" --tokens-dir tokens_pool2 "$@" 2>&1 | grep -v -i warning > "$R/$name.log"
  for s in val test; do python -m icl.eval_ckpt "$R/$name/best.pt" "$D/rel_$s" --name $s 2>&1 | grep -v -i warning | tail -1 > "$R/$name.$s.json"; done
  echo "done $name $(date +%H:%M)"
}
export -f job; export D R
grep -v '^#' "$1" | grep . | xargs -P "${2:-3}" -I{} bash -c 'job {}'
echo QUEUE_DONE
