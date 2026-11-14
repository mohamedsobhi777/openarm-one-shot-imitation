#!/usr/bin/env bash
# Copy Colab run outputs (logs, metrics, best checkpoints; not last.pt) into openarm_isaac/runs every 10 minutes,
# until both kernel launch logs report their queue done (or 8 hours pass). Usage: colab_sync.sh <ssh config> <icl log> <sort log>
CONF=$1; ICL_LOG=$2; SORT_LOG=$3
cd "$(dirname "$0")"
for i in $(seq 1 48); do
  for host in colab-icl colab-sort; do
    rsync -a --exclude="last.pt" -e "ssh -F $CONF" "$host:/content/openarm_isaac/runs/" runs/ >/dev/null 2>&1 && echo "$(date +%H:%M) synced $host" || echo "$(date +%H:%M) sync failed $host"
  done
  grep -q "QUEUE_DONE\|queue exit" "$ICL_LOG" 2>/dev/null && grep -q "SORT_QUEUE_DONE\|queue exit" "$SORT_LOG" 2>/dev/null && { echo "both queues done"; break; }
  sleep 600
done
