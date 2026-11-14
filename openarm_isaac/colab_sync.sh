#!/usr/bin/env bash
# Copy Colab run outputs (logs, metrics, evaluations, best checkpoints; not last.pt) into openarm_isaac/runs every
# 10 minutes, until every kernel launch log reports its queue done (or 8 hours pass).
# Usage: colab_sync.sh <ssh config> <ssh host>=<kernel log> [<ssh host>=<kernel log> ...]
CONF=$1; shift
cd "$(dirname "$0")"
for i in $(seq 1 48); do
  all=1
  for spec in "$@"; do
    host=${spec%%=*}; log=${spec#*=}
    rsync -a --exclude="last.pt" -e "ssh -F $CONF" "$host:/content/openarm_isaac/runs/" runs/ >/dev/null 2>&1 && echo "$(date +%H:%M) synced $host" || echo "$(date +%H:%M) sync failed $host"
    grep -q "QUEUE_DONE\|queue exit" "$log" 2>/dev/null || all=0
  done
  [ $all = 1 ] && { echo "all queues done"; break; }
  sleep 600
done
