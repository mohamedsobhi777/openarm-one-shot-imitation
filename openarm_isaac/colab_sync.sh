#!/usr/bin/env bash
# Copy Colab run outputs (logs, metrics, evaluations, best checkpoints; not last.pt) into openarm_isaac/runs every
# 10 minutes until every kernel launch log reports its queue done (or 8 hours pass). When all queues are done, each
# runtime is synced once more and then released (colab stop), so that a finished runtime does not keep billing while
# nobody is watching; a runtime whose final sync fails is left running.
# The ssh host alias must be "colab-<session name>".
# Usage: colab_sync.sh <ssh config> <ssh host>=<kernel log> [<ssh host>=<kernel log> ...]
CONF=$1; shift
cd "$(dirname "$0")"
COLAB=${COLAB:-$HOME/.local/bin/colab}
pull() { rsync -a --exclude="last.pt" -e "ssh -F $CONF" "$1:/content/openarm_isaac/runs/" runs/ >/dev/null 2>&1; }
for i in $(seq 1 48); do
  all=1
  for spec in "$@"; do
    host=${spec%%=*}; log=${spec#*=}
    pull "$host" && echo "$(date +%H:%M) synced $host" || echo "$(date +%H:%M) sync failed $host"
    grep -q "QUEUE_DONE\|queue exit" "$log" 2>/dev/null || all=0
  done
  if [ $all = 1 ]; then
    for spec in "$@"; do
      host=${spec%%=*}; ok=0
      for try in 1 2 3 4 5; do pull "$host" && { ok=1; break; }; sleep 60; done
      if [ $ok = 1 ]; then
        timeout 120 "$COLAB" stop -s "${host#colab-}" >/dev/null 2>&1
        echo "$(date +%H:%M) final sync of $host done, runtime ${host#colab-} released"
      else
        echo "$(date +%H:%M) final sync of $host FAILED, runtime ${host#colab-} left running"
      fi
    done
    echo "all queues done"; break
  fi
  sleep 600
done
