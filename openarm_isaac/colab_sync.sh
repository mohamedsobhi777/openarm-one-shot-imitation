#!/usr/bin/env bash
# Copy Colab run outputs (logs, metrics, evaluations, best checkpoints; not last.pt) into openarm_isaac/runs every
# 10 minutes until every kernel launch log reports its queue done (or 8 hours pass). When all queues are done, each
# runtime is synced once more and then released (colab stop), so that a finished runtime does not keep billing while
# nobody is watching; a runtime whose final sync fails is left running. If the 8 hours pass without the end marker,
# every runtime is synced and released as well: nothing here is meant to run that long, and an unattended runtime
# must not keep billing. If a kernel launch loses its connection ("Connection was lost" in its log) the marker never
# arrives: start colab_follow.sh, stop this loop and start it again with the follower's log.
# A host may list several logs separated by commas; its queue counts as done when any of them has the marker. Give
# the kernel launch log and the marker file that the queue script writes into the runs (pulled by the sync), e.g.
#   colab-NAME=<kernel log>,$PWD/runs/.queue_done_<jobs file name>
# so that the end is seen even when the kernel connection was lost. Markers are not trusted in the first round
# (a marker file left from an earlier queue must first be removed by the new queue).
# Full local disk: a copy that fails is repeated into $FALLBACK/<host>/ (RAM-backed /dev/shm by default), and the
# marker file is looked for there as well, so that a full disk can neither hide the end of a queue nor keep a finished
# runtime billing (seen on 2026-11-15: another job filled / while two runtimes were training). Outputs that landed in
# the fallback are reported in the log line and have to be moved into runs/ by hand.
# The ssh host alias must be "colab-<session name>".
# Usage: colab_sync.sh <ssh config> <ssh host>=<log>[,<log>...] [<ssh host>=<log>[,<log>...] ...]
CONF=$1; shift
cd "$(dirname "$0")"
COLAB=${COLAB:-$HOME/.local/bin/colab}
FALLBACK=${FALLBACK:-/dev/shm/isdn5240_colab_runs}
WHERE=runs
pull() {   # pull <host>: 0 when the outputs were copied (WHERE says where to)
  WHERE=runs
  rsync -a --exclude="last.pt" -e "ssh -F $CONF" "$1:/content/openarm_isaac/runs/" runs/ >/dev/null 2>&1 && return 0
  mkdir -p "$FALLBACK/$1" 2>/dev/null || return 1
  WHERE="$FALLBACK/$1 (copy into runs/ failed)"
  rsync -a --exclude="last.pt" -e "ssh -F $CONF" "$1:/content/openarm_isaac/runs/" "$FALLBACK/$1/" >/dev/null 2>&1
}
release() {   # release <session>: stop, then check that the server no longer lists it
  for try in 1 2 3; do
    timeout 120 "$COLAB" stop -s "$1" >/dev/null 2>&1
    listed=$(timeout 120 "$COLAB" sessions 2>&1) || { sleep 20; continue; }
    echo "$listed" | grep -qw "$1" || return 0
    sleep 20
  done
  return 1
}
for i in $(seq 1 48); do
  all=1
  for spec in "$@"; do
    host=${spec%%=*}; log=${spec#*=}
    pull "$host" && echo "$(date +%H:%M) synced $host to $WHERE" || echo "$(date +%H:%M) sync failed $host"
    done_here=0
    IFS=, read -ra logs <<< "$log"
    for l in "${logs[@]}"; do
      grep -q "QUEUE_DONE\|queue exit" "$l" "$FALLBACK/$host/${l##*/}" 2>/dev/null && done_here=1
    done
    [ $done_here = 1 ] && [ $i -gt 1 ] || all=0
  done
  if [ $all = 1 ]; then
    for spec in "$@"; do
      host=${spec%%=*}; ok=0
      for try in 1 2 3 4 5; do pull "$host" && { ok=1; break; }; sleep 60; done
      if [ $ok = 1 ]; then
        release "${host#colab-}" && r="released" || r="STILL LISTED after three stop attempts"
        echo "$(date +%H:%M) final sync of $host done (to $WHERE), runtime ${host#colab-} $r"
      else
        echo "$(date +%H:%M) final sync of $host FAILED, runtime ${host#colab-} left running"
      fi
    done
    echo "all queues done"; exit 0
  fi
  sleep 600
done
for spec in "$@"; do
  host=${spec%%=*}
  pull "$host"; release "${host#colab-}" && r="released" || r="STILL LISTED after three stop attempts"
  echo "$(date +%H:%M) 8 hours without the end marker: $host synced once more (to $WHERE), runtime ${host#colab-} $r"
done
