#!/usr/bin/env bash
# Re-attach to a Colab queue whose kernel launch lost its connection ("Connection was lost" in the launch log while
# the queue keeps running on the VM). Runs train/colab_kernel_follow.py in the kernel, which keeps the kernel busy
# until the queue script has ended and then prints the end marker; if this connection drops too, it attaches again
# (the new cell queues behind the old one and reports the end when it runs). Give the log to colab_sync.sh, which
# releases the runtime after the marker:
#   colab_follow.sh <session> <log> &      colab_sync.sh <ssh config> colab-<session>=<log>
S=$1; LOG=$2; COLAB=${COLAB:-$HOME/.local/bin/colab}
cd "$(dirname "$0")/train"
for try in $(seq 1 40); do
  echo "--- follower attach $try $(date +%H:%M:%S)" >> "$LOG"
  "$COLAB" exec -s "$S" -f colab_kernel_follow.py 2>&1 | grep -v --line-buffered "update check\|enable_update_check\|new version\|colab update\|uv tool install" >> "$LOG"
  grep -q "queue exit" "$LOG" && { echo "$(date +%H:%M) follower: queue ended"; exit 0; }
  sleep 30
done
echo "$(date +%H:%M) follower: gave up after 40 attaches"; exit 1
