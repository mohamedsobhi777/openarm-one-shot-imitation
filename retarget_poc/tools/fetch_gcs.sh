#!/usr/bin/env bash
# Download the first BYTES bytes (or all) of a public GCS object with N parallel range requests, direct egress
# (no proxy; one connection to storage.googleapis.com was throttled to ~30 KB/s, parallel ranges add up). Resumable.
# A TFRecord prefix is readable up to its last complete record.
# Usage: fetch_gcs.sh <bucket/path> <out file> <BYTES|all> [N=16] [CHUNK_MB=8]
set -uo pipefail
OBJ=$1; OUT=$2; BYTES=$3; N=${4:-16}; CH=$(( ${5:-8} * 1000000 ))
URL="https://storage.googleapis.com/$OBJ"
SIZE=$(curl -sSI "$URL" | grep -i '^content-length' | tail -1 | tr -dc 0-9)
[ "$BYTES" = all ] && BYTES=$SIZE
[ "$BYTES" -gt "$SIZE" ] && BYTES=$SIZE
PARTS="$OUT.parts"; mkdir -p "$PARTS"
NCH=$(( (BYTES + CH - 1) / CH ))
echo "$(date +%T) $OBJ: size $SIZE, fetching $BYTES bytes in $NCH chunks, $N parallel"
fetch() {   # chunk index
  local a=$(( $1 * CH )) b=$(( ($1 + 1) * CH - 1 )) f; f=$(printf '%s/c%06d' "$PARTS" "$1")
  [ $b -ge $BYTES ] && b=$(( BYTES - 1 ))
  local need=$(( b - a + 1 ))
  for t in 1 2 3 4 5 6 7 8; do
    local have; have=$(stat -c %s "$f" 2>/dev/null || echo 0)
    [ "$have" -ge "$need" ] && return 0
    curl -sS --max-time 600 -r $(( a + have ))-$b "$URL" >> "$f" || sleep 2
  done
}
export -f fetch; export PARTS CH BYTES URL
seq 0 $(( NCH - 1 )) | xargs -P "$N" -I{} bash -c 'fetch {}'
tot=0; for f in "$PARTS"/c*; do tot=$(( tot + $(stat -c %s "$f") )); done
echo "$(date +%T) got $tot / $BYTES"
if [ "$tot" -eq "$BYTES" ]; then cat "$PARTS"/c* > "$OUT" && rm -r "${PARTS:?}" && echo "wrote $OUT"; fi
