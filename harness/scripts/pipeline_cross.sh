#!/usr/bin/env bash
# Frozen tournaments between policies from different runs, on one VM so hardware is held fixed.
# Usage: pipeline_cross.sh MATCHUPS TAG
#   MATCHUPS: lines "label dirA dirB" (dirs relative to /opt/snakeduel). The policy in dirA plays as "A".
#   env: GCS (gs:// prefix)
# Runs each matchup as a 40-game tournament (seeds 1000-1019, both seats), syncs after each, shuts down.
set -uo pipefail
MATCHUPS="$1"; TAG="$2"
ROOT=/opt/snakeduel
OUT="$ROOT/runs/$TAG"
mkdir -p "$OUT"
cp "$MATCHUPS" "$OUT/matchups.txt"
sync() { gsutil -q -m rsync -r -x '.*/seed[0-9]+_.*' "$OUT" "$GCS/$TAG" ; }
finish() { echo "CROSS EXIT $? $(date -u +%FT%TZ)" | tee -a "$OUT/cross.log"; sync; shutdown -h +1; }
trap finish EXIT
cd "$ROOT"
while read -r label a b; do
  [ -z "$label" ] && continue
  [ -f "$a/policy.py" ] && [ -f "$b/policy.py" ] || { echo "MISSING policy for $label" | tee -a "$OUT/cross.log"; exit 1; }
  echo "START $label $(date -u +%FT%TZ)" | tee -a "$OUT/cross.log"
  python3 scripts/frozen_match.py --a "$a" --b "$b" --seeds 20 --seed0 1000 --out "$OUT/$label" > "$OUT/$label.log" 2>&1
  echo "DONE $label $(grep FINAL "$OUT/$label.log") $(date -u +%FT%TZ)" | tee -a "$OUT/cross.log"
  sync
done < "$MATCHUPS"
