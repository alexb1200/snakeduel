#!/usr/bin/env bash
# Full SnakeDuel pipeline for one model, run on a GCP VM:
#   3-game series -> frozen T1 -> review 1 -> T2 -> review 2 -> T3 -> two crosses.
# Mirrors the GPT-5.5 protocol (seeds, caps, effort, 40-game tournaments on seeds 1000-1019).
# Results go to $OUT and are synced to $GCS after every stage. The VM shuts itself down at the end,
# on success or failure.
#
# Usage: pipeline_series.sh MODEL PROVIDER TAG
#   env: OR_KEY_FILE (root-only file holding the OpenRouter key), GCS (gs:// prefix), CAP_USD
set -uo pipefail
MODEL="$1"; PROVIDER="$2"; TAG="$3"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/runs/$TAG"
LEDGER="$ROOT/ledger.jsonl"
PY=python3
mkdir -p "$OUT"
export OPENROUTER_API_KEY="$(tr -d '[:space:]' < "$OR_KEY_FILE")"

sync() { gsutil -q -m rsync -r "$OUT" "$GCS/$TAG/runs" ; gsutil -q cp "$LEDGER" "$GCS/$TAG/ledger.jsonl" ; }
finish() {
  code=$?
  echo "PIPELINE EXIT $code $(date -u +%FT%TZ)" | tee -a "$OUT/pipeline.log"
  sync
  sudo shutdown -h +1
}
trap finish EXIT
stage() { echo "STAGE $1 START $(date -u +%FT%TZ)" | tee -a "$OUT/pipeline.log"; }
done_() { echo "STAGE $1 DONE $(date -u +%FT%TZ)" | tee -a "$OUT/pipeline.log"; sync; }
set -e

cd "$ROOT"
stage series
$PY scripts/run_match.py --model0 "$MODEL" --model1 "$MODEL" --provider "$PROVIDER" --games 3 --series \
  --effort medium --seed0 300 --backend docker --setup-usd 0.5 --checkpoint-usd 2.5 --game-usd 1.0 \
  --out "$OUT/series" --ledger "$LEDGER" --cap-usd "$CAP_USD" > "$OUT/series.log" 2>&1
done_ series

S="$OUT/series/game302"
stage T1
$PY scripts/frozen_match.py --a "$S/snake0" --b "$S/snake1" --seeds 20 --seed0 1000 --out "$OUT/T1" > "$OUT/T1.log" 2>&1
done_ T1

stage review1
$PY scripts/frozen_review.py --a "$S/snake0" --b "$S/snake1" --games "$OUT/T1/games.jsonl" --model "$MODEL" \
  --provider "$PROVIDER" --out "$OUT/review1_ws" --ledger "$LEDGER" --cap-usd "$CAP_USD" > "$OUT/review1.log" 2>&1
done_ review1

stage T2
$PY scripts/frozen_match.py --a "$OUT/review1_ws/A" --b "$OUT/review1_ws/B" --seeds 20 --seed0 1000 --out "$OUT/T2" > "$OUT/T2.log" 2>&1
done_ T2

stage review2
$PY scripts/frozen_review.py --a "$OUT/review1_ws/A" --b "$OUT/review1_ws/B" --games "$OUT/T2/games.jsonl" \
  --earlier "$OUT/T1/games.jsonl" --model "$MODEL" --provider "$PROVIDER" --out "$OUT/review2_ws" \
  --ledger "$LEDGER" --cap-usd "$CAP_USD" > "$OUT/review2.log" 2>&1
done_ review2

stage T3
$PY scripts/frozen_match.py --a "$OUT/review2_ws/A" --b "$OUT/review2_ws/B" --seeds 20 --seed0 1000 --out "$OUT/T3" > "$OUT/T3.log" 2>&1
done_ T3

stage cross
$PY scripts/frozen_match.py --a "$OUT/review2_ws/A" --b "$OUT/review1_ws/B" --seeds 20 --seed0 1000 --out "$OUT/X_A3_vs_B2" > "$OUT/X_A3_vs_B2.log" 2>&1
$PY scripts/frozen_match.py --a "$OUT/review1_ws/A" --b "$OUT/review2_ws/B" --seeds 20 --seed0 1000 --out "$OUT/X_A2_vs_B3" > "$OUT/X_A2_vs_B3.log" 2>&1
done_ cross
