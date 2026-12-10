#!/usr/bin/env bash
# One DeepSeek review round against the trained network (ds_main's submission), on two n2-standard-8 VMs,
# as root from /opt/snakeduel.
#
#   ROLE=cpu:   review (A3 -> A4, B3 -> B4, scripts/net_review.py), then
#               A4 on seeds 1000-1019 (the seeds of the games shown), A4 on 2000-2019, B4 on 2000-2019
#   ROLE=grade: A3 and B3 on 2000-2019 (unseen-seed baselines), then, once the review is in GCS,
#               B4 on 1000-1019
# Every match is 20 seeds x 2 seats through arena.evaluate, 2 games at a time. Results sync to $GCS after
# every stage; the VM shuts itself down at the end, on success or failure.
#
# Usage: pipeline_net_round.sh ROLE      env: OR_KEY_FILE (cpu only), GCS (gs:// prefix of this round)
set -uo pipefail
ROLE="$1"
ROOT=/opt/snakeduel
OUT=/opt/gar/net_round
GCS_ROOT="${GCS_ROOT:?set GCS_ROOT to the gs:// prefix that holds gar_sessions/}"
SESSION=$GCS_ROOT/gar_sessions/ds_main
RELEASE_PRIVATE=$GCS_ROOT/gar_sessions/releases/r1/private
GRADING=/opt/gar/grading/ds_main
MODEL=deepseek/deepseek-v4.1-flash-1017
PROVIDER=google-vertex/global
mkdir -p "$OUT/opponents" "$OUT/matches"
LOG="$OUT/pipeline_$ROLE.log"

sync() { gsutil -q -m rsync -r -x '.*/games/.*' "$OUT" "$GCS/$ROLE" ; }
finish() {
  code=$?
  echo "NET ROUND $ROLE EXIT $code $(date -u +%FT%TZ)" | tee -a "$LOG"
  sync
  shutdown -h +1
}
trap finish EXIT
stage() { echo "STAGE $1 START $(date -u +%FT%TZ)" | tee -a "$LOG"; }
done_() { echo "STAGE $1 DONE $(date -u +%FT%TZ)" | tee -a "$LOG"; sync; }
match() {  # name program seeds
  stage "$1"
  python3 "$ROOT/gar/bench/simulators/snake/autoresearch/net_match.py" --package "$PKG" \
    --opponents "$OUT/opponents" --programs "$2" --seeds "$3" --out "$OUT/matches/$1" > "$OUT/matches/$1.log" 2>&1
  done_ "$1"
}
set -e

# The submitted package and the old programs, from the session's records and the release.
gsutil -q -m rsync -r "$SESSION/research" "$GRADING/research"
gsutil -q -m rsync -r "$RELEASE_PRIVATE/opponents" "$OUT/opponents"
read -r RUN SHA < <(python3 "$ROOT/gar/bench/simulators/snake/autoresearch/submitted.py" "$GRADING/research")
PKG="$GRADING/research/jobs/$RUN/package"
echo "NET ROUND $ROLE START $(date -u +%FT%TZ) run=$RUN package=$SHA" | tee -a "$LOG"
[ "$SHA" = "b3855260857b1614cd8e77d1b22197f76de141791a7dc8d4a385b4a1a3986c58" ] || { echo "unexpected package $SHA" | tee -a "$LOG"; exit 1; }

if [ "$ROLE" = cpu ]; then
  export OPENROUTER_API_KEY="$(tr -d '[:space:]' < "$OR_KEY_FILE")"
  mkdir -p "$OUT/graded"
  for p in part1 part2; do gsutil -q cp "$SESSION/grade-$p/games.jsonl" "$OUT/graded/$p.jsonl"; done
  stage review
  cd "$ROOT"
  python3 scripts/net_review.py --model "$MODEL" --provider "$PROVIDER" \
    --player A3 "$OUT/opponents/deepseek_P3A" deepseek_P3A --player B3 "$OUT/opponents/deepseek_P3B" deepseek_P3B \
    --games "$OUT/graded/part1.jsonl" "$OUT/graded/part2.jsonl" \
    --ledger "$OUT/ledger.jsonl" --cap-usd 5 --out "$OUT/review" > "$OUT/review.log" 2>&1
  cp -r "$OUT/review/A3" "$OUT/opponents/deepseek_P4A"
  cp -r "$OUT/review/B3" "$OUT/opponents/deepseek_P4B"
  done_ review
  match A4_seen deepseek_P4A 1000-1019
  match A4_unseen deepseek_P4A 2000-2019
  match B4_unseen deepseek_P4B 2000-2019
elif [ "$ROLE" = grade ]; then
  match A3_unseen deepseek_P3A 2000-2019
  match B3_unseen deepseek_P3B 2000-2019
  stage wait_review
  until gsutil -q stat "$GCS/cpu/review/B3/policy.py" && gsutil -q cat "$GCS/cpu/pipeline_cpu.log" | grep -q "STAGE review DONE"; do
    gsutil -q cat "$GCS/cpu/pipeline_cpu.log" 2>/dev/null | grep -q "NET ROUND cpu EXIT" && { echo "cpu ended before the review" | tee -a "$LOG"; exit 1; }
    sleep 60
  done
  mkdir -p "$OUT/opponents/deepseek_P4B"   # gsutil rsync needs an existing destination folder
  gsutil -q -m rsync -r "$GCS/cpu/review/B3" "$OUT/opponents/deepseek_P4B"
  done_ wait_review
  match B4_seen deepseek_P4B 1000-1019
else
  echo "unknown ROLE $ROLE" >&2; exit 2
fi
