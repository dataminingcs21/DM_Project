#!/usr/bin/env bash
# 24-hour triage overnight chain (docs/protocol.md, Amendment 3).
# Runs autonomously with checkpoint/resume; no human in the loop.
#   1. screening            (resumes instantly if already complete)
#   2. confirmatory CV 5x2  (full data, no tuning)
#   3. day-split v2         (training rows only, headline)
#   4. final test + refit + save model (A6)
# Each stage is independently resumable; the chain continues past a failed stage so stage 4
# (the honest test numbers) still runs. A stage reads the previous stage's selection from JSON
# and falls back to a sensible default if it is missing.

set -u
cd "$(dirname "$0")/.." || exit 1
PY=".venv/Scripts/python.exe"
mkdir -p logs
STAMP="$(date +%Y%m%d_%H%M%S)"
CHAIN_LOG="logs/run_24h_${STAMP}.log"

stage() {
  local name="$1"; shift
  local log="$1"; shift
  echo "===== $(date '+%F %T') START ${name} =====" | tee -a "$CHAIN_LOG"
  "$PY" "$@" > "$log" 2>&1
  local rc=$?
  echo "===== $(date '+%F %T') END ${name} (exit ${rc}, log ${log}) =====" | tee -a "$CHAIN_LOG"
  tail -5 "$log" | tee -a "$CHAIN_LOG"
  return $rc
}

echo "24h chain started ${STAMP}" | tee -a "$CHAIN_LOG"

stage "1/4 screening"       "logs/22_screening.log"      scripts/22_screening.py
stage "2/4 confirmatory CV" "logs/23_confirmatory.log"   scripts/23_confirmatory_cv.py
stage "3/4 day-split"       "logs/25_day_split.log"      scripts/25_day_split_v2.py
stage "4/4 final test"      "logs/24_final_test.log"     scripts/24_final_test.py

echo "===== $(date '+%F %T') 24h chain COMPLETE =====" | tee -a "$CHAIN_LOG"
echo "Reports: reports/v2/{screening,confirmatory,day_split,final_test}" | tee -a "$CHAIN_LOG"
