#!/usr/bin/env bash
# Run several configs x thread counts x repeats, interleaved so no variant always runs first.
# Usage: bash scripts/run_matrix.sh <board> <cooling> <repeats> "<threads...>" <config...>
# Optional: IDLE_UNTIL=55 bash scripts/run_matrix.sh ... (cool-down target for boards that idle warmer)
# Optional: AMBIENT=18 records the room temperature in C with every run
# Example: bash scripts/run_matrix.sh pi5 none-open-air 3 "4 1" configs/T01_*.json
set -uo pipefail
board=$1; cooling=$2; reps=$3; threads=$4; shift 4
source .venv/bin/activate
export PYTHONUNBUFFERED=1  # log lines appear as they happen
for r in $(seq 1 "$reps"); do
  for cfg in "$@"; do
    for t in $threads; do
      echo "=== $(date -u +%FT%TZ) repeat $r $cfg threads $t"
      python -m bench.run "$cfg" --board "$board" --cooling "$cooling" --threads "$t" ${IDLE_UNTIL:+--idle-until "$IDLE_UNTIL"} ${AMBIENT:+--ambient "$AMBIENT"}
    done
  done
done
echo "=== MATRIX DONE $(date -u +%FT%TZ)"
