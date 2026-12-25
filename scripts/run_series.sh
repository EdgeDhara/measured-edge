#!/usr/bin/env bash
# Run one config several times, alternating thread counts. Usage:
#   bash scripts/run_series.sh <config.json> <board> <cooling> <repeats> <threads...>
# Example: bash scripts/run_series.sh configs/T01_mobilenetv2_ort_fp32.json pi5 none-open-air 3 4 1
set -uo pipefail
cfg=$1; board=$2; cooling=$3; reps=$4; shift 4
source .venv/bin/activate
for r in $(seq 1 "$reps"); do
  for t in "$@"; do
    echo "=== $(date -u +%FT%TZ) repeat $r threads $t"
    python -m bench.run "$cfg" --board "$board" --cooling "$cooling" --threads "$t"
  done
done
echo "=== SERIES DONE $(date -u +%FT%TZ)"
