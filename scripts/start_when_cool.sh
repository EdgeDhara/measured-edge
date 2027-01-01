#!/usr/bin/env bash
# Wait until the board has cooled down, then run a matrix. Logs the idle temperature once a minute.
# Usage: bash scripts/start_when_cool.sh <not-before HH:MM> <hours to keep trying> <start temp C> <run_matrix.sh arguments...>
# Example: bash scripts/start_when_cool.sh 21:00 9 48.5 pi5 none-open-air 3 "1 4" configs/T11_*.json
set -uo pipefail
begin=$(date -d "$1" +%s); [ "$begin" -lt "$(date +%s)" ] && begin=$(date +%s); end=$((begin + $2 * 3600)); limit=$3; shift 3
log=idle_temps_$(date +%Y%m%d-%H%M).csv; echo "time,temp_c" > "$log"; w=()
while [ "$(date +%s)" -lt "$end" ]; do
  t=$(vcgencmd measure_temp | tr -dc '0-9.'); echo "$(date +%FT%T),$t" >> "$log"; w+=("$t"); [ ${#w[@]} -gt 10 ] && w=("${w[@]:1}")
  if [ "$(date +%s)" -ge "$begin" ] && [ ${#w[@]} -eq 10 ] && printf '%s\n' "${w[@]}" | awk -v l="$limit" '{s+=$1} END{exit !(s/NR<=l)}'; then
    echo "COOL ENOUGH $(date +%FT%T)"; exec bash scripts/run_matrix.sh "$@"
  fi
  sleep 60
done
echo "NOT STARTED: never cool enough"
