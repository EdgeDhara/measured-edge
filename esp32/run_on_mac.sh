#!/bin/bash
# Back up the board, load each test version, run it and save the results.
#   bash run_on_mac.sh            back up (first time only), then run the test (about 15 minutes)
#   bash run_on_mac.sh restore    put the board's original software back
cd "$(dirname "$0")" || exit 1
ROOT="$(cd ../.. && pwd)"; BACKUP="$ROOT/system/tbeam_backup"; OUT="$ROOT/00_inbox"; VENV="$HOME/.edgedhara_esp32"
say() { printf '\n== %s\n' "$*"; }
stop() { printf '\nSTOPPED: %s\n' "$*"; exit 1; }

PORT=""; COUNT=0
for p in /dev/cu.usbserial* /dev/cu.wchusbserial* /dev/cu.usbmodem*; do [ -e "$p" ] && { PORT="$p"; COUNT=$((COUNT+1)); }; done
[ $COUNT -eq 0 ] && stop "I can't see the T-Beam. Plug it into this Mac and run this again."
[ $COUNT -gt 1 ] && stop "More than one USB serial device is connected. Unplug the others and run this again."

if [ ! -x "$VENV/bin/esptool.py" ]; then
  say "Installing the ESP32 loader (first time only)"
  python3 -m venv "$VENV" && "$VENV/bin/pip" install -q "esptool==4.8.1" "pyserial==3.5" || stop "The loader didn't install."
fi
TOOL() { "$VENV/bin/esptool.py" --chip esp32 --port "$PORT" --baud 460800 "$@"; }

mkdir -p "$BACKUP" "$OUT"
FILE="$BACKUP/original_flash_4MB.bin"
if [ "$1" = restore ]; then
  [ -s "$FILE" ] || stop "There is no backup to restore."
  say "Putting the original software back"; TOOL write_flash 0x0 "$FILE" || stop "Restore failed."
  say "Done. The original software is back."; exit 0
fi

if [ ! -s "$FILE" ]; then
  say "Step 1 of 2: backing up the software on the board (a few minutes)"
  TOOL flash_id | tee "$BACKUP/board_info.txt" | grep -E "Chip is|Crystal|flash size" || stop "The board didn't answer. Hold it still, check the cable and try again."
  grep -q "4MB" "$BACKUP/board_info.txt" || stop "This board doesn't report 4 MB of storage, so nothing was changed. Tell Claude."
  TOOL read_flash 0x0 0x400000 "$FILE.part" || stop "The backup didn't finish. Nothing on the board was changed."
  [ "$(wc -c < "$FILE.part" | tr -d ' ')" = 4194304 ] || stop "The backup is the wrong size. Nothing on the board was changed."
  mv "$FILE.part" "$FILE"; echo "Backup saved."
else
  say "Step 1 of 2: backup already done"
fi

N=2
for v in fast; do
  say "Step $N of 2: loading and running the test (about 15 minutes). Leave the board plugged in."
  TOOL write_flash 0x0 "firmware/measured_edge_esp32_$(cat version.txt)_$v.bin" > "/tmp/esp32_flash.log" 2>&1 || { tail -5 /tmp/esp32_flash.log; stop "Loading failed."; }
  LOG="$OUT/$(date -u +%Y%m%d-%H%M%S)_esp32_$v.log"
  caffeinate -i "$VENV/bin/python" tools/capture.py "$PORT" "$LOG" 60 || stop "The $v test didn't finish. Tell Claude: the log is saved."
  N=$((N+1))
done
say "ALL DONE. Tell Claude: esp32 done"
