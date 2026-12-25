#!/usr/bin/env bash
# One-time setup on a fresh Raspberry Pi OS (64-bit) benchmark SD card.
# Run from the 03_bench folder:  bash scripts/setup_pi.sh
set -euo pipefail

sudo apt-get update
sudo apt-get install -y python3-venv python3-pip git

python3 -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

echo "Setup done. Activate with:  source .venv/bin/activate"
echo "Smoke test:  python -m bench.run configs/smoke_dummy.json --board pi5 --cooling active-cooler"
