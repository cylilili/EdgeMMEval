#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source ../.venv/bin/activate
export MAX_JOBS=1
host="${1:?Usage: launch.sh jetson|rpi5 [output_directory]}"
out="${2:-results/e5_10ms_r3_${host}_$(date -u +%Y%m%dT%H%M%SZ)}"
mkdir -p "$out"
python -u e5_10ms_r3/run_matrix.py --host "$host" --out "$out" --rounds 3 --power-interval-ms 10 --execute 2>&1 | tee -a "$out/queue.log"
