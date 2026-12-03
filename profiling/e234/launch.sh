#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source ../.venv/bin/activate
export MAX_JOBS=1
host="${1:?Usage: launch.sh jetson|rpi5 [output_directory]}"
out="${2:-results/e234_${host}_$(date -u +%Y%m%dT%H%M%SZ)}"
mkdir -p "$out"
printf 'Output: %s\n' "$out"
python -u e234/run_matrix.py --host "$host" --out "$out" --execute 2>&1 | tee "$out/queue.log"
