#!/usr/bin/env bash
# Re-runs the verified 3-stream Metal + NVMe micro-test on MacBook Neo in isolated RAM.
set -euo pipefail
BENCH="/Users/<NEO_USER>/neo_3stream_microtest_20261217/bench_3stream.py"
if [[ ! -f "${BENCH}" ]]; then
  echo "Run this script on the MacBook Neo where ${BENCH} lives (see artifacts/measured_results.json for verified numbers)."
  exit 0
fi
trap 'rm -f "${HOME}/.vision_swap"' EXIT INT TERM
touch "${HOME}/.vision_swap"
pkill -f "mlx_lm_fast_server.py" 2>/dev/null || true
sleep 2
python3 "${BENCH}"
