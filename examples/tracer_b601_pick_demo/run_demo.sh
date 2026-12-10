#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run the Tracer Mini + ReBot B601-RS mobile-manipulation demo dataflow and stop cleanly once the mission completes.
# Usage:
#   ./examples/tracer_b601_pick_demo/run_demo.sh          # live Isaac Sim 6.2+ (start ./tools/run_mobile_manip_sim.sh first)
#   ./examples/tracer_b601_pick_demo/run_demo.sh --mock   # CPU-only mock (no GPU required)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

MODE="live"
if [[ "${1:-}" == "--mock" ]]; then
  MODE="mock"
fi

if [[ "$MODE" == "mock" ]]; then
  FLOW="examples/tracer_b601_pick_demo/dataflow_mock.yml"
  WORK_DIR="work_demo_mock"
  TIMEOUT_S=35
else
  FLOW="examples/tracer_b601_pick_demo/dataflow.yml"
  WORK_DIR="work_demo"
  TIMEOUT_S=55
fi

REPORT="$WORK_DIR/mission_report.json"
rm -rf "$WORK_DIR/snapshots" "$REPORT"
mkdir -p "$WORK_DIR"

export PYTHONPATH=""
export PATH="$REPO_ROOT/.venv/bin:$PATH"

dora run "$FLOW" &
DORA_PID=$!

cleanup() {
  if kill -0 "$DORA_PID" 2>/dev/null; then
    kill -INT "$DORA_PID" 2>/dev/null || true
    wait "$DORA_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

START_S=$(date +%s)
while kill -0 "$DORA_PID" 2>/dev/null; do
  if [[ -f "$REPORT" ]]; then
    sleep 0.5
    kill -INT "$DORA_PID" 2>/dev/null || true
    break
  fi
  NOW_S=$(date +%s)
  if (( NOW_S - START_S >= TIMEOUT_S )); then
    echo "[run_demo] Timed out after ${TIMEOUT_S}s waiting for $REPORT" >&2
    kill -INT "$DORA_PID" 2>/dev/null || true
    wait "$DORA_PID" 2>/dev/null || true
    exit 1
  fi
  sleep 0.2
done

wait "$DORA_PID" || true
if [[ ! -f "$REPORT" ]]; then
  echo "[run_demo] Mission report not written: $REPORT" >&2
  exit 1
fi
cat "$REPORT"
grep -q '"status": "PASS"' "$REPORT"
