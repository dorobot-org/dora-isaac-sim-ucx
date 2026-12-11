#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# End-to-end Tier A/B Edge & Cloud VLA test harness for dorobot-org/arp-sdk#8.
#
# Usage:
#   ./examples/tracer_b601_vla_demo/run_vla_demo.sh --mock --tier a          # CPU CI, 20 ms local edge
#   ./examples/tracer_b601_vla_demo/run_vla_demo.sh --mock --tier b          # CPU CI, 200 ms +/- 30 ms cloud + stale epoch
#   ./examples/tracer_b601_vla_demo/run_vla_demo.sh --mock --fault timeout   # CPU CI, mid-lift CLOUD_CHUNK_TIMEOUT Safe-Hold
#   ./examples/tracer_b601_vla_demo/run_vla_demo.sh --tier a                 # Live Isaac Sim 6.2 RTX (Tier A)
#   ./examples/tracer_b601_vla_demo/run_vla_demo.sh --tier b                 # Live Isaac Sim 6.2 RTX (Tier B Cloud)
#   ./examples/tracer_b601_vla_demo/run_vla_demo.sh --fault timeout          # Live Isaac Sim 6.2 RTX mid-lift outage
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

MODE="live"
TIER="a"
FAULT="none"
PORT="${VLA_SERVER_PORT:-18765}"
REMOTE_ENDPOINT=""
ARM_ONLY=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mock) MODE="mock"; shift ;;
    --arm-only) ARM_ONLY=1; shift ;;
    --tier) TIER="$2"; shift 2 ;;
    --fault) FAULT="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --endpoint) REMOTE_ENDPOINT="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

export PYTHONPATH=""
export PATH="$REPO_ROOT/.venv/bin:$PATH"

LATENCY_MS=20
JITTER_MS=5
HORIZON=32
STALE_EVERY=0
DROP_ARGS=()
EXPECT_SAFE_HOLD=0
CLOUD_TIMEOUT_MS=900

if [[ "$TIER" == "b" ]]; then
  LATENCY_MS=200
  JITTER_MS=30
  HORIZON=48
  STALE_EVERY=6
  CLOUD_TIMEOUT_MS=1100
fi

if [[ "$FAULT" == "timeout" ]]; then
  TIER="b"
  LATENCY_MS=180
  JITTER_MS=25
  HORIZON=48
  DROP_ARGS=(--drop-after-s 7.5)
  EXPECT_SAFE_HOLD=1
  CLOUD_TIMEOUT_MS=650
fi

if [[ "$ARM_ONLY" == "1" ]]; then
  FLOW="examples/tracer_b601_vla_demo/dataflow_b601_arm_only.yml"
  WORK_DIR="work_vla_armonly_${TIER}_${FAULT}"
  TIMEOUT_S=55
elif [[ "$MODE" == "mock" ]]; then
  FLOW="examples/tracer_b601_vla_demo/dataflow_mock.yml"
  WORK_DIR="work_vla_mock_${TIER}_${FAULT}"
  TIMEOUT_S=55
else
  FLOW="examples/tracer_b601_vla_demo/dataflow.yml"
  WORK_DIR="work_vla_${TIER}_${FAULT}"
  TIMEOUT_S=75
fi

mkdir -p "$WORK_DIR"
REPORT="$REPO_ROOT/$WORK_DIR/vla_report.json"
rm -f "$REPORT"

SRV_PID=""
DORA_PID=""
cleanup() {
  if [[ -n "$DORA_PID" ]] && kill -0 "$DORA_PID" 2>/dev/null; then
    kill -INT "$DORA_PID" 2>/dev/null || true
    wait "$DORA_PID" 2>/dev/null || true
  fi
  if [[ -n "$SRV_PID" ]] && kill -0 "$SRV_PID" 2>/dev/null; then
    kill -TERM "$SRV_PID" 2>/dev/null || true
    wait "$SRV_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

if [[ -z "$REMOTE_ENDPOINT" ]]; then
  # Start local stateless VLA chunk server
  PROFILE="pick_place"
  [[ "$ARM_ONLY" == "1" ]] && PROFILE="bench"
  .venv/bin/python examples/tracer_b601_vla_demo/vla_chunk_server.py \
    --port "$PORT" \
    --profile "$PROFILE" \
    --tier "$TIER" \
    --latency-ms "$LATENCY_MS" \
    --jitter-ms "$JITTER_MS" \
    --horizon "$HORIZON" \
    --inject-stale-epoch-every "$STALE_EVERY" \
    "${DROP_ARGS[@]}" &
  SRV_PID=$!

  # Wait for HTTP /health ready (fail fast if server exited)
  READY=0
  for _ in $(seq 1 30); do
    if ! kill -0 "$SRV_PID" 2>/dev/null; then
      echo "[run_vla_demo] vla_chunk_server exited early on port $PORT" >&2
      exit 1
    fi
    if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
      READY=1
      break
    fi
    sleep 0.1
  done
  if [[ "$READY" != "1" ]]; then
    echo "[run_vla_demo] vla_chunk_server failed health check on port $PORT" >&2
    exit 1
  fi
  export VLA_ENDPOINT_URL="http://127.0.0.1:${PORT}/predict_chunk"
else
  export VLA_ENDPOINT_URL="$REMOTE_ENDPOINT"
fi

export VLA_TIER="$TIER"
export VLA_ARM_ONLY="$ARM_ONLY"
export VLA_EXPECT_SAFE_HOLD="$EXPECT_SAFE_HOLD"
export VLA_CLOUD_TIMEOUT_MS="$CLOUD_TIMEOUT_MS"
export VLA_REPORT_PATH="$REPORT"
export VLA_TIMEOUT_S="$((TIMEOUT_S - 5))"

dora run "$FLOW" &
DORA_PID=$!

START_S=$(date +%s)
while kill -0 "$DORA_PID" 2>/dev/null; do
  if [[ -f "$REPORT" ]]; then
    sleep 0.5
    kill -INT "$DORA_PID" 2>/dev/null || true
    break
  fi
  NOW_S=$(date +%s)
  if (( NOW_S - START_S >= TIMEOUT_S )); then
    echo "[run_vla_demo] Timed out after ${TIMEOUT_S}s waiting for $REPORT" >&2
    kill -INT "$DORA_PID" 2>/dev/null || true
    wait "$DORA_PID" 2>/dev/null || true
    exit 1
  fi
  sleep 0.2
done

wait "$DORA_PID" || true
if [[ ! -f "$REPORT" ]]; then
  echo "[run_vla_demo] Report not written: $REPORT" >&2
  exit 1
fi
cat "$REPORT"
grep -q '"status": "PASS"' "$REPORT"
