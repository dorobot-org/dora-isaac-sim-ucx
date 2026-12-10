#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Launch Isaac Sim 6.2+ with the Tracer Mini + ReBot B601-RS mobile-manipulator scene.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${ISAAC_SIM_IMAGE:-nvcr.io/nvidia/isaac-sim:6.2.0.1}"
CACHE_ROOT="${ISAAC_SIM_CACHE_ROOT:-$REPO_ROOT/../.isaac-sim-cache}"
SCENE_REL="${ISAAC_SIM_SCENE:-scenes/generated/tracer_b601_ucx.usd}"
PORT="${ISAAC_UCX_PORT:-50008}"
SIDECAR_PORT="${ISAAC_SIDECAR_PORT:-50009}"

mkdir -p \
  "$CACHE_ROOT/.cache" "$CACHE_ROOT/.config" "$CACHE_ROOT/.nv" \
  "$CACHE_ROOT/.nvidia-omniverse" "$CACHE_ROOT/.local/share/ov" \
  "$CACHE_ROOT/kit/cache" "$CACHE_ROOT/kit/data" "$CACHE_ROOT/kit/logs"

exec docker run --rm --init --network host --entrypoint "" \
  --gpus all --env NVIDIA_DRIVER_CAPABILITIES=all \
  --env ACCEPT_EULA=Y --env PRIVACY_CONSENT=Y --env OMNI_ENV_PRIVACY_CONSENT=Y \
  --user "$(id -u):1234" --env HOME=/isaac-sim --volume /etc/passwd:/etc/passwd:ro \
  --volume "$CACHE_ROOT/.cache:/isaac-sim/.cache:rw" \
  --volume "$CACHE_ROOT/.config:/isaac-sim/.config:rw" \
  --volume "$CACHE_ROOT/.nv:/isaac-sim/.nv:rw" \
  --volume "$CACHE_ROOT/.nvidia-omniverse:/isaac-sim/.nvidia-omniverse:rw" \
  --volume "$CACHE_ROOT/.local/share/ov:/isaac-sim/.local/share/ov:rw" \
  --volume "$CACHE_ROOT/kit/cache:/isaac-sim/kit/cache:rw" \
  --volume "$CACHE_ROOT/kit/data:/isaac-sim/kit/data:rw" \
  --volume "$CACHE_ROOT/kit/logs:/isaac-sim/kit/logs:rw" \
  --volume "$REPO_ROOT:/work:rw" \
  --workdir /work \
  "$IMAGE" \
  /isaac-sim/python.sh /work/tools/isaac_sim_mobile_manip.py \
    --scene "/work/$SCENE_REL" \
    --port "$PORT" \
    --sidecar-port "$SIDECAR_PORT" \
    --headless \
    "$@"
