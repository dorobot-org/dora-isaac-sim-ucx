#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$root"
sim_root="${ISAAC_SIM_ROOT:-/home/demo/isaacsim}"
image="${ISAAC_SIM_IMAGE:-nvcr.io/nvidia/isaac-sim:6.2.0.1}"
builder="$root/tools/build_g1_23_dex1_usd.py"
mode=(--build-and-play)
gui=false
for arg in "$@"; do
  case "$arg" in
    --dry-run|--help|-h)
      exec "${G1_DRY_RUN_PYTHON:-$root/.venv/bin/python}" "$builder" "$@"
      ;;
    --build-only|--play|--build-and-play) mode=() ;;
    --gui) gui=true ;;
  esac
done

# UCX ActionGraph support starts in Isaac Sim 6.2.
if [[ -x "$sim_root/python.sh" && -r "$sim_root/VERSION" ]]; then
  IFS=. read -r major minor _ <<< "$(cat "$sim_root/VERSION")"
  if (( major > 6 || (major == 6 && minor >= 2) )); then
    exec "$sim_root/python.sh" "$builder" "${mode[@]}" "$@"
  fi
fi

cache="$root/.isaac-sim-cache/g1-shelf"
mkdir -p "$cache"/{cache,config,data,logs,kit-cache,user-data}
display_args=()
if "$gui"; then
  if [[ -z "${DISPLAY:-}" ]]; then
    echo "Isaac Sim --gui requires an X11 DISPLAY." >&2
    exit 2
  fi
  display_args=(--env DISPLAY --volume /tmp/.X11-unix:/tmp/.X11-unix:ro)
  if [[ -n "${XAUTHORITY:-}" && -r "$XAUTHORITY" ]]; then
    display_args+=(--env XAUTHORITY=/tmp/isaac-xauth --volume "$XAUTHORITY:/tmp/isaac-xauth:ro")
  fi
fi
# Mount the checkout at the same path so --out and relative URDF assets work in both runtimes.
exec docker run --rm --init --network host --entrypoint "" --gpus all \
  --user "$(id -u):1234" --volume /etc/passwd:/etc/passwd:ro \
  --env ACCEPT_EULA=Y --env OMNI_ENV_PRIVACY_CONSENT=Y --env NVIDIA_DRIVER_CAPABILITIES=all \
  --env XDG_CACHE_HOME=/isaac-sim/.cache --env XDG_CONFIG_HOME=/isaac-sim/.config \
  --env XDG_DATA_HOME=/isaac-sim/.local/share \
  --env ISAAC_UCX_PORT --env ISAAC_UCX_CAMERA_PORT --env G1_URDF \
  --volume "$cache/cache:/isaac-sim/.cache:rw" \
  --volume "$cache/config:/isaac-sim/.config:rw" \
  --volume "$cache/user-data:/isaac-sim/.local/share:rw" \
  --volume "$cache/kit-cache:/isaac-sim/kit/cache:rw" \
  --volume "$cache/data:/isaac-sim/kit/data:rw" \
  --volume "$cache/logs:/isaac-sim/kit/logs:rw" \
  --volume "$root:$root:rw" --workdir "$root" \
  "${display_args[@]}" \
  "$image" /isaac-sim/python.sh "$builder" "${mode[@]}" "$@"
