# G1-23 + Dex1-1 retail shelf demo

The scene fixes the G1 pelvis in a standing pose and drives its waist, arms, and
two Dex1-1 grippers. Two rigid-body bottles sit on the lowest shelf. The robot
can hand a bottle to a second hand or release it onto the green tray beside the
shelf. A head D435i model, two wrist D405 models, and a head-mounted IMU provide
the recording streams.

## Build and launch

Run these commands from the repository root. Use the checkout's Python
environment with the bridge, Dora Python bindings, and the UCX/CUDA dependencies
installed. The live scene needs an RTX GPU. The launcher uses
`/home/demo/isaacsim` when it contains Isaac Sim 6.2 or later and otherwise runs
the `nvcr.io/nvidia/isaac-sim:6.2.0.1` container. Override either location with
`ISAAC_SIM_ROOT` or `ISAAC_SIM_IMAGE`.

```bash
tools/run_g1_shelf_sim.sh --dry-run
tools/run_g1_shelf_sim.sh
```

The default build writes `scenes/generated/g1_shelf.usda` and
`scenes/generated/g1_shelf.meta.json`. The metadata records the PhysX DOF order
for the bridge. Use `--build-only` to export the scene or `--play` to reuse
it. When setting `--out` to a different scene, set `G1_SCENE_METADATA` in
the Dora process to the corresponding absolute metadata path. The default
UCX port is 50008. It carries joint state, IMU and joint commands. The cameras
use a second UCX listener on the next port (50009 by default), so camera frames
don't delay the control traffic. Set `ISAAC_UCX_PORT` in both terminals to use
another port. To move only the camera listener, set `ISAAC_UCX_CAMERA_PORT` (or
pass `--camera-port`) to the same value in both terminals.

The procedural model is self-contained. To import a textured model, provide a
mesh-resolved URDF for the G1 23-DOF with both Dex1-1 grippers in
`scenes/assets/g1_23_dex1.urdf`, set `G1_URDF`, or pass `--urdf PATH`.
That URDF needs the 27 driven DOF names and the camera and IMU parent link names
from `scenes/g1_23_dex1_joint_map.yaml`. Keep the URDF and its meshes in the
checkout when using the container.

## Record a pick and handover

Install `dorobot` (with its `gate` and `telemetry` extras) and `arp-sdk` in the
environment that runs the dataflow. The flow runs `dorobot.teleop.xr`
(`xr_teleop`), `dorobot.nodes.robot_gate`, arp-sdk's `zenoh_bridge_node` and the
dorobot recorder. `robot_gate` forwards XR actions to the bridge only after a
controller (Studio, or dorobot's `tools/collection/s0_smoke.py`) has claimed the
lease on its WebSocket (port 9010) and sent `robot.teleop.enable`. It reads its
Bearer token from `~/.dorobot/robot_gate.token` or `ROBOT_GATE_TOKEN`. To run
the same flow without Isaac Sim, use `examples/dataflow-g1-23-dex1-fake-record.yml`.

Start the simulator in one terminal. For a manual pick, use
`tools/run_g1_shelf_sim.sh --gui` and select the head or wrist camera in the
Isaac Sim viewport. The container GUI uses the current X11 `DISPLAY` and
`XAUTHORITY`, when set.

When the simulator reports that it is waiting on UCX, run the dataflow from a
second terminal. Use the local Dora coordinator to check the camera rates.

```bash
export PATH="$PWD/.venv/bin:$PATH"
unset PYTHONPATH
dorobot zenoh-router --listen tcp/127.0.0.1:7447 &
dora up
dora start --detach --debug --name g1-shelf examples/dataflow-g1-23-dex1-isaac-record.yml
dora topic hz --duration 5 --dataflow g1-shelf \
  isaac_g1/image_head_rgb isaac_g1/image_left_wrist_rgb isaac_g1/image_right_wrist_rgb
```

The example uses `--source mock` to exercise the stream without a headset.
Wait for all three cameras to report frames before recording. A cold RTX cache
can delay the first rendered frames while Isaac Sim compiles shaders.
For a manual pick, set the XR node's argument to `--source xr_teleoperate` and
complete headset calibration using the XR node's workflow. With the tracker
reporting `OK`, start an episode using the Studio controls or this interactive
command from the recorder environment.

```bash
python - <<'PY'
import json
import time
from uuid import uuid4

import zenoh

topic = "dorobot/g1-shelf-sim/recorder/cmd"
episode = str(uuid4())
task = "ctask_g1_shelf_demo"
steps = [
    {"step_index": 0, "label": "approach", "display": "Approach bottle", "expected_sec": 3.0},
    {"step_index": 1, "label": "grasp", "display": "Grip and lift", "expected_sec": 2.0},
    {"step_index": 2, "label": "place", "display": "Handover or place", "expected_sec": 3.0},
]

with zenoh.open(zenoh.Config()) as session, open("/dev/tty", encoding="utf-8") as tty:
    print("Press Enter to start the approach and recording.", flush=True)
    tty.readline()
    session.put(topic, json.dumps({
        "cmd": "start_episode", "task_id": task, "dataset_id": task, "episode_uuid": episode,
        "atomic_steps": steps, "abnormal": False,
    }))
    for step in steps[1:]:
        print(f"Press Enter to start {step['display']}.", flush=True)
        tty.readline()
        session.put(topic, json.dumps({
            "cmd": "mark_step", "episode_uuid": episode,
            "step_index": step["step_index"], "ts_ns": time.time_ns(),
        }))
    print("Press Enter to stop the recording.", flush=True)
    tty.readline()
    session.put(topic, json.dumps({"cmd": "stop_episode", "episode_uuid": episode}))
PY
```

1. Approach a bottle with the wrist aligned with the bottle body and the
   gripper open.
2. Mark the grasp step. Close the gripper around the bottle body and keep the
   closed command active while lifting clear of the shelf.
3. Move into handover range. Close the receiving gripper before opening the
   first, or release onto the green tray. Mark the place step when beginning
   the handover or placement. Stop the episode after release.

Review the episode in the recorder's LeRobot v3.0 output. Check
`observation.state` and `action` are 25 floats, all three named camera views are
present, and the marked steps cover the episode. To exercise tracking loss
without a headset, use the headless bridge tests. The bridge holds the measured
arm pose on invalid or expired input and keeps drive pressure on an obstructed
gripper. The XR `BOTH_PALMS_STOP` gesture latches the brake in the bridge and
in `robot_gate`. Clear it with a `rearm` on the gate's WebSocket (Studio's reset).
After an estop, stop on Grip release stays unsupported (the gate never reports it `on`)
until a new Enable (`robot.teleop.enable`): the estop retires the session's scope, and only a new scope
starts a release session again. Use `dora stop g1-shelf` to stop the flow after recording.

## Stream contract

| Dora port | Payload |
| --- | --- |
| `action_joint` | `float32[25]` with `source_id`, `capture_monotonic_ns`, `capture_utc_ns`, `tracking_state`, and `calibration_id` |
| `joint_state` | `float32[25]` with `source_id`, `capture_monotonic_ns`, and `capture_utc_ns` |
| `imu_state` | `float32[10]` in `quat[4] + gyro[3] + accel[3]` order with `source_id`, `capture_monotonic_ns`, and `capture_utc_ns` |
| `image_head_rgb` | `head_rgb` (D435i), RGB8 |
| `image_left_wrist_rgb` | `left_wrist_rgb` (D405), RGB8 |
| `image_right_wrist_rgb` | `right_wrist_rgb` (D405), RGB8 |

The cameras use a 640 × 480 render product with a 30 Hz sensor rate and
`width`, `height`, `encoding`, and capture metadata. Isaac Sim stamps the
live measurements at their producers in UTC. The bridge derives the
corresponding monotonic times from its local clock offset. The simulated IMU uses
an XYZW quaternion, gyroscope in rad/s, and accelerometer in m/s². The joint
map defines the exact order. The bridge holds positions 0–11 at their initial
standing values, drives waist and arm positions 12–22, and converts the two
Dex1-1 values at 23–24 from normalized closure to symmetric jaw travel.
A gripper value of `0.0` is fully open and `1.0` is fully closed.

## Verify headless and live

Run the full headless suite from the repository root.

```bash
env -u PYTHONPATH "$PWD/.venv/bin/pytest" -v
```

To run the same recording flow with synthetic data, change the bridge's
`--backend ucx` argument to `--backend fake`. The XR mock can exercise the
flow without Isaac Sim or a GPU. To verify the live USD build, joint motion,
and all five sensor streams over UCX, run the optional RTX test.

```bash
G1_RUN_LIVE_SMOKE=1 env -u PYTHONPATH "$PWD/.venv/bin/pytest" -v \
  tests/test_g1_23_dex1_usd_builder.py
```
