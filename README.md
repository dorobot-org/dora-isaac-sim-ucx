# dora-isaac-sim-ucx

Apache-2.0 **Dora-rs** simulator bridge for **NVIDIA Isaac Sim 6.2+** over **UCX** (+ lightweight loopback UDP sidecar), providing a drop-in external package for **`dora-moveit`** (`arm_controller_contract` 1.2 / `arm-exec/2`), **`dora-nav`** (`chassis_contract` 1.3 / `SENSOR_CONTRACT`), **`dora-pose-tree`** (`DPT1`), and **`arp-sdk`** (`robot-gateway` `RobotPack` / `robot-exec/2`) with **zero core edits** to any of those repositories.

![Tracer Mini + ReBot B601-RS real PhysX pick-and-place in Isaac Sim 6.2 RTX driven by Dora-rs](docs/assets/tracer_b601_pick_place.gif)

> **Live 5-node Dora-rs pick-and-place demo in NVIDIA Isaac Sim 6.2 RTX** (`examples/tracer_b601_pick_demo/`): Tracer Mini drives smoothly to the workbench with zero bounce (`base_z = 0.0650 m`), disarms for `arm_requires_still_base`, solves 6-DOF IK (`0.03–0.10 mm`), physically grasps and lifts a dynamic `4.8 cm` rigid-body cube `+14.1 cm` using real PhysX contact friction, and places it onto the green drop-zone pad—while streaming live **Mast D415** and **Wrist D405** RGB over GPU-direct UCX, **20,000-point 360° RTX LiDAR**, **IMU**, and **`DPT1` multi-hop TF**.

---

## How This Benefits Dora Developers

| Benefit | What It Gives You in Practice |
| --- | --- |
| **Develop & test full mobile manipulators without hardware** | Validate closed-loop navigation, 6-DOF manipulation, multi-finger contact grasping, dual cameras, and 360° LiDAR on a workstation before touching physical robots. |
| **2-tier simulation CI (CPU PRs + RTX GPU nightly)** | **Tier 1 (CPU / ARM64 PR CI, ~20 s):** Wire-faithful `MockUcxTransport` runs `dora-moveit-check` L0/L1 and `--mock` missions with no GPU. **Tier 2 (x86_64 RTX GPU):** Exact same `dataflow.yml` runs against PhysX 5 rigid-body dynamics and photorealistic RTX sensors. |
| **Single-node sim-to-real swap** | All downstream Dora nodes (`arm_gate`, `pose_tree_node`, `perception_monitor`, `mission_coordinator`, or your own VLA policy) speak canonical `dora-moveit` / `dora-nav` / `dora-pose-tree` contracts. Swap only `isaac_mobile_manip` for physical CAN/USB/Ethernet drivers to deploy on real hardware. |
| **Zero ROS 2, DDS, or Holoscan 5 runtime lock-in** | Speaks stock Isaac Sim 6.2 UCX FlatBuffers directly from lightweight Python/Rust (`schemas/*.fbs` + `ucxx`)—no Isaac OS / Holoscan SDK runtime or ROS 2 bridge required. |
| **Deterministic safety decoupled from AI policies** | Every arm/gripper command is gated through `dora-moveit`'s `arm_gate` (`arm_controller_contract` 1.2) and `chassis_contract` 1.3 fail-closed watchdogs—keeping joint limits, estop, and still-base interlocks enforced even when plugging in VLA policies (GR00T N1, OpenVLA, Pi0, ACT, Diffusion Policy). |

---

## Example Demo Architecture (`examples/tracer_b601_pick_demo/`)

See [ARCHITECTURE.md](ARCHITECTURE.md) for the full technical deep dive—including every Dora node, classical vs. AI/VLA inference plug points, and when NVIDIA Isaac OS is (and isn't) needed.

```mermaid
flowchart LR
    subgraph SIM["NVIDIA Isaac Sim 6.2+ (RTX GPU Container)"]
        PHYSX["PhysX 5 Articulation (200 Hz)<br/>4 Wheels + 6-DOF B601-RS + 2 Parallel Jaws<br/>Dynamic Tabletop Cubes"]
        SENS["RTX Sensors<br/>Mast D415 + Wrist D405 (640x480)<br/>360° RTX LiDAR + IMU"]
        OG["ActionGraph (isaacsim.ucx.nodes)<br/>UCX Port 50008"]
        SC["UDP Sidecar (isaac_sim_mobile_manip.py)<br/>UDP Port 50009 (Read-Only usdrt Fabric)"]
        PHYSX --- OG
        SENS --- OG
        PHYSX --- SC
        SENS --- SC
    end

    subgraph DORA["Dora-rs Dataflow (dataflow.yml — swap 1 node for real hardware or --mock)"]
        BRIDGE["1. isaac_mobile_manip<br/>UCX + Sidecar Bridge (50 Hz)"]
        GATE["2. arm_gate<br/>dora-moveit Safety Gate (20 Hz)"]
        PT["3. pose_tree_node<br/>Live DPT1 SE(3) Pose Tree"]
        PERC["4. perception_monitor<br/>RGB Target + LiDAR Clearance + IMU"]
        COORD["5. mission_coordinator<br/>Pick-and-Place FSM + 6-DOF IK<br/>(or drop-in VLA Policy)"]
    end

    OG <-->|"UCX FlatBuffers<br/>JointState, JointCommand (IJCM),<br/>Time, Odometry, Imu, Image x2"| BRIDGE
    SC -->|"Loopback UDP<br/>XYZI LiDAR, TRTH Pose, DPT1 TF"| BRIDGE

    BRIDGE -->|"arm_status"| GATE
    GATE -->|"joint_setpoint, end_effector,<br/>stop, estop, release"| BRIDGE

    BRIDGE -->|"dpt1_tf"| PT
    PT -->|"tf_summary"| COORD

    BRIDGE -->|"camera_front_rgb, camera_wrist_rgb,<br/>lidar_cloud, imu"| PERC
    PERC -->|"perception_status"| COORD

    BRIDGE -->|"arm_joint_state, chassis_state,<br/>sim_truth, odom"| COORD
    COORD -->|"setpoint_in, end_effector_in,<br/>stop/estop/release_request"| GATE
    COORD -->|"cmd_vel, arm, chassis_estop"| BRIDGE
```

### Supported Bridge Modes

- **Phase 1 — Arm + Gripper (`dora_isaac_sim_ucx.node`):** Connects stock `scenes/so101_ucx_robot_only.usda` (SO-101) or any arm-only UCX scene to `dora-moveit` (`arm_joint_state`, `arm_status`, `camera_rgb`, `sim_clock`) and `arp-sdk` (`packs/so101-isaac-sim/`).
- **Phase 2 — Mobile Manipulator (`dora_isaac_sim_ucx.mobile_manip_node`):** Connects unified 12-DOF Tracer Mini + ReBot B601-RS + dual-finger parallel gripper + Mast D415 + Wrist D405 + RTX LiDAR + IMU + `DPT1` TF to `dora-moveit`, `dora-nav`, `dora-pose-tree`, and `arp-sdk` (`packs/tracer-b601-isaac-sim/`).

---

## Key Engineering Details

1. **Zero Holoscan 5 runtime dependency:** Minimal wire-compatible `.fbs` schemas (`schemas/*.fbs`) cover `JointState`, `JointCommand` (`"IJCM"`), `Time`, `Image`, `Odometry`, and `Imu`, verified against golden binary fixtures (`tests/fixtures/*.bin`) captured directly from Isaac Sim `6.2.0.1`.
2. **UCX 1.19+ / 1.21+ compatibility:** `UcxTransport` pins `UCX_CM_USE_ALL_DEVICES=n`, enables `UCX_TLS=tcp,cuda_copy,self` for 2-stage GPU-direct cameras, primes the CUDA primary context via RMM before creating `UCXContext`, and runs a dedicated pump thread that continuously drains all active tags and replies to every `JointState` so `timeoutMs=UINT32_MAX` never deadlocks physics.
3. **PhysX 5 fidelity on Isaac Sim 6.2+:**
   - USD `DriveAPI("angular")` stiffness/damping are authored in `N·m/deg` and `N·m·s/deg` (critically damped wheel drives `0.35 N·m·s/deg`, arm base `120/6`, wrist `30/1.6`, linear gripper `400/22`).
   - `SidecarPublisher` reads live transforms strictly read-only via `usdrt` Fabric matrices (never mutating `xformOpOrder` on live articulation links).
   - `IsaacSimArmBridge` uses duplicate-sample-guarded finite-difference velocity (`dq/dt`), sustained holding preload when `GripperCore` enters `"blocked"` state on a grasped object, symmetric dual-finger `mimic_joints`, and a constant-command braking rest lock so stops and estops hold to `< 0.001 rad`.
4. **Fail-closed safety:** Any UCX disconnect trips `estop`, emits a final `enabled=false` status, disarms the chassis, and exits cleanly. `ChassisController` implements `chassis_contract` 1.3 + SDK 1.2 source-time feedback (boot disarmed, explicit `arm`, level-sensitive `estop` where malformed payloads fail closed to `true`, `cmd_timeout_s <= 0.5`, speed clamping, `base_silent` & `upstream_lost` disarms, distinct `odom.wheel/v2`).
5. **CPU-only wire-faithful mocks (`so101_isaac_fake`, `b601_isaac_fake`):** `MockUcxTransport` round-trips real FlatBuffers (`JointCommand`, `JointState`, `Time`, `Odometry`, `Imu`) in-process so L0/L1, `arm-exec/2`, and `--mock` demo flows run on CPU-only hosts without a GPU.

---

## Quickstart

### 1. Install

```bash
uv venv .venv --python 3.11
uv pip install --python .venv/bin/python -e ".[dev,demo]"
# On an x86_64 CUDA 13 host for live Isaac Sim UCX:
uv pip install --python .venv/bin/python -e ".[ucx]"
# Install dora-moveit and dora-rs matching your dora CLI version.
```

### 2. Run Unit & Golden Fixture Tests

```bash
PYTHONPATH="" .venv/bin/pytest -v
```

### 3. Build & Launch the Phase 2 Mobile-Manipulator USD Scene (Local CAD URDFs)

Vendor CAD STL meshes are kept out of git; build the local USD scene from your Tracer Mini and ReBot B601-RS URDF directories:

```bash
# 1. Merge Tracer Mini + ReBot B601-RS URDFs and copy local STL meshes into git-ignored scenes/generated/
.venv/bin/python tools/merge_tracer_b601_urdf.py \
  --tracer-dir /path/to/tracer_mini_description \
  --b601-dir /path/to/rebotarm_bringup/description \
  --out-dir scenes/generated/urdf_bundle

# 2. Import URDF into Isaac Sim 6.2+ and author PhysX drives, D415/D405 cameras, RTX LiDAR, IMU & UCX ActionGraph
docker run --rm --init --network host --entrypoint "" --gpus all \
  --env NVIDIA_DRIVER_CAPABILITIES=all --env ACCEPT_EULA=Y --env PRIVACY_CONSENT=Y \
  --user "$(id -u):1234" --env HOME=/isaac-sim --volume /etc/passwd:/etc/passwd:ro \
  --volume "$PWD:/work:rw" --workdir /work \
  nvcr.io/nvidia/isaac-sim:6.2.0.1 \
  /isaac-sim/python.sh /work/tools/build_tracer_b601_usd.py \
    --urdf /work/scenes/generated/urdf_bundle/tracer_b601_rs.urdf \
    --out /work/scenes/generated/tracer_b601_ucx.usd

# 3. Launch headless Isaac Sim 6.2+ UCX + UDP sidecar (add --record-dir /work/work_demo/overview_seq to record video)
./tools/run_mobile_manip_sim.sh --substeps 4 --render-every 5 --lidar-max-points 20000
```

### 4. Run `dora-moveit-check` Conformance Suites

```bash
# Phase 1 (SO-101) — L0 + L1 (CPU mock) or --level 2 (live Isaac Sim)
PYTHONPATH="" .venv/bin/dora-moveit-check check --package . --arm so101 --level 1 --workspace ./work

# Phase 2 (ReBot B601-RS on Tracer Mini) — L0 + L1 + Live L2 (against running Isaac Sim 6.2.0.1)
PYTHONPATH="" .venv/bin/dora-moveit-check check --package . --arm b601_rs --level 2 --workspace ./work

# arm-exec/2 (managed mode, all 15 steps incl. dual-finger gripper & settle-stop)
PYTHONPATH="" .venv/bin/dora-moveit-check arm-exec --package . --arm b601_rs --workspace ./work \
  --health-ttl-ns 2000000000 --lease-ttl-ns 5000000000
```

### 5. Run the 5-Node Mobile-Manipulator Pick-and-Place Demo (`examples/tracer_b601_pick_demo/`)

```bash
# CPU-only mock (no GPU required, ~21 s)
./examples/tracer_b601_pick_demo/run_demo.sh --mock

# Live Isaac Sim 6.2+ on RTX GPU (start ./tools/run_mobile_manip_sim.sh first)
./examples/tracer_b601_pick_demo/run_demo.sh

# Optional: stitch 3-view composite MP4 (Overview + Mast D415 + Wrist D405)
./examples/tracer_b601_pick_demo/encode_video.sh work_demo/tracer_b601_demo.mp4
```

### 6. Run the Tier A/B Edge & Cloud VLA Testbed (`examples/tracer_b601_vla_demo/`)

Validates dual-rate async VLA inference (`dora_isaac_sim_ucx.vla_chunk.ActionChunkHandler` + `vla_client_node` + `action_chunk_executor`) for [`dorobot-org/arp-sdk#8`](https://github.com/dorobot-org/arp-sdk/issues/8) with Echo Monotonic Timestamp latency compensation, `control_epoch` fencing, cosine chunk-boundary blending, and rate-limited `CLOUD_CHUNK_TIMEOUT` Safe-Hold:

```bash
# CPU-only CI mocks (Tier A edge, Tier B 200 ms +/- 30 ms cloud + stale epoch, mid-lift outage)
./examples/tracer_b601_vla_demo/run_vla_demo.sh --mock --tier a
./examples/tracer_b601_vla_demo/run_vla_demo.sh --mock --tier b
./examples/tracer_b601_vla_demo/run_vla_demo.sh --mock --fault timeout

# Live Isaac Sim 6.2+ on RTX GPU (start ./tools/run_mobile_manip_sim.sh first; add --randomize-cubes for multi-trial eval)
./examples/tracer_b601_vla_demo/run_vla_demo.sh --tier a
./examples/tracer_b601_vla_demo/run_vla_demo.sh --tier b
./examples/tracer_b601_vla_demo/run_vla_demo.sh --fault timeout
```

---

## Verified Results (Isaac Sim 6.2.0.1, RTX 5090)

| Suite | Target / Adapter | Result | Highlights |
| --- | --- | --- | --- |
| Unit & Golden Fixtures (`pytest`) | Codecs + Mock + Chassis + VLA Chunk + Packs | **30/30 PASS** | Golden Isaac Sim 6.2.0.1 fixtures (`JointState 376 B`, `Time 32 B`, `Image meta 152 B`, `JointCommand 328 B "IJCM"`, `Odometry 456 B`, `Imu 120 B`) + `DPT1` + `dora-nav` + `chassis_contract` 1.3 + sustained `blocked` grip preload + `ActionChunkHandler` (Echo Monotonic Timestamp, fencing, blending, Safe-Hold) + both `arp-sdk` capability pins |
| Phase 1 SO-101 L0 / L1 / Live L2 | `so101_isaac_fake`, `so101_isaac_sim` | **9/9, 21/21, 6/6 PASS (`level: L2`)** | `boot_still: 0.0000 rad`, `reach: 0.0088 rad`, `stop: 0.54 s / 0.0026 rad`, `estop: 0.0000 rad`, `static.core_untouched` PASS |
| Phase 1 SO-101 `arm-api` & `arm-exec/2` | `so101_isaac_fake` + live `so101_isaac_sim` | **13/13, 15/15 PASS** | `move_measured: 0.0029 rad`, `gripper: 0.000`, 0 tracebacks |
| Phase 2 B601-RS L0 / L1 / Live L2 | `b601_isaac_fake`, `b601_isaac_sim` | **9/9, 21/21, 6/6 PASS (`level: L2`)** | `boot_still: 0.0001 rad`, `reach: 0.0019 rad < 0.02`, `stop: 0.0000 rad`, `estop: 0.0000 rad`, `static.core_untouched` PASS |
| Phase 2 B601-RS `arm-exec/2` | `b601_isaac_fake` + live `b601_isaac_sim` | **15/15 PASS** (both) | Live Isaac Sim: `move_measured: 0.0042 rad`, dual-finger `gripper: 0.001`, `revoke_evidence <= 0.0003 rad`, 0 tracebacks |
| `dora-pose-tree` Rust `DPT1` Interop | `dora-pose-tree-wire` (`apply_wire_bytes`) | **PASS** | Byte-for-byte decode of `FrameManifest` + `StaticBatch` + `DynamicBatch` and multi-hop `map -> laser_frame` / `map -> wrist_d405_link` lookups in Rust `PoseTree` |
| 5-Node Mobile-Manip Pick-and-Place Demo (`examples/tracer_b601_pick_demo/`) | Mock & Live Isaac Sim `6.2.0.1` (`dora run`) | **PASS** | All 5 Dora nodes exit 0: zero-bounce approach (`base_z = 0.0650 m`), 6-DOF IK (`0.03–0.10 mm`), real PhysX friction pickup of `TargetGreen` from `(1.260, 0.000, 0.474)` → `+14.1 cm` lift → placed onto drop-zone pad at `(1.241, +0.215, 0.474)`, 3-view composite MP4 & GIF |
| Tier A/B Edge & Cloud VLA Testbed (`examples/tracer_b601_vla_demo/`) | Mock & Live Isaac Sim `6.2.0.1` (`dora run`) | **6/6 PASS** (3 mock + 3 live RTX) | Live RTX Tier A: `max_lift_z = 0.6151 m`, `place_error = 3.5 mm`, `max_step = 0.0256 rad`; Live RTX Tier B (`400.6 ms` avg / `527.5 ms` p95 end-to-end latency, 16 stale-epoch chunks fenced): `max_lift_z = 0.6205 m`, `place_error = 5.5 mm`, `max_step = 0.0250 rad`; Live RTX mid-lift outage: `CLOUD_CHUNK_TIMEOUT` Safe-Hold holds cube mid-air at `z = 0.6095 m` with `0.00004 rad` post-settle drift |

## `arp-sdk` Integration (`packs/`)

- `packs/so101-isaac-sim/` — arm-only `RobotPack` + `robot-exec/2` profile with offline-verified `so101` capability digest.
- `packs/tracer-b601-isaac-sim/` — combined mobile-manipulator `RobotPack` + `robot-exec/2` profile (`base` + `arm` + `gripper`, `arm_requires_still_base: true`) with offline-verified `b601_rs` capability digest.

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
