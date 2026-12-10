# dora-isaac-sim-ucx

Apache-2.0 Dora simulator bridge for **NVIDIA Isaac Sim 6.2+** over **UCX** (+ lightweight loopback UDP sidecar), providing a drop-in external package for **`dora-moveit`** (`arm_controller_contract` 1.2 / `arm-exec/2`), **`dora-nav`** (`chassis_contract` 1.3 / `SENSOR_CONTRACT`), **`dora-pose-tree`** (`DPT1`), and **`arp-sdk`** (`robot-gateway` `RobotPack` / `robot-exec/2`) with **zero core edits** to any of those repositories.

## Positioning (2-Tier Simulation Strategy)

- **Tier 1 (CPU / ARM64 PR CI — 10–30 s):** Keep `sim2d_dora` and `dora-mujoco` for fast deterministic L1/L2 CI conformance without a GPU.
- **Tier 2 (x86_64 RTX GPU — L2.5/L3):** Use `dora-isaac-sim-ucx` on an RTX host for photorealistic dual-camera rendering (`isaac.Image` GPU-direct), RTX LiDAR raytracing, 3D PhysX mobile-manipulator dynamics, and `dora-pose-tree` live TF validation.

## Architecture

See [ARCHITECTURE.md](ARCHITECTURE.md) for a deep dive into the 5-node Tracer Mini + ReBot B601-RS pick-and-place demo, Dora components, inference & AI/VLA plug points, advantages of Dora-rs + Isaac Sim 6.2 UCX, and when NVIDIA Isaac OS is (and isn't) needed.

### Phase 1: SO-101 Arm + Gripper (`dora_isaac_sim_ucx.node`)

```text
Isaac Sim 6.2+ (nvcr.io/nvidia/isaac-sim:6.2.0.1)
  so101_ucx_robot_only.usda --port 50008
    │  UCX tags (FlatBuffers, no Holoscan 5 runtime dep):
    │    RX: isaac.JointState (0xe2e1a077), isaac.Time (0xb1ebcedf),
    │        isaac.Image (0x1018c86b, 2-stage metadata + CUDA tensor)
    │    TX: isaac.JointCommand (0x3ad708d3, file_id="IJCM")
    ▼
dora_isaac_sim_ucx.node (wire_codec + UcxTransport + IsaacSimArmBridge)
    ├── arm_joint_state, arm_status ──▶ dora-moveit (arm_gate -> planner -> arm_command)
    ├── camera_rgb, sim_clock        ──▶ perception / logging nodes
    └── arm-exec/2 (loopback UDP)    ──▶ arp-sdk robot-gateway (packs/so101-isaac-sim/)
```

### Phase 2: Tracer Mini + ReBot B601-RS Mobile Manipulator (`dora_isaac_sim_ucx.mobile_manip_node`)

```text
Isaac Sim 6.2+ (tools/isaac_sim_mobile_manip.py + scenes/generated/tracer_b601_ucx.usd)
  │  UCX port 50008 (12 DOFs: 4 wheels + 6 B601 arm + 2 parallel gripper fingers):
  │    RX: isaac.JointState, isaac.Time, isaac.Odometry (0xf688d3f5),
  │        holoscan.schema.Imu (0x59efb15f),
  │        isaac.Image (mast D415 640x480), isaac.Image.wrist (dorsal D405 640x480)
  │    TX: isaac.JointCommand ("IJCM", wheel velocities + arm/gripper positions)
  │  UDP sidecar port 50009:
  │    b"XYZI" -> chunked cloud.XYZI/v1 (360° RTX LiDAR)
  │    b"TRTH" -> pose.map_base/v1 (live PhysX sim.truth)
  │    b"DPT1" -> dora-pose-tree v1 FrameManifest + StaticBatch + DynamicBatch
  ▼
dora_isaac_sim_ucx.mobile_manip_node (IsaacSimArmBridge + ChassisController + SidecarUdpReceiver)
  ├── arm_joint_state, arm_status     ──▶ dora-moveit (b601_rs + dual-finger gripper)
  ├── chassis_state, odom, imu,       ──▶ dora-nav (chassis_contract 1.3 + SDK 1.2)
  │   lidar_cloud, sim_truth
  ├── dpt1_tf                         ──▶ dora-pose-tree (DPT1 binary wire)
  ├── camera_front_rgb, camera_wrist_rgb, sim_clock
  └── robot-exec/2 (base+arm+gripper) ──▶ arp-sdk robot-gateway (packs/tracer-b601-isaac-sim/)
```

## Key Engineering Details

1. **Zero Holoscan 5 runtime dependency:** Minimal wire-compatible `.fbs` schemas (`schemas/*.fbs`) cover `JointState`, `JointCommand` (`"IJCM"`), `Time`, `Image`, `Odometry`, and `Imu`, verified against golden binary fixtures (`tests/fixtures/*.bin`) captured directly from Isaac Sim `6.2.0.1`.
2. **UCX 1.19+ / 1.21+ compatibility:** `UcxTransport` pins `UCX_CM_USE_ALL_DEVICES=n`, enables `UCX_TLS=tcp,cuda_copy,self` for 2-stage GPU-direct cameras, primes the CUDA primary context via RMM before creating `UCXContext`, and runs a dedicated pump thread that continuously drains all active tags and replies to every `JointState` so `timeoutMs=UINT32_MAX` never deadlocks physics.
3. **PhysX drive behavior on Isaac Sim <= 6.2.1.0:**
   - Isaac Sim ignores UCX `kp`/`kd` and uses USD `DriveAPI` gains (`N·m/deg` for angular drives).
   - `IsaacSimArmBridge` uses duplicate-sample-guarded finite-difference joint velocity (`dq/dt` only when `sim_time_ns` advances), a connect-time sim-time settle window (`>= 0.75 s` sim time), optional low-speed-gated gravity-sag trim, and a constant-command braking rest lock so stops and estops hold cleanly (`< 0.003 rad`).
   - Parallel dual-finger grippers (`gripper_joint1` + `gripper_joint2`) are driven symmetrically via `gripper.mimic_joints` in `scenes/tracer_b601_joint_map.yaml`.
4. **Fail-closed safety:** Any UCX disconnect trips `estop`, emits a final `enabled=false` status, disarms the chassis, and exits cleanly. `ChassisController` implements `chassis_contract` 1.3 + SDK 1.2 source-time feedback (boot disarmed, explicit `arm`, level-sensitive `estop` where malformed payloads fail closed to `true`, `cmd_timeout_s <= 0.5`, speed clamping, `base_silent` & `upstream_lost` disarms, distinct `odom.wheel/v2`).
5. **CPU-only wire-faithful mocks (`so101_isaac_fake`, `b601_isaac_fake`):** `MockUcxTransport` round-trips real FlatBuffers (`JointCommand`, `JointState`, `Time`, `Odometry`, `Imu`) in-process so L0/L1 and `arm-exec/2` conformance run on CPU-only hosts without a GPU.

## Quickstart

### 1. Install

```bash
uv venv .venv --python 3.11
uv pip install --python .venv/bin/python -e ".[dev]"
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

# 3. Launch headless Isaac Sim 6.2+ UCX + UDP sidecar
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

### 5. Run the Full 5-Node Mobile-Manipulator Demo (`examples/tracer_b601_pick_demo/`)

Runs `isaac_mobile_manip`, `dora-moveit` `arm_gate`, `pose_tree_node` (live `DPT1`), `perception_monitor` (RTX LiDAR clearance + D415/D405 green-cube detection + PNG snapshots), and `mission_coordinator` (approach `WorkTable` → `arm_requires_still_base` disarm interlock → pre-grasp + open dual gripper → reach & grasp → lift → stow):

```bash
# CPU-only mock (no GPU required, ~12 s)
./examples/tracer_b601_pick_demo/run_demo.sh --mock

# Live Isaac Sim 6.2+ on RTX GPU (start ./tools/run_mobile_manip_sim.sh first)
./examples/tracer_b601_pick_demo/run_demo.sh
```

## Verified Results (Isaac Sim 6.2.0.1, RTX 5090, `dora-moveit` `442ff01`)

| Suite | Target / Adapter | Result | Highlights |
| --- | --- | --- | --- |
| Unit & Golden Fixtures (`pytest`) | Codecs + Mock + Chassis + Packs | **25/25 PASS** | Golden Isaac Sim 6.2.0.1 fixtures (`JointState 376 B`, `Time 32 B`, `Image meta 152 B`, `JointCommand 328 B "IJCM"`, `Odometry 456 B`, `Imu 120 B`) + `DPT1` + `dora-nav` + `chassis_contract` 1.3 + sustained `blocked` grip preload + both `arp-sdk` capability pins |
| Phase 1 SO-101 L0 / L1 / Live L2 | `so101_isaac_fake`, `so101_isaac_sim` | **9/9, 21/21, 6/6 PASS (`level: L2`)** | `boot_still: 0.0000 rad`, `reach: 0.0088 rad`, `stop: 0.54 s / 0.0026 rad`, `estop: 0.0000 rad`, `static.core_untouched` PASS |
| Phase 1 SO-101 `arm-api` & `arm-exec/2` | `so101_isaac_fake` + live `so101_isaac_sim` | **13/13, 15/15 PASS** | `move_measured: 0.0029 rad`, `gripper: 0.000`, 0 tracebacks |
| Phase 2 B601-RS L0 / L1 / Live L2 | `b601_isaac_fake`, `b601_isaac_sim` | **9/9, 21/21, 6/6 PASS (`level: L2`)** | `boot_still: 0.0001 rad`, `reach: 0.0019 rad < 0.02`, `stop: 0.0000 rad`, `estop: 0.0000 rad`, `static.core_untouched` PASS |
| Phase 2 B601-RS `arm-exec/2` | `b601_isaac_fake` + live `b601_isaac_sim` | **15/15 PASS** (both) | Live Isaac Sim: `move_measured: 0.0042 rad`, dual-finger `gripper: 0.001`, `revoke_evidence <= 0.0003 rad`, 0 tracebacks |
| Phase 2 Live Mobile-Manipulator E2E | `mobile_manip_node` (Tracer Mini + B601-RS) | **PASS** | ~34 Hz live control, chassis drove `0.296 m` (`DPT1` & `UCX Odometry` exact match), arm tracked `[0.35, 0.45, 0.25]` (`<= 0.019 rad` while driving), dual gripper symmetric (`0.0453 / 0.0449 m`), malformed `chassis_estop` stopped wheels to `0.0000 rad/s`, live `20,000`-pt RTX LiDAR, live IMU (`1g` + yaw rate), lit 640×480 D415 & D405 RGB |
| `dora-pose-tree` Rust `DPT1` Interop | `dora-pose-tree-wire` (`apply_wire_bytes`) | **PASS** | Byte-for-byte decode of `FrameManifest` + `StaticBatch` + `DynamicBatch` and multi-hop `map -> laser_frame` / `map -> wrist_d405_link` lookups in Rust `PoseTree` |
| 5-Node Mobile-Manip Pick-and-Place Demo (`examples/tracer_b601_pick_demo/`) | Mock & Live Isaac Sim `6.2.0.1` (`dora run`) | **PASS** | All 5 Dora nodes exit 0: zero-bounce approach (`base_z = 0.0650 m`), 6-DOF IK (`0.03–0.10 mm`), real PhysX friction pickup of `TargetGreen` from `(1.260, 0.000, 0.474)` → `+14.1 cm` lift → placed onto drop-zone pad at `(1.241, +0.215, 0.474)`, 3-view composite MP4 |

## `arp-sdk` Integration (`packs/`)

- `packs/so101-isaac-sim/` — arm-only `RobotPack` + `robot-exec/2` profile with offline-verified `so101` capability digest.
- `packs/tracer-b601-isaac-sim/` — combined mobile-manipulator `RobotPack` + `robot-exec/2` profile (`base` + `arm` + `gripper`, `arm_requires_still_base: true`) with offline-verified `b601_rs` capability digest.

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
