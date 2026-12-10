# dora-isaac-sim-ucx

Apache-2.0 Dora simulator bridge for **NVIDIA Isaac Sim 6.2+** over **UCX**, providing a drop-in external package for **`dora-moveit`** (`arm_controller_contract` 1.2 / `arm-exec/2`) and **`arp-sdk`** (`robot-gateway` `RobotPack`) with **zero core edits** to either codebase.

## Positioning (2-Tier Simulation Strategy)

- **Tier 1 (CPU / ARM64 PR CI — 10–30 s):** Keep `sim2d_dora` and `dora-mujoco` for fast deterministic L1/L2 CI conformance without a GPU.
- **Tier 2 (x86_64 RTX GPU — L2.5/L3):** Use `dora-isaac-sim-ucx` on an RTX host for photorealistic camera rendering (`isaac.Image` GPU-direct), 3D PhysX articulation dynamics, and mobile-manipulator validation.

## Architecture

```text
Isaac Sim 6.2+ (nvcr.io/nvidia/isaac-sim:6.2.0.1)
  isaac_sim_ucx.py --scene so101_ucx_robot_only.usda --port 50008
    │  UCX tags (FlatBuffers, no Holoscan 5 runtime dep):
    │    RX: isaac.JointState (0xe2e1a077), isaac.Time (0xb1ebcedf),
    │        isaac.Image (0x1018c86b, 2-stage metadata + CUDA tensor)
    │    TX: isaac.JointCommand (0x3ad708d3, file_id="IJCM")
    ▼
dora-isaac-sim-ucx (Python node: wire_codec + UcxTransport + IsaacSimArmBridge)
  • Dedicated UCX pump thread: continuous hold/setpoint reply on every JointState
    (prevents UCXSubscribeJointCommand timeoutMs=UINT32_MAX deadlock)
  • Drop-oldest GPU-direct camera drain (decouples camera FPS from control rate)
  • SetpointAdapterCore + GripperCore + velocity/accel DriveProfile
  • Velocity-gated static gravity-sag trim + constant-command braking rest lock
  • Host CLOCK_MONOTONIC SourceStamper + monotonic seq + fail-closed disconnect
    │
    ├── arm_joint_state, arm_status ──▶ dora-moveit (arm_gate -> planner -> arm_command)
    ├── camera_rgb, sim_clock        ──▶ perception / logging nodes
    └── arm-exec/2 (loopback UDP)    ──▶ arp-sdk robot-gateway (packs/so101-isaac-sim/)
```

## Key Engineering Details

1. **Zero Holoscan 5 runtime dependency:** Minimal wire-compatible `.fbs` schemas are vendored in `schemas/`, verified against golden binary fixtures (`tests/fixtures/*.bin`) captured directly from Isaac Sim `6.2.0.1`.
2. **UCX 1.19+ compatibility:** `UcxTransport` pins `UCX_CM_USE_ALL_DEVICES=n`, enables `UCX_TLS=tcp,cuda_copy,self` for 2-stage GPU-direct `isaac.Image`, and primes the CUDA primary context via RMM before constructing `UCXContext`.
3. **PhysX drive behavior on Isaac Sim <= 6.2.1.0:**
   - Isaac Sim ignores UCX `kp`/`kd` and uses USD articulation drive gains.
   - Implicit PhysX drives report non-zero unconstrained velocity bias at rest and exhibit ~0.03 rad static gravity sag on soft joints. `IsaacSimArmBridge` uses finite-difference joint velocity (`dq/dt`), a connect-time static equilibrium settle window, a low-speed-gated gravity-sag integral trim, and a constant-command braking rest lock so stops and estops hold to `< 0.003 rad`.
4. **Fail-closed disconnect:** Isaac Sim binds one UCX client per port and resets the USD stage on disconnect. Any UCX disconnect immediately trips `estop`, emits a final `enabled=false` status, and exits the node cleanly.
5. **CPU-only wire-faithful mock (`so101_isaac_fake`):** `MockUcxTransport` encodes and decodes real `isaac.JointCommand` (`"IJCM"`) and `isaac.JointState` FlatBuffers on every physics tick so L1 and `arm-exec/2` conformance run without a GPU.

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
.venv/bin/pytest -v
```

### 3. Boot Isaac Sim 6.2.0.1 (SO-101 Scene)

```bash
./isaac_sim run -y \
  --cache-root /path/to/isaac-sim-cache \
  --scene /path/to/dora-isaac-sim-ucx/scenes/so101_ucx_robot_only.usda \
  -- --port 50008
```

### 4. Run `dora-moveit-check` Conformance Suites

```bash
# L0 + L1 (CPU-only wire-faithful mock, incl. gripper + A9.source_stamps)
dora-moveit-check check --package . --arm so101 --level 1 --workspace ./work

# L0 + L1 + Live L2 (against running Isaac Sim 6.2.0.1 on port 50008)
dora-moveit-check check --package . --arm so101 --level 2 --workspace ./work

# Live arm-api (against running Isaac Sim 6.2.0.1 + fake)
dora-moveit-check arm-api --package . --arm so101 --workspace ./work

# arm-exec/2 (managed mode, all 15 steps incl. gripper & settle-stop)
dora-moveit-check arm-exec --package . --arm so101 --workspace ./work \
  --health-ttl-ns 2000000000 --lease-ttl-ns 5000000000
```

## Verified Results (Isaac Sim 6.2.0.1, RTX 5090, `dora-moveit` `442ff01`)

| Suite | Adapter | Result | Highlights |
| --- | --- | --- | --- |
| Unit & Golden Fixtures (`pytest`) | Codec + Mock + Pack | **16/16 PASS** | Exact wire fixtures (`376 B` JointState, `32 B` Time, `152 B` Image meta, `328 B` `"IJCM"` JointCommand) + offline `arp-sdk` capability pin match |
| L0 Static Checks | `so101_isaac_fake`, `so101_isaac_sim` | **9/9 PASS** | Manifest 1.2, safety wiring, `static.core_untouched` PASS |
| L1 Conformance | `so101_isaac_fake` | **21/21 PASS** (1 mode SKIP) | `A1`–`A9` (2,562 stamped states) + `E1`–`E4` gripper checks |
| Live L2 Conformance | `so101_isaac_sim` (Isaac Sim 6.2.0.1) | **6/6 PASS (`level: L2`)** | `boot_still: 0.0000 rad`, `reach: 0.0088 rad < 0.02` (5 targets), `stop: 0.54 s / 0.0026 rad`, `estop: 0.0000 rad`, 0 tracebacks |
| Live `arm-api` | `so101_isaac_sim` + `so101_isaac_fake` | **13/13 PASS** | `move_named up: 0.0058 rad`, `stop_mid_move`, `estop_app_port`, `gripper_open`/`gripper_close` |
| `arm-exec/2` | `so101_isaac_fake` | **15/15 PASS** | Full `describe` → `revoke`/`evidence` → `rearm` → `move_measured` → `gripper` → `retire` (`settle-stop`) → `cancel` → `lease_lapse` → `health_lapse` → `operator_estop` |
| Live `arm-exec/2` | `so101_isaac_sim` (Isaac Sim 6.2.0.1) | **15/15 PASS** | `revoke_evidence: 0.0000 rad`, `move_measured: 0.0029 rad`, `gripper: 0.000`, `settle_after_success`, 0 tracebacks |
| Live Camera + Clock E2E | `so101_isaac_sim` (Isaac Sim 6.2.0.1) | **PASS** | `640x480 rgb8` (`921600 B`, GPU-direct 2-stage), 25 frames / 80 control ticks in 1.70 s, max inter-state delta `47.5 ms` (`< 500 ms` `arp-sdk` budget) |

## `arp-sdk` Integration (`packs/so101-isaac-sim/`)

`packs/so101-isaac-sim/` provides an Apache-2.0 `RobotPack` (`pack.yaml`) and an arm-only `robot-exec/2` execution profile (`execution.yaml`) with the offline-computed `arm_api` capability digest for `arms/so101.arm.yaml`. `robot-gateway` connects directly to `dora-moveit`'s `arm_command` (`arm-exec/2`) loopback endpoint with zero modifications to `arp-sdk`.

## Roadmap (Phase 2)

- Mobile-manipulator USD scene (`Tracer Mini + ReBot B601 + D415 + D405 + RTX LiDAR`) using extrinsics from `dora-pose-tree/examples/tracer_b601/`.
- Thin Isaac Sim Python/ScriptNode sidecar for RTX LiDAR (`XYZITRR`/`SOURCE_CLOUD`), `sim.truth` (`pose.map_base/v1`), `dora-pose-tree` `DPT1` TF, and diff-drive `cmd_vel` → wheel velocity mapping for `dora-nav`.

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
