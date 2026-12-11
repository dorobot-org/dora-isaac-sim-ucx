# Tracer Mini + ReBot B601-RS Mobile-Manipulator Demo Architecture

This document explains the end-to-end architecture of the **Tracer Mini + ReBot B601-RS** pick-and-place demonstration (`examples/tracer_b601_pick_demo/`), detailing every **Dora** component, what algorithms/models are used for perception and motion today (and where AI/VLA inference plugs in), which capabilities of Dora nodes are demonstrated, the advantages of pairing **Dora-rs** with **NVIDIA Isaac Sim 6.2 UCX**, and the exact role of **NVIDIA Isaac OS** (whether it is used here, and when you actually need it).

---

## 1. End-to-End System Topology

The demo runs **NVIDIA Isaac Sim 6.2+** (headless RTX GPU container) alongside a **5-node Dora-rs dataflow**. All simulator-to-Dora communication uses **stock Isaac Sim UCX FlatBuffers** (zero Holoscan 5 or ROS 2 runtime dependency) plus a thin loopback UDP sidecar for RTX LiDAR, ground-truth pose, and `dora-pose-tree` (`DPT1`) transforms.

```mermaid
flowchart LR
    subgraph SIM["NVIDIA Isaac Sim 6.2+ (RTX GPU Container)"]
        PHYSX["PhysX 5 Articulation (200 Hz)<br/>4 Wheels + 6-DOF B601-RS + 2 Parallel Jaws<br/>Dynamic Tabletop Cubes"]
        SENS["RTX Sensors<br/>Mast D415 + Wrist D405 (640x480)<br/>Livox Mid-360 RTX LiDAR + IMU"]
        OG["ActionGraph (isaacsim.ucx.nodes)<br/>UCX Port 50008"]
        SC["UDP Sidecar (isaac_sim_mobile_manip.py)<br/>UDP Port 50009 (Read-Only usdrt Fabric)"]
        PHYSX --- OG
        SENS --- OG
        PHYSX --- SC
        SENS --- SC
    end

    subgraph DORA["Dora-rs Dataflow (examples/tracer_b601_pick_demo/dataflow.yml)"]
        BRIDGE["1. isaac_mobile_manip<br/>dora_isaac_sim_ucx.mobile_manip_node<br/>(50 Hz tick)"]
        GATE["2. arm_gate<br/>dora-moveit Safety Gate<br/>(20 Hz tick)"]
        PT["3. pose_tree_node<br/>Live DPT1 Multi-Hop SE(3) Tree"]
        PERC["4. perception_monitor<br/>RGB Target Detection + LiDAR Clearance + IMU"]
        COORD["5. mission_coordinator<br/>11-Stage Pick-and-Place FSM + 6-DOF IK<br/>(20 Hz tick)"]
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

### Physical Robot & Scene Breakdown
- **Mobile Base (Tracer Mini):** 4-wheel skid-steer differential drive (`fl/fr/rl/rr_wheel_joint`, 200 Hz velocity-driven with zero-restitution high-friction tire contact, `base_z = 0.0650 m` zero-bounce ground contact).
- **Manipulator (ReBot B601-RS):** 6-DOF revolute arm (`joint1..joint6`) with `gripper_end` rigidly composed into `link6` and a symmetric dual-finger parallel gripper (`gripper_joint1`, `gripper_joint2`, 0–9.0 cm stroke, flat pad box collisions + high-friction grip material).
- **Sensors:**
  - **Mast Intel RealSense D415** (`640×480` RGB over GPU-direct UCX tag `isaac.Image`) on a raised rear-deck aluminum mast.
  - **Dorsal Wrist Intel RealSense D405** (`640×480` RGB over GPU-direct UCX tag `isaac.Image.wrist`) looking directly between the orange parallel gripper jaws.
  - **360° RTX LiDAR** (`laser_frame`, 20,000 pts/scan chunked as `cloud.XYZI/v1`).
  - **Base IMU** (`base_link`, `imu/v1` linear acceleration in `g` + angular velocity).
- **Environment:** 4-legged matte dark-slate workbench (`top z = 0.450 m`) with dynamic rigid-body `4.8 cm` cubes (`TargetRed`, `TargetGreen`, `TargetBlue`, `0.06 kg` each) and a green drop-zone pad at `(1.24, +0.22, 0.450)`.

---

## 2. Dora Components Used in This Demo

### Active Runtime Nodes (`examples/tracer_b601_pick_demo/dataflow.yml`)

| # | Node ID | Implementation | Rate / Trigger | Responsibilities |
| --- | --- | --- | --- | --- |
| 1 | `isaac_mobile_manip` | `dora_isaac_sim_ucx.mobile_manip_node` | 50 Hz (`dora/timer/millis/20`) | Unified simulator bridge: UCX pump thread + FlatBuffers wire codec (`wire_codec.py`), `IsaacSimArmBridge` (`controller.py`), `ChassisController` (`chassis.py`), and `SidecarUdpReceiver` (`transport.py`). |
| 2 | `arm_gate` | `dora_moveit.nodes.arm_gate` | 20 Hz (`dora/timer/millis/50`) | Deterministic safety gate from **`dora-moveit`**: the *only* node allowed to send `joint_setpoint`, `end_effector`, `stop`, `estop`, or `release` commands to the arm adapter. |
| 3 | `pose_tree_node` | `examples/tracer_b601_pick_demo/pose_tree_node.py` | Event-driven (`dpt1_tf`) | Decodes **`dora-pose-tree`** v1 binary wire packets (`FrameManifest`, `StaticBatch`, `DynamicBatch`) and computes live multi-hop SE(3) transforms (`map -> base_footprint -> base_link -> arm_base -> gripper_end -> wrist_d405_link`, `map -> laser_frame`, `map -> front_d415`). |
| 4 | `perception_monitor` | `examples/tracer_b601_pick_demo/perception_monitor.py` | Event-driven (cameras, LiDAR, IMU) | Consumes live 640×480 RGB frames from both cameras, computes green target detection centroids/pixel counts, filters 3D `cloud.XYZI/v1` scans for forward obstacle clearance, monitors IMU gravity norm, and optionally records camera frames. |
| 5 | `mission_coordinator` | `examples/tracer_b601_pick_demo/mission_coordinator.py` | 20 Hz (`dora/timer/millis/50`) | Closed-loop 11-stage mission state machine: trapezoidal diff-drive approach, `arm_requires_still_base` interlock enforcement, live 6-DOF IK solve from locked base pose, minimum-jerk joint interpolation, gripper open/grasp/release sequencing, and JSON mission report emission. |

### Dora Ecosystem Contracts & Companion Packages Demonstrated

| Ecosystem Component | Contract / Wire Format Used | Role in This Repo |
| --- | --- | --- |
| **`dora-rs`** | `dataflow.yml`, Apache Arrow IPC, `dora run` | Process orchestration, typed zero-copy shared-memory pub/sub, timers, clean `STOP` / `INPUT_CLOSED` / `NODE_FAILED` propagation. |
| **`dora-moveit`** | `arm_controller_contract` 1.2, `arm-exec/2`, `b601_rs.arm.yaml` | Arm description schema, `arm_gate` safety wiring, `SetpointAdapterCore` & `GripperCore` semantics, L0/L1/Live L2 conformance (`dora-moveit-check`). |
| **`dora-nav`** | `chassis_contract` 1.3, SDK 1.2 feedback, `odom.wheel/v2`, `imu/v1`, `cloud.XYZI/v1`, `pose.map_base/v1` | Fail-closed chassis state machine (boot disarmed, explicit arm, level-sensitive estop, `<= 0.5 s` cmd timeout, `<= 1.0 s` base-silence watchdog, upstream-lost disarm). |
| **`dora-pose-tree`** | `DPT1` binary wire (`dpt1_codec.py`, FNV-1a 64-bit frame keys) | Byte-for-byte wire compatibility with Rust `dora-pose-tree-wire` (`apply_wire_bytes`) for static and dynamic SE(3) frames. |
| **`arp-sdk`** | `RobotPack` + `robot-exec/2` (`packs/tracer-b601-isaac-sim/`) | Packaged deployment profile binding `base` + `arm` + `gripper` with `arm_requires_still_base: true` and offline-verified capability digest. |

---

## 3. What Model Is Used for Inference?

### Current Demo Baseline: Deterministic Classical Robotics (No Neural Network Yet)

**No deep-learning model or VLA (Vision-Language-Action) neural network is running in this baseline demo.** That is deliberate: before introducing learned policies, every link in the physics, transport, transform tree, safety contract, and contact-grasping loop is proven deterministically:

| Capability | Current Algorithm in Demo | Implementation Location |
| --- | --- | --- |
| **Visual Target Detection** | Classical RGB green-excess color segmentation (`G > 110`, `G - R > 35`, `G - B > 35`) computing target bounding pixel count & `(cx, cy)` centroid on Mast D415 & Wrist D405 frames. | `examples/tracer_b601_pick_demo/perception_monitor.py` (`detect_green_cube`) |
| **Obstacle Clearance** | 3D forward safety-corridor point filtering (`x > 0.15 m`, `\|y\| < 0.25 m`, `z ∈ [-0.25, 0.35] m`) on live 20,000-point `cloud.XYZI/v1` RTX LiDAR scans. | `examples/tracer_b601_pick_demo/perception_monitor.py` |
| **Base Navigation** | Closed-loop proportional heading/lateral tracking with smooth trapezoidal acceleration limiting (`<= 0.40 m/s²`, `<= 0.80 rad/s²`) using live `sim_truth` (or `odom.wheel/v2` in CPU mock mode). | `examples/tracer_b601_pick_demo/mission_coordinator.py` (`APPROACH`) |
| **Manipulation Kinematics** | Exact 6-DOF numerical Inverse Kinematics via bounded nonlinear least squares (`scipy.optimize.least_squares`) over the full ReBot B601-RS kinematic chain (`0.03–0.10 mm` TCP accuracy) + cubic smoothstep joint-space interpolation. | `examples/tracer_b601_pick_demo/mission_coordinator.py` (`fk_b601`, `solve_ik`) |
| **Grasp Contact & Hold** | Real PhysX 5 rigid-body contact friction (`staticFriction = 2.2`) with `GripperCore` contact-stall detection (`state = "blocked"`) and sustained holding preload in `IsaacSimArmBridge`. | `src/dora_isaac_sim_ucx/controller.py` |

### Drop-In Plug Points for AI / VLA / Perception Inference

Because the Dora dataflow already exposes standard, contract-typed streams, you can replace or augment `perception_monitor` and `mission_coordinator` with neural inference nodes **without changing `isaac_mobile_manip`, `arm_gate`, or `pose_tree_node`**:

1. **Vision / 6-DOF Pose Estimation (Modular Pipeline):**
   - Subscribe a PyTorch/ONNX/TensorRT Dora node to `camera_front_rgb`, `camera_wrist_rgb`, and `tf_summary`.
   - Run **YOLO / GroundingDINO + SAM2** for open-vocabulary segmentation and **FoundationPose / MegaPose** for 6-DOF object pose estimation in `map` frame, feeding the detected `(x, y, z, yaw)` directly into `mission_coordinator`'s `solve_ik()`.
2. **End-to-End VLA / Visuomotor Policy (e.g., GR00T N1, OpenVLA, Pi0, ACT, Diffusion Policy):**
   - Replace `mission_coordinator`'s arm stages with a policy node subscribing to `camera_front_rgb` + `camera_wrist_rgb` + `arm_joint_state` and publishing joint targets to `arm_gate/setpoint_in` + `arm_gate/end_effector_in`.
   - Crucially, **`arm_gate` remains in the loop**, enforcing joint limits, setpoint expiry (`expires_in`), velocity bounds, and instant `stop`/`estop` even if the neural policy hallucinates or stalls.

---

## 4. What Aspects of Dora Nodes Are Demonstrated?

1. **Declarative Polyglot Dataflow Wiring (`dataflow.yml`):** Five independent processes wired purely through YAML ports—no global ROS master, no DDS discovery storms, and clean teardown when the mission finishes.
2. **High-Throughput Apache Arrow Zero-Copy IPC:** Simultaneous streaming of dual `640×480` RGB images (~921 KB/frame each), 20,000-point `cloud.XYZI/v1` LiDAR clouds (~320 KB/scan), 50 Hz joint state/odometry, IMU, and binary `DPT1` TF frames over shared memory.
3. **Multi-Rate Event + Timer Execution:** Mixing `20 ms` (50 Hz) hardware/sim control loops (`isaac_mobile_manip`), `50 ms` (20 Hz) planning/gating ticks (`arm_gate`, `mission_coordinator`), and purely event-driven nodes (`pose_tree_node`, `perception_monitor`).
4. **Fail-Closed Safety & Lifecycle Isolation:**
   - All arm commands must flow through `arm_gate` (statically verified by `dora-moveit-check` `static.safety_wiring`).
   - `INPUT_CLOSED` and `NODE_FAILED` events immediately disarm the chassis and stop the arm.
   - Any UCX disconnect from Isaac Sim latches `estop`, emits `enabled=false`, disarms the wheels, and exits cleanly.
   - Explicit `arm_requires_still_base` interlock: the base disarms and settles to `< 0.025 m/s` before the B601-RS arm begins moving.
5. **Drop-In Sim / Mock / Hardware Parity:** Switching between CPU-only CI (`dataflow_mock.yml`, zero GPU, ~21 s), live RTX Isaac Sim (`dataflow.yml`), and real hardware requires swapping *only* the `isaac_mobile_manip` bridge node—the other 4 nodes stay identical.
6. **Contract-Verified Conformance:** The bridge passes `dora-moveit-check` L0 (8/8), L1 (21/21), Live L2 (6/6, reach error `0.0019 rad`, stop/estop drift `0.0000 rad`), `arm-exec/2` (15/15), and Rust `dora-pose-tree-wire` byte-level interop without modifying a single line of any core repo.

---

## 5. Advantages of Combining Dora-rs + Isaac Sim 6.2 UCX

| Dimension | Why This Combination Works Well |
| --- | --- |
| **No ROS 2 / DDS / Holoscan Lock-In** | Speaks Isaac Sim 6.2's native UCX FlatBuffers wire protocol directly from lightweight Python/Rust (`schemas/*.fbs` + `ucxx`), avoiding DDS overhead, ROS 2 environment conflicts, and heavy Holoscan C++ SDK dependencies. |
| **2-Tier Simulation CI** | **Tier 1 (CPU / ARM64 PR CI):** Wire-faithful `MockUcxTransport` runs L0/L1/mock missions in ~20 s with no GPU. **Tier 2 (RTX GPU):** Exact same Dora graph runs against PhysX 5 rigid-body contact + RTX cameras + RTX LiDAR. |
| **Real Contact Physics + Photorealistic Sensors** | Unlike kinematic-only or 2D simulators, this setup validates real multi-finger friction grasping (`TargetGreen` lifted `+14.1 cm` and placed onto the pad purely via PhysX contact friction), wheel traction, camera occlusion, and 3D LiDAR geometry. |
| **Safety Decoupled from Policies** | Whether driven by classical IK or a future VLA model, safety invariants (`arm_gate`, `chassis_contract` 1.3, `GripperCore`) stay deterministic and testable outside the simulator and outside the AI model. |
| **Sim-to-Real Continuity** | All downstream Dora nodes consume canonical `dora-moveit`, `dora-nav`, and `dora-pose-tree` contracts, so deploying to the physical Tracer Mini + ReBot B601-RS hardware reuses the exact same graph. |

---

## 6. Is NVIDIA Isaac OS Used? When Would We Need Isaac OS?

### Short Answer: **No — Isaac OS is NOT used in this demo.**

NVIDIA **Isaac OS** is NVIDIA's deterministic real-time robotics runtime built on **Holoscan SDK 5** and **JetPack / IGX OS** (targeting platforms like **Jetson AGX Thor** and **IGX Orin/Thor**). Although NVIDIA built Isaac Sim 6.2's `isaacsim.ucx.nodes` extension primarily to connect Isaac Sim to Holoscan / Isaac OS applications over UCX, **`dora-isaac-sim-ucx` deliberately replaces the Isaac OS / Holoscan client side with a native, Apache-2.0 Dora-rs bridge** that speaks the exact same UCX FlatBuffers protocol (`isaac.JointState`, `isaac.JointCommand`, `isaac.Odometry`, `holoscan.schema.Imu`, `isaac.Image`).

### Engineering Decision Matrix: Dora-rs vs. NVIDIA Isaac OS

| Requirement / Scenario | Recommended Stack | Why |
| --- | --- | --- |
| **Mobile manipulators & AMRs on standard Linux / x86_64 / Orin NX / ARM64** (like Tracer Mini + B601-RS) at 20–100 Hz control | **Dora-rs + `dora-isaac-sim-ucx`** | Hardware-agnostic, lightweight Python/Rust developer loop, zero Holoscan/IGX OS dependency, fast Apache Arrow IPC, and CPU-only CI mocks. |
| **Multi-vendor fleet / open-source robotics stack** (`dora-nav`, `dora-moveit`, `dora-pose-tree`, `arp-sdk`) | **Dora-rs + `dora-isaac-sim-ucx`** | Apache-2.0 clean-room contracts, vendor-neutral hardware adapters, and instant swap between sim, mock, and physical CAN/USB/Ethernet drivers. |
| **Rapid VLA / LLM / PyTorch research & prototyping** | **Dora-rs + `dora-isaac-sim-ucx`** | Native Python nodes with Arrow zero-copy buffers let you iterate on PyTorch/ONNX/vLLM policies in seconds while `arm_gate` enforces safety. |
| **Hard real-time (<1 ms jitter) humanoid whole-body control (500 Hz–1 kHz) co-resident with heavy on-chip VLA inference (e.g., GR00T) on Jetson AGX Thor / IGX** | **NVIDIA Isaac OS** | Isaac OS provides CUDA **Green Context** GPU SM partitioning and RT kernel CPU/GPU isolation so a heavy foundation model cannot stall a 1 kHz balance/WBC loop on the same SoC. |
| **High-bandwidth multi-camera (4–8+ cameras) FPGA/Ethernet RDMA directly into TensorRT via Holoscan Sensor Bridge (HSB)** | **NVIDIA Isaac OS (Holoscan)** | Native GPUDirect RDMA from sensor NIC directly into GPU memory without host CPU copies. |
| **Commercial safety-certified industrial / medical edge deployments on IGX** | **NVIDIA Isaac OS (IGX OS)** | NVIDIA commercial LTS support, RT kernel certification, and hardware-validated Holoscan pipelines. |
| **Hybrid Deployment (Best of Both Worlds)** | **Isaac OS Edge RT + Dora-rs High-Level Graph** | Because `dora-isaac-sim-ucx` already speaks the native **UCX + FlatBuffers** wire protocol, a Jetson Thor / IGX running Isaac OS can handle low-level 1 kHz WBC or HSB camera ingestion and stream directly over UCX/RDMA to a Dora-rs mission/navigation/fleet graph. |

### Bottom Line for Tracer Mini + ReBot B601-RS
For a wheeled mobile manipulator with a 6-DOF arm running 50 Hz control loops, 2 RealSense cameras, and a Livox Mid-360 LiDAR, **Isaac OS is unnecessary overhead**: Dora-rs + `dora-isaac-sim-ucx` delivers full Isaac Sim 6.2 RTX fidelity, deterministic fail-closed safety, and sim-to-real parity on standard Linux hardware while keeping the door open to interoperate with Isaac OS over UCX whenever future humanoid or Jetson Thor hard-RT workloads require it.

---

## 7. Tier A/B Edge & Cloud Async VLA Testbed (`examples/tracer_b601_vla_demo/`)

To directly validate [`dorobot-org/arp-sdk#8`](https://github.com/dorobot-org/arp-sdk/issues/8) (*Support edge/cloud VLA high-efficiency inference — Tier A/B*), `dora-isaac-sim-ucx` includes a pure-CPU dual-rate chunk execution library (`src/dora_isaac_sim_ucx/vla_chunk.py`) and an end-to-end 4-node Dora testbed (`examples/tracer_b601_vla_demo/`):

- **Step 1A (`ActionChunkHandler` + `action_chunk_executor.py`, 50 Hz on robot edge):** Enforces `control_epoch` & monotonic `frame_seq` fencing, **Echo Monotonic Timestamp** delay compensation (`skip_steps = (now_mono_ns - edge_capture_monotonic_ns) / dt_s`, zero wall-clock sync required), cosine chunk-boundary blending (`handover_blend_steps`), `StartUpOp` smoothstep takeover, and rate/accel-limited fail-closed `CLOUD_CHUNK_TIMEOUT` Safe-Hold—all feeding strictly through `dora-moveit` `arm_gate`.
- **Step 1B (`vla_client_node.py` + `vla_chunk_server.py`, ~6 Hz pipelined async HTTP):** Compresses Mast D415 + Wrist D405 frames to 160×120 PNG thumbnails, pipelines up to 3 in-flight `/predict_chunk` requests so 200+ ms cloud RTT never starves the 50 Hz edge buffer, and supports latency/jitter, stale-epoch, and mid-lift cloud outage fault injection—swappable 1:1 with GR00T / Pi0 / OpenVLA / Ascend 910B endpoints.
- **Closed-Loop Eval Scoring (`EVAL` UDP sidecar + `--randomize-cubes`):** Streams ground-truth `TargetGreen` lift height and drop-zone placement error on optional `eval_metrics` (`ISAAC_PUBLISH_EVAL=1`).

| Scenario (Isaac Sim 6.2.0.1 RTX) | Avg / p95 E2E Latency | Skip Steps | Stale Epochs Fenced | Max Joint Step | Physical Outcome |
| --- | --- | --- | --- | --- | --- |
| **Tier A (Edge ~20 ms)** | 218.2 / 365.4 ms | 10.9 | 0 | 0.0256 rad | Picked (`max_z = 0.6151 m`) & placed (**3.5 mm** error) |
| **Tier B (Cloud 200 ± 30 ms + stale)** | 400.6 / 527.5 ms | 20.0 | **16** | 0.0250 rad | Picked (`max_z = 0.6205 m`) & placed (**5.5 mm** error) |
| **Mid-Lift Outage (`--fault timeout`)** | 377.7 / 538.7 ms | 18.9 | 0 | 0.0250 rad | `CLOUD_CHUNK_TIMEOUT` Safe-Hold: cube held mid-air at `z = 0.6095 m`, **`0.00004 rad`** drift |
