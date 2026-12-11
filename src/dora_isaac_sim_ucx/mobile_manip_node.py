# SPDX-License-Identifier: Apache-2.0
"""Unified Dora node for the Tracer Mini + ReBot B601-RS mobile manipulator in Isaac Sim 6.2+.

Bridges a single Isaac Sim 6.2+ UCX + UDP sidecar session to:
  - ``dora-moveit`` (``arm_controller_contract`` 1.2):
      inputs:  ``tick``, ``joint_setpoint``, ``stop``, ``estop``, ``release``, ``end_effector``
      outputs: ``arm_joint_state``, ``arm_status``
  - ``dora-nav`` (``chassis_contract`` 1.3 + SDK 1.2 feedback + ``SENSOR_CONTRACT``):
      inputs:  ``cmd_vel``, ``arm``, ``chassis_estop``
      outputs: ``chassis_state``, ``odom`` (``odom.wheel/v2``), ``imu`` (``imu/v1``),
               ``lidar_cloud`` (``cloud.XYZI/v1``), ``sim_truth`` (``pose.map_base/v1``)
  - ``dora-pose-tree`` (``DPT1`` binary TF batches):
      outputs: ``dpt1_tf``
  - Perception & simulation clock:
      outputs: ``camera_front_rgb``, ``camera_wrist_rgb``, ``sim_clock``
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import time
from types import SimpleNamespace
from typing import Any, Callable, Iterable, Mapping, Optional

import numpy as np
import pyarrow as pa

from dora_moveit.controller.messages import (
    CONTRACT_VERSION,
    ArmStatus,
    ContractError,
    decode_estop,
    decode_request,
    decode_setpoint,
    encode,
)
from dora_moveit.controller.source_stamps import SourceStamper
from dora_moveit.controller.truth import TruthLog
from dora_moveit.description.arm import load_arm_description

from dora_isaac_sim_ucx.chassis import ChassisConfig, ChassisController
from dora_isaac_sim_ucx.controller import FULL_SPEED_S, IsaacSimArmBridge, UcxJointMap
from dora_isaac_sim_ucx.nav_codec import build_imu_v1_payload
from dora_isaac_sim_ucx.transport import MockUcxTransport, SidecarUdpReceiver, SimTransport, UcxTransport

STATUS_PERIOD_S = 0.1
CHASSIS_STATE_PERIOD_S = 0.2


def _decode_json_event(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (dict, list, bool, int, float)):
        return value
    if isinstance(value, (bytes, bytearray, memoryview)):
        raw = bytes(value)
    elif isinstance(value, str):
        raw = value.encode("utf-8")
    elif hasattr(value, "to_pylist"):
        py = value.to_pylist()
        if not py:
            return None
        if isinstance(py[0], int):
            raw = bytes(py)
        elif isinstance(py[0], str):
            raw = py[0].encode("utf-8")
        elif isinstance(py[0], (bytes, bytearray)):
            raw = bytes(py[0])
        else:
            return py[0]
    else:
        return value
    if not raw:
        return None
    return json.loads(raw.decode("utf-8"))


def _encode_json_bytes(obj: Any) -> pa.Array:
    raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
    return pa.array(np.frombuffer(raw, dtype=np.uint8), type=pa.uint8())


class DoraIsaacMobileManipNode:
    """Unified mobile-manipulator Dora event handler (arm + gripper + chassis + sensors + DPT1 TF)."""

    def __init__(
        self,
        bridge: IsaacSimArmBridge,
        chassis: ChassisController,
        out: Callable,
        truth: TruthLog,
        *,
        sidecar: Optional[SidecarUdpReceiver] = None,
        publish_cameras: bool = True,
        publish_clock: bool = True,
        publish_eval: bool = False,
        clock: Callable[[], float] = time.monotonic,
        wall: Callable[[], float] = time.time,
    ) -> None:
        self.bridge = bridge
        self.chassis = chassis
        self.sidecar = sidecar
        self.node = SimpleNamespace(send_output=out)
        self.truth = truth
        self.publish_cameras = bool(publish_cameras)
        self.publish_clock = bool(publish_clock)
        self.publish_eval = bool(publish_eval)
        self.clock = clock
        self.wall = wall
        self.stamper = SourceStamper(mono_ns=bridge.mono_ns)
        self.last_status: Optional[ArmStatus] = None
        self.last_status_t: float = -math.inf
        self.last_chassis_state_t: float = -math.inf
        self._last_imu_sim_ns: int = -1

    def handle(self, event: dict) -> bool:
        now = self.clock()
        kind = event["type"]
        if kind == "INPUT":
            port = event["id"]
            value = event.get("value")
            if port == "tick":
                if not self._on_tick(now):
                    self._send_arm_status(now, force=True)
                    self._send_chassis_state(now, force=True)
                    return False
            # --- dora-moveit arm inputs ---
            elif port == "joint_setpoint":
                try:
                    sp = decode_setpoint(value)
                except ContractError as exc:
                    self.bridge.core.refuse("not_finite" if "finite" in str(exc) else "format", now)
                else:
                    self.bridge.core.on_setpoint(sp, now)
            elif port == "stop":
                try:
                    req_id = decode_request(value)
                except ContractError:
                    req_id = "malformed_stop"
                self.bridge.on_stop(req_id, now)
            elif port == "estop":
                self.bridge.on_estop(decode_estop(value), now)
            elif port == "release":
                try:
                    self.bridge.core.on_release(decode_request(value), now)
                except ContractError:
                    pass
            elif port == "end_effector":
                self.bridge.on_gripper_command(value, now)
            # --- dora-nav chassis inputs ---
            elif port == "cmd_vel":
                try:
                    payload = _decode_json_event(value)
                except Exception:
                    payload = None
                if isinstance(payload, dict):
                    self.chassis.on_cmd_vel(payload, now_mono=now)
            elif port == "arm":
                try:
                    payload = _decode_json_event(value)
                except Exception:
                    payload = None
                if isinstance(payload, dict) and type(payload.get("arm")) is bool:
                    self.chassis.on_arm(payload["arm"], now_mono=now)
            elif port == "chassis_estop":
                raw_estop: Any = value
                if hasattr(value, "to_pylist"):
                    py = value.to_pylist()
                    raw_estop = bytes(py) if (py and isinstance(py[0], int)) else (py[0] if py else b"")
                self.chassis.on_estop(raw_estop)
        elif kind == "INPUT_CLOSED":
            pid = event["id"]
            if pid in ("cmd_vel", "arm", "chassis_estop"):
                self.chassis.on_upstream_lost()
            else:
                self.bridge.on_upstream_lost(pid, now)
        elif kind == "NODE_FAILED":
            for pid in event.get("affected_input_ids") or []:
                if pid in ("cmd_vel", "arm", "chassis_estop"):
                    self.chassis.on_upstream_lost()
                else:
                    self.bridge.on_upstream_lost(pid, now)
        elif kind == "STOP":
            self.chassis.on_arm(False, now_mono=now)
            self.bridge.set_wheel_velocities((0.0, 0.0, 0.0, 0.0))
            return False

        self._send_arm_status(now)
        self._send_chassis_state(now)
        return not self.bridge.disconnected

    def _on_tick(self, now: float) -> bool:
        # 1. Compute wheel velocity command from chassis_contract state machine
        wheel_cmd = self.chassis.compute_wheel_command(now_mono=now)
        self.bridge.set_wheel_velocities(wheel_cmd)

        # 2. Step arm/gripper/wheel UCX bridge
        js = self.bridge.tick(now)
        if self.bridge.disconnected:
            self.chassis.on_upstream_lost()
            return False
        if js is None:
            return True

        # 3. Publish dora-moveit arm_joint_state
        self.truth.write(
            self.wall(),
            {c: np.array(s.position, dtype=float) for c, s in js.chains.items()},
            self.bridge.last_gripper_position if self.bridge.gripper is not None else None,
        )
        stamped = self.stamper.stamp_state(js, self.bridge.read_ns)
        self.node.send_output("arm_joint_state", encode(stamped))

        # 4. Feed wheel velocity + UCX odometry back into ChassisController and publish odom.wheel/v2
        sample = self.bridge.transport.latest_sample()
        if sample is not None and self.bridge.map.wheel_indices is not None:
            w_idx = self.bridge.map.wheel_indices
            wheel_vel = tuple(float(sample.velocity[i]) for i in w_idx)
            odom_s = getattr(self.bridge.transport, "latest_odometry", lambda: None)()
            self.chassis.on_feedback(
                wheel_vel_rad_s=wheel_vel,
                now_mono=now,
                source_ns=sample.read_mono_ns,
                odom_linear_xyz=tuple(odom_s.linear_velocity.tolist()) if odom_s is not None else None,
                odom_angular_xyz=tuple(odom_s.angular_velocity.tolist()) if odom_s is not None else None,
            )
            odom_payload = self.chassis.build_odom_payload(now_wall=self.wall(), now_mono=now)
            self.node.send_output("odom", _encode_json_bytes(odom_payload))

        # 5. Publish dora-nav imu/v1 (linear acceleration in g)
        imu_s = getattr(self.bridge.transport, "latest_imu", lambda: None)()
        if imu_s is not None and imu_s.sim_time_ns != self._last_imu_sim_ns:
            self._last_imu_sim_ns = imu_s.sim_time_ns
            imu_payload = build_imu_v1_payload(
                timestamp_s=self.wall(),
                linear_accel_m_s2=imu_s.linear_acceleration.tolist(),
                angular_vel_rad_s=imu_s.angular_velocity.tolist(),
                frame_id=imu_s.frame_id,
            )
            self.node.send_output("imu", _encode_json_bytes(imu_payload))

        # 6. Publish UDP sidecar streams (RTX LiDAR cloud.XYZI/v1, sim.truth, DPT1 TF, optional eval_metrics)
        if self.sidecar is not None:
            tr = self.sidecar.pop_truth()
            if tr is not None:
                self.node.send_output("sim_truth", _encode_json_bytes(tr))
            if self.publish_eval:
                ev = self.sidecar.pop_eval()
                if ev is not None:
                    self.node.send_output("eval_metrics", _encode_json_bytes(ev))
            cloud = self.sidecar.pop_cloud_xyzi()
            if cloud is not None:
                self.node.send_output(
                    "lidar_cloud",
                    pa.array(np.frombuffer(cloud, dtype=np.uint8), type=pa.uint8()),
                )
            for pkt in self.sidecar.pop_dpt1_packets():
                self.node.send_output(
                    "dpt1_tf",
                    pa.array(np.frombuffer(pkt, dtype=np.uint8), type=pa.uint8()),
                )

        # 7. Publish sim_clock and dual cameras (front D415 + wrist D405)
        if self.publish_clock:
            self.node.send_output(
                "sim_clock",
                pa.array([self.bridge.last_sim_time_ns], type=pa.int64()),
            )
        if self.publish_cameras:
            front = self.bridge.pop_camera_frame()
            if front is not None:
                self.node.send_output(
                    "camera_front_rgb",
                    pa.array(np.frombuffer(front.data, dtype=np.uint8), type=pa.uint8()),
                    metadata={
                        "width": front.width,
                        "height": front.height,
                        "encoding": front.encoding,
                        "sim_time_ns": front.sim_time_ns,
                        "capture_mono_ns": front.read_mono_ns,
                    },
                )
            wrist_fn = getattr(self.bridge.transport, "pop_wrist_camera_frame", None)
            wrist = wrist_fn() if wrist_fn is not None else None
            if wrist is not None:
                self.node.send_output(
                    "camera_wrist_rgb",
                    pa.array(np.frombuffer(wrist.data, dtype=np.uint8), type=pa.uint8()),
                    metadata={
                        "width": wrist.width,
                        "height": wrist.height,
                        "encoding": wrist.encoding,
                        "sim_time_ns": wrist.sim_time_ns,
                        "capture_mono_ns": wrist.read_mono_ns,
                    },
                )
        return True

    def _send_arm_status(self, now: float, *, force: bool = False) -> None:
        s = self.bridge.status(now)
        key = s
        if key.end_effector is not None:
            import dataclasses

            key = dataclasses.replace(key, stamp=0.0, end_effector=dataclasses.replace(key.end_effector, position=0.0))
        else:
            import dataclasses

            key = dataclasses.replace(key, stamp=0.0)
        changed = self.last_status is None or key != self.last_status
        if force or changed or now - self.last_status_t >= STATUS_PERIOD_S - 1e-9:
            import dataclasses

            stamped = self.stamper.stamp_status(
                dataclasses.replace(s, stamp=self.wall()),
                self.bridge.read_ns,
            )
            self.node.send_output("arm_status", encode(stamped))
            self.last_status = key
            self.last_status_t = now

    def _send_chassis_state(self, now: float, *, force: bool = False) -> None:
        dirty = self.chassis.consume_state_dirty()
        if force or dirty or (now - self.last_chassis_state_t) >= CHASSIS_STATE_PERIOD_S - 1e-9:
            payload = self.chassis.build_state_payload(now_wall=self.wall(), now_mono=now)
            self.node.send_output("chassis_state", _encode_json_bytes(payload))
            self.last_chassis_state_t = now

    def close(self) -> None:
        if self.sidecar is not None:
            self.sidecar.close()
        self.truth.close()
        self.bridge.transport.close()


def build_mobile_manip_node_from_env(
    env: Mapping[str, str],
    out: Callable,
    *,
    clock: Callable[[], float] = time.monotonic,
    wall: Callable[[], float] = time.time,
) -> DoraIsaacMobileManipNode:
    desc_path = env.get("ROBOT_DESCRIPTION")
    if not desc_path:
        raise ValueError("ROBOT_DESCRIPTION is not set")
    desc = load_arm_description(Path(desc_path))

    map_path_str = (env.get("ISAAC_JOINT_MAP") or "").strip()
    joint_map = UcxJointMap.from_yaml(
        Path(map_path_str) if map_path_str else None,
        desc,
        enable_gripper=True,
    )
    if joint_map.wheel_indices is None:
        raise ValueError("Mobile manipulator joint map must define 4 wheels: [fl, fr, rl, rr]")

    mono_ns = time.monotonic_ns if clock is time.monotonic else (lambda: int(round(clock() * 1e9)))
    mode = (env.get("ISAAC_UCX_TRANSPORT") or "ucx").strip().lower()
    publish_cameras = (env.get("ISAAC_PUBLISH_CAMERA") or "1").strip() == "1"
    publish_clock = (env.get("ISAAC_PUBLISH_CLOCK") or "1").strip() == "1"

    chassis_cfg = ChassisConfig(
        wheel_radius_m=float(env.get("ISAAC_WHEEL_RADIUS_M") or "0.065"),
        track_width_m=float(env.get("ISAAC_TRACK_WIDTH_M") or "0.2624"),
        max_linear_m_s=float(env.get("ISAAC_MAX_LINEAR_M_S") or "0.8"),
        max_reverse_m_s=float(env.get("ISAAC_MAX_REVERSE_M_S") or "0.4"),
        max_angular_rad_s=float(env.get("ISAAC_MAX_ANGULAR_RAD_S") or "1.2"),
        cmd_timeout_s=float(env.get("ISAAC_CMD_TIMEOUT_S") or "0.5"),
    )
    chassis = ChassisController(chassis_cfg)

    sidecar: Optional[SidecarUdpReceiver] = None
    transport: SimTransport
    if mode == "mock":
        pose = (env.get("ISAAC_INITIAL_POSE") or "home").strip()
        q0 = np.zeros(joint_map.num_ucx_joints, dtype=float)
        v_max = np.full(joint_map.num_ucx_joints, 3.0, dtype=float)
        a_max = np.full(joint_map.num_ucx_joints, 6.0, dtype=float)
        for c in desc.chains:
            idx = joint_map.chain_indices[c.name]
            q0[idx] = np.asarray(c.named_poses[pose], dtype=float)
            v_max[idx] = np.array([j.velocity for j in c.joints], dtype=float)
            a_max[idx] = np.array(
                [j.acceleration if j.acceleration else j.velocity / FULL_SPEED_S for j in c.joints],
                dtype=float,
            )
        if joint_map.gripper is not None:
            g_init = joint_map.gripper.norm_to_rad(0.5)
            for g_idx in joint_map.gripper.all_ucx_indices:
                q0[g_idx] = g_init
        transport = MockUcxTransport(
            q0,
            v_max,
            a_max,
            joint_names=joint_map.ucx_joint_names,
            gripper_indices=joint_map.gripper.all_ucx_indices if joint_map.gripper is not None else (),
            wheel_indices=joint_map.wheel_indices,
            wheel_radius_m=chassis_cfg.wheel_radius_m,
            track_width_m=chassis_cfg.track_width_m,
            mono_ns=mono_ns,
            enable_camera=publish_cameras,
        )
        velocity_mode = "wire"
        default_ki = 0.0
    elif mode == "ucx":
        host = (env.get("ISAAC_UCX_HOST") or "127.0.0.1").strip()
        port = int(env.get("ISAAC_UCX_PORT") or "50008")
        sidecar_port = int(env.get("ISAAC_SIDECAR_PORT") or "50009")
        if sidecar_port > 0:
            sidecar = SidecarUdpReceiver(host, sidecar_port)
            sidecar.start()
        transport = UcxTransport(
            host=host,
            port=port,
            num_joints=joint_map.num_ucx_joints,
            enable_camera=publish_cameras,
            drain_camera=True,
            enable_wrist_camera=publish_cameras,
            drain_wrist_camera=True,
            drain_odometry=True,
            drain_imu=True,
            connect_timeout_s=float(env.get("ISAAC_CONNECT_TIMEOUT_S") or "30.0"),
            settle_s=float(env.get("ISAAC_CONNECT_SETTLE_S") or "1.5"),
            initial_hold_ki=float(env.get("ISAAC_GRAVITY_TRIM_KI") or "1.5"),
            initial_hold_trim_max=float(env.get("ISAAC_GRAVITY_TRIM_MAX") or "0.04"),
            mono_ns=mono_ns,
        )
        velocity_mode = "finite_diff"
        default_ki = 1.5
    else:
        raise ValueError(f"ISAAC_UCX_TRANSPORT={mode!r}: expected 'ucx' or 'mock'")

    ki = float(env.get("ISAAC_GRAVITY_TRIM_KI") or str(default_ki))
    trim_max = float(env.get("ISAAC_GRAVITY_TRIM_MAX") or "0.04")
    transport.start()

    bridge = IsaacSimArmBridge(
        transport,
        desc,
        joint_map,
        velocity_mode=velocity_mode,
        gravity_trim_ki=ki,
        gravity_trim_max=trim_max,
        wall=wall,
        mono_ns=mono_ns,
    )
    first = transport.latest_sample()
    if first is not None:
        bridge.initialize_from_sample(first, clock())

    truth = TruthLog(Path(env["ARM_TRUTH_LOG"]) if env.get("ARM_TRUTH_LOG") else None)
    print(
        f"[dora-isaac-sim-ucx/mobile_manip] contract {CONTRACT_VERSION}, transport={mode}, "
        f"arm={desc.name}, wheels=4, cameras={'on' if publish_cameras else 'off'}",
        flush=True,
    )
    publish_eval = (env.get("ISAAC_PUBLISH_EVAL") or "0").strip() == "1"
    return DoraIsaacMobileManipNode(
        bridge,
        chassis,
        out,
        truth,
        sidecar=sidecar,
        publish_cameras=publish_cameras,
        publish_clock=publish_clock,
        publish_eval=publish_eval,
        clock=clock,
        wall=wall,
    )


def run(
    events: Iterable[dict],
    out: Callable,
    env: Mapping[str, str] = os.environ,
    clock: Callable[[], float] = time.monotonic,
    wall: Callable[[], float] = time.time,
) -> None:
    node = build_mobile_manip_node_from_env(env, out, clock=clock, wall=wall)
    try:
        for event in events:
            if not node.handle(event):
                break
    finally:
        node.close()


def main() -> None:
    from dora import Node  # noqa: PLC0415

    node = Node()
    run(node, node.send_output)


if __name__ == "__main__":
    main()
