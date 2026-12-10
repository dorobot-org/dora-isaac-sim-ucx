# SPDX-License-Identifier: Apache-2.0
"""Dora node entrypoint for ``dora-isaac-sim-ucx`` (arm_controller_contract 1.2).

Environment variables:
    ROBOT_DESCRIPTION         Path to arm_description YAML (required).
    ISAAC_UCX_TRANSPORT       ``ucx`` (default) or ``mock`` (wire-faithful CPU mock for L1/CI).
    ISAAC_UCX_HOST            Isaac Sim UCX hostname/IP (default: ``127.0.0.1``).
    ISAAC_UCX_PORT            Isaac Sim UCX listener port (default: ``50008``).
    ISAAC_JOINT_MAP           Path to joint mapping YAML (optional).
    ISAAC_END_EFFECTOR        ``gripper`` or empty (default: empty).
    ISAAC_INITIAL_POSE        Named pose for ``mock`` transport (default: ``home``).
    ISAAC_CONNECT_TIMEOUT_S   UCX connect timeout in seconds (default: ``30.0``).
    ISAAC_CONNECT_SETTLE_S    Hold settle window before first state emit (default: ``0.5``).
    ISAAC_GRAVITY_TRIM_KI     Outer-loop gravity-sag trim gain (default: ``2.5`` for ucx, ``0.0`` for mock).
    ISAAC_PUBLISH_CAMERA      ``1`` to publish ``camera_rgb`` Arrow frames (default: ``0``).
    ISAAC_PUBLISH_CLOCK       ``1`` to publish ``sim_clock`` Int64 ns (default: ``0``).
    ARM_TRUTH_LOG             Optional ground-truth JSONL path for ``dora-moveit-check``.
"""

from __future__ import annotations

import dataclasses
import math
import os
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Iterable, Mapping, Optional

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

from dora_isaac_sim_ucx.controller import FULL_SPEED_S, IsaacSimArmBridge, UcxJointMap
from dora_isaac_sim_ucx.transport import MockUcxTransport, SimTransport, UcxTransport

STATUS_PERIOD_S = 0.1


class DoraIsaacSimNode:
    """Dora event handler wrapping ``IsaacSimArmBridge`` with contract 1.2 ``SourceStamper``."""

    def __init__(
        self,
        bridge: IsaacSimArmBridge,
        out: Callable,
        truth: TruthLog,
        *,
        publish_camera: bool = False,
        publish_clock: bool = False,
        clock: Callable[[], float] = time.monotonic,
        wall: Callable[[], float] = time.time,
    ) -> None:
        self.bridge = bridge
        # Literal send_output("...") calls keep dora-moveit's static port scanner happy.
        self.node = SimpleNamespace(send_output=out)
        self.truth = truth
        self.publish_camera = bool(publish_camera)
        self.publish_clock = bool(publish_clock)
        self.clock = clock
        self.wall = wall
        self.stamper = SourceStamper(mono_ns=bridge.mono_ns)
        self.last_status: Optional[ArmStatus] = None
        self.last_status_t: float = -math.inf

    def handle(self, event: dict) -> bool:
        now = self.clock()
        kind = event["type"]
        if kind == "INPUT":
            port = event["id"]
            value = event.get("value")
            if port == "tick":
                if not self._on_tick(now):
                    self._send_status(now, force=True)
                    return False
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
                except ContractError as exc:
                    print(f"[dora-isaac-sim-ucx] release ignored: {exc}", flush=True)
            elif port == "end_effector":
                self.bridge.on_gripper_command(value, now)
        elif kind == "INPUT_CLOSED":
            self.bridge.on_upstream_lost(event["id"], now)
        elif kind == "NODE_FAILED":
            for port in event.get("affected_input_ids") or []:
                self.bridge.on_upstream_lost(port, now)
        elif kind == "STOP":
            return False

        self._send_status(now)
        return not self.bridge.disconnected

    def _on_tick(self, now: float) -> bool:
        js = self.bridge.tick(now)
        if self.bridge.disconnected:
            return False
        if js is None:
            return True

        self.truth.write(
            self.wall(),
            {c: np.array(s.position, dtype=float) for c, s in js.chains.items()},
            self.bridge.last_gripper_position if self.bridge.gripper is not None else None,
        )
        stamped = self.stamper.stamp_state(js, self.bridge.read_ns)
        self.node.send_output("arm_joint_state", encode(stamped))

        if self.publish_clock:
            self.node.send_output(
                "sim_clock",
                pa.array([self.bridge.last_sim_time_ns], type=pa.int64()),
            )
        if self.publish_camera:
            frame = self.bridge.pop_camera_frame()
            if frame is not None:
                self.node.send_output(
                    "camera_rgb",
                    pa.array(np.frombuffer(frame.data, dtype=np.uint8), type=pa.uint8()),
                    metadata={
                        "width": frame.width,
                        "height": frame.height,
                        "encoding": frame.encoding,
                        "sim_time_ns": frame.sim_time_ns,
                        "capture_mono_ns": frame.read_mono_ns,
                    },
                )
        return True

    def _send_status(self, now: float, *, force: bool = False) -> None:
        s = self.bridge.status(now)
        key = dataclasses.replace(s, stamp=0.0)
        if key.end_effector is not None:
            key = dataclasses.replace(key, end_effector=dataclasses.replace(key.end_effector, position=0.0))
        changed = self.last_status is None or key != self.last_status
        if force or changed or now - self.last_status_t >= STATUS_PERIOD_S - 1e-9:
            stamped = self.stamper.stamp_status(
                dataclasses.replace(s, stamp=self.wall()),
                self.bridge.read_ns,
            )
            self.node.send_output("arm_status", encode(stamped))
            self.last_status = key
            self.last_status_t = now

    def close(self) -> None:
        self.truth.close()
        self.bridge.transport.close()


def build_node_from_env(
    env: Mapping[str, str],
    out: Callable,
    *,
    clock: Callable[[], float] = time.monotonic,
    wall: Callable[[], float] = time.time,
) -> DoraIsaacSimNode:
    desc_path = env.get("ROBOT_DESCRIPTION")
    if not desc_path:
        raise ValueError("ROBOT_DESCRIPTION is not set")
    desc = load_arm_description(Path(desc_path))

    ee_kind = (env.get("ISAAC_END_EFFECTOR") or "").strip()
    if ee_kind not in ("", "gripper"):
        raise ValueError(f"ISAAC_END_EFFECTOR={ee_kind!r}: expected '' or 'gripper'")
    enable_gripper = ee_kind == "gripper"

    map_path_str = (env.get("ISAAC_JOINT_MAP") or "").strip()
    joint_map = UcxJointMap.from_yaml(
        Path(map_path_str) if map_path_str else None,
        desc,
        enable_gripper=enable_gripper,
    )

    mono_ns = time.monotonic_ns if clock is time.monotonic else (lambda: int(round(clock() * 1e9)))
    mode = (env.get("ISAAC_UCX_TRANSPORT") or "ucx").strip().lower()
    publish_camera = (env.get("ISAAC_PUBLISH_CAMERA") or "0").strip() == "1"
    publish_clock = (env.get("ISAAC_PUBLISH_CLOCK") or "0").strip() == "1"

    transport: SimTransport
    if mode == "mock":
        pose = (env.get("ISAAC_INITIAL_POSE") or "home").strip()
        q0 = np.zeros(joint_map.num_ucx_joints, dtype=float)
        v_max = np.full(joint_map.num_ucx_joints, 3.0, dtype=float)
        a_max = np.full(joint_map.num_ucx_joints, 6.0, dtype=float)
        for c in desc.chains:
            if pose not in c.named_poses:
                raise ValueError(f"ISAAC_INITIAL_POSE={pose!r} not in chain {c.name!r} named_poses")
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
            mono_ns=mono_ns,
            enable_camera=publish_camera,
        )
        velocity_mode = "wire"
        default_ki = 0.0
    elif mode == "ucx":
        host = (env.get("ISAAC_UCX_HOST") or "127.0.0.1").strip()
        port = int(env.get("ISAAC_UCX_PORT") or "50008")
        connect_timeout = float(env.get("ISAAC_CONNECT_TIMEOUT_S") or "30.0")
        settle_s = float(env.get("ISAAC_CONNECT_SETTLE_S") or "0.5")
        drain_camera = (env.get("ISAAC_DRAIN_CAMERA") or "1").strip() != "0"
        default_mobile = "1" if joint_map.wheel_indices is not None else "0"
        drain_wrist_camera = (env.get("ISAAC_DRAIN_WRIST_CAMERA") or default_mobile).strip() == "1"
        drain_odometry = (env.get("ISAAC_DRAIN_ODOMETRY") or default_mobile).strip() == "1"
        drain_imu = (env.get("ISAAC_DRAIN_IMU") or default_mobile).strip() == "1"
        ki_init = float(env.get("ISAAC_GRAVITY_TRIM_KI") or "3.0")
        trim_max_init = float(env.get("ISAAC_GRAVITY_TRIM_MAX") or "0.05")
        transport = UcxTransport(
            host=host,
            port=port,
            num_joints=joint_map.num_ucx_joints,
            enable_camera=publish_camera,
            drain_camera=drain_camera,
            enable_wrist_camera=False,
            drain_wrist_camera=drain_wrist_camera,
            drain_odometry=drain_odometry,
            drain_imu=drain_imu,
            connect_timeout_s=connect_timeout,
            settle_s=settle_s,
            initial_hold_ki=ki_init,
            initial_hold_trim_max=trim_max_init,
            mono_ns=mono_ns,
        )
        velocity_mode = "finite_diff"
        default_ki = 3.0
    else:
        raise ValueError(f"ISAAC_UCX_TRANSPORT={mode!r}: expected 'ucx' or 'mock'")

    ki = float(env.get("ISAAC_GRAVITY_TRIM_KI") or str(default_ki))
    trim_max = float(env.get("ISAAC_GRAVITY_TRIM_MAX") or "0.05")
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
        f"[dora-isaac-sim-ucx] contract {CONTRACT_VERSION}, transport={mode}, arm={desc.name}, "
        f"gripper={'on' if enable_gripper else 'off'}, camera={'on' if publish_camera else 'off'}",
        flush=True,
    )
    return DoraIsaacSimNode(
        bridge,
        out,
        truth,
        publish_camera=publish_camera,
        publish_clock=publish_clock,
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
    node = build_node_from_env(env, out, clock=clock, wall=wall)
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
