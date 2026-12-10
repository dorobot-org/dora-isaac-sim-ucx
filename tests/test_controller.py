# SPDX-License-Identifier: Apache-2.0
"""Unit tests for IsaacSimArmBridge, DoraIsaacSimNode, braking, gravity trim, and fail-closed disconnect."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

from dora_moveit.controller.messages import (
    ChainTarget,
    EndEffectorCommand,
    Setpoint,
    decode_state,
    decode_status,
    encode,
)
from dora_moveit.description.arm import load_arm_description

from dora_isaac_sim_ucx.controller import UcxJointMap
from dora_isaac_sim_ucx.node import build_node_from_env
from dora_isaac_sim_ucx.transport import MockUcxTransport

PKG_ROOT = Path(__file__).resolve().parents[1]
ARM_YAML = PKG_ROOT / "arms" / "so101.arm.yaml"
MAP_YAML = PKG_ROOT / "scenes" / "so101_joint_map.yaml"
JOINT_NAMES = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")


def _json_arr(obj: dict) -> pa.Array:
    return pa.array(list(json.dumps(obj).encode("utf-8")), type=pa.uint8())


class FakeClock:
    def __init__(self, t0: float = 100.0) -> None:
        self.t = t0

    def __call__(self) -> float:
        return self.t

    def mono_ns(self) -> int:
        return int(round(self.t * 1e9))

    def advance(self, dt: float) -> None:
        self.t += dt


def _make_node(clock: FakeClock, *, publish_camera: bool = False, publish_clock: bool = False):
    outputs = []

    def out(port, value, metadata=None):
        outputs.append((port, value, metadata))

    env = {
        "ROBOT_DESCRIPTION": str(ARM_YAML),
        "ISAAC_UCX_TRANSPORT": "mock",
        "ISAAC_JOINT_MAP": str(MAP_YAML),
        "ISAAC_END_EFFECTOR": "gripper",
        "ISAAC_INITIAL_POSE": "home",
        "ISAAC_PUBLISH_CAMERA": "1" if publish_camera else "0",
        "ISAAC_PUBLISH_CLOCK": "1" if publish_clock else "0",
    }
    node = build_node_from_env(env, out, clock=clock, wall=clock)
    return node, outputs


def test_joint_map_loads_so101_with_gripper():
    desc = load_arm_description(ARM_YAML)
    jmap = UcxJointMap.from_yaml(MAP_YAML, desc, enable_gripper=True)
    assert jmap.num_ucx_joints == 6
    assert list(jmap.chain_indices["main"]) == [0, 1, 2, 3, 4]
    assert jmap.gripper is not None
    assert jmap.gripper.ucx_index == 5
    assert jmap.gripper.norm_to_rad(0.0) == pytest.approx(0.0)
    assert jmap.gripper.norm_to_rad(1.0) == pytest.approx(1.0)
    assert jmap.gripper.rad_to_norm(0.5) == pytest.approx(0.5)


def test_node_tracks_setpoint_and_stamps_monotonically():
    clk = FakeClock()
    node, outputs = _make_node(clk, publish_camera=True, publish_clock=True)
    try:
        assert node.handle({"type": "INPUT", "id": "tick"})
        for i in range(60):
            sp = Setpoint(
                seq=i + 1,
                expires_in=0.5,
                chains={"main": ChainTarget(JOINT_NAMES, (0.5, -1.0, 1.0, 0.0, 0.0))},
            )
            assert node.handle({"type": "INPUT", "id": "joint_setpoint", "value": encode(sp)})
            clk.advance(0.02)
            assert node.handle({"type": "INPUT", "id": "tick"})

        states = [decode_state(v) for p, v, _ in outputs if p == "arm_joint_state"]
        assert len(states) >= 60
        seqs = [s.source.seq for s in states]
        stamps = [s.source.stamp_mono_ns for s in states]
        assert seqs == list(range(seqs[0], seqs[0] + len(seqs)))
        assert all(b >= a for a, b in zip(stamps, stamps[1:]))
        assert states[-1].chains["main"].position[0] == pytest.approx(0.5, abs=0.01)

        cam_frames = [(v, m) for p, v, m in outputs if p == "camera_rgb"]
        clocks = [v for p, v, _ in outputs if p == "sim_clock"]
        assert len(cam_frames) >= 1
        assert cam_frames[-1][1]["width"] == 64
        assert cam_frames[-1][1]["encoding"] == "rgb8"
        assert len(clocks) >= 1
    finally:
        node.close()


def test_stop_confirms_and_holds_still():
    clk = FakeClock()
    node, outputs = _make_node(clk)
    try:
        assert node.handle({"type": "INPUT", "id": "tick"})
        for i in range(15):
            sp = Setpoint(
                seq=i + 1,
                expires_in=0.5,
                chains={"main": ChainTarget(JOINT_NAMES, (1.0, -1.0, 1.0, 0.0, 0.0))},
            )
            assert node.handle({"type": "INPUT", "id": "joint_setpoint", "value": encode(sp)})
            clk.advance(0.02)
            assert node.handle({"type": "INPUT", "id": "tick"})

        # Verify arm actually moved before stop
        q_before_stop = np.array(
            [decode_state(v) for p, v, _ in outputs if p == "arm_joint_state"][-1].chains["main"].position
        )
        assert q_before_stop[0] > 0.1

        # Issue stop mid-motion
        assert node.handle({"type": "INPUT", "id": "stop", "value": _json_arr({"id": "s1"})})
        confirmed_t = None
        for _ in range(50):
            clk.advance(0.02)
            assert node.handle({"type": "INPUT", "id": "tick"})
            statuses = [decode_status(v) for p, v, _ in outputs if p == "arm_status"]
            if statuses and statuses[-1].stop is not None and statuses[-1].stop.state == "confirmed":
                confirmed_t = clk.t
                break
        assert confirmed_t is not None, "Stop was never confirmed"

        q_at_confirm = np.array(
            [decode_state(v) for p, v, _ in outputs if p == "arm_joint_state"][-1].chains["main"].position
        )
        for _ in range(25):
            clk.advance(0.02)
            assert node.handle({"type": "INPUT", "id": "tick"})
        q_after = np.array(
            [decode_state(v) for p, v, _ in outputs if p == "arm_joint_state"][-1].chains["main"].position
        )
        assert float(np.max(np.abs(q_after - q_at_confirm))) < 0.002
    finally:
        node.close()


def test_gripper_command_and_estop_hold():
    clk = FakeClock()
    node, outputs = _make_node(clk)
    try:
        assert node.handle({"type": "INPUT", "id": "tick"})
        cmd = EndEffectorCommand(id="g1", position=0.9, effort=None)
        assert node.handle({"type": "INPUT", "id": "end_effector", "value": encode(cmd)})
        for _ in range(40):
            clk.advance(0.02)
            assert node.handle({"type": "INPUT", "id": "tick"})
        statuses = [decode_status(v) for p, v, _ in outputs if p == "arm_status"]
        assert statuses[-1].end_effector is not None
        assert statuses[-1].end_effector.position > 0.85

        assert node.handle({"type": "INPUT", "id": "estop", "value": _json_arr({"reason": "test_estop"})})
        cmd2 = EndEffectorCommand(id="g2", position=0.1, effort=None)
        assert node.handle({"type": "INPUT", "id": "end_effector", "value": encode(cmd2)})
        for _ in range(20):
            clk.advance(0.02)
            assert node.handle({"type": "INPUT", "id": "tick"})
        statuses = [decode_status(v) for p, v, _ in outputs if p == "arm_status"]
        assert statuses[-1].estop is not None
        assert statuses[-1].end_effector.position > 0.80
    finally:
        node.close()


def test_ucx_disconnect_fails_closed_and_exits():
    clk = FakeClock()
    node, outputs = _make_node(clk)
    try:
        assert node.handle({"type": "INPUT", "id": "tick"})
        assert isinstance(node.bridge.transport, MockUcxTransport)
        node.bridge.transport.inject_fault("UCX peer closed")
        clk.advance(0.02)
        alive = node.handle({"type": "INPUT", "id": "tick"})
        assert alive is False
        statuses = [decode_status(v) for p, v, _ in outputs if p == "arm_status"]
        assert statuses[-1].enabled is False
        assert statuses[-1].estop is not None
    finally:
        node.close()


def test_gripper_sustains_preload_when_blocked():
    """When GripperCore reports ``blocked`` on a grasped object, keep pressing toward target."""
    clk = FakeClock()
    node, _outputs = _make_node(clk)
    try:
        assert node.handle({"type": "INPUT", "id": "tick"})
        bridge = node.bridge
        assert bridge.gripper is not None and bridge.map.gripper is not None
        g_idx = bridge.map.gripper.ucx_index

        # Start from wide-open (0.9), then command close (0.0) while pinning the measured
        # jaw position at 0.55 (simulating a rigid cube physically stopping the jaws).
        bridge.gripper.on_measure(0.9, clk.t)
        cmd = EndEffectorCommand(id="grasp-cube", position=0.0, effort=1.0)
        assert node.handle({"type": "INPUT", "id": "end_effector", "value": encode(cmd)})
        for _ in range(30):
            clk.advance(0.02)
            bridge.gripper.on_measure(0.55, clk.t)
        assert bridge.gripper.status().state == "blocked"

        # Verify _apply_command commands preload past contact (< 0.55 norm), not zero-force hold
        contact_rad = bridge.map.gripper.norm_to_rad(0.55)
        sample = bridge.transport.latest_sample()
        assert sample is not None
        q_cur, _ = bridge._extract_chains(sample)
        bridge._apply_command(q_cur, bridge._v_still, clk.t, 0.02, sample=sample)
        assert bridge._ucx_cmd[g_idx] < contact_rad - 1e-3
    finally:
        node.close()
