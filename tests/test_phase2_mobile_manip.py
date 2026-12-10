# SPDX-License-Identifier: Apache-2.0
"""Phase 2 unit & golden fixture tests: Odometry/IMU wire codecs, DPT1, dora-nav,
chassis_contract 1.3, dual-finger B601-RS mobile-manipulator node, and arp-sdk pack pin.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from dora_moveit.arm_api.capabilities import build_capabilities
from dora_moveit.controller.messages import EndEffectorCommand, encode
from dora_moveit.description.arm import load_arm_description

from dora_isaac_sim_ucx.chassis import ChassisConfig, ChassisController, parse_estop_payload
from dora_isaac_sim_ucx.dpt1_codec import (
    KIND_DYNAMIC_BATCH,
    KIND_FRAME_MANIFEST,
    KIND_STATIC_BATCH,
    Dpt1DecodeError,
    Dpt1Sample,
    decode_dpt1_packet,
    encode_frame_manifest,
    encode_tf_batch,
    fnv1a_64,
)
from dora_isaac_sim_ucx.mobile_manip_node import build_mobile_manip_node_from_env
from dora_isaac_sim_ucx.nav_codec import (
    GRAVITY_M_S2,
    build_imu_v1_payload,
    build_odom_wheel_v2_payload,
    build_pose_map_base_v1_payload,
    decode_cloud_mid360_v1,
    decode_cloud_xyzi_v1,
    diff_drive_wheel_velocities,
    encode_cloud_mid360_v1,
    encode_cloud_xyzi_v1,
    wheel_velocities_to_twist,
)
from dora_isaac_sim_ucx.wire_codec import (
    decode_imu,
    decode_odometry,
    encode_imu,
    encode_odometry,
)

PKG_ROOT = Path(__file__).resolve().parents[1]
FIXTURES = PKG_ROOT / "tests" / "fixtures"


# ------------------------------------------------------------------ Golden Isaac Sim 6.2.0.1 wire fixtures


def test_golden_odometry_fixture():
    raw = (FIXTURES / "odometry.bin").read_bytes()
    assert len(raw) > 100
    odom = decode_odometry(raw)
    assert odom.position.shape == (3,)
    assert odom.orientation_wxyz.shape == (4,)
    assert odom.linear_velocity.shape == (3,)
    assert odom.angular_velocity.shape == (3,)
    assert np.all(np.isfinite(odom.position))
    assert abs(float(np.linalg.norm(odom.orientation_wxyz)) - 1.0) < 1e-2
    qx, qy, qz, qw = odom.orientation_xyzw
    assert abs(qw - float(odom.orientation_wxyz[0])) < 1e-6


def test_golden_imu_fixture():
    raw = (FIXTURES / "imu.bin").read_bytes()
    assert len(raw) >= 100
    imu = decode_imu(raw)
    assert imu.frame_id == "base_link"
    assert imu.flags == 1
    assert imu.linear_acceleration.shape == (3,)
    assert imu.angular_velocity.shape == (3,)
    # Stationary robot on floor: z acceleration ~ +9.81 m/s^2
    assert 8.5 < float(imu.linear_acceleration[2]) < 11.0


def test_odometry_and_imu_roundtrip():
    odom_raw = encode_odometry([1.2, -0.5, 0.0], [1.0, 0.0, 0.0, 0.0], [0.3, 0.0, 0.0], [0.0, 0.0, 0.4], 123456)
    odom = decode_odometry(odom_raw)
    assert odom.timestamp_ns == 123456
    assert np.allclose(odom.position, [1.2, -0.5, 0.0], atol=1e-5)
    assert np.allclose(odom.linear_velocity, [0.3, 0.0, 0.0], atol=1e-5)
    assert np.allclose(odom.angular_velocity, [0.0, 0.0, 0.4], atol=1e-5)

    imu_raw = encode_imu([0.0, 0.0, 0.0, 1.0], [0.01, -0.02, 0.3], [0.1, 0.2, 9.81], 999999, frame_id="imu_link")
    imu = decode_imu(imu_raw)
    assert imu.timestamp_ns == 999999
    assert imu.frame_id == "imu_link"
    assert np.allclose(imu.linear_acceleration, [0.1, 0.2, 9.81], atol=1e-5)
    assert np.allclose(imu.angular_velocity, [0.01, -0.02, 0.3], atol=1e-5)


# ------------------------------------------------------------------ DPT1 codec


def test_dpt1_manifest_and_batches_roundtrip():
    frames = ["map", "base_footprint", "base_link", "laser_frame", "arm_base", "gripper_end"]
    man_bytes = encode_frame_manifest(frames)
    assert man_bytes[:4] == b"DPT1"
    assert len(man_bytes) == 16 + len(frames) * 80
    kind, entries = decode_dpt1_packet(man_bytes)
    assert kind == KIND_FRAME_MANIFEST
    assert [name for _, name in entries] == frames
    assert entries[0][0] == fnv1a_64("map")

    s1 = Dpt1Sample.from_names("map", "base_footprint", 1_000_000_000, [1.5, -0.2, 0.0], [0.0, 0.0, 0.0, 1.0])
    dyn_bytes = encode_tf_batch([s1], static=False)
    assert len(dyn_bytes) == 16 + 80
    dkind, drecs = decode_dpt1_packet(dyn_bytes)
    assert dkind == KIND_DYNAMIC_BATCH
    assert drecs[0].parent_key == fnv1a_64("map")
    assert drecs[0].child_key == fnv1a_64("base_footprint")
    assert drecs[0].stamp_ns == 1_000_000_000
    assert drecs[0].translation == pytest.approx((1.5, -0.2, 0.0))

    stat_bytes = encode_tf_batch([s1], static=True)
    skind, srecs = decode_dpt1_packet(stat_bytes)
    assert skind == KIND_STATIC_BATCH
    assert srecs[0].stamp_ns == 0

    with pytest.raises(Dpt1DecodeError):
        decode_dpt1_packet(b"BAD!" + dyn_bytes[4:])


# ------------------------------------------------------------------ dora-nav sensor codecs


def test_nav_codecs_and_kinematics():
    pts = np.array([[1.0, 2.0, 0.5, 100.0], [-3.0, 0.0, 1.2, 42.0]], dtype=np.float32)
    xyzi = encode_cloud_xyzi_v1(pts, 12.5)
    stamp, dec = decode_cloud_xyzi_v1(xyzi)
    assert stamp == pytest.approx(12.5)
    assert np.allclose(dec, pts)

    m360 = encode_cloud_mid360_v1(pts, 12.5, seq=7)
    seq, stamp2, spts = decode_cloud_mid360_v1(m360)
    assert seq == 7 and stamp2 == pytest.approx(12.5)
    assert len(spts) == 2
    assert float(spts["x"][0]) == pytest.approx(1.0)

    imu_v1 = build_imu_v1_payload(
        timestamp_s=1.0, linear_accel_m_s2=[0.0, 0.0, GRAVITY_M_S2], angular_vel_rad_s=[0.0, 0.0, 0.25]
    )
    assert imu_v1["linear_acceleration"]["z"] == pytest.approx(1.0, abs=1e-5)

    odom = build_odom_wheel_v2_payload(
        timestamp_s=1.0,
        stamp_mono_s=10.0,
        seq=3,
        position_xyz=[1.0, 2.0, 0.0],
        orientation_xyzw=[0.0, 0.0, 0.0, 1.0],
        linear_xyz=[0.3, 0.0, 0.0],
        angular_xyz=[0.0, 0.0, 0.2],
    )
    assert odom["header"]["frame_id"] == "wheel_odom"
    assert odom["header"]["child_frame_id"] == "wheel_base_footprint"

    truth = build_pose_map_base_v1_payload(
        timestamp_s=1.0, stamp_mono_s=10.0, position_xyz=[0.1, 0.2, 0.0], orientation_xyzw=[0.0, 0.0, 0.0, 1.0]
    )
    assert truth["header"]["frame_id"] == "map"

    wheels = diff_drive_wheel_velocities(0.4, 0.5)
    vx, wz = wheel_velocities_to_twist(*wheels)
    assert vx == pytest.approx(0.4)
    assert wz == pytest.approx(0.5)


# ------------------------------------------------------------------ chassis_contract 1.3 safety tests


def test_chassis_contract_safety_state_machine():
    cfg = ChassisConfig(max_linear_m_s=0.6, max_reverse_m_s=0.0, max_angular_rad_s=1.0, cmd_timeout_s=0.5)
    c = ChassisController(cfg, clock_domain="test-boot-id")

    # C1: boot disarmed
    assert not c.armed
    assert c.compute_wheel_command(now_mono=1.0) == (0.0, 0.0, 0.0, 0.0)

    # C10: arm refused without feedback
    assert not c.on_arm(True, now_mono=1.0)
    assert c.reason == "arm_refused:no_feedback"

    # Provide fresh feedback -> arm succeeds
    c.on_feedback(wheel_vel_rad_s=(0.0, 0.0, 0.0, 0.0), now_mono=1.0, source_ns=1_000_000_000)
    assert c.on_arm(True, now_mono=1.05)
    assert c.armed

    # C3: speed clamping (forward capped to 0.6, reverse clamped to 0 when max_reverse=0)
    c.on_cmd_vel({"linear": {"x": 2.0}, "angular": {"z": -3.0}}, now_mono=1.1)
    w = c.compute_wheel_command(now_mono=1.12)
    vx, wz = wheel_velocities_to_twist(*w)
    assert vx == pytest.approx(0.6)
    assert wz == pytest.approx(-1.0)

    c.on_cmd_vel({"linear": {"x": -0.5}, "angular": {"z": 0.0}}, now_mono=1.2)
    w_rev = c.compute_wheel_command(now_mono=1.22)
    assert wheel_velocities_to_twist(*w_rev)[0] == pytest.approx(0.0)

    # C4: cmd timeout (> 0.5s) zeros wheels
    c.on_feedback(wheel_vel_rad_s=(0.0, 0.0, 0.0, 0.0), now_mono=1.8, source_ns=1_800_000_000)
    assert c.compute_wheel_command(now_mono=1.8) == (0.0, 0.0, 0.0, 0.0)

    # C6: malformed estop fails closed to True
    for bad in (b"", "", "not-json", "{}", '{"estop": 1}', '{"estop": "false"}', None):
        assert parse_estop_payload(bad) is True

    c.on_estop(b"")
    assert c.estop and not c.armed
    assert not c.on_arm(True, now_mono=1.85)
    assert c.reason == "arm_refused:estop"

    # Release estop stays disarmed until explicit re-arm
    c.on_estop({"estop": False})
    assert not c.estop and not c.armed
    assert c.on_arm(True, now_mono=1.9)

    # C8: upstream lost disarms immediately
    c.on_upstream_lost()
    assert not c.armed and c.reason == "upstream_lost"

    # SDK 1.2 state payload format
    st = c.build_state_payload(now_wall=100.0, now_mono=1.95)
    assert st["source_id"] == cfg.source_id
    assert st["source_timestamp"]["clock_domain"] == "test-boot-id"
    assert st["source_timestamp"]["value_ns"].isdigit()
    assert st["linear_speed_m_s"] >= 0.0
    assert st["angular_speed_rad_s"] >= 0.0


# ------------------------------------------------------------------ Unified mobile-manip mock E2E + Pack pin


def test_mobile_manip_node_mock_drives_wheels_and_dual_gripper():
    outputs = []
    t_mono = [1.0]

    def out(port, data, metadata=None):
        outputs.append((port, data, metadata))

    env = {
        "ROBOT_DESCRIPTION": str(PKG_ROOT / "arms" / "b601_rs.arm.yaml"),
        "ISAAC_JOINT_MAP": str(PKG_ROOT / "scenes" / "tracer_b601_joint_map.yaml"),
        "ISAAC_UCX_TRANSPORT": "mock",
        "ISAAC_PUBLISH_CAMERA": "1",
        "ISAAC_PUBLISH_CLOCK": "1",
    }
    node = build_mobile_manip_node_from_env(env, out, clock=lambda: t_mono[0], wall=lambda: t_mono[0])
    try:
        # Tick once to prime feedback
        assert node.handle({"type": "INPUT", "id": "tick"})
        t_mono[0] += 0.02

        # Arm chassis and command forward + turn
        assert node.handle({"type": "INPUT", "id": "arm", "value": json.dumps({"arm": True}).encode()})
        assert node.chassis.armed
        assert node.handle(
            {"type": "INPUT", "id": "cmd_vel", "value": json.dumps({"linear": {"x": 0.4}, "angular": {"z": 0.5}}).encode()}
        )
        # Command gripper open -> both gripper_joint1 and gripper_joint2 should move identically!
        assert node.handle(
            {"type": "INPUT", "id": "end_effector", "value": encode(EndEffectorCommand(id="g1", position=1.0, effort=None))}
        )

        for _ in range(30):
            t_mono[0] += 0.02
            assert node.handle({"type": "INPUT", "id": "tick"})

        sample = node.bridge.transport.latest_sample()
        assert sample is not None
        # Dual gripper fingers both moved toward open_rad = 0.045
        assert sample.position[10] > 0.035
        assert sample.position[11] > 0.035
        assert abs(sample.position[10] - sample.position[11]) < 1e-6
        # Chassis displaced forward via mock wheel kinematics
        odom_s = node.bridge.transport.latest_odometry()
        assert odom_s is not None and odom_s.position[0] > 0.15
        ports = {p for p, _, _ in outputs}
        assert {"arm_joint_state", "arm_status", "chassis_state", "odom", "imu", "camera_front_rgb", "camera_wrist_rgb", "sim_clock"} <= ports
    finally:
        node.close()


def test_tracer_b601_arp_pack_and_digest_pin():
    pack_dir = PKG_ROOT / "packs" / "tracer-b601-isaac-sim"
    pack = yaml.safe_load((pack_dir / "pack.yaml").read_text(encoding="utf-8"))
    assert pack["metadata"]["name"] == "tracer-b601-isaac-sim"
    assert pack["robot"]["embodiment"] == "mobile_manipulator"

    prof = yaml.safe_load((pack_dir / "execution.yaml").read_text(encoding="utf-8"))
    assert prof["simulation"] is True
    assert prof["versions"]["schema"] == "robot-exec/2"
    assert prof["interlocks"]["arm_requires_still_base"] is True
    assert [c["resource"] for c in prof["components"]] == ["base", "arm", "gripper"]

    arm = prof["components"][1]
    desc = load_arm_description(PKG_ROOT / "arms" / "b601_rs.arm.yaml")
    caps = build_capabilities(
        desc,
        "main",
        "gripper",
        None,
        30.0,
        9101,
        None,
        "00000000-0000-0000-0000-000000000000",
        managed=True,
    )
    assert arm["capabilities"]["digest"] == caps["description_sha256"]
    assert arm["capabilities"]["component_robot"] == "b601_rs"
