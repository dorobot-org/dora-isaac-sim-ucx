# SPDX-License-Identifier: Apache-2.0
"""Golden binary fixture and round-trip tests for the Isaac Sim 6.2+ UCX wire codec."""

from pathlib import Path

import numpy as np
import pytest

from dora_isaac_sim_ucx.wire_codec import (
    DL_CUDA,
    DL_UINT,
    JOINT_COMMAND_FILE_ID,
    TAG_IMAGE,
    TAG_IMU,
    TAG_JOINT_COMMAND,
    TAG_JOINT_STATE,
    TAG_TIME,
    WireDecodeError,
    decode_image_meta,
    decode_joint_command,
    decode_joint_state,
    decode_time,
    encode_joint_command,
    encode_joint_state,
    encode_time,
    fnv1a_32,
)

FIXTURES = Path(__file__).parent / "fixtures"


def test_fnv1a_tags_match_isaac_sim_constants():
    assert fnv1a_32("isaac.JointState") == TAG_JOINT_STATE == 0xE2E1A077
    assert fnv1a_32("isaac.JointCommand") == TAG_JOINT_COMMAND == 0x3AD708D3
    assert fnv1a_32("isaac.Time") == TAG_TIME == 0xB1EBCEDF
    assert fnv1a_32("isaac.Image") == TAG_IMAGE == 0x1018C86B
    assert fnv1a_32("isaac.Imu") == TAG_IMU == 0x59EFB15F


def test_golden_joint_state_from_isaac_sim():
    raw = (FIXTURES / "joint_state.bin").read_bytes()
    js = decode_joint_state(raw)
    assert js.timestamp_ns == 20_000_000
    assert js.position.shape == (6,)
    assert js.velocity.shape == (6,)
    assert js.position.dtype == np.float32
    assert np.all(np.isfinite(js.position))
    assert np.all(np.isfinite(js.velocity))


def test_golden_time_from_isaac_sim():
    raw = (FIXTURES / "time.bin").read_bytes()
    t = decode_time(raw)
    assert t.time_ns == 20_000_000


def test_golden_image_meta_from_isaac_sim():
    raw = (FIXTURES / "image_meta.bin").read_bytes()
    img = decode_image_meta(raw)
    assert img.width == 640
    assert img.height == 480
    assert img.encoding == "rgb8"
    assert img.tensor is not None
    assert img.tensor.shape == (480, 640, 3)
    assert img.tensor.dtype_code == DL_UINT
    assert img.tensor.dtype_bits == 8
    assert img.tensor.device_type == DL_CUDA
    assert img.expected_bytes == 640 * 480 * 3


def test_golden_joint_command_has_ijcm_identifier():
    raw = (FIXTURES / "joint_command.bin").read_bytes()
    assert raw[4:8] == JOINT_COMMAND_FILE_ID
    cmd = decode_joint_command(raw)
    assert cmd.position.shape == (6,)
    assert cmd.velocity.shape == (6,)
    assert cmd.effort.shape == (6,)


def test_joint_command_round_trip():
    pos = np.array([0.1, -0.5, 0.8, 0.2, -0.1, 0.6], dtype=np.float32)
    vel = np.array([0.0, 0.1, -0.1, 0.0, 0.0, 0.0], dtype=np.float32)
    eff = np.zeros(6, dtype=np.float32)
    kp = np.full(6, 50.0, dtype=np.float32)
    kd = np.full(6, 5.0, dtype=np.float32)
    names = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
    raw = encode_joint_command(
        pos, 123_456_789, velocity=vel, effort=eff, kp=kp, kd=kd, names=names, frame_id="test"
    )
    assert raw[4:8] == b"IJCM"
    dec = decode_joint_command(raw)
    assert dec.timestamp_ns == 123_456_789
    assert dec.frame_id == "test"
    assert dec.names == names
    np.testing.assert_allclose(dec.position, pos)
    np.testing.assert_allclose(dec.velocity, vel)
    np.testing.assert_allclose(dec.effort, eff)
    np.testing.assert_allclose(dec.kp, kp)
    np.testing.assert_allclose(dec.kd, kd)


def test_joint_state_round_trip():
    pos = np.array([0.0, -1.0, 1.0, 0.0, 0.0, 0.5], dtype=np.float32)
    vel = np.array([0.01, -0.02, 0.03, 0.0, 0.0, 0.0], dtype=np.float32)
    raw = encode_joint_state(pos, vel, 999_000_000, effort=np.zeros(6, dtype=np.float32), frame_id="sim")
    dec = decode_joint_state(raw)
    assert dec.timestamp_ns == 999_000_000
    assert dec.frame_id == "sim"
    np.testing.assert_allclose(dec.position, pos)
    np.testing.assert_allclose(dec.velocity, vel)


def test_time_round_trip():
    raw = encode_time(42_000_000, 41_900_000)
    dec = decode_time(raw)
    assert dec.time_ns == 42_000_000
    assert dec.acqtime_ns == 41_900_000


def test_rejects_malformed_and_missing_ijcm():
    with pytest.raises(WireDecodeError):
        decode_joint_state(b"short")
    with pytest.raises(WireDecodeError):
        decode_joint_command(b"\x00" * 32)
    # Valid JointState lacks "IJCM" identifier -> rejected as JointCommand
    js_raw = (FIXTURES / "joint_state.bin").read_bytes()
    with pytest.raises(WireDecodeError):
        decode_joint_command(js_raw)
    with pytest.raises(ValueError):
        encode_joint_command(np.array([], dtype=np.float32), 1)
