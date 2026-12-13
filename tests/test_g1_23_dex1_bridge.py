# SPDX-License-Identifier: Apache-2.0
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import yaml

from dora_isaac_sim_ucx.transport import CameraFrame, ImuSample, JointSample

MAP = yaml.safe_load(
    (Path(__file__).resolve().parents[1] / "scenes/g1_23_dex1_joint_map.yaml").read_text()
)


@pytest.fixture
def bridge_module():
    assert importlib.util.find_spec("dora_isaac_sim_ucx.g1_23_dex1_bridge") is not None
    from dora_isaac_sim_ucx import g1_23_dex1_bridge

    return g1_23_dex1_bridge


class Clock:
    ns = 1_000_000_000

    def __call__(self):
        return self.ns

    def advance(self, ms=20):
        self.ns += ms * 1_000_000

    def action_meta(self, tracking="OK"):
        return {
            "source_id": "test_xr",
            "capture_monotonic_ns": self.ns,
            "capture_utc_ns": self.ns + 1_700_000_000_000_000_000,
            "tracking_state": tracking,
            "calibration_id": "test",
        }


def sample(sim, clock, target=None, tracking="OK"):
    clock.advance()
    if target is not None:
        assert sim.action_joint(target, clock.action_meta(tracking)) == (tracking == "OK")
    return sim.tick()["joint_state"].value


def test_fake_joint_clamp_stance_and_estop(bridge_module):
    clock = Clock()
    sim = bridge_module.G1FakeSim(mono_ns=clock)
    assert tuple(MAP["joint_names"]) == bridge_module.JOINT_NAMES_25
    initial = sample(sim, clock)
    target = np.full(25, 100, dtype=np.float32)
    target[24] = -100
    moving = sample(sim, clock, target)
    assert 0 < moving[12] - initial[12] <= 0.080001
    for _ in range(60):
        q = sample(sim, clock, target)
    np.testing.assert_array_equal(q[:12], initial[:12])
    np.testing.assert_allclose(q[12:23], np.asarray(MAP["limits_rad"])[12:, 1], atol=1e-5)
    np.testing.assert_array_equal(q[23:], [1, 0])

    q = sample(sim, clock, np.zeros(25, dtype=np.float32))
    sim.estop()
    for _ in range(20):
        assert not sim.action_joint(target, clock.action_meta())
        stopped = sample(sim, clock)
        assert np.max(np.abs(stopped - q)) < 0.001


def test_fake_tracking_and_watchdog_hold(bridge_module):
    clock = Clock()
    sim = bridge_module.G1FakeSim(mono_ns=clock)
    target = np.ones(25, dtype=np.float32)
    first = sample(sim, clock, target)
    np.testing.assert_array_equal(sample(sim, clock, target, "LOST"), first)
    assert not sim.action_joint(np.ones(24), clock.action_meta())
    assert not sim.action_joint(np.full(25, np.nan), clock.action_meta())
    next_position = sample(sim, clock, target)
    clock.advance(101)
    assert not sim.action_joint(target, {**clock.action_meta(), "capture_monotonic_ns": clock.ns - 101_000_000})
    np.testing.assert_array_equal(sample(sim, clock), next_position)

    moving = sample(sim, clock, target)
    clock.advance(101)
    np.testing.assert_array_equal(sample(sim, clock), moving)


def test_fake_blocked_fingers_keep_preload_until_released(bridge_module):
    clock = Clock()
    contacts = {"left_dex1_gripper": 0.4}
    sim = bridge_module.G1FakeSim(mono_ns=clock, contact_closure=contacts)
    target = np.ones(25, dtype=np.float32)
    for _ in range(16):
        q = sample(sim, clock, target)
    np.testing.assert_allclose(q[23:], [0.4, 1.0])
    # Remove the obstruction while the last command is still fresh.
    sim.contact_closure.clear()
    assert sample(sim, clock)[23] > 0.4
    q = sample(sim, clock)
    sim.estop()
    np.testing.assert_allclose(sample(sim, clock), q)


def test_fake_frozen_sensor_payloads_and_capture_metadata(bridge_module):
    clock = Clock()
    sim = bridge_module.G1FakeSim(mono_ns=clock, utc_ns=lambda: clock() + 10_000_000)
    first = sim.tick()
    clock.advance(40)
    second = sim.tick()
    expected = {"joint_state", "imu_state", *MAP["cameras"]}
    assert first.keys() == second.keys() == expected
    for port in expected:
        meta = first[port].metadata
        assert {"source_id", "capture_monotonic_ns", "capture_utc_ns"} <= meta.keys()
        assert meta["capture_utc_ns"] == meta["capture_monotonic_ns"] + 10_000_000
        assert second[port].metadata["capture_monotonic_ns"] > meta["capture_monotonic_ns"]
    assert first["joint_state"].value.dtype == np.float32
    assert first["joint_state"].value.shape == (25,)
    imu = first["imu_state"].value
    assert imu.dtype == np.float32 and imu.shape == (10,)
    np.testing.assert_allclose(imu, [0, 0, 0, 1, 0, 0, 0, 0, 0, 9.81])
    for name in MAP["cameras"]:
        frame = first[name]
        assert frame.value.dtype == np.uint8 and frame.value.size == 640 * 480 * 3
        assert frame.metadata["encoding"] == "rgb8"
        assert (frame.metadata["width"], frame.metadata["height"]) == (640, 480)


def test_live_maps_named_ucx_state_and_three_images(bridge_module):
    clock = Clock()
    names = tuple(reversed(MAP["ucx_joint_names"]))
    # In canonical order the two finger pairs are half closed and fully open.
    joints = np.array([0.0] * 23 + [0.02, 0.02, 0.0375, 0.0375])[::-1]

    class Backend:
        def latest_sample(self):
            return JointSample(joints, np.zeros(27), np.zeros(27), 10, clock(), names)

        def set_command(self, value):
            self.command = value

        def step_if_sync(self, dt_s):
            pass

        def fault_reason(self):
            return None

        def latest_imu(self):
            return ImuSample((0, 0, 0, 1), np.ones(3), np.arange(3), 0, 10, clock())

        def pop_tagged_camera_frame(self, tag):
            return CameraFrame(1, 1, "rgba8", 10, clock(), b"\x01\x02\x03\xff")

    backend = Backend()
    sim = bridge_module.G1IsaacBridge(backend, mono_ns=clock)
    first = sim.tick()
    np.testing.assert_allclose(first["joint_state"].value[23:], [0.5, 0])
    np.testing.assert_array_equal(first["imu_state"].value, [0, 0, 0, 1, 1, 1, 1, 0, 1, 2])
    for name in MAP["cameras"]:
        np.testing.assert_array_equal(first[name].value, [1, 2, 3])
    np.testing.assert_allclose(backend.command, joints)
    target = np.ones(25, dtype=np.float32)
    clock.advance()
    assert sim.action_joint(target, clock.action_meta())
    sim.tick()
    np.testing.assert_allclose(backend.command[-12:], 0)
    np.testing.assert_allclose(backend.command[:4], [0.0347, 0.0347, 0.0172, 0.0172])


def test_action_received_before_first_tick_still_expires(bridge_module):
    clock = Clock()
    sim = bridge_module.G1FakeSim(mono_ns=clock)
    before_expiry = sample(sim, clock, np.ones(25, dtype=np.float32))
    clock.advance(101)
    np.testing.assert_array_equal(sample(sim, clock), before_expiry)
