# SPDX-License-Identifier: Apache-2.0
"""Dex1 convention (P0-5, Isaac side): normalised 1.0 = closed, 0.0 = open."""

from pathlib import Path

import numpy as np
import yaml

from dora_isaac_sim_ucx import g1_23_dex1_bridge as bridge

MAP = yaml.safe_load(
    (Path(__file__).resolve().parents[1] / "scenes/g1_23_dex1_joint_map.yaml").read_text()
)


class Clock:
    ns = 1_000_000_000

    def __call__(self):
        return self.ns

    def advance(self, ms=20):
        self.ns += ms * 1_000_000

    def meta(self):
        return {
            "source_id": "test_xr",
            "capture_monotonic_ns": self.ns,
            "capture_utc_ns": self.ns + 1_700_000_000_000_000_000,
            "tracking_state": "OK",
            "calibration_id": "test",
        }


def _drive(value):
    clock = Clock()
    sim = bridge.G1FakeSim(mono_ns=clock)
    target = np.zeros(25, dtype=np.float32)
    target[bridge.BODY_COUNT:] = value
    for _ in range(60):
        clock.advance()
        assert sim.action_joint(target, clock.meta())
        state = sim.tick()["joint_state"].value
    return sim, np.asarray(state)


def _finger_targets(sim, name):
    index = bridge.JOINT_NAMES_25[bridge.BODY_COUNT:].index(name)
    start = bridge.BODY_COUNT + index * 2
    return sim.transport.command[start:start + 2]


def test_dex1_action_one_closes_isaac_fingers():
    sim, state = _drive(1.0)
    for name in bridge.JOINT_NAMES_25[bridge.BODY_COUNT:]:
        np.testing.assert_allclose(_finger_targets(sim, name), MAP["grippers"][name]["closed_m"])
    np.testing.assert_allclose(state[bridge.BODY_COUNT:], [1.0, 1.0])


def test_dex1_action_zero_opens_isaac_fingers():
    sim, state = _drive(0.0)
    for name in bridge.JOINT_NAMES_25[bridge.BODY_COUNT:]:
        np.testing.assert_allclose(_finger_targets(sim, name), MAP["grippers"][name]["open_m"])
    np.testing.assert_allclose(state[bridge.BODY_COUNT:], [0.0, 0.0])


def test_dex1_action_half_is_the_midpoint_of_the_stroke():
    sim, state = _drive(0.5)
    for name in bridge.JOINT_NAMES_25[bridge.BODY_COUNT:]:
        gripper = MAP["grippers"][name]
        mid = (gripper["open_m"] + gripper["closed_m"]) / 2
        np.testing.assert_allclose(_finger_targets(sim, name), mid)
    np.testing.assert_allclose(state[bridge.BODY_COUNT:], [0.5, 0.5], atol=1e-6)
