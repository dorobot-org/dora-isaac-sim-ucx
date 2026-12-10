# SPDX-License-Identifier: Apache-2.0
"""Validate the arp-sdk RobotPack and robot-exec/2 execution profile for SO-101 Isaac Sim."""

from pathlib import Path

import yaml

from dora_moveit.arm_api.capabilities import build_capabilities
from dora_moveit.description.arm import load_arm_description

PKG_ROOT = Path(__file__).resolve().parents[1]
PACK_DIR = PKG_ROOT / "packs" / "so101-isaac-sim"


def test_pack_yaml_structure():
    pack = yaml.safe_load((PACK_DIR / "pack.yaml").read_text(encoding="utf-8"))
    assert pack["apiVersion"] == "openrobot.dev/v1alpha1"
    assert pack["kind"] == "RobotPack"
    assert pack["metadata"]["name"] == "so101-isaac-sim"
    assert pack["robot"]["embodiment"] == "arm"
    primitives = {p["name"] for p in pack["safetyPrimitives"]}
    assert {"estop", "heartbeat", "release-control"} <= primitives
    cap_ids = {c["id"] for c in pack["provides"]["capabilities"]}
    assert {"robot.arm.move-named", "robot.arm.move-joints", "robot.gripper.command", "robot.state.snapshot"} <= cap_ids


def test_execution_yaml_pin_matches_so101_arm_description():
    prof = yaml.safe_load((PACK_DIR / "execution.yaml").read_text(encoding="utf-8"))
    assert prof["simulation"] is True
    assert prof["versions"]["schema"] == "robot-exec/2"
    assert [c["resource"] for c in prof["components"]] == ["arm", "gripper"]
    arm = prof["components"][0]
    assert arm["provider"] == "arm-exec/2"
    assert arm["endpoint"]["host"] == "127.0.0.1"

    # Recompute description_sha256 offline from arms/so101.arm.yaml and assert exact match.
    desc = load_arm_description(PKG_ROOT / "arms" / "so101.arm.yaml")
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
    assert arm["capabilities"]["api"] == caps["api"]
    assert arm["capabilities"]["digest"] == caps["description_sha256"]
    assert arm["capabilities"]["component_robot"] == desc.name
