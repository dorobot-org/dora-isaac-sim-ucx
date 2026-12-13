# SPDX-License-Identifier: Apache-2.0
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
PACK_NAME = "g1-23-dex1-isaac-sim"
PACK_DIR = ROOT / "packs" / PACK_NAME
JOINT_NAMES = [
    "left_hip_pitch", "left_hip_roll", "left_hip_yaw", "left_knee",
    "left_ankle_pitch", "left_ankle_roll",
    "right_hip_pitch", "right_hip_roll", "right_hip_yaw", "right_knee",
    "right_ankle_pitch", "right_ankle_roll", "waist_yaw",
    "left_shoulder_pitch", "left_shoulder_roll", "left_shoulder_yaw",
    "left_elbow", "left_wrist_roll",
    "right_shoulder_pitch", "right_shoulder_roll", "right_shoulder_yaw",
    "right_elbow", "right_wrist_roll",
    "left_dex1_gripper", "right_dex1_gripper",
]


def load(path):
    assert path.is_file(), f"Missing {path.name}"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def test_pack_and_simulation_execution_profile():
    pack = load(PACK_DIR / "pack.yaml")
    execution = load(PACK_DIR / "execution.yaml")
    assert pack["apiVersion"] == "openrobot.dev/v1alpha1"
    assert pack["kind"] == "RobotPack"
    assert pack["metadata"]["name"] == execution["robot_id"] == PACK_NAME
    assert pack["robot"]["embodiment"] == "humanoid"
    assert {item["name"] for item in pack["safetyPrimitives"]} >= {"estop"}
    assert {item["id"] for item in pack["provides"]["capabilities"]} == {
        "robot.teleop.stream", "robot.state.snapshot"
    }
    assert execution["simulation"] is True
    assert execution["versions"]["schema"] == "robot-exec/2"
    assert [item["resource"] for item in execution["components"]] == [
        "upper_body", "left_gripper", "right_gripper"
    ]
    assert execution["components"][0]["endpoint"]["host"] == "127.0.0.1"
    assert (PACK_DIR / execution["joint_map"]).resolve().is_file()


def load_joint_map():
    return load(ROOT / "scenes" / "g1_23_dex1_joint_map.yaml")


def test_frozen_joint_order_and_symmetric_grippers():
    joint_map = load_joint_map()
    assert joint_map["joint_names"] == JOINT_NAMES
    wire = joint_map["ucx_joint_names"]
    assert wire[:23] == [f"{name}_joint" for name in JOINT_NAMES[:23]]
    assert len(set(wire)) == len(wire) == 27
    for index, name in enumerate(JOINT_NAMES[23:]):
        gripper = joint_map["grippers"][name]
        assert [gripper["joint"], *gripper["mimic_joints"]] == wire[23 + 2 * index:25 + 2 * index]
        assert 0 <= gripper["closed_m"] < gripper["open_m"]
        assert [gripper["open_normalized"], gripper["closed_normalized"]] == [0.0, 1.0]


def test_frozen_camera_and_imu_names():
    joint_map = load_joint_map()
    cameras = joint_map["cameras"]
    assert list(cameras) == ["head_rgb", "left_wrist_rgb", "right_wrist_rgb"]
    assert [cam["model"] for cam in cameras.values()] == ["D435i", "D405", "D405"]
    assert [cam["parent_link"] for cam in cameras.values()] == [
        "torso_link", "left_wrist_roll_link", "right_wrist_roll_link"
    ]
    for cam in cameras.values():
        assert (cam["width"], cam["height"], cam["fps"]) == (640, 480, 30)
        assert len(cam["xyz_m"]) == len(cam["rpy_deg"]) == 3
    imu = joint_map["imu"]
    assert imu["name"] == "imu_state"
    assert imu["xyz_m"] == cameras["head_rgb"]["xyz_m"]
    assert imu["layout"] == ["quat[4]", "gyro[3]", "accel[3]"]
