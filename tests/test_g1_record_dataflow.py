# SPDX-License-Identifier: Apache-2.0
"""The G1 record dataflows route xr_teleop through robot_gate into Isaac and the dorobot recorder."""

from pathlib import Path

import pytest
import yaml

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
ISAAC = EXAMPLES / "dataflow-g1-23-dex1-isaac-record.yml"
FAKE = EXAMPLES / "dataflow-g1-23-dex1-fake-record.yml"
TELEVUER = EXAMPLES / "dataflow-g1-23-dex1-isaac-televuer-record.yml"
NODE_IDS = {"xr_teleop", "robot_gate", "zenoh_bridge", "isaac_g1", "recorder"}
GATE_OUTPUTS = {
    "action_joint", "estop", "release", "cmd_response", "capabilities", "state", "safety_event",
    "gate_status",
}


def _nodes(path):
    return {node["id"]: node for node in yaml.safe_load(path.read_text())["nodes"]}


@pytest.mark.parametrize("path", [ISAAC, FAKE], ids=["isaac", "fake"])
def test_record_dataflow_wires_the_gate_and_recorder(path):
    nodes = _nodes(path)
    assert set(nodes) == NODE_IDS

    gate = nodes["robot_gate"]
    assert gate["args"] == (
        "-m dorobot.nodes.robot_gate --robot-profile unitree_g1_23dof_dex1 --robot-id g1-shelf-sim"
    )
    assert gate["inputs"] == {
        "tick": "dora/timer/millis/20",
        "action_in": "xr_teleop/action_joint",
        "tracking_status": "xr_teleop/tracking_status",
        "xr_gesture": "xr_teleop/xr_gesture",
        "robot_status": "isaac_g1/robot_status",
        "joint_state": "isaac_g1/joint_state",
        "cmd_request": "zenoh_bridge/cmd_request",
    }
    assert set(gate["outputs"]) == GATE_OUTPUTS

    isaac = nodes["isaac_g1"]
    assert isaac["inputs"] == {
        "tick": "dora/timer/millis/20",
        "action_joint": "robot_gate/action_joint",
        "estop": "robot_gate/estop",
        "release": "robot_gate/release",
        "xr_gesture": "xr_teleop/xr_gesture",
    }
    assert "robot_status" in isaac["outputs"]

    xr = nodes["xr_teleop"]
    assert xr["args"] == "-m dorobot.teleop.xr --robot-profile unitree_g1_23dof_dex1 --source mock"
    assert xr["inputs"]["recorder_cmd"] == "recorder/calibrate_xr_cmd"
    assert xr["inputs"]["gate_status"] == "robot_gate/gate_status"

    bridge = nodes["zenoh_bridge"]
    assert bridge["args"] == "-m arp_sdk.conformance.zenoh_bridge_node"
    assert bridge["env"] == {
        "ROBOT_ID": "g1-shelf-sim",
        "ZENOH_LISTEN_ENDPOINT": "",
        "ZENOH_CONNECT_ENDPOINTS": "tcp/127.0.0.1:7447",
        "ZENOH_BRIDGE_CAPABILITIES_REPUBLISH_S": "5",
    }
    assert bridge["inputs"] == {
        port: f"robot_gate/{port}" for port in ("cmd_response", "capabilities", "state", "safety_event")
    }
    assert bridge["outputs"] == ["cmd_request"]

    recorder = nodes["recorder"]
    assert "--zenoh-connect tcp/127.0.0.1:7447 --zenoh-mode client" in recorder["args"]
    assert recorder["inputs"]["tick"] == "dora/timer/millis/100"
    assert recorder["inputs"]["head_rgb"] == "isaac_g1/image_head_rgb"
    assert recorder["inputs"]["gate_status"] == "robot_gate/gate_status"
    assert recorder["outputs"] == ["calibrate_xr_cmd"]


def test_record_dataflows_differ_only_in_the_isaac_backend():
    isaac, fake = _nodes(ISAAC), _nodes(FAKE)
    assert isaac["isaac_g1"]["args"].endswith("--backend ucx")
    assert fake["isaac_g1"]["args"].endswith("--backend fake")
    isaac["isaac_g1"].pop("args")
    fake["isaac_g1"].pop("args")
    assert isaac == fake


def _xr_args(path):
    return _nodes(path)["xr_teleop"]["args"].split()


def _strip_xr_source(path):
    """The whole dataflow with `--source <x>` and `--scenario <x>` removed from xr_teleop's args."""
    df = yaml.safe_load(path.read_text())
    for node in df["nodes"]:
        if node["id"] == "xr_teleop":
            args, kept = node["args"].split(), []
            skip = False
            for arg in args:
                if skip:
                    skip = False
                elif arg in ("--source", "--scenario"):
                    skip = True
                else:
                    kept.append(arg)
            node["args"] = " ".join(kept)
    return df


def test_televuer_record_differs_from_isaac_record_only_in_xr_source():
    real = _xr_args(TELEVUER)
    assert real.count("--source") == 1
    assert real[real.index("--source") + 1] == "televuer"
    assert "--scenario" not in real
    assert _strip_xr_source(TELEVUER) == _strip_xr_source(ISAAC)
