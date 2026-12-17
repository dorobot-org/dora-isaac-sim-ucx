# SPDX-License-Identifier: Apache-2.0
"""The G1 record dataflows route xr_teleop through robot_gate into Isaac and the dorobot recorder."""

from pathlib import Path

import pytest
import yaml

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
ISAAC = EXAMPLES / "dataflow-g1-23-dex1-isaac-record.yml"
FAKE = EXAMPLES / "dataflow-g1-23-dex1-fake-record.yml"
TELEVUER = EXAMPLES / "dataflow-g1-23-dex1-isaac-televuer-record.yml"
CONTROLLERS = EXAMPLES / "dataflow-g1-23-dex1-isaac-controllers-record.yml"
ALL_RECORD = [ISAAC, FAKE, TELEVUER, CONTROLLERS]
CONTROLLERS_PROFILE = "unitree_g1_23dof_dex1_isaac_controllers"
# Its profile lets a controller button discard a take, so a discarded one must stay recoverable.
KEEP_DISCARDED = " --keep-discarded --purge-discarded-after-days 7"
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
    assert recorder["inputs"]["action_joint"] == "robot_gate/action_joint"
    assert recorder["inputs"]["intent_joint"] == "xr_teleop/action_joint"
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


def _arg_value(args, flag):
    tokens = args.split()
    assert tokens.count(flag) == 1, flag
    return tokens[tokens.index(flag) + 1]


@pytest.mark.parametrize("path", ALL_RECORD, ids=lambda p: p.stem)
def test_all_record_dataflows_take_action_from_gate_and_intent_from_xr(path):
    recorder = _nodes(path)["recorder"]
    assert recorder["inputs"]["action_joint"] == "robot_gate/action_joint"
    assert recorder["inputs"]["intent_joint"] == "xr_teleop/action_joint"
    assert _arg_value(recorder["args"], "--action-definition") == "gate_forwarded"


@pytest.mark.parametrize("path", ALL_RECORD, ids=lambda p: p.stem)
def test_all_record_dataflows_wire_gate_status_and_joint_state_to_xr(path):
    inputs = _nodes(path)["xr_teleop"]["inputs"]
    assert inputs["gate_status"] == "robot_gate/gate_status"
    assert inputs["joint_state"] == "isaac_g1/joint_state"


def test_controllers_dataflow_uses_isaac_controllers_profile_everywhere():
    nodes = _nodes(CONTROLLERS)
    for node_id in ("xr_teleop", "robot_gate", "recorder"):
        assert _arg_value(nodes[node_id]["args"], "--robot-profile") == CONTROLLERS_PROFILE, node_id


def _declared_diff(df):
    """Reduce a controllers or televuer dataflow to what must be identical between them."""
    for node in df["nodes"]:
        args = node["args"].split()
        if node["id"] in ("xr_teleop", "robot_gate", "recorder"):
            args[args.index("--robot-profile") + 1] = "PROFILE"
        if node["id"] == "recorder":
            kept, skip = [], False
            for arg in args:
                if arg in ("--collection-meta", "--collection-meta-env"):
                    skip = True
                elif skip:
                    skip = False
                else:
                    kept.append(arg)
            args = kept
        node["args"] = " ".join(args).replace(KEEP_DISCARDED, "")
        if node["id"] == "xr_teleop":
            for port in (
                "isaac_g1/image_head_rgb", "isaac_g1/image_left_wrist_rgb",
                "isaac_g1/image_right_wrist_rgb", "recorder/recorder_status",
            ):
                node["inputs"] = {k: v for k, v in node["inputs"].items() if v != port}
            node["outputs"] = [o for o in node["outputs"] if o != "xr_controls"]
        if node["id"] == "recorder":
            node["inputs"].pop("xr_controls", None)
            node["inputs"].pop("robot_status", None)  # plan ruling P8: the bridge's release session and stops
            node["outputs"] = [o for o in node["outputs"] if o != "recorder_status"]
    return df


def test_controllers_dataflow_differs_from_televuer_only_in_declared_lines():
    controllers, televuer = (yaml.safe_load(p.read_text()) for p in (CONTROLLERS, TELEVUER))
    nodes = {n["id"]: n for n in controllers["nodes"]}
    xr, recorder = nodes["xr_teleop"], nodes["recorder"]
    for suffix in ("image_head_rgb", "image_left_wrist_rgb", "image_right_wrist_rgb"):
        assert f"isaac_g1/{suffix}" in xr["inputs"].values()
    assert "recorder/recorder_status" in xr["inputs"].values()
    assert "xr_controls" in xr["outputs"]
    assert recorder["inputs"]["xr_controls"] == "xr_teleop/xr_controls"
    assert "recorder_status" in recorder["outputs"]
    assert recorder["args"].split().count("--collection-meta") == 6
    assert KEEP_DISCARDED in recorder["args"]
    assert _declared_diff(controllers) == _declared_diff(televuer)


def test_controllers_dataflow_collection_meta_uses_one_flag_per_pair():
    tokens = _nodes(CONTROLLERS)["recorder"]["args"].split()
    meta = [tokens[i + 1] for i, t in enumerate(tokens) if t == "--collection-meta"]
    assert meta == [
        "real_or_sim=sim", "input=controllers", "xr_impl=televuer", "xr_commit=766de45",
        "camera_source=isaac", "profile_variant=isaac_controllers",
    ]
    env = [tokens[i + 1] for i, t in enumerate(tokens) if t == "--collection-meta-env"]
    assert env == ["headset=DOROBOT_HEADSET"]
    # argparse action="append": every flag is followed by exactly one KEY=VALUE token.
    for i, t in enumerate(tokens):
        if t.startswith("--collection-meta"):
            assert "=" in tokens[i + 1] and not tokens[i + 1].startswith("--")
            assert i + 2 == len(tokens) or tokens[i + 2].startswith("--")


def test_controllers_dataflow_names_camera_inputs_as_xr_teleop_reads_them():
    inputs = _nodes(CONTROLLERS)["xr_teleop"]["inputs"]
    cameras = {k: v for k, v in inputs.items() if k.endswith("_rgb")}
    assert cameras == {
        "head_rgb": "isaac_g1/image_head_rgb",
        "left_wrist_rgb": "isaac_g1/image_left_wrist_rgb",
        "right_wrist_rgb": "isaac_g1/image_right_wrist_rgb",
    }


def test_controllers_dataflow_records_robot_status():
    """Plan ruling P8: the recorder keeps the Isaac bridge's release mode, session and stop records."""
    nodes = _nodes(CONTROLLERS)
    assert nodes["recorder"]["inputs"]["robot_status"] == "isaac_g1/robot_status"
    assert "robot_status" in nodes["isaac_g1"]["outputs"]
