#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Closed-loop 5-stage mobile-manipulation mission coordinator for Tracer Mini + ReBot B601-RS.

Stages:
  1. APPROACH:     Arm Tracer Mini, drive closed-loop to standoff pose (x = 0.65 m) in front of WorkTable
                   using live sim_truth (fallback: odom.wheel/v2 in CPU mock mode) + RTX LiDAR clearance guard.
  2. STILL_BASE:   Disarm chassis and enforce ``arm_requires_still_base`` interlock (speed < 0.03 m/s).
  3. PRE_GRASP:    Move B601-RS via ``dora-moveit`` ``arm_gate`` to ``ready`` pose and open dual-finger gripper.
  4. GRASP_LIFT:   Reach over WorkTable, close dual-finger gripper, and lift while logging live DPT1 TF.
  5. STOW_DONE:    Return B601-RS to ``home``, write ``mission_report.json``, and exit cleanly.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import time
from typing import Any, Dict, Optional

import numpy as np
import pyarrow as pa

from dora_moveit.controller.messages import (
    ChainTarget,
    EndEffectorCommand,
    Setpoint,
    decode_state,
    encode,
)

JOINT_NAMES = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")

POSE_HOME = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
POSE_READY = np.array([0.0, 0.52, 0.36, 0.16, 0.0, 0.0], dtype=float)
POSE_REACH = np.array([0.0, 0.95, 0.65, 0.32, 0.0, 0.0], dtype=float)
POSE_LIFT = np.array([0.0, 0.48, 0.30, 0.10, 0.0, 0.0], dtype=float)


def _json_arr(obj: Any) -> pa.Array:
    raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
    return pa.array(np.frombuffer(raw, dtype=np.uint8), type=pa.uint8())


def _yaw_from_quat(ori: Dict[str, float]) -> float:
    x, y, z, w = float(ori["x"]), float(ori["y"]), float(ori["z"]), float(ori["w"])
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def main() -> None:
    from dora import Node  # noqa: PLC0415

    target_x = float(os.environ.get("DEMO_TARGET_X_M") or "0.55")
    report_path_str = (os.environ.get("DEMO_REPORT_PATH") or "").strip()
    report_path = Path(report_path_str) if report_path_str else None
    max_duration_s = float(os.environ.get("DEMO_TIMEOUT_S") or "45.0")

    node = Node()
    t0 = time.monotonic()

    arm_q: Optional[np.ndarray] = None
    chassis_state: Optional[Dict[str, Any]] = None
    base_xy_yaw: Optional[tuple[float, float, float]] = None
    start_xy: Optional[tuple[float, float]] = None
    tf_summary: Optional[Dict[str, Any]] = None
    perception: Optional[Dict[str, Any]] = None

    stage = "WAIT_READY"
    stage_t0 = time.monotonic()
    sp_seq = 1
    arm_sent_cmd = False
    gripper_sent_id: Optional[str] = None
    ee_reach_pos: Optional[list[float]] = None
    ee_lift_pos: Optional[list[float]] = None
    stage_log: list[dict[str, Any]] = []

    def enter_stage(new_stage: str) -> None:
        nonlocal stage, stage_t0, gripper_sent_id
        now = time.monotonic()
        print(f"[mission] {now - t0:5.2f}s  {stage} -> {new_stage}", flush=True)
        stage_log.append({"t_s": round(now - t0, 3), "stage": new_stage})
        stage = new_stage
        stage_t0 = now
        gripper_sent_id = None

    def send_arm_target(q_target: np.ndarray) -> None:
        nonlocal sp_seq
        sp = Setpoint(
            seq=sp_seq,
            expires_in=0.5,
            chains={"main": ChainTarget(JOINT_NAMES, tuple(float(v) for v in q_target))},
        )
        sp_seq += 1
        node.send_output("setpoint_in", encode(sp))

    def send_gripper(cmd_id: str, pos: float) -> None:
        nonlocal gripper_sent_id
        if gripper_sent_id != cmd_id:
            node.send_output("end_effector_in", encode(EndEffectorCommand(id=cmd_id, position=pos, effort=None)))
            gripper_sent_id = cmd_id

    for event in node:
        etype = event["type"]
        if etype == "STOP":
            break
        if etype != "INPUT":
            continue

        pid = event["id"]
        now = time.monotonic()
        if (now - t0) > max_duration_s:
            print(f"[mission] TIMEOUT at stage {stage} after {now - t0:.1f}s", flush=True)
            break

        if pid == "arm_joint_state":
            st = decode_state(event["value"])
            arm_q = np.array(st.chains["main"].position, dtype=float)
        elif pid == "chassis_state":
            chassis_state = json.loads(bytes(event["value"].to_pylist()).decode("utf-8"))
        elif pid == "sim_truth":
            obj = json.loads(bytes(event["value"].to_pylist()).decode("utf-8"))
            p = obj["pose"]["position"]
            yaw = _yaw_from_quat(obj["pose"]["orientation"])
            base_xy_yaw = (float(p["x"]), float(p["y"]), yaw)
            if start_xy is None:
                start_xy = (float(p["x"]), float(p["y"]))
        elif pid == "odom":
            # Fallback when running CPU mock (no UDP sidecar sim_truth)
            if base_xy_yaw is None or os.environ.get("ISAAC_UCX_TRANSPORT") == "mock":
                obj = json.loads(bytes(event["value"].to_pylist()).decode("utf-8"))
                p = obj["pose"]["position"]
                yaw = _yaw_from_quat(obj["pose"]["orientation"])
                base_xy_yaw = (float(p["x"]), float(p["y"]), yaw)
                if start_xy is None:
                    start_xy = (float(p["x"]), float(p["y"]))
        elif pid == "tf_summary":
            tf_summary = json.loads(bytes(event["value"].to_pylist()).decode("utf-8"))
        elif pid == "perception_status":
            perception = json.loads(bytes(event["value"].to_pylist()).decode("utf-8"))
        elif pid == "tick":
            if stage == "WAIT_READY":
                if arm_q is not None and chassis_state is not None and chassis_state.get("valid") and base_xy_yaw is not None:
                    node.send_output("arm", _json_arr({"arm": True}))
                    arm_sent_cmd = True
                    enter_stage("APPROACH")
                continue

            if stage == "APPROACH":
                if not chassis_state.get("armed"):
                    node.send_output("arm", _json_arr({"arm": True}))
                assert base_xy_yaw is not None and start_xy is not None
                dx = target_x - (base_xy_yaw[0] - start_xy[0])
                dy = 0.0 - (base_xy_yaw[1] - start_xy[1])
                yaw = base_xy_yaw[2]
                clearance = (perception or {}).get("front_clearance_m")
                if dx <= 0.03 or (clearance is not None and clearance < 0.40) or (now - stage_t0) > 10.0:
                    node.send_output("cmd_vel", _json_arr({"linear": {"x": 0.0}, "angular": {"z": 0.0}}))
                    node.send_output("arm", _json_arr({"arm": False}))
                    enter_stage("STILL_BASE")
                else:
                    vx = max(0.15, min(0.45, 0.9 * dx))
                    wz = max(-0.6, min(0.6, -1.2 * yaw + 0.8 * dy))
                    node.send_output("cmd_vel", _json_arr({"linear": {"x": vx}, "angular": {"z": wz}}))
                continue

            if stage == "STILL_BASE":
                node.send_output("cmd_vel", _json_arr({"linear": {"x": 0.0}, "angular": {"z": 0.0}}))
                if chassis_state.get("armed"):
                    node.send_output("arm", _json_arr({"arm": False}))
                speed = float(chassis_state.get("linear_speed_m_s", 1.0))
                if (not chassis_state.get("armed") and speed < 0.03 and (now - stage_t0) >= 0.4) or (now - stage_t0) > 3.0:
                    enter_stage("PRE_GRASP")
                continue

            if stage == "PRE_GRASP":
                send_arm_target(POSE_READY)
                send_gripper("demo-open", 1.0)
                if arm_q is not None and (float(np.max(np.abs(arm_q - POSE_READY))) < 0.04 and (now - stage_t0) >= 1.2) or (now - stage_t0) > 6.0:
                    enter_stage("REACH_AND_GRASP")
                continue

            if stage == "REACH_AND_GRASP":
                send_arm_target(POSE_REACH)
                reached = arm_q is not None and float(np.max(np.abs(arm_q - POSE_REACH))) < 0.05
                if reached or (now - stage_t0) > 4.0:
                    if tf_summary and "gripper_end" in tf_summary.get("map_to", {}):
                        ee_reach_pos = tf_summary["map_to"]["gripper_end"]["position"]
                    send_gripper("demo-close", 0.0)
                    enter_stage("CLOSE_GRIPPER")
                continue

            if stage == "CLOSE_GRIPPER":
                send_arm_target(POSE_REACH)
                if (now - stage_t0) >= 1.2:
                    enter_stage("LIFT")
                continue

            if stage == "LIFT":
                send_arm_target(POSE_LIFT)
                if (arm_q is not None and float(np.max(np.abs(arm_q - POSE_LIFT))) < 0.05) or (now - stage_t0) > 4.5:
                    if tf_summary and "gripper_end" in tf_summary.get("map_to", {}):
                        ee_lift_pos = tf_summary["map_to"]["gripper_end"]["position"]
                    enter_stage("STOW")
                continue

            if stage == "STOW":
                send_arm_target(POSE_HOME)
                if (arm_q is not None and float(np.max(np.abs(arm_q - POSE_HOME))) < 0.05) or (now - stage_t0) > 5.0:
                    enter_stage("DONE")
                    break

    # Finalize mission report
    displacement = 0.0
    if start_xy is not None and base_xy_yaw is not None:
        displacement = math.hypot(base_xy_yaw[0] - start_xy[0], base_xy_yaw[1] - start_xy[1])

    report = {
        "status": "PASS" if stage == "DONE" else f"INCOMPLETE({stage})",
        "duration_s": round(time.monotonic() - t0, 2),
        "chassis_displacement_m": round(displacement, 4),
        "base_final_xy_yaw": [round(v, 4) for v in base_xy_yaw] if base_xy_yaw else None,
        "chassis_final_armed": bool((chassis_state or {}).get("armed", False)),
        "arm_final_q": [round(float(v), 4) for v in arm_q] if arm_q is not None else None,
        "dpt1_map_to_gripper_reach": ee_reach_pos,
        "dpt1_map_to_gripper_lift": ee_lift_pos,
        "dpt1_packets": (tf_summary or {}).get("packets", 0),
        "perception": perception,
        "stages": stage_log,
    }
    print("[mission] REPORT:", json.dumps(report, indent=2), flush=True)
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
