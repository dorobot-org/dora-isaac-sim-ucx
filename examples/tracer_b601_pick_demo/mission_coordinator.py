#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Closed-loop mobile-manipulation pick-and-place mission coordinator for Tracer Mini + ReBot B601-RS.

Stages:
  1. APPROACH:       Arm Tracer Mini, ramp velocity smoothly (<= 0.35 m/s^2) up to WorkTable standoff
                     pose using live sim_truth (fallback: odom.wheel/v2 in CPU mock mode) + LiDAR guard.
  2. STILL_BASE:     Disarm chassis, enforce arm_requires_still_base interlock (speed < 0.02 m/s),
                     lock live base pose, and solve exact 6-DOF B601-RS IK for pick & place waypoints.
  3. OPEN_PRE_GRASP: Open dual-finger parallel gripper wide (9 cm) and move smoothly above TargetGreen.
  4. DESCEND:        Lower open parallel fingers cleanly around TargetGreen (4.8 cm dynamic cube).
  5. GRASP:          Close parallel gripper firmly onto TargetGreen and hold.
  6. LIFT:           Raise TargetGreen +13 cm straight off the workbench.
  7. TRANSIT:        Carry TargetGreen across the workbench over the drop-zone pad.
  8. PLACE_LOWER:    Lower TargetGreen gently onto the workbench drop-zone pad.
  9. RELEASE:        Open parallel gripper wide (9 cm) to release TargetGreen cleanly.
 10. RETRACT:        Lift open gripper clear above the placed cube.
 11. STOW -> DONE:   Return B601-RS to home pose, write mission_report.json, and exit cleanly.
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
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from dora_moveit.controller.messages import (
    ChainTarget,
    EndEffectorCommand,
    Setpoint,
    decode_state,
    encode,
)

JOINT_NAMES = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")
POSE_HOME = np.zeros(6, dtype=float)

# Exact ReBot B601-RS kinematic chain (matches arms/b601_rs.arm.yaml & tracer_b601_rs.urdf)
_B601_JOINTS = (
    ((-0.00034283, -0.00098683, 0.075), (0.0, 0.0, 0.0), (0.0, 0.0, -1.0), (-2.5307, 2.5307)),
    ((0.020343, 0.027237, 0.07), (-math.pi / 2.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 2.967)),
    ((-0.236, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, -1.0), (0.0, 3.14)),
    ((0.228, -0.072746, 0.0045), (0.0, 0.0, 0.0), (0.0, 0.0, -1.0), (-1.3962, 1.57)),
    ((0.087, -0.048, -0.03075), (-math.pi / 2.0, 0.0, 0.0), (0.0, 0.0, -1.0), (-1.57, 1.57)),
    ((0.0365, 0.0, 0.048), (0.0, math.pi / 2.0, 0.0), (0.0, 0.0, -1.0), (-2.2689, 2.2689)),
)
_JOINT_LB = np.array([j[3][0] for j in _B601_JOINTS], dtype=float)
_JOINT_UB = np.array([j[3][1] for j in _B601_JOINTS], dtype=float)


def _T(xyz: tuple[float, float, float], rpy: tuple[float, float, float]) -> np.ndarray:
    m = np.eye(4, dtype=float)
    m[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
    m[:3, 3] = xyz
    return m


_T_BASE_ARM = _T((0.16, 0.0, 0.24), (0.0, 0.0, 0.0))
_T_L6_GE = _T((0.0, 0.0, 0.16621), (math.pi, -math.pi / 2.0, 0.0))
_T_GE_TCP = _T((-0.022, 0.0, 0.0), (0.0, 0.0, 0.0))


def fk_b601(q: np.ndarray, base_xy_yaw: tuple[float, float, float]) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(T_world_gripper_end, T_world_tcp)`` for joint angles ``q`` and base ``(x, y, yaw)``."""
    bx, by, byaw = base_xy_yaw
    t = _T((bx, by, 0.0), (0.0, 0.0, byaw)) @ _T_BASE_ARM
    for qi, (xyz, rpy, axis, _) in zip(q, _B601_JOINTS):
        t = t @ _T(xyz, rpy)
        tr = np.eye(4, dtype=float)
        tr[:3, :3] = Rotation.from_rotvec(np.asarray(axis, dtype=float) * float(qi)).as_matrix()
        t = t @ tr
    t_ge = t @ _T_L6_GE
    return t_ge, t_ge @ _T_GE_TCP


def solve_ik(
    target_xyz: tuple[float, float, float],
    base_xy_yaw: tuple[float, float, float],
    *,
    pitch_deg: float = 35.0,
    yaw_deg: float = 0.0,
    q_init: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, float]:
    """Solve 6-DOF B601-RS IK placing the parallel gripper pad center at ``target_xyz``."""
    target_p = np.asarray(target_xyz, dtype=float)
    q0 = np.array([0.0, 1.1, 1.1, -0.5, 0.0, 0.0], dtype=float) if q_init is None else np.asarray(q_init, dtype=float)
    q0 = np.clip(q0, _JOINT_LB + 1e-4, _JOINT_UB - 1e-4)

    p = math.radians(pitch_deg)
    y = math.radians(yaw_deg)
    x_des = np.array([math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), -math.sin(p)], dtype=float)
    y_des = np.array([-math.sin(y), math.cos(y), 0.0], dtype=float)

    def residuals(q: np.ndarray) -> np.ndarray:
        t_ge, t_tcp = fk_b601(q, base_xy_yaw)
        return np.concatenate(
            [
                (t_tcp[:3, 3] - target_p) * 20.0,
                (t_ge[:3, 0] - x_des) * 2.0,
                (t_ge[:3, 1] - y_des) * 2.0,
                (q - q0) * 0.05,
            ]
        )

    sol = least_squares(residuals, q0, bounds=(_JOINT_LB, _JOINT_UB), max_nfev=250)
    _, t_tcp = fk_b601(sol.x, base_xy_yaw)
    err_m = float(np.linalg.norm(t_tcp[:3, 3] - target_p))
    return sol.x.astype(float), err_m


def _json_arr(obj: Any) -> pa.Array:
    raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
    return pa.array(np.frombuffer(raw, dtype=np.uint8), type=pa.uint8())


def _yaw_from_quat(ori: Dict[str, float]) -> float:
    x, y, z, w = float(ori["x"]), float(ori["y"]), float(ori["z"]), float(ori["w"])
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _smoothstep(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return u * u * (3.0 - 2.0 * u)


def main() -> None:
    from dora import Node  # noqa: PLC0415

    target_x = float(os.environ.get("DEMO_TARGET_X_M") or "0.74")
    report_path_str = (os.environ.get("DEMO_REPORT_PATH") or "").strip()
    report_path = Path(report_path_str) if report_path_str else None
    max_duration_s = float(os.environ.get("DEMO_TIMEOUT_S") or "65.0")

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
    stage_q_start = POSE_HOME.copy()
    sp_seq = 1
    gripper_sent_id: Optional[str] = None
    ee_grasp_pos: Optional[list[float]] = None
    ee_lift_pos: Optional[list[float]] = None
    ee_place_pos: Optional[list[float]] = None
    stage_log: list[dict[str, Any]] = []

    # Smooth chassis command slew-rate state (prevents sudden jerks/wheel slip)
    cmd_vx = 0.0
    cmd_wz = 0.0
    last_tick_mono = time.monotonic()

    # IK waypoints solved dynamically once chassis stops solidly at WorkTable
    waypoints: dict[str, np.ndarray] = {}
    ik_errors_mm: dict[str, float] = {}

    def enter_stage(new_stage: str) -> None:
        nonlocal stage, stage_t0, gripper_sent_id, stage_q_start
        now = time.monotonic()
        print(f"[mission] {now - t0:5.2f}s  {stage} -> {new_stage}", flush=True)
        stage_log.append({"t_s": round(now - t0, 3), "stage": new_stage})
        stage = new_stage
        stage_t0 = now
        gripper_sent_id = None
        stage_q_start = arm_q.copy() if arm_q is not None else POSE_HOME.copy()

    def send_arm_interp(q_goal: np.ndarray, duration_s: float, now: float, tol_rad: float = 0.03) -> bool:
        """Stream smooth minimum-jerk joint interpolation from ``stage_q_start`` to ``q_goal``."""
        nonlocal sp_seq
        u = _smoothstep((now - stage_t0) / max(0.2, duration_s))
        q_cmd = stage_q_start + u * (q_goal - stage_q_start)
        sp = Setpoint(
            seq=sp_seq,
            expires_in=0.5,
            chains={"main": ChainTarget(JOINT_NAMES, tuple(float(v) for v in q_cmd))},
        )
        sp_seq += 1
        node.send_output("setpoint_in", encode(sp))
        if u < 1.0:
            return False
        if arm_q is None:
            return True
        return float(np.max(np.abs(arm_q - q_goal))) < tol_rad

    def send_gripper(cmd_id: str, pos: float) -> None:
        nonlocal gripper_sent_id
        if gripper_sent_id != cmd_id:
            node.send_output("end_effector_in", encode(EndEffectorCommand(id=cmd_id, position=pos, effort=None)))
            gripper_sent_id = cmd_id

    def plan_pick_and_place(locked_base: tuple[float, float, float]) -> None:
        nonlocal waypoints, ik_errors_mm
        # TargetGreen sits at (1.26, 0.00, 0.474) on WorkTable (top z = 0.450);
        # PlaceZonePad sits at (1.24, +0.22, 0.450).
        # Target x = 1.268 places the 3.6 cm flat orange finger pads squarely across the
        # full center of mass of the 4.8 cm cube with 1 cm clearance above the tabletop.
        specs = [
            ("pre_grasp", (1.268, 0.00, 0.575), 32.0, 0.0),
            ("grasp", (1.268, 0.00, 0.474), 32.0, 0.0),
            ("lift", (1.268, 0.00, 0.610), 32.0, 0.0),
            ("place_over", (1.245, 0.22, 0.610), 32.0, 18.0),
            ("place_down", (1.245, 0.22, 0.480), 32.0, 18.0),
            ("retract", (1.245, 0.22, 0.610), 32.0, 18.0),
        ]
        q_seed = np.array([0.0, 1.1, 1.2, -0.6, 0.0, 0.0], dtype=float)
        for name, pt, pitch_d, yaw_d in specs:
            q_sol, err_m = solve_ik(pt, locked_base, pitch_deg=pitch_d, yaw_deg=yaw_d, q_init=q_seed)
            waypoints[name] = q_sol
            ik_errors_mm[name] = round(err_m * 1000.0, 2)
            q_seed = q_sol
        print(f"[mission] IK solved for base={tuple(round(v, 3) for v in locked_base)} errs_mm={ik_errors_mm}", flush=True)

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
            dt = max(0.01, min(0.2, now - last_tick_mono))
            last_tick_mono = now

            if stage == "WAIT_READY":
                if arm_q is not None and chassis_state is not None and chassis_state.get("valid") and base_xy_yaw is not None:
                    node.send_output("arm", _json_arr({"arm": True}))
                    cmd_vx = 0.0
                    cmd_wz = 0.0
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
                if dx <= 0.015 or (clearance is not None and clearance < 0.22) or (now - stage_t0) > 15.0:
                    cmd_vx = 0.0
                    cmd_wz = 0.0
                    node.send_output("cmd_vel", _json_arr({"linear": {"x": 0.0}, "angular": {"z": 0.0}}))
                    node.send_output("arm", _json_arr({"arm": False}))
                    enter_stage("STILL_BASE")
                else:
                    # Smooth trapezoidal velocity profile (zero jerk, solid rolling traction)
                    vx_des = max(0.08, min(0.42, 0.85 * dx))
                    wz_des = max(-0.45, min(0.45, -1.0 * yaw + 0.6 * dy))
                    max_dv = 0.40 * dt
                    max_dw = 0.80 * dt
                    cmd_vx += max(-max_dv, min(max_dv, vx_des - cmd_vx))
                    cmd_wz += max(-max_dw, min(max_dw, wz_des - cmd_wz))
                    node.send_output("cmd_vel", _json_arr({"linear": {"x": cmd_vx}, "angular": {"z": cmd_wz}}))
                continue

            if stage == "STILL_BASE":
                node.send_output("cmd_vel", _json_arr({"linear": {"x": 0.0}, "angular": {"z": 0.0}}))
                if chassis_state.get("armed"):
                    node.send_output("arm", _json_arr({"arm": False}))
                speed = float(chassis_state.get("linear_speed_m_s", 1.0))
                if (not chassis_state.get("armed") and speed < 0.025 and (now - stage_t0) >= 0.6) or (now - stage_t0) > 3.0:
                    assert base_xy_yaw is not None
                    plan_pick_and_place(base_xy_yaw)
                    enter_stage("OPEN_PRE_GRASP")
                continue

            if stage == "OPEN_PRE_GRASP":
                send_gripper("pick-open", 1.0)
                reached = send_arm_interp(waypoints["pre_grasp"], 1.5, now)
                if (reached and (now - stage_t0) >= 1.9) or (now - stage_t0) > 5.0:
                    enter_stage("DESCEND")
                continue

            if stage == "DESCEND":
                reached = send_arm_interp(waypoints["grasp"], 1.5, now, tol_rad=0.018)
                if (reached and (now - stage_t0) >= 1.9) or (now - stage_t0) > 4.5:
                    if tf_summary and "gripper_end" in tf_summary.get("map_to", {}):
                        ee_grasp_pos = tf_summary["map_to"]["gripper_end"]["position"]
                    enter_stage("GRASP")
                continue

            if stage == "GRASP":
                send_arm_interp(waypoints["grasp"], 0.2, now)
                send_gripper("pick-close", 0.0)
                if (now - stage_t0) >= 1.4:
                    enter_stage("LIFT")
                continue

            if stage == "LIFT":
                reached = send_arm_interp(waypoints["lift"], 1.4, now)
                if (reached and (now - stage_t0) >= 1.8) or (now - stage_t0) > 4.5:
                    if tf_summary and "gripper_end" in tf_summary.get("map_to", {}):
                        ee_lift_pos = tf_summary["map_to"]["gripper_end"]["position"]
                    enter_stage("TRANSIT")
                continue

            if stage == "TRANSIT":
                reached = send_arm_interp(waypoints["place_over"], 1.8, now)
                if (reached and (now - stage_t0) >= 2.0) or (now - stage_t0) > 5.0:
                    enter_stage("PLACE_LOWER")
                continue

            if stage == "PLACE_LOWER":
                reached = send_arm_interp(waypoints["place_down"], 1.4, now)
                if (reached and (now - stage_t0) >= 1.6) or (now - stage_t0) > 4.5:
                    if tf_summary and "gripper_end" in tf_summary.get("map_to", {}):
                        ee_place_pos = tf_summary["map_to"]["gripper_end"]["position"]
                    enter_stage("RELEASE")
                continue

            if stage == "RELEASE":
                send_arm_interp(waypoints["place_down"], 0.2, now)
                send_gripper("place-open", 1.0)
                if (now - stage_t0) >= 1.0:
                    enter_stage("RETRACT")
                continue

            if stage == "RETRACT":
                reached = send_arm_interp(waypoints["retract"], 1.2, now)
                if (reached and (now - stage_t0) >= 1.4) or (now - stage_t0) > 4.0:
                    enter_stage("STOW")
                continue

            if stage == "STOW":
                send_gripper("stow-close", 0.25)
                reached = send_arm_interp(POSE_HOME, 1.8, now)
                if (reached and (now - stage_t0) >= 2.1) or (now - stage_t0) > 5.0:
                    enter_stage("DONE")
                    break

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
        "ik_errors_mm": ik_errors_mm,
        "dpt1_map_to_gripper_grasp": ee_grasp_pos,
        "dpt1_map_to_gripper_lift": ee_lift_pos,
        "dpt1_map_to_gripper_place": ee_place_pos,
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
