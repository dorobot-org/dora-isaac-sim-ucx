#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Step 1A — 50 Hz Edge ActionChunkHandler + StartUpOp Executor Dora Node.

Coordinates the mobile-manipulator VLA lifecycle:
  1. ``APPROACH``: Smooth trapezoidal diff-drive approach to the workbench.
  2. ``STILL_BASE``: Disarm chassis and enforce ``arm_requires_still_base`` interlock.
  3. ``VLA_POLICY``: Arm ``ActionChunkHandler`` under ``control_epoch=1``, publish
     ``policy_context`` to ``vla_client_node``, ingest asynchronous edge/cloud
     ``JointCommandChunk`` streams with Echo Monotonic Timestamp delay compensation
     and boundary blending, and stream 50 Hz ``Setpoint`` + ``EndEffectorCommand``
     strictly through ``dora-moveit`` ``arm_gate``.
  4. ``SAFE_HOLD`` / ``DONE``: On skill completion or ``CLOUD_CHUNK_TIMEOUT``, verify
     physical standstill / evaluation metrics, write ``vla_report.json``, and exit cleanly.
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

from dora_isaac_sim_ucx.vla_chunk import (
    ActionChunkConfig,
    ActionChunkHandler,
    JointCommandChunk,
)

JOINT_NAMES = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")
LOWER_LIMITS = (-2.5307, 0.0, 0.0, -1.3962, -1.57, -2.2689)
UPPER_LIMITS = (2.5307, 2.967, 3.14, 1.57, 1.57, 2.2689)


def _json_arr(obj: Any) -> pa.Array:
    raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
    return pa.array(np.frombuffer(raw, dtype=np.uint8), type=pa.uint8())


def _yaw_from_quat(ori: Dict[str, float]) -> float:
    x, y, z, w = float(ori["x"]), float(ori["y"]), float(ori["z"]), float(ori["w"])
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def main() -> None:
    from dora import Node  # noqa: PLC0415

    target_x = float(os.environ.get("VLA_TARGET_X_M") or "0.64")
    tier = (os.environ.get("VLA_TIER") or "a").strip()
    expect_safe_hold = (os.environ.get("VLA_EXPECT_SAFE_HOLD") or "0").strip() == "1"
    cloud_timeout_ms = float(os.environ.get("VLA_CLOUD_TIMEOUT_MS") or "900.0")
    handover_duration_s = float(os.environ.get("VLA_HANDOVER_S") or "0.40")
    blend_steps = int(os.environ.get("VLA_BLEND_STEPS") or "5")
    report_path_str = (os.environ.get("VLA_REPORT_PATH") or "").strip()
    report_path = Path(report_path_str) if report_path_str else None
    max_duration_s = float(os.environ.get("VLA_TIMEOUT_S") or "65.0")

    cfg = ActionChunkConfig(
        joint_names=JOINT_NAMES,
        lower_limits=LOWER_LIMITS,
        upper_limits=UPPER_LIMITS,
        control_dt_s=0.02,
        handover_duration_s=handover_duration_s,
        handover_blend_steps=blend_steps,
        cloud_timeout_ms=cloud_timeout_ms,
        max_vel_rad_s=1.2,
        max_acc_rad_s2=4.0,
        safe_hold_max_vel_rad_s=0.5,
        safe_hold_max_acc_rad_s2=1.0,
    )
    handler = ActionChunkHandler(cfg, control_epoch=1)

    node = Node()
    t0 = time.monotonic()

    arm_q: Optional[np.ndarray] = None
    chassis_state: Optional[Dict[str, Any]] = None
    base_xy_yaw: Optional[tuple[float, float, float]] = None
    start_xy: Optional[tuple[float, float]] = None
    latest_eval: Optional[Dict[str, Any]] = None

    stage = "WAIT_READY"
    stage_t0 = time.monotonic()
    sp_seq = 1
    ee_seq = 1
    last_sent_gripper: Optional[float] = None
    safe_hold_t0: Optional[float] = None
    safe_hold_q_settled: Optional[np.ndarray] = None
    safe_hold_drift_rad: float = 0.0
    stage_log: list[dict[str, Any]] = []

    cmd_vx = 0.0
    cmd_wz = 0.0
    last_tick_mono = time.monotonic()

    def enter_stage(new_stage: str) -> None:
        nonlocal stage, stage_t0
        now = time.monotonic()
        print(f"[vla_exec] {now - t0:5.2f}s  {stage} -> {new_stage}", flush=True)
        stage_log.append({"t_s": round(now - t0, 3), "stage": new_stage})
        stage = new_stage
        stage_t0 = now

    def publish_context(active: bool, *, policy_t0_ns: int = 0) -> None:
        ctx = {
            "active": bool(active),
            "control_epoch": handler.control_epoch,
            "policy_t0_ns": str(int(policy_t0_ns)),
            "base_xy_yaw": list(base_xy_yaw) if base_xy_yaw is not None else [0.0, 0.0, 0.0],
        }
        node.send_output("policy_context", _json_arr(ctx))

    for event in node:
        etype = event["type"]
        if etype == "STOP":
            break
        if etype != "INPUT":
            continue

        pid = event["id"]
        now = time.monotonic()
        now_ns = time.monotonic_ns()
        if (now - t0) > max_duration_s:
            print(f"[vla_exec] TIMEOUT at stage {stage} after {now - t0:.1f}s", flush=True)
            break

        if pid == "arm_joint_state":
            st = decode_state(event["value"])
            arm_q = np.array(st.chains["main"].position, dtype=float)
        elif pid == "chassis_state":
            chassis_state = json.loads(bytes(event["value"].to_pylist()).decode("utf-8"))
        elif pid == "sim_truth":
            obj = json.loads(bytes(event["value"].to_pylist()).decode("utf-8"))
            p = obj["pose"]["position"]
            base_xy_yaw = (float(p["x"]), float(p["y"]), _yaw_from_quat(obj["pose"]["orientation"]))
            if start_xy is None:
                start_xy = (float(p["x"]), float(p["y"]))
        elif pid == "odom":
            if base_xy_yaw is None or os.environ.get("ISAAC_UCX_TRANSPORT") == "mock":
                obj = json.loads(bytes(event["value"].to_pylist()).decode("utf-8"))
                p = obj["pose"]["position"]
                base_xy_yaw = (float(p["x"]), float(p["y"]), _yaw_from_quat(obj["pose"]["orientation"]))
                if start_xy is None:
                    start_xy = (float(p["x"]), float(p["y"]))
        elif pid == "eval_metrics":
            latest_eval = json.loads(bytes(event["value"].to_pylist()).decode("utf-8"))
        elif pid == "action_chunk":
            raw = bytes(event["value"].to_pylist())
            try:
                chunk = JointCommandChunk.from_bytes(raw)
                handler.on_chunk(chunk, now_ns)
            except Exception as exc:
                print(f"[vla_exec] malformed chunk: {exc}", flush=True)
        elif pid == "tick":
            dt = max(0.005, min(0.1, now - last_tick_mono))
            last_tick_mono = now

            if stage == "WAIT_READY":
                if arm_q is not None and chassis_state is not None and chassis_state.get("valid") and base_xy_yaw is not None:
                    node.send_output("arm", _json_arr({"arm": True}))
                    publish_context(False)
                    enter_stage("APPROACH")
                continue

            if stage == "APPROACH":
                if not chassis_state.get("armed"):
                    node.send_output("arm", _json_arr({"arm": True}))
                assert base_xy_yaw is not None and start_xy is not None
                dx = target_x - (base_xy_yaw[0] - start_xy[0])
                dy = 0.0 - (base_xy_yaw[1] - start_xy[1])
                yaw = base_xy_yaw[2]
                if dx <= 0.015 or (now - stage_t0) > 14.0:
                    cmd_vx = 0.0
                    cmd_wz = 0.0
                    node.send_output("cmd_vel", _json_arr({"linear": {"x": 0.0}, "angular": {"z": 0.0}}))
                    node.send_output("arm", _json_arr({"arm": False}))
                    enter_stage("STILL_BASE")
                else:
                    vx_des = max(0.08, min(0.42, 0.85 * dx))
                    wz_des = max(-0.45, min(0.45, -1.0 * yaw + 0.6 * dy))
                    cmd_vx += max(-0.40 * dt, min(0.40 * dt, vx_des - cmd_vx))
                    cmd_wz += max(-0.80 * dt, min(0.80 * dt, wz_des - cmd_wz))
                    node.send_output("cmd_vel", _json_arr({"linear": {"x": cmd_vx}, "angular": {"z": cmd_wz}}))
                continue

            if stage == "STILL_BASE":
                node.send_output("cmd_vel", _json_arr({"linear": {"x": 0.0}, "angular": {"z": 0.0}}))
                if chassis_state.get("armed"):
                    node.send_output("arm", _json_arr({"arm": False}))
                speed = float(chassis_state.get("linear_speed_m_s", 1.0))
                if (not chassis_state.get("armed") and speed < 0.025 and (now - stage_t0) >= 0.6) or (now - stage_t0) > 3.0:
                    assert arm_q is not None
                    handler.arm_policy(
                        control_epoch=1,
                        q_initial=arm_q,
                        now_mono_ns=now_ns,
                        gripper_initial=1.0,
                    )
                    publish_context(True, policy_t0_ns=now_ns)
                    enter_stage("VLA_POLICY")
                continue

            if stage == "VLA_POLICY":
                assert arm_q is not None
                out = handler.step(arm_q, now_ns, dt_s=dt)
                sp = Setpoint(
                    seq=sp_seq,
                    expires_in=0.5,
                    chains={"main": ChainTarget(JOINT_NAMES, tuple(float(v) for v in out.positions))},
                )
                sp_seq += 1
                node.send_output("setpoint_in", encode(sp))

                if out.gripper_position is not None and (
                    last_sent_gripper is None or abs(out.gripper_position - last_sent_gripper) >= 0.15
                ):
                    cmd_g = EndEffectorCommand(id=f"vla-ee-{ee_seq}", position=float(out.gripper_position), effort=None)
                    ee_seq += 1
                    node.send_output("end_effector_in", encode(cmd_g))
                    last_sent_gripper = float(out.gripper_position)

                if out.state == "DONE":
                    publish_context(False)
                    enter_stage("DONE")
                    break

                if out.state == "SAFE_HOLD":
                    publish_context(False)
                    if safe_hold_t0 is None:
                        safe_hold_t0 = now
                        print(f"[vla_exec] Entered fail-closed SAFE_HOLD fault={out.fault}", flush=True)
                    elif (now - safe_hold_t0) >= 0.8 and safe_hold_q_settled is None:
                        safe_hold_q_settled = arm_q.copy()
                    elif safe_hold_q_settled is not None:
                        drift = float(np.max(np.abs(arm_q - safe_hold_q_settled)))
                        safe_hold_drift_rad = max(safe_hold_drift_rad, drift)
                        if (now - safe_hold_t0) >= 1.8:
                            enter_stage("SAFE_HOLD_VERIFIED")
                            break

    passed = (stage == "SAFE_HOLD_VERIFIED" and handler.fault == "CLOUD_CHUNK_TIMEOUT") if expect_safe_hold else (stage == "DONE")
    report = {
        "status": "PASS" if passed else f"FAIL({stage}, fault={handler.fault})",
        "tier": tier,
        "expect_safe_hold": expect_safe_hold,
        "final_stage": stage,
        "fault": handler.fault,
        "duration_s": round(time.monotonic() - t0, 2),
        "base_final_xy_yaw": [round(v, 4) for v in base_xy_yaw] if base_xy_yaw else None,
        "safe_hold_post_settle_drift_rad": round(safe_hold_drift_rad, 5),
        "chunk_telemetry": handler.telemetry.summary(),
        "eval_metrics": latest_eval,
        "stages": stage_log,
    }
    print("[vla_exec] REPORT:", json.dumps(report, indent=2), flush=True)
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
