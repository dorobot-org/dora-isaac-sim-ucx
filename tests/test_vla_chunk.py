# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Step 1A dual-rate VLA ActionChunkHandler + StartUpOp safe handover."""

from __future__ import annotations

import numpy as np
import pytest

from dora_isaac_sim_ucx.vla_chunk import (
    ActionChunkConfig,
    ActionChunkHandler,
    JointCommandChunk,
)

JOINTS = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")
LOWER = (-2.5, 0.0, 0.0, -1.4, -1.57, -2.2)
UPPER = (2.5, 2.9, 3.1, 1.57, 1.57, 2.2)


def _make_handler(**overrides) -> ActionChunkHandler:
    params = dict(
        joint_names=JOINTS,
        lower_limits=LOWER,
        upper_limits=UPPER,
        control_dt_s=0.02,
        handover_duration_s=0.20,
        handover_blend_steps=5,
        cloud_timeout_ms=500.0,
        max_vel_rad_s=1.2,
        max_acc_rad_s2=4.0,
        safe_hold_max_vel_rad_s=0.5,
        safe_hold_max_acc_rad_s2=1.0,
    )
    params.update(overrides)
    cfg = ActionChunkConfig(**params)
    return ActionChunkHandler(cfg, control_epoch=7)


def _linear_chunk(
    q_start: np.ndarray,
    q_end: np.ndarray,
    *,
    horizon: int = 32,
    dt_s: float = 0.02,
    capture_ns: int = 1_000_000_000,
    frame_seq: int = 1,
    control_epoch: int = 7,
    gripper: float = 1.0,
    done: bool = False,
) -> JointCommandChunk:
    ts = np.linspace(0.0, 1.0, horizon)[:, None]
    pos = (1.0 - ts) * q_start[None, :] + ts * q_end[None, :]
    gp = np.full(horizon, gripper, dtype=np.float64)
    return JointCommandChunk(
        joint_names=JOINTS,
        dt_s=dt_s,
        positions=pos,
        gripper_positions=gp,
        edge_capture_monotonic_ns=capture_ns,
        frame_seq=frame_seq,
        control_epoch=control_epoch,
        done=done,
    )


def test_chunk_wire_roundtrip_and_echo_monotonic_delay_offset():
    h = _make_handler(handover_duration_s=0.01)
    t0_ns = 10_000_000_000
    q0 = np.zeros(6)
    h.arm_policy(control_epoch=7, q_initial=q0, now_mono_ns=t0_ns, gripper_initial=1.0)

    # Simulate 200 ms Cloud RTT (dt=20 ms -> skip_steps = 10.0)
    capture_ns = t0_ns
    rx_ns = t0_ns + 200_000_000
    chunk = _linear_chunk(
        np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        np.array([0.0, 0.62, 0.0, 0.0, 0.0, 0.0]),  # 0.02 rad/step -> step 10 = 0.20 rad
        horizon=32,
        capture_ns=capture_ns,
        frame_seq=1,
        control_epoch=7,
    )
    decoded = JointCommandChunk.from_bytes(chunk.to_bytes())
    ok, reason = h.on_chunk(decoded, now_mono_ns=rx_ns)
    assert ok is True and reason is None
    assert pytest.approx(h.telemetry.rtt_samples_ms[-1], abs=0.1) == 200.0
    assert pytest.approx(h.telemetry.skip_step_samples[-1], abs=0.01) == 10.0

    # Stepping 0.02 s later samples step index 11.0 (not 0.0!)
    out = h.step(q0, rx_ns + 20_000_000)
    assert out.state == "RUNNING"
    assert pytest.approx(out.step_index, abs=0.05) == 11.0
    assert out.positions[1] > 0.0


def test_fencing_rejects_stale_epoch_out_of_order_and_expired_chunks():
    h = _make_handler()
    t0_ns = 20_000_000_000
    h.arm_policy(control_epoch=7, q_initial=np.zeros(6), now_mono_ns=t0_ns)

    # Stale control_epoch rejected
    ok, reason = h.on_chunk(_linear_chunk(np.zeros(6), np.ones(6) * 0.2, capture_ns=t0_ns, frame_seq=1, control_epoch=6), t0_ns + 20_000_000)
    assert not ok and reason == "STALE_CONTROL_EPOCH"

    # Expired chunk (RTT = 700 ms > 31 * 20 ms = 620 ms horizon) rejected
    ok, reason = h.on_chunk(_linear_chunk(np.zeros(6), np.ones(6) * 0.2, capture_ns=t0_ns, frame_seq=2, control_epoch=7), t0_ns + 700_000_000)
    assert not ok and reason == "EXPIRED_CHUNK"

    # Valid chunk seq=5 accepted
    ok, reason = h.on_chunk(_linear_chunk(np.zeros(6), np.ones(6) * 0.2, capture_ns=t0_ns + 700_000_000, frame_seq=5, control_epoch=7), t0_ns + 750_000_000)
    assert ok and reason is None

    # Out-of-order seq=4 rejected
    ok, reason = h.on_chunk(_linear_chunk(np.zeros(6), np.ones(6) * 0.3, capture_ns=t0_ns + 720_000_000, frame_seq=4, control_epoch=7), t0_ns + 760_000_000)
    assert not ok and reason == "OUT_OF_ORDER_CHUNK"

    assert h.telemetry.chunks_accepted == 1
    assert h.telemetry.chunks_dropped_epoch == 1
    assert h.telemetry.chunks_dropped_expired == 1
    assert h.telemetry.chunks_dropped_order == 1


def test_chunk_boundary_blending_eliminates_step_discontinuities():
    h = _make_handler(handover_duration_s=0.05, handover_blend_steps=5, max_vel_rad_s=1.2, max_acc_rad_s2=4.0)
    t_ns = 30_000_000_000
    q = np.zeros(6)
    h.arm_policy(control_epoch=7, q_initial=q, now_mono_ns=t_ns)

    # First chunk moves smoothly toward 0.5 rad on joint2
    c1 = _linear_chunk(np.zeros(6), np.array([0.0, 0.5, 0.0, 0.0, 0.0, 0.0]), capture_ns=t_ns, frame_seq=1)
    assert h.on_chunk(c1, t_ns + 100_000_000)[0]
    for _ in range(10):
        t_ns += 20_000_000
        out = h.step(q, t_ns + 100_000_000)
        q = out.positions

    # Second chunk jumps abruptly by +0.4 rad on joint2 (simulating noisy cloud replan)
    c2 = _linear_chunk(
        np.array([0.0, 0.9, 0.0, 0.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0]),
        capture_ns=t_ns - 80_000_000,
        frame_seq=2,
    )
    assert h.on_chunk(c2, t_ns + 100_000_000)[0]

    prev_q = q.copy()
    max_step = 0.0
    for _ in range(10):
        t_ns += 20_000_000
        out = h.step(prev_q, t_ns + 100_000_000)
        max_step = max(max_step, float(np.max(np.abs(out.positions - prev_q))))
        prev_q = out.positions

    # Bounded smoothly by max_vel * dt = 1.2 * 0.02 = 0.024 rad (no jump!)
    assert max_step <= 1.2 * 0.02 + 1e-6


def test_cloud_timeout_and_revoke_enter_rate_limited_safe_hold():
    h = _make_handler(cloud_timeout_ms=300.0, handover_duration_s=0.05)
    t_ns = 40_000_000_000
    q = np.zeros(6)
    h.arm_policy(control_epoch=7, q_initial=q, now_mono_ns=t_ns, gripper_initial=0.0)

    c1 = _linear_chunk(
        np.zeros(6),
        np.array([0.0, 0.8, 0.6, 0.0, 0.0, 0.0]),
        horizon=32,
        capture_ns=t_ns,
        frame_seq=1,
        gripper=0.0,  # holding cube closed!
    )
    assert h.on_chunk(c1, t_ns + 40_000_000)[0]

    # Run 8 ticks (160 ms) to build velocity
    now = t_ns + 40_000_000
    for _ in range(8):
        now += 20_000_000
        out = h.step(q, now)
        q = out.positions
    assert out.state == "RUNNING"

    # Now stop sending cloud chunks until > 300 ms passes -> CLOUD_CHUNK_TIMEOUT Safe-Hold
    speeds = []
    for _ in range(40):
        now += 20_000_000
        out = h.step(q, now)
        speeds.append(float(np.max(np.abs(out.positions - q))) / 0.02)
        q = out.positions

    assert out.state == "SAFE_HOLD"
    assert out.fault == "CLOUD_CHUNK_TIMEOUT"
    assert out.gripper_position == 0.0  # Gripper kept holding cube cleanly during safe-hold!
    assert speeds[-1] < 1e-4  # Decelerated smoothly to full stop

    # Revoke advances epoch so any late in-flight cloud chunk is rejected
    old_epoch = h.control_epoch
    h.revoke("REVOKED")
    assert h.control_epoch == old_epoch + 1
    ok, _ = h.on_chunk(c1, now + 20_000_000)
    assert not ok


def test_repeated_terminal_done_chunks_complete_cleanly():
    h = _make_handler(handover_duration_s=0.02, cloud_timeout_ms=1000.0)
    t_ns = 50_000_000_000
    q = np.zeros(6)
    h.arm_policy(control_epoch=7, q_initial=q, now_mono_ns=t_ns)

    c_done1 = _linear_chunk(q, q, horizon=16, capture_ns=t_ns, frame_seq=1, done=True)
    ok, reason = h.on_chunk(c_done1, t_ns + 40_000_000)
    assert ok and reason is None

    now = t_ns + 40_000_000
    for k in range(25):
        now += 20_000_000
        # Repeated done=True chunks arriving mid-drain must not prevent terminal completion
        if k in (4, 8):
            c_dup = _linear_chunk(q, q, horizon=16, capture_ns=now - 40_000_000, frame_seq=k, done=True)
            ok2, reason2 = h.on_chunk(c_dup, now)
            assert not ok2 and reason2 == "TERMINAL_CHUNK_ACTIVE"
        out = h.step(q, now)
        q = out.positions
        if out.state == "DONE":
            break
    assert h.state == "DONE"


def test_workspace_guard_trips_safe_hold_before_emitting_out_of_box_command():
    def guard(q: np.ndarray):
        if float(q[1]) > 0.5:
            return False, "z_below_table"
        return True, ""

    cfg = ActionChunkConfig(
        joint_names=JOINTS,
        lower_limits=LOWER,
        upper_limits=UPPER,
        control_dt_s=0.02,
        handover_duration_s=0.02,
        handover_blend_steps=2,
        cloud_timeout_ms=500.0,
    )
    h = ActionChunkHandler(cfg, control_epoch=7, workspace_check_fn=guard)
    t_ns = 60_000_000_000
    q0 = np.zeros(6)
    h.arm_policy(control_epoch=7, q_initial=q0, now_mono_ns=t_ns)

    # Chunk immediately commands joint2=1.0 (> 0.5 guard threshold)
    bad = _linear_chunk(np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0]), np.array([0.0, 1.2, 0.0, 0.0, 0.0, 0.0]), capture_ns=t_ns, frame_seq=1)
    assert h.on_chunk(bad, t_ns + 40_000_000)[0]
    out = h.step(q0, t_ns + 60_000_000)
    assert out.state == "SAFE_HOLD"
    assert out.fault == "WORKSPACE_VIOLATION:z_below_table"
    assert out.positions[1] <= 0.5


def test_rate_limiter_brakes_without_overshoot_or_limit_cycle():
    """Verify _rate_limit brakes smoothly onto a step target without bang-bang oscillation."""
    cfg = ActionChunkConfig(
        joint_names=JOINTS,
        lower_limits=LOWER,
        upper_limits=UPPER,
        control_dt_s=0.02,
        handover_duration_s=0.02,
        handover_blend_steps=0,
        max_vel_rad_s=0.65,
        max_acc_rad_s2=2.2,
        cloud_timeout_ms=5000.0,
    )
    h = ActionChunkHandler(cfg, control_epoch=7)
    t_ns = 70_000_000_000
    h.arm_policy(control_epoch=7, q_initial=np.zeros(6), now_mono_ns=t_ns)

    target = np.array([0.0, 0.30, 0.25, -0.15, 0.0, 0.0])
    chunk = _linear_chunk(target, target, capture_ns=t_ns, frame_seq=1, horizon=120)
    assert h.on_chunk(chunk, t_ns + 20_000_000)[0]

    traj = []
    q = np.zeros(6)
    for k in range(1, 100):
        out = h.step(q, t_ns + (k + 1) * 20_000_000)
        q = out.positions
        traj.append(q.copy())
    traj_arr = np.asarray(traj)

    # Zero overshoot (< 0.002 rad = 0.11 deg) and zero steady-state ripple (< 0.001 rad)
    assert float(np.max(traj_arr[:, 1]) - target[1]) < 0.002
    assert float(np.min(traj_arr[:, 3]) - target[3]) > -0.002
    assert float(np.ptp(traj_arr[60:, 1])) < 0.001
    assert abs(float(traj_arr[-1, 1] - target[1])) < 0.002
