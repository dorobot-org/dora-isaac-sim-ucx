# SPDX-License-Identifier: Apache-2.0
"""Pure-CPU dual-rate VLA Action-Chunk executor (Step 1A of Tier A/B edge/cloud VLA).

Implements Isaac OS-inspired ``Gr00tActionHandlerOp`` + ``StartUpOp`` patterns in a
hardware-agnostic, zero-Holoscan Python/NumPy library compatible with ``dora-moveit``
``arm_gate`` and ``arp-sdk`` ``robot-exec/2`` fencing:

  - **Echo Monotonic Timestamp delay compensation:** Never subtracts cloud wall-clock
    from edge monotonic time. Computes ``skip_steps = (edge_now_ns - echo_capture_ns) / dt``
    strictly on local ``CLOCK_MONOTONIC``.
  - **Epoch & sequence fencing:** Rejects chunks from stale ``control_epoch`` or
    out-of-order ``frame_seq`` (matching ``arp-sdk`` ``ResourceControl.control_epoch``).
  - **Smooth chunk-boundary blending:** Cosine-blends outgoing trajectory into newly
    arrived chunks over ``handover_blend_steps`` to prevent velocity spikes under
    ``100-300 ms`` cloud RTT and jitter.
  - **Fail-closed StartUpOp Safe-Hold:** Smoothstep takeover on start, and velocity +
    acceleration-limited deceleration (``<= 0.5 rad/s``, ``<= 1.0 rad/s^2``) on
    ``CLOUD_CHUNK_TIMEOUT``, ``LEASE_EXPIRED``, or ``REVOKED`` while preserving gripper hold.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class JointCommandChunk:
    """Timestamped action chunk produced by an edge or cloud VLA policy."""

    joint_names: Tuple[str, ...]
    dt_s: float
    positions: np.ndarray  # shape (H, N), float64
    edge_capture_monotonic_ns: int
    frame_seq: int
    control_epoch: int
    gripper_positions: Optional[np.ndarray] = None  # shape (H,) in [0.0, 1.0]
    policy_id: str = "vla"
    done: bool = False

    def __post_init__(self) -> None:
        pos = np.asarray(self.positions, dtype=np.float64)
        if pos.ndim != 2 or pos.shape[0] < 1 or pos.shape[1] != len(self.joint_names):
            raise ValueError(
                f"positions must have shape (H>=1, {len(self.joint_names)}), got {pos.shape}"
            )
        if not np.all(np.isfinite(pos)):
            raise ValueError("positions must be finite")
        if self.dt_s <= 0.0 or not math.isfinite(self.dt_s):
            raise ValueError("dt_s must be finite and positive")
        object.__setattr__(self, "positions", pos)
        if self.gripper_positions is not None:
            gp = np.asarray(self.gripper_positions, dtype=np.float64)
            if gp.ndim != 1 or gp.shape[0] != pos.shape[0] or not np.all(np.isfinite(gp)):
                raise ValueError(f"gripper_positions must have finite shape ({pos.shape[0]},)")
            object.__setattr__(self, "gripper_positions", np.clip(gp, 0.0, 1.0))

    @property
    def horizon(self) -> int:
        return int(self.positions.shape[0])

    @property
    def duration_s(self) -> float:
        return self.horizon * self.dt_s

    def sample_at(self, step_f: float) -> Tuple[np.ndarray, Optional[float]]:
        """Linearly interpolate joint (and optional gripper) target at fractional step index."""
        h = self.horizon
        if step_f <= 0.0:
            g = float(self.gripper_positions[0]) if self.gripper_positions is not None else None
            return self.positions[0].copy(), g
        if step_f >= h - 1:
            g = float(self.gripper_positions[-1]) if self.gripper_positions is not None else None
            return self.positions[-1].copy(), g
        i0 = int(math.floor(step_f))
        alpha = step_f - i0
        q = (1.0 - alpha) * self.positions[i0] + alpha * self.positions[i0 + 1]
        g: Optional[float] = None
        if self.gripper_positions is not None:
            g = float((1.0 - alpha) * self.gripper_positions[i0] + alpha * self.gripper_positions[i0 + 1])
        return q, g

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "joint_names": list(self.joint_names),
            "dt_s": float(self.dt_s),
            "positions": self.positions.tolist(),
            "edge_capture_monotonic_ns": str(int(self.edge_capture_monotonic_ns)),
            "frame_seq": int(self.frame_seq),
            "control_epoch": int(self.control_epoch),
            "policy_id": self.policy_id,
            "done": bool(self.done),
        }
        if self.gripper_positions is not None:
            out["gripper_positions"] = self.gripper_positions.tolist()
        return out

    def to_bytes(self) -> bytes:
        return json.dumps(self.to_dict(), separators=(",", ":")).encode("utf-8")

    @classmethod
    def from_dict(cls, obj: Dict[str, Any]) -> "JointCommandChunk":
        gp = obj.get("gripper_positions")
        return cls(
            joint_names=tuple(str(n) for n in obj["joint_names"]),
            dt_s=float(obj["dt_s"]),
            positions=np.asarray(obj["positions"], dtype=np.float64),
            edge_capture_monotonic_ns=int(obj["edge_capture_monotonic_ns"]),
            frame_seq=int(obj["frame_seq"]),
            control_epoch=int(obj["control_epoch"]),
            gripper_positions=np.asarray(gp, dtype=np.float64) if gp is not None else None,
            policy_id=str(obj.get("policy_id", "vla")),
            done=bool(obj.get("done", False)),
        )

    @classmethod
    def from_bytes(cls, raw: bytes) -> "JointCommandChunk":
        return cls.from_dict(json.loads(raw.decode("utf-8")))


@dataclass(frozen=True)
class ActionChunkConfig:
    """Configuration for 50 Hz edge ActionChunkHandler + StartUpOp safe handover."""

    joint_names: Tuple[str, ...]
    lower_limits: Tuple[float, ...]
    upper_limits: Tuple[float, ...]
    control_dt_s: float = 0.02
    handover_duration_s: float = 0.40
    handover_blend_steps: int = 5
    cloud_timeout_ms: float = 800.0
    max_vel_rad_s: float = 1.2
    max_acc_rad_s2: float = 4.0
    safe_hold_max_vel_rad_s: float = 0.5
    safe_hold_max_acc_rad_s2: float = 1.0
    hold_on_revoke: bool = True

    def __post_init__(self) -> None:
        n = len(self.joint_names)
        if len(self.lower_limits) != n or len(self.upper_limits) != n:
            raise ValueError("joint_names, lower_limits, and upper_limits must have equal length")
        if self.control_dt_s <= 0.0 or self.cloud_timeout_ms <= 0.0:
            raise ValueError("control_dt_s and cloud_timeout_ms must be positive")


@dataclass
class ChunkStepOutput:
    """Command emitted by ``ActionChunkHandler.step()`` on each 50 Hz control tick."""

    positions: np.ndarray
    gripper_position: Optional[float]
    state: str  # IDLE | TAKEOVER | RUNNING | SAFE_HOLD | DONE
    fault: Optional[str] = None
    active_frame_seq: Optional[int] = None
    step_index: float = 0.0


@dataclass
class ChunkTelemetry:
    """Running statistics for latency, blending smoothness, and fencing verification."""

    chunks_accepted: int = 0
    chunks_dropped_epoch: int = 0
    chunks_dropped_order: int = 0
    chunks_dropped_expired: int = 0
    chunks_dropped_invalid: int = 0
    rtt_samples_ms: list[float] = field(default_factory=list)
    skip_step_samples: list[float] = field(default_factory=list)
    max_joint_step_rad: float = 0.0
    safe_hold_count: int = 0

    def summary(self) -> Dict[str, Any]:
        return {
            "chunks_accepted": self.chunks_accepted,
            "chunks_dropped_epoch": self.chunks_dropped_epoch,
            "chunks_dropped_order": self.chunks_dropped_order,
            "chunks_dropped_expired": self.chunks_dropped_expired,
            "chunks_dropped_invalid": self.chunks_dropped_invalid,
            "avg_rtt_ms": round(float(np.mean(self.rtt_samples_ms)), 2) if self.rtt_samples_ms else 0.0,
            "p95_rtt_ms": round(float(np.percentile(self.rtt_samples_ms, 95)), 2) if self.rtt_samples_ms else 0.0,
            "avg_skip_steps": round(float(np.mean(self.skip_step_samples)), 2) if self.skip_step_samples else 0.0,
            "max_joint_step_rad": round(float(self.max_joint_step_rad), 5),
            "safe_hold_count": self.safe_hold_count,
        }


def _smoothstep(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return u * u * (3.0 - 2.0 * u)


class ActionChunkHandler:
    """50 Hz edge executor for asynchronous edge/cloud VLA ``JointCommandChunk`` streams.

    Combines:
      1. ``control_epoch`` & monotonic ``frame_seq`` fencing
      2. Echo Monotonic Timestamp delay compensation
      3. Cosine chunk-boundary blending
      4. ``StartUpOp`` smoothstep takeover and rate/accel-limited fail-closed Safe-Hold
    """

    def __init__(
        self,
        config: ActionChunkConfig,
        *,
        control_epoch: int = 1,
        workspace_check_fn: Optional[Callable[[np.ndarray], Tuple[bool, str]]] = None,
    ) -> None:
        self.config = config
        self._lower = np.asarray(config.lower_limits, dtype=np.float64)
        self._upper = np.asarray(config.upper_limits, dtype=np.float64)
        self._n = len(config.joint_names)
        self._workspace_check_fn = workspace_check_fn

        self.control_epoch: int = int(control_epoch)
        self.state: str = "IDLE"
        self.fault: Optional[str] = None
        self.telemetry = ChunkTelemetry()

        self._active_chunk: Optional[JointCommandChunk] = None
        self._chunk_anchor_ns: int = 0
        self._chunk_start_step_f: float = 0.0
        self._last_chunk_rx_ns: Optional[int] = None
        self._last_frame_seq: int = -1
        self._hard_deadline_ns: Optional[int] = None

        # Outgoing blended state (StartUpOp smoothstep + boundary blend + velocity/accel limiter)
        self._cmd_q: Optional[np.ndarray] = None
        self._cmd_v: np.ndarray = np.zeros(self._n, dtype=np.float64)
        self._cmd_gripper: Optional[float] = None

        self._takeover_q0: Optional[np.ndarray] = None
        self._takeover_t0_ns: int = 0

        self._blend_from_q: Optional[np.ndarray] = None
        self._blend_step: int = 0
        self._blend_total: int = 0

        self._safe_hold_target: Optional[np.ndarray] = None

    def arm_policy(
        self,
        *,
        control_epoch: int,
        q_initial: Sequence[float],
        now_mono_ns: int,
        gripper_initial: Optional[float] = None,
        hard_deadline_ns: Optional[int] = None,
    ) -> None:
        """Start or re-arm a ``vla_policy`` session under ``control_epoch``."""
        q0 = np.clip(np.asarray(q_initial, dtype=np.float64), self._lower, self._upper)
        self.control_epoch = int(control_epoch)
        self.state = "TAKEOVER"
        self.fault = None
        self._active_chunk = None
        self._last_chunk_rx_ns = int(now_mono_ns)
        self._last_frame_seq = -1
        self._hard_deadline_ns = int(hard_deadline_ns) if hard_deadline_ns is not None else None
        self._cmd_q = q0.copy()
        self._cmd_v = np.zeros(self._n, dtype=np.float64)
        self._cmd_gripper = float(gripper_initial) if gripper_initial is not None else None
        self._takeover_q0 = q0.copy()
        self._takeover_t0_ns = int(now_mono_ns)
        self._blend_from_q = None
        self._safe_hold_target = None

    def revoke(self, reason: str = "REVOKED") -> None:
        """Immediately fence out in-flight chunks and enter rate-limited Safe-Hold."""
        self.control_epoch += 1
        self._enter_safe_hold(reason)

    def _enter_safe_hold(self, fault: str) -> None:
        if self.state != "SAFE_HOLD":
            self.telemetry.safe_hold_count += 1
        self.state = "SAFE_HOLD"
        self.fault = fault
        self._active_chunk = None
        self._blend_from_q = None
        if self._cmd_q is not None:
            self._safe_hold_target = self._cmd_q.copy()

    def on_chunk(self, chunk: JointCommandChunk, now_mono_ns: int) -> Tuple[bool, Optional[str]]:
        """Validate and ingest a new ``JointCommandChunk`` using Echo Monotonic Timestamp."""
        if chunk.joint_names != self.config.joint_names:
            self.telemetry.chunks_dropped_invalid += 1
            return False, "INVALID_JOINT_NAMES"

        if self.state in ("IDLE", "SAFE_HOLD", "DONE"):
            self.telemetry.chunks_dropped_epoch += 1
            return False, f"NOT_ACCEPTING_IN_{self.state}"

        if chunk.control_epoch != self.control_epoch:
            self.telemetry.chunks_dropped_epoch += 1
            return False, "STALE_CONTROL_EPOCH"

        if chunk.frame_seq <= self._last_frame_seq:
            self.telemetry.chunks_dropped_order += 1
            return False, "OUT_OF_ORDER_CHUNK"

        # Once a terminal chunk (done=True) is draining, do not overwrite and reset step_f
        if self._active_chunk is not None and self._active_chunk.done:
            self._last_chunk_rx_ns = int(now_mono_ns)
            self._last_frame_seq = int(chunk.frame_seq)
            return False, "TERMINAL_CHUNK_ACTIVE"

        # Echo Monotonic Timestamp delay compensation strictly in local CLOCK_MONOTONIC
        rtt_ns = max(0, int(now_mono_ns) - int(chunk.edge_capture_monotonic_ns))
        rtt_s = rtt_ns * 1e-9
        skip_steps = rtt_s / chunk.dt_s

        # Reject chunks whose entire predicted horizon already expired in transit
        if skip_steps >= max(1.0, float(chunk.horizon - 1)):
            self.telemetry.chunks_dropped_expired += 1
            return False, "EXPIRED_CHUNK"

        # Record previous commanded pose for smooth boundary blending
        if self._cmd_q is not None and self._active_chunk is not None and self.config.handover_blend_steps > 0:
            self._blend_from_q = self._cmd_q.copy()
            self._blend_step = 0
            self._blend_total = int(self.config.handover_blend_steps)
        else:
            self._blend_from_q = None

        self._active_chunk = chunk
        self._chunk_anchor_ns = int(now_mono_ns)
        self._chunk_start_step_f = float(skip_steps)
        self._last_chunk_rx_ns = int(now_mono_ns)
        self._last_frame_seq = int(chunk.frame_seq)

        self.telemetry.chunks_accepted += 1
        self.telemetry.rtt_samples_ms.append(rtt_s * 1000.0)
        self.telemetry.skip_step_samples.append(skip_steps)
        return True, None

    def _rate_limit(self, q_raw: np.ndarray, dt_s: float, *, max_v: float, max_a: float) -> np.ndarray:
        """Enforce smooth per-joint velocity and acceleration limits without overshoot."""
        assert self._cmd_q is not None
        q_clamped = np.clip(q_raw, self._lower, self._upper)
        if dt_s <= 1e-6:
            return self._cmd_q.copy()
        err = q_clamped - self._cmd_q
        abs_err = np.abs(err)
        # Time-optimal braking envelope (with 15% discrete-tick margin) so _cmd_q never
        # overshoots q_clamped and enters a bang-bang limit cycle.
        v_brake = 0.85 * np.sqrt(2.0 * max_a * abs_err)
        v_mag = np.minimum(np.minimum(abs_err / dt_s, v_brake), max_v)
        v_des = np.sign(err) * v_mag
        dv = np.clip(v_des - self._cmd_v, -max_a * dt_s, max_a * dt_s)
        v_new = np.clip(self._cmd_v + dv, -max_v, max_v)
        q_new = np.clip(self._cmd_q + v_new * dt_s, self._lower, self._upper)
        step_mag = float(np.max(np.abs(q_new - self._cmd_q)))
        if step_mag > self.telemetry.max_joint_step_rad:
            self.telemetry.max_joint_step_rad = step_mag
        self._cmd_v = (q_new - self._cmd_q) / dt_s
        self._cmd_q = q_new
        return q_new.copy()

    def step(
        self,
        q_measured: Sequence[float],
        now_mono_ns: int,
        dt_s: Optional[float] = None,
    ) -> ChunkStepOutput:
        """Advance the 50 Hz edge executor by one tick and return gated target command."""
        dt = float(self.config.control_dt_s if dt_s is None else dt_s)
        q_meas = np.clip(np.asarray(q_measured, dtype=np.float64), self._lower, self._upper)

        if self._cmd_q is None:
            self._cmd_q = q_meas.copy()

        if self.state == "IDLE":
            return ChunkStepOutput(self._cmd_q.copy(), self._cmd_gripper, "IDLE", self.fault)

        if self.state == "DONE":
            q_out = self._rate_limit(
                self._cmd_q, dt, max_v=self.config.safe_hold_max_vel_rad_s, max_a=self.config.safe_hold_max_acc_rad_s2
            )
            return ChunkStepOutput(q_out, self._cmd_gripper, "DONE", None, self._last_frame_seq)

        # Check hard_deadline_ns (lease / policy budget)
        if self._hard_deadline_ns is not None and int(now_mono_ns) > self._hard_deadline_ns:
            self._enter_safe_hold("LEASE_EXPIRED")

        # Check cloud_timeout_ms watchdog
        if self.state in ("TAKEOVER", "RUNNING") and self._last_chunk_rx_ns is not None:
            since_rx_ms = (int(now_mono_ns) - self._last_chunk_rx_ns) * 1e-6
            if since_rx_ms > self.config.cloud_timeout_ms:
                self._enter_safe_hold("CLOUD_CHUNK_TIMEOUT")

        if self.state == "SAFE_HOLD":
            # Smoothly decelerate residual velocity to zero and hold current pose (StartUpOp UpperBodyHold)
            if dt > 1e-6:
                dv = np.clip(-self._cmd_v, -self.config.safe_hold_max_acc_rad_s2 * dt, self.config.safe_hold_max_acc_rad_s2 * dt)
                self._cmd_v = np.clip(self._cmd_v + dv, -self.config.safe_hold_max_vel_rad_s, self.config.safe_hold_max_vel_rad_s)
                q_next = np.clip(self._cmd_q + self._cmd_v * dt, self._lower, self._upper)
                step_mag = float(np.max(np.abs(q_next - self._cmd_q)))
                if step_mag > self.telemetry.max_joint_step_rad:
                    self.telemetry.max_joint_step_rad = step_mag
                self._cmd_q = q_next
            return ChunkStepOutput(self._cmd_q.copy(), self._cmd_gripper, "SAFE_HOLD", self.fault)

        # Still waiting for the very first chunk in TAKEOVER -> hold initial pose cleanly
        if self._active_chunk is None:
            q_out = self._rate_limit(
                self._takeover_q0 if self._takeover_q0 is not None else q_meas,
                dt,
                max_v=self.config.safe_hold_max_vel_rad_s,
                max_a=self.config.safe_hold_max_acc_rad_s2,
            )
            return ChunkStepOutput(q_out, self._cmd_gripper, self.state, None)

        chunk = self._active_chunk
        elapsed_since_anchor_s = max(0.0, (int(now_mono_ns) - self._chunk_anchor_ns) * 1e-9)
        step_f = self._chunk_start_step_f + elapsed_since_anchor_s / chunk.dt_s

        # Horizon exhausted: if chunk marked skill done -> DONE; otherwise fail-closed CLOUD_CHUNK_TIMEOUT
        if step_f > float(chunk.horizon - 1):
            if chunk.done:
                self.state = "DONE"
                q_final, g_final = chunk.sample_at(float(chunk.horizon - 1))
                if g_final is not None:
                    self._cmd_gripper = g_final
                q_out = self._rate_limit(
                    q_final, dt, max_v=self.config.max_vel_rad_s, max_a=self.config.max_acc_rad_s2
                )
                return ChunkStepOutput(q_out, self._cmd_gripper, "DONE", None, chunk.frame_seq, float(chunk.horizon - 1))
            self._enter_safe_hold("CLOUD_CHUNK_TIMEOUT")
            return self.step(q_measured, now_mono_ns, dt)

        q_raw, g_raw = chunk.sample_at(step_f)
        if g_raw is not None:
            self._cmd_gripper = g_raw

        # Apply cosine boundary blend if transitioning from previous chunk
        if self._blend_from_q is not None and self._blend_total > 0:
            self._blend_step += 1
            u = min(1.0, self._blend_step / float(self._blend_total))
            w = 0.5 * (1.0 - math.cos(math.pi * u))
            q_raw = (1.0 - w) * self._blend_from_q + w * q_raw
            if self._blend_step >= self._blend_total:
                self._blend_from_q = None

        # Apply StartUpOp smoothstep takeover during initial handover_duration_s
        if self.state == "TAKEOVER":
            u_to = (int(now_mono_ns) - self._takeover_t0_ns) * 1e-9 / max(1e-3, self.config.handover_duration_s)
            if u_to >= 1.0:
                self.state = "RUNNING"
            elif self._takeover_q0 is not None:
                s = _smoothstep(u_to)
                q_raw = (1.0 - s) * self._takeover_q0 + s * q_raw

        # Optional edge FK workspace-box guard BEFORE committing command to _cmd_q
        if self._workspace_check_fn is not None:
            q_cand = np.clip(q_raw, self._lower, self._upper)
            ok_ws, ws_reason = self._workspace_check_fn(q_cand)
            if not ok_ws:
                self._enter_safe_hold(f"WORKSPACE_VIOLATION:{ws_reason}")
                return self.step(q_measured, now_mono_ns, dt)

        q_out = self._rate_limit(q_raw, dt, max_v=self.config.max_vel_rad_s, max_a=self.config.max_acc_rad_s2)
        if self._workspace_check_fn is not None:
            ok_ws, ws_reason = self._workspace_check_fn(q_out)
            if not ok_ws:
                self._enter_safe_hold(f"WORKSPACE_VIOLATION:{ws_reason}")
                return self.step(q_measured, now_mono_ns, dt)
        return ChunkStepOutput(q_out, self._cmd_gripper, self.state, None, chunk.frame_seq, step_f)
