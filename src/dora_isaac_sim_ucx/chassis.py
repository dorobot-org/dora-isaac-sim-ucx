# SPDX-License-Identifier: Apache-2.0
"""``dora-nav`` ``chassis_contract`` 1.3 + SDK 1.2 diff-drive chassis controller.

Implements the Tracer Mini 4-wheel skid-steer safety state machine for Isaac Sim UCX:
  - Boot disarmed; requires explicit ``arm: true``.
  - Level-sensitive ``estop``; malformed ``estop`` payloads fail closed to ``estop=True``.
  - Speed clamping ``v in [-max_reverse, max_linear]``, ``|w| <= max_angular``; NaN/Inf -> 0.
  - Command timeout ``cmd_timeout_s <= 0.5 s`` -> zero velocity while armed.
  - Base feedback silence watchdog (``base_silent_s <= 1.0 s``) -> self-disarm.
  - Upstream disconnect (``InputClosed`` / ``NodeFailed``) -> immediate disarm + zero velocity.
  - SDK 1.2 source-time feedback (``source_id``, ``source_timestamp``, ``valid``,
    nonnegative ``linear_speed_m_s`` & ``angular_speed_rad_s``, ``fault_clear``,
    ``local_reset_ready``) and distinct ``odom.wheel/v2`` (``wheel_odom`` ->
    ``wheel_base_footprint``) wheel-integrated odometry.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, Optional, Tuple

from .nav_codec import (
    build_odom_wheel_v2_payload,
    diff_drive_wheel_velocities,
    wheel_velocities_to_twist,
    yaw_to_quat_xyzw,
)


def _read_linux_boot_id() -> str:
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text(encoding="utf-8").strip()
    except OSError:
        return "sim-local-boot"


def parse_estop_payload(raw: Any) -> bool:
    """Parse ``estop`` message fail-closed: any malformed input returns ``True``."""
    if raw is None:
        return True
    if isinstance(raw, (bytes, bytearray, memoryview)):
        if len(raw) == 0:
            return True
        try:
            obj = json.loads(bytes(raw).decode("utf-8"))
        except Exception:
            return True
    elif isinstance(raw, str):
        if not raw.strip():
            return True
        try:
            obj = json.loads(raw)
        except Exception:
            return True
    elif isinstance(raw, dict):
        obj = raw
    else:
        return True

    if not isinstance(obj, dict) or "estop" not in obj:
        return True
    val = obj["estop"]
    if type(val) is not bool:
        return True
    return val


@dataclass(frozen=True)
class ChassisConfig:
    wheel_radius_m: float = 0.065
    track_width_m: float = 0.2624
    max_linear_m_s: float = 0.8
    max_reverse_m_s: float = 0.4
    max_angular_rad_s: float = 1.2
    cmd_timeout_s: float = 0.5
    base_silent_s: float = 1.0
    source_id: str = "sim:isaac_sim_ucx:tracer_mini"
    uncertainty_ns: int = 5_000_000

    def __post_init__(self) -> None:
        if self.wheel_radius_m <= 0.0 or self.track_width_m <= 0.0:
            raise ValueError("wheel_radius_m and track_width_m must be positive")
        if self.max_linear_m_s < 0.0 or self.max_reverse_m_s < 0.0 or self.max_angular_rad_s < 0.0:
            raise ValueError("speed limits must be non-negative")
        if not (0.0 < self.cmd_timeout_s <= 0.5):
            raise ValueError("chassis_contract requires 0 < cmd_timeout_s <= 0.5")
        if not (0.0 < self.base_silent_s <= 1.0):
            raise ValueError("chassis_contract requires 0 < base_silent_s <= 1.0")


class ChassisController:
    """Stateful ``chassis_contract`` 1.3 diff-drive controller + wheel odometry integrator."""

    def __init__(self, config: Optional[ChassisConfig] = None, *, clock_domain: Optional[str] = None) -> None:
        self.config = config or ChassisConfig()
        self.clock_domain = clock_domain or _read_linux_boot_id()

        self.armed: bool = False
        self.estop: bool = False
        self.reason: str = "boot_disarmed"
        self.error_code: int = 0
        self.fault_clear: bool = True
        self.local_reset_ready: bool = True

        self._cmd_v: float = 0.0
        self._cmd_w: float = 0.0
        self._last_cmd_mono: Optional[float] = None

        self._last_feedback_mono: Optional[float] = None
        self._last_feedback_ns: int = 0
        self._measured_v: float = 0.0
        self._measured_w: float = 0.0
        self._measured_linear_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._measured_angular_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0)

        # Dead-reckoned wheel odometry (wheel_odom -> wheel_base_footprint)
        self._odom_x: float = 0.0
        self._odom_y: float = 0.0
        self._odom_yaw: float = 0.0
        self._odom_last_mono: Optional[float] = None
        self._odom_seq: int = 0

        self._state_dirty: bool = True

    def _clamp_cmd(self, v: float, w: float) -> Tuple[float, float]:
        if not (math.isfinite(v) and math.isfinite(w)):
            return (0.0, 0.0)
        if v < 0.0:
            v = 0.0 if self.config.max_reverse_m_s == 0.0 else max(-self.config.max_reverse_m_s, v)
        else:
            v = min(self.config.max_linear_m_s, v)
        w = max(-self.config.max_angular_rad_s, min(self.config.max_angular_rad_s, w))
        return (v, w)

    def on_feedback(
        self,
        *,
        wheel_vel_rad_s: Tuple[float, float, float, float],
        now_mono: Optional[float] = None,
        source_ns: Optional[int] = None,
        odom_linear_xyz: Optional[Tuple[float, float, float]] = None,
        odom_angular_xyz: Optional[Tuple[float, float, float]] = None,
    ) -> None:
        """Update measured wheel velocities and integrate ``odom.wheel/v2``."""
        t = time.monotonic() if now_mono is None else float(now_mono)
        ts_ns = time.monotonic_ns() if source_ns is None else int(source_ns)

        w_fl, w_fr, w_rl, w_rr = wheel_vel_rad_s
        v_x, omega_z = wheel_velocities_to_twist(
            w_fl,
            w_fr,
            w_rl,
            w_rr,
            wheel_radius_m=self.config.wheel_radius_m,
            track_width_m=self.config.track_width_m,
        )
        if self._odom_last_mono is not None:
            dt = t - self._odom_last_mono
            if 0.0 < dt <= 0.5:
                mid_yaw = self._odom_yaw + 0.5 * omega_z * dt
                self._odom_x += v_x * math.cos(mid_yaw) * dt
                self._odom_y += v_x * math.sin(mid_yaw) * dt
                self._odom_yaw = math.atan2(
                    math.sin(self._odom_yaw + omega_z * dt),
                    math.cos(self._odom_yaw + omega_z * dt),
                )
        self._odom_last_mono = t
        self._last_feedback_mono = t
        self._last_feedback_ns = ts_ns

        if odom_linear_xyz is not None and odom_angular_xyz is not None:
            self._measured_linear_xyz = (
                float(odom_linear_xyz[0]),
                float(odom_linear_xyz[1]),
                float(odom_linear_xyz[2]),
            )
            self._measured_angular_xyz = (
                float(odom_angular_xyz[0]),
                float(odom_angular_xyz[1]),
                float(odom_angular_xyz[2]),
            )
            self._measured_v = math.hypot(self._measured_linear_xyz[0], self._measured_linear_xyz[1])
            self._measured_w = abs(self._measured_angular_xyz[2])
        else:
            self._measured_linear_xyz = (v_x, 0.0, 0.0)
            self._measured_angular_xyz = (0.0, 0.0, omega_z)
            self._measured_v = abs(v_x)
            self._measured_w = abs(omega_z)

    def feedback_fresh(self, now_mono: Optional[float] = None) -> bool:
        if self._last_feedback_mono is None:
            return False
        t = time.monotonic() if now_mono is None else float(now_mono)
        return (t - self._last_feedback_mono) <= self.config.base_silent_s

    def on_arm(self, request_arm: bool, *, now_mono: Optional[float] = None) -> bool:
        t = time.monotonic() if now_mono is None else float(now_mono)
        if not request_arm:
            if self.armed or self.reason != "disarm":
                self._state_dirty = True
            self.armed = False
            self._cmd_v = 0.0
            self._cmd_w = 0.0
            self.reason = "disarm"
            return True

        # Arming pre-checks
        if self.estop:
            self.armed = False
            self.reason = "arm_refused:estop"
            self._state_dirty = True
            return False
        if self.error_code != 0 or not self.fault_clear:
            self.armed = False
            self.reason = "arm_refused:base_fault"
            self._state_dirty = True
            return False
        if not self.feedback_fresh(t):
            self.armed = False
            self.reason = "arm_refused:no_feedback"
            self._state_dirty = True
            return False

        self.armed = True
        self.reason = "armed"
        self._cmd_v = 0.0
        self._cmd_w = 0.0
        self._last_cmd_mono = None
        self._state_dirty = True
        return True

    def on_estop(self, raw_payload: Any) -> bool:
        active = parse_estop_payload(raw_payload)
        if active:
            if not self.estop or self.armed:
                self._state_dirty = True
            self.estop = True
            self.armed = False
            self._cmd_v = 0.0
            self._cmd_w = 0.0
            self.reason = "estop"
        else:
            if self.estop:
                self._state_dirty = True
                self.estop = False
                # Stay disarmed after releasing estop (chassis_contract #6)
                self.armed = False
                self.reason = "estop_released"
        return self.estop

    def on_cmd_vel(self, payload: Dict[str, Any], *, now_mono: Optional[float] = None) -> None:
        t = time.monotonic() if now_mono is None else float(now_mono)
        linear = payload.get("linear") if isinstance(payload, dict) else None
        angular = payload.get("angular") if isinstance(payload, dict) else None
        vx = float(linear.get("x", 0.0)) if isinstance(linear, dict) else 0.0
        wz = float(angular.get("z", 0.0)) if isinstance(angular, dict) else 0.0
        self._cmd_v, self._cmd_w = self._clamp_cmd(vx, wz)
        self._last_cmd_mono = t

    def on_upstream_lost(self) -> None:
        self.armed = False
        self._cmd_v = 0.0
        self._cmd_w = 0.0
        self.reason = "upstream_lost"
        self._state_dirty = True

    def compute_wheel_command(
        self, *, now_mono: Optional[float] = None
    ) -> Tuple[float, float, float, float]:
        """Evaluate watchdogs and return ``(w_fl, w_fr, w_rl, w_rr)`` rad/s for this tick."""
        t = time.monotonic() if now_mono is None else float(now_mono)

        # Base silence watchdog while armed
        if self.armed and not self.feedback_fresh(t):
            self.armed = False
            self._cmd_v = 0.0
            self._cmd_w = 0.0
            self.reason = "base_silent"
            self._state_dirty = True

        if self.estop or not self.armed:
            return (0.0, 0.0, 0.0, 0.0)

        if self._last_cmd_mono is None or (t - self._last_cmd_mono) > self.config.cmd_timeout_s:
            return (0.0, 0.0, 0.0, 0.0)

        return diff_drive_wheel_velocities(
            self._cmd_v,
            self._cmd_w,
            wheel_radius_m=self.config.wheel_radius_m,
            track_width_m=self.config.track_width_m,
        )

    def consume_state_dirty(self) -> bool:
        dirty = self._state_dirty
        self._state_dirty = False
        return dirty

    def build_state_payload(
        self, *, now_wall: Optional[float] = None, now_mono: Optional[float] = None
    ) -> Dict[str, Any]:
        t_mono = time.monotonic() if now_mono is None else float(now_mono)
        t_wall = time.time() if now_wall is None else float(now_wall)
        fresh = self.feedback_fresh(t_mono)
        ts_ns = self._last_feedback_ns if fresh else time.monotonic_ns()
        return {
            "armed": bool(self.armed),
            "reason": self.reason,
            "estop": bool(self.estop),
            "error_code": int(self.error_code),
            "sim": True,
            "timestamp": t_wall,
            # SDK 1.2 execution feedback fields
            "source_id": self.config.source_id,
            "source_timestamp": {
                "value_ns": str(int(ts_ns)),
                "clock_domain": self.clock_domain,
                "uncertainty_ns": str(int(self.config.uncertainty_ns)),
            },
            "valid": bool(fresh and self.error_code == 0),
            "linear_speed_m_s": float(max(0.0, self._measured_v)),
            "angular_speed_rad_s": float(max(0.0, self._measured_w)),
            "fault_clear": bool(self.fault_clear and self.error_code == 0),
            "local_reset_ready": bool(self.local_reset_ready and not self.estop),
        }

    def build_odom_payload(
        self, *, now_wall: Optional[float] = None, now_mono: Optional[float] = None
    ) -> Dict[str, Any]:
        t_mono = time.monotonic() if now_mono is None else float(now_mono)
        t_wall = time.time() if now_wall is None else float(now_wall)
        self._odom_seq += 1
        return build_odom_wheel_v2_payload(
            timestamp_s=t_wall,
            stamp_mono_s=t_mono,
            seq=self._odom_seq,
            position_xyz=(self._odom_x, self._odom_y, 0.0),
            orientation_xyzw=yaw_to_quat_xyzw(self._odom_yaw),
            linear_xyz=self._measured_linear_xyz,
            angular_xyz=self._measured_angular_xyz,
        )
