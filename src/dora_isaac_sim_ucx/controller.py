# SPDX-License-Identifier: Apache-2.0
"""Arm controller contract 1.2 bridge backed by an Isaac Sim UCX transport.

Implements:
  - ``SetpointAdapterCore`` (limits, setpoint expiry, stop/estop/release latch, upstream loss)
  - Optional ``GripperCore`` (mapped linearly to the scene's gripper joint index)
  - Smooth velocity/acceleration-limited ``DriveProfile`` (prevents PhysX velocity spikes)
  - Bounded anti-windup outer-loop gravity-sag trim (compensates soft USD PhysX drives
    without causing drift after stop/estop confirmation)
  - Active braking + standstill rest lock on ``hold``/``estop``
  - Configurable velocity estimation (``finite_diff`` for live PhysX where implicit drives
    report non-zero velocity bias at rest; ``wire`` for exact kinematic/mock plants)
  - Fail-closed disconnect handling when the UCX peer drops
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Mapping, Optional, Sequence, Tuple
import time

import numpy as np
import yaml

from dora_moveit.controller.adapter_core import UPSTREAM_PORTS, AdapterCommand, SetpointAdapterCore
from dora_moveit.controller.end_effector_core import GripperCore
from dora_moveit.controller.messages import (
    DEFAULTS,
    ArmStatus,
    ChainState,
    ContractDefaults,
    JointState,
    chain_spec,
)
from dora_moveit.description.arm import ArmDescription

from dora_isaac_sim_ucx.transport import CameraFrame, JointSample, SimTransport

FULL_SPEED_S = 0.5
FULL_SPEED_S_MOCK = 0.25
SETPOINT_STALE_S = 0.06
MAX_STEP_S = 0.05
BRAKE_REST_VELOCITY = 0.015  # rad/s: lock constant hold target once nearly still (well below 0.05 stop_velocity)
BRAKE_MAX_S = 0.45  # s: cap braking window so hold target is always locked well before confirmation
TRIM_MAX_SPEED = 0.08  # rad/s: only integrate static gravity trim when nearly stationary


Positions = Dict[str, np.ndarray]


@dataclass(frozen=True)
class GripperSpec:
    joint_name: str
    ucx_index: int
    closed_rad: float
    open_rad: float
    mimic_ucx_indices: Tuple[int, ...] = ()

    @property
    def all_ucx_indices(self) -> Tuple[int, ...]:
        return (self.ucx_index,) + self.mimic_ucx_indices

    def norm_to_rad(self, norm: float) -> float:
        u = float(np.clip(norm, 0.0, 1.0))
        return self.closed_rad + u * (self.open_rad - self.closed_rad)

    def rad_to_norm(self, rad: float) -> float:
        span = self.open_rad - self.closed_rad
        if abs(span) < 1e-9:
            return 0.0
        return float(np.clip((rad - self.closed_rad) / span, 0.0, 1.0))


@dataclass(frozen=True)
class UcxJointMap:
    """Maps ``dora-moveit`` chain joints + optional gripper + optional wheels to Isaac Sim UCX vector indices."""

    ucx_joint_names: Tuple[str, ...]
    spec: Dict[str, Tuple[str, ...]]
    chain_indices: Dict[str, np.ndarray]
    gripper: Optional[GripperSpec] = None
    wheel_indices: Optional[Tuple[int, int, int, int]] = None

    @property
    def num_ucx_joints(self) -> int:
        return len(self.ucx_joint_names)

    @classmethod
    def from_yaml(
        cls,
        path: Optional[Path],
        desc: ArmDescription,
        *,
        enable_gripper: bool = False,
    ) -> "UcxJointMap":
        spec = chain_spec(desc)
        if path is None:
            # Default: concatenate description chain joints in order.
            names = [j.name for c in desc.chains for j in c.joints]
            if enable_gripper:
                names.append("gripper")
            data: Mapping = {"ucx_joint_names": names}
            if enable_gripper:
                data["gripper"] = {"joint": "gripper", "closed_rad": 0.0, "open_rad": 1.0}
        else:
            data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
            if not isinstance(data, Mapping):
                raise ValueError(f"{path}: expected YAML mapping")

        ucx_names = tuple(str(n) for n in data.get("ucx_joint_names", []))
        if not ucx_names:
            raise ValueError("Joint map must define non-empty ucx_joint_names")
        name_to_idx = {n: i for i, n in enumerate(ucx_names)}

        chains_override = data.get("chains") or {}
        chain_indices: Dict[str, np.ndarray] = {}
        for c in desc.chains:
            mapped = chains_override.get(c.name)
            if mapped is not None:
                if len(mapped) != len(c.joints):
                    raise ValueError(f"Chain {c.name!r}: expected {len(c.joints)} joints, got {len(mapped)}")
                names_for_chain = [str(n) for n in mapped]
            else:
                names_for_chain = [j.name for j in c.joints]
            idxs = []
            for jn in names_for_chain:
                if jn not in name_to_idx:
                    raise ValueError(f"Joint {jn!r} not in ucx_joint_names {list(ucx_names)}")
                idxs.append(name_to_idx[jn])
            chain_indices[c.name] = np.asarray(idxs, dtype=int)

        gripper_spec: Optional[GripperSpec] = None
        if enable_gripper:
            gcfg = data.get("gripper")
            if not isinstance(gcfg, Mapping) or "joint" not in gcfg:
                raise ValueError("Gripper enabled, but joint map has no gripper.{joint, closed_rad, open_rad}")
            gname = str(gcfg["joint"])
            if gname not in name_to_idx:
                raise ValueError(f"Gripper joint {gname!r} not in ucx_joint_names {list(ucx_names)}")
            mimic_idxs = []
            for mname in gcfg.get("mimic_joints") or ():
                ms = str(mname)
                if ms not in name_to_idx:
                    raise ValueError(f"Gripper mimic joint {ms!r} not in ucx_joint_names {list(ucx_names)}")
                mimic_idxs.append(name_to_idx[ms])
            gripper_spec = GripperSpec(
                joint_name=gname,
                ucx_index=name_to_idx[gname],
                closed_rad=float(gcfg.get("closed_rad", 0.0)),
                open_rad=float(gcfg.get("open_rad", 1.0)),
                mimic_ucx_indices=tuple(mimic_idxs),
            )

        wheel_indices: Optional[Tuple[int, int, int, int]] = None
        wcfg = data.get("wheels")
        if wcfg is not None:
            if not isinstance(wcfg, (list, tuple)) or len(wcfg) != 4:
                raise ValueError("wheels must be a 4-element list [fl, fr, rl, rr]")
            widxs = []
            for wn in wcfg:
                ws = str(wn)
                if ws not in name_to_idx:
                    raise ValueError(f"Wheel joint {ws!r} not in ucx_joint_names {list(ucx_names)}")
                widxs.append(name_to_idx[ws])
            wheel_indices = (widxs[0], widxs[1], widxs[2], widxs[3])

        return cls(
            ucx_joint_names=ucx_names,
            spec=spec,
            chain_indices=chain_indices,
            gripper=gripper_spec,
            wheel_indices=wheel_indices,
        )


class DriveProfile:
    """Rate-limited position reference generator matching ``dora-mujoco`` ``_Drive``."""

    def __init__(self, r: np.ndarray, v_max: np.ndarray, a_max: np.ndarray) -> None:
        self.v_max = np.asarray(v_max, dtype=float)
        self.a_max = np.asarray(a_max, dtype=float)
        self.reset(r)

    def reset(self, r: np.ndarray) -> None:
        self.r = np.array(r, dtype=float)
        self.w = np.zeros_like(self.r)

    def step(self, s: np.ndarray, s_dot: np.ndarray, h: float) -> np.ndarray:
        if h <= 0.0:
            return self.r
        e = s - self.r
        approach = np.sign(e) * np.minimum(np.sqrt(2.0 * self.a_max * np.abs(e)), np.abs(e) / h)
        w_des = np.clip(s_dot + approach, -self.v_max, self.v_max)
        self.w = self.w + np.clip(w_des - self.w, -self.a_max * h, self.a_max * h)
        self.r = self.r + self.w * h
        return self.r


class IsaacSimArmBridge:
    """Bridges ``SetpointAdapterCore`` (+ optional ``GripperCore``) to an Isaac Sim UCX transport."""

    def __init__(
        self,
        transport: SimTransport,
        desc: ArmDescription,
        joint_map: UcxJointMap,
        *,
        defaults: ContractDefaults = DEFAULTS,
        velocity_mode: str = "finite_diff",
        gravity_trim_ki: float = 3.0,
        gravity_trim_max: float = 0.05,
        wall: Callable[[], float] = time.time,
        mono_ns: Callable[[], int] = time.monotonic_ns,
    ) -> None:
        if velocity_mode not in ("finite_diff", "wire"):
            raise ValueError(f"velocity_mode must be 'finite_diff' or 'wire', got {velocity_mode!r}")
        self.transport = transport
        self.desc = desc
        self.map = joint_map
        self.velocity_mode = velocity_mode
        self.gravity_trim_ki = float(gravity_trim_ki)
        self.gravity_trim_max = float(gravity_trim_max)
        self.wall = wall
        self.mono_ns = mono_ns

        self.lower = {c.name: np.array([j.lower for j in c.joints], dtype=float) for c in desc.chains}
        self.upper = {c.name: np.array([j.upper for j in c.joints], dtype=float) for c in desc.chains}
        self.core = SetpointAdapterCore(joint_map.spec, self.lower, self.upper, defaults)
        self.gripper: Optional[GripperCore] = None

        self.read_ns: int = mono_ns()
        self.last_sim_time_ns: int = 0
        self._last_tick: Optional[float] = None
        self._ucx_cmd: np.ndarray = np.zeros(joint_map.num_ucx_joints, dtype=float)
        self._ucx_vel: np.ndarray = np.zeros(joint_map.num_ucx_joints, dtype=float)
        self._trim: Dict[str, np.ndarray] = {
            c.name: np.zeros(len(c.joints), dtype=float) for c in desc.chains
        }
        full_speed_s = FULL_SPEED_S_MOCK if velocity_mode == "wire" else FULL_SPEED_S
        self._drives: Dict[str, DriveProfile] = {}
        for c in desc.chains:
            v = np.array([j.velocity for j in c.joints], dtype=float)
            a = np.array(
                [j.acceleration if j.acceleration else j.velocity / full_speed_s for j in c.joints],
                dtype=float,
            )
            self._drives[c.name] = DriveProfile(np.zeros(len(c.joints), dtype=float), v, a)

        self._initialized = False
        self._target: Optional[Positions] = None
        self._target_t: float = 0.0
        self._target_dot: Positions = {}
        self._hold_key: Optional[tuple] = None
        self._rest: Optional[Positions] = None
        self._rest_cmd: Optional[Positions] = None
        self._brake_t0: float = 0.0
        self._prev_q: Optional[Positions] = None
        self._prev_sim_ns: int = 0
        self._v_est: Dict[str, np.ndarray] = {
            c.name: np.zeros(len(c.joints), dtype=float) for c in desc.chains
        }
        self._v_still: Dict[str, np.ndarray] = {
            c.name: np.zeros(len(c.joints), dtype=float) for c in desc.chains
        }
        self._last_gripper_norm: Optional[float] = None
        self._disconnected: bool = False

    def initialize_from_sample(self, sample: JointSample, now: float) -> None:
        if sample.position.size < self.map.num_ucx_joints:
            raise ValueError(
                f"UCX JointState has {sample.position.size} joints, need at least {self.map.num_ucx_joints}"
            )
        self._ucx_cmd = sample.position[: self.map.num_ucx_joints].copy()
        init_trim = getattr(self.transport, "initial_trim", None)
        for c in self.desc.chains:
            idx = self.map.chain_indices[c.name]
            q0 = sample.position[idx].copy()
            self._drives[c.name].reset(q0)
            if init_trim is not None and len(init_trim) >= self.map.num_ucx_joints:
                self._trim[c.name] = np.clip(
                    init_trim[idx].copy(),
                    -self.gravity_trim_max,
                    self.gravity_trim_max,
                )
                self._ucx_cmd[idx] = q0 + self._trim[c.name]
        if self.map.gripper is not None:
            g0 = self.map.gripper.rad_to_norm(float(sample.position[self.map.gripper.ucx_index]))
            self.gripper = GripperCore(g0)
            self._last_gripper_norm = g0
        self._prev_q = {c: sample.position[idx].copy() for c, idx in self.map.chain_indices.items()}
        self._prev_sim_ns = sample.sim_time_ns
        self.read_ns = sample.read_mono_ns
        self.last_sim_time_ns = sample.sim_time_ns
        self._initialized = True
        # Prime the core with the initial stationary reading so hold commands know where the arm is.
        zeros = {c: np.zeros(len(names), dtype=float) for c, names in self.map.spec.items()}
        self.core.on_state(self._prev_q, zeros, now)

    @property
    def disconnected(self) -> bool:
        return self._disconnected

    def check_transport_health(self, now: float) -> Optional[str]:
        reason = self.transport.fault_reason()
        if reason is not None and not self._disconnected:
            self._disconnected = True
            if self.gripper is not None:
                self.gripper.on_estop(now)
            self.core.on_estop(f"ucx_fault: {reason}", now)
        return reason

    def on_stop(self, req_id: str, now: float) -> None:
        if self.gripper is not None:
            self.gripper.on_stop(now)
        self.core.on_stop(req_id, now)

    def on_estop(self, reason: str, now: float) -> None:
        if self.gripper is not None:
            self.gripper.on_estop(now)
        self.core.on_estop(reason, now)

    def on_upstream_lost(self, port: str, now: float) -> None:
        if self.gripper is not None and port in UPSTREAM_PORTS:
            self.gripper.on_stop(now)
        self.core.on_upstream_lost(port, now)

    def on_gripper_command(self, value, now: float) -> None:
        if self.gripper is not None:
            self.gripper.on_command(value, now, latched=self.core.latched)

    def _extract_chains(self, sample: JointSample) -> Tuple[Positions, Positions]:
        q = {c: sample.position[idx].copy() for c, idx in self.map.chain_indices.items()}
        v_wire = {c: sample.velocity[idx].copy() for c, idx in self.map.chain_indices.items()}
        return q, v_wire

    def _estimate_velocity(self, q: Positions, v_wire: Positions, sample: JointSample, dt_wall: float) -> Tuple[Positions, Positions]:
        has_new_sim = sample.sim_time_ns > self._prev_sim_ns
        dt_sim = (sample.sim_time_ns - self._prev_sim_ns) * 1e-9 if has_new_sim else 0.0

        if self.velocity_mode == "wire":
            dt = dt_sim if dt_sim > 1e-4 else dt_wall
            if self._prev_q is not None and dt > 1e-4:
                v_fd = {c: (q[c] - self._prev_q[c]) / dt for c in q}
            else:
                v_fd = {c: np.zeros_like(q[c]) for c in q}
            v_out = v_wire
            v_still = {c: np.maximum(np.abs(v_wire[c]), np.abs(v_fd[c])) for c in q}
            self._prev_q = {c: q[c].copy() for c in q}
            self._prev_sim_ns = sample.sim_time_ns
            self._v_still = {c: v_still[c].copy() for c in v_still}
            return v_out, v_still

        # Live PhysX implicit drives report non-zero velocity bias at rest; use true dq/dt.
        # Only update finite-difference velocity when a genuinely new Isaac Sim physics sample
        # arrives — otherwise intermediate Dora ticks seeing the same sample would compute dq=0
        # and falsely report standstill mid-slew.
        if has_new_sim and self._prev_q is not None and dt_sim > 1e-4:
            v_fd = {c: (q[c] - self._prev_q[c]) / dt_sim for c in q}
            for c in q:
                self._v_est[c] = 0.65 * v_fd[c] + 0.35 * self._v_est[c]
            self._v_still = {c: np.maximum(np.abs(v_fd[c]), np.abs(self._v_est[c])) for c in q}
            self._prev_q = {c: q[c].copy() for c in q}
            self._prev_sim_ns = sample.sim_time_ns
        elif self._prev_q is None:
            self._prev_q = {c: q[c].copy() for c in q}
            self._prev_sim_ns = sample.sim_time_ns

        v_out = {c: self._v_est[c].copy() for c in q}
        v_still = {c: self._v_still[c].copy() for c in q}
        return v_out, v_still

    def set_wheel_velocities(self, wheel_vel_rad_s: Tuple[float, float, float, float]) -> None:
        """Set desired 4-wheel angular velocities ``(fl, fr, rl, rr)`` rad/s for the next UCX command."""
        if self.map.wheel_indices is None:
            return
        for idx, vel in zip(self.map.wheel_indices, wheel_vel_rad_s):
            self._ucx_vel[idx] = float(vel)

    def _apply_command(
        self, q_meas: Positions, v_still: Positions, now: float, dt: float, sample: Optional[JointSample] = None
    ) -> None:
        cmd: AdapterCommand = self.core.command(now)
        if cmd.target is None:
            return

        if cmd.kind == "track":
            self._hold_key, self._rest, self._rest_cmd = None, None, None
            if self._target is None:
                for c, drive in self._drives.items():
                    drive.reset(q_meas[c])
                self._target_dot = {c: np.zeros_like(q_meas[c]) for c in q_meas}
            elif any(np.any(cmd.target[c] != self._target[c]) for c in cmd.target):
                dt_sp = max(now - self._target_t, 1e-3)
                for c, drive in self._drives.items():
                    raw = np.clip((cmd.target[c] - self._target[c]) / dt_sp, -drive.v_max, drive.v_max)
                    self._target_dot[c] = 0.5 * self._target_dot[c] + 0.5 * raw
            else:
                if now - self._target_t > SETPOINT_STALE_S:
                    self._target_dot = {c: np.zeros_like(v) for c, v in self._target_dot.items()}
            self._target = {c: np.array(v, dtype=float) for c, v in cmd.target.items()}
            self._target_t = now

            for c, drive in self._drives.items():
                ref = drive.step(self._target[c], self._target_dot[c], dt)
                if self.gravity_trim_ki > 0.0 and dt > 0.0:
                    # Strictly gate integral trim to low-speed steady state so dynamic
                    # tracking lag during slews never winds up the integrator.
                    still_mask = (np.abs(v_still[c]) < TRIM_MAX_SPEED) & (np.abs(drive.w) < TRIM_MAX_SPEED)
                    err = np.where(still_mask, np.clip(ref - q_meas[c], -0.06, 0.06), 0.0)
                    self._trim[c] = np.clip(
                        self._trim[c] + self.gravity_trim_ki * err * dt,
                        -self.gravity_trim_max,
                        self.gravity_trim_max,
                    )
                self._ucx_cmd[self.map.chain_indices[c]] = ref + self._trim[c]
        else:
            # Hold or estop: actively brake to standstill without overshoot, then lock rest pose.
            was_tracking = self._target is not None or self._hold_key is None
            self._target = None
            key = (cmd.kind,) + tuple(float(x) for c in sorted(cmd.target) for x in cmd.target[c])
            if was_tracking:
                # Fresh transition from track/boot into hold/estop.
                self._hold_key = key
                max_speed = max((float(np.max(np.abs(v))) for v in v_still.values()), default=0.0)
                if max_speed < BRAKE_REST_VELOCITY:
                    self._rest = {c: q_meas[c].copy() for c in q_meas}
                    self._rest_cmd = {c: (q_meas[c] + self._trim[c]).copy() for c in q_meas}
                else:
                    self._rest = None
                    self._rest_cmd = None
                    self._brake_t0 = now
            else:
                # Already in hold/estop (e.g. estop arriving while stopped): preserve locked hold command.
                self._hold_key = key
            if self._rest_cmd is None:
                max_speed = max((float(np.max(np.abs(v))) for v in v_still.values()), default=0.0)
                if max_speed < BRAKE_REST_VELOCITY or (now - self._brake_t0) >= BRAKE_MAX_S:
                    self._rest = {c: q_meas[c].copy() for c in q_meas}
                    self._rest_cmd = {c: (q_meas[c] + self._trim[c]).copy() for c in q_meas}
                else:
                    # While decelerating at high speed, track measured position + static gravity trim.
                    for c, idx in self.map.chain_indices.items():
                        self._ucx_cmd[idx] = q_meas[c] + self._trim[c]
            if self._rest_cmd is not None:
                for c, idx in self.map.chain_indices.items():
                    self._ucx_cmd[idx] = self._rest_cmd[c]

        # Gripper command (primary + any symmetric parallel-finger mimic joints).
        # Per GripperCore's contract, in ``blocked`` state ``command()`` returns the
        # contact pose (zero error -> zero holding force on a position servo), so keep
        # a bounded preload toward the commanded target to sustain physical grip friction.
        if self.gripper is not None and self.map.gripper is not None:
            g_state = self.gripper.status()
            if g_state.state == "blocked" and g_state.target is not None:
                direction = 1.0 if g_state.target > g_state.position else -1.0
                effort_scale = float(self.gripper.effort) if self.gripper.effort is not None else 1.0
                effort_scale = max(0.2, min(1.0, effort_scale))
                g_norm = max(0.0, min(1.0, g_state.position + direction * 0.25 * effort_scale))
            else:
                g_norm = self.gripper.command()
            g_val = self.map.gripper.norm_to_rad(g_norm)
            for g_idx in self.map.gripper.all_ucx_indices:
                self._ucx_cmd[g_idx] = g_val

        # Keep wheel position targets aligned with current angles (wheels are velocity-driven)
        if self.map.wheel_indices is not None and sample is not None:
            for w_idx in self.map.wheel_indices:
                self._ucx_cmd[w_idx] = float(sample.position[w_idx])

        self.transport.set_command(self._ucx_cmd, self._ucx_vel)

    def tick(self, now: float) -> Optional[JointState]:
        """Run one control tick: check transport, step sync sim if applicable, measure, command."""
        if self.check_transport_health(now) is not None:
            return None

        dt = 0.0 if self._last_tick is None else min(max(now - self._last_tick, 0.0), MAX_STEP_S)
        self._last_tick = now

        sample = self.transport.latest_sample()
        if sample is None:
            return None
        if not self._initialized:
            self.initialize_from_sample(sample, now)

        # Apply command BEFORE stepping sync mock transport (for live UCX, pushes immediately to pump thread).
        q_cur, _ = self._extract_chains(sample)
        self._apply_command(q_cur, self._v_still, now, dt, sample=sample)

        # Advance deterministic mock plant (no-op for live asynchronous Isaac Sim).
        self.transport.step_if_sync(dt)
        sample = self.transport.latest_sample()
        if sample is None:
            return None

        self.read_ns = sample.read_mono_ns
        self.last_sim_time_ns = sample.sim_time_ns
        q, v_wire = self._extract_chains(sample)
        v_out, v_still = self._estimate_velocity(q, v_wire, sample, dt)
        self.core.on_state(q, v_still, now)

        if self.gripper is not None and self.map.gripper is not None:
            g_pos = self.map.gripper.rad_to_norm(float(sample.position[self.map.gripper.ucx_index]))
            self._last_gripper_norm = g_pos
            self.gripper.on_measure(g_pos, now)

        return JointState(
            self.wall(),
            {
                c: ChainState(
                    names,
                    tuple(float(x) for x in q[c]),
                    tuple(float(x) for x in v_out[c]),
                )
                for c, names in self.map.spec.items()
            },
        )

    @property
    def last_gripper_position(self) -> Optional[float]:
        return self._last_gripper_norm

    def pop_camera_frame(self) -> Optional[CameraFrame]:
        return self.transport.pop_camera_frame()

    def status(self, now: float) -> ArmStatus:
        s = self.core.status(now, mode="setpoint", enabled=not self._disconnected)
        if self.gripper is not None:
            s = dataclasses.replace(s, end_effector=self.gripper.status())
        return s
