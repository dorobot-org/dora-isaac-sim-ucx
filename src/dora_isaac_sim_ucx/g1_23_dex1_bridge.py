# SPDX-License-Identifier: Apache-2.0
"""Dora streaming bridge for the fixed-base G1-23 and two Dex1-1 grippers.

Following is limited by time: each step moves a joint at most 4 rad/s x min(dt, 20 ms), dt since the last
``set_command``, so a faster tick does not move it faster.

Stop on Grip release (design stop-on-release r4 + r4.1 + r4.2, §4.8) runs the driver's own module,
:mod:`dora_isaac_sim_ucx.release_stop`, a byte-identical copy that is never edited here; everything Isaac needs is
adapted in this bridge. Without a grant, the session is identified by the gate's forwarding keys (plan ruling P3):
the first frame that carries a ``forward_boot`` fixes it and every frame of another boot is dropped (a gate restart
needs a bridge restart). A frame is then ordered by its ``forward_gen`` against the largest one seen: older, or as
old but of another ``forward_scope``, is dropped whole and counted ``release_stale``; larger with the same scope is
a generation switch inside the session; larger with another scope is a new session (``ReleaseSession(scope,
boot)``: each arm INIT, the mode pending), whose scope is the session (R14). Dropped frames touch nothing.

Phase (i) runs on receipt of every frame of the session, whatever its tracking, age or order; phase (ii) at the
tick, on the one frame the bridge adopted since the last tick. A released arm decelerates under the driver's law
(T_L read on receipt, T_d at the tick's start, T_r after ``set_command`` returns) and then holds its stopped
command: every hold writes the command of a STOPPING, HELD or REFUSED arm, never its measurement. As in the driver,
an arm the guard (here only the joint limits) changes while it stops holds whole at the guard's output (R29).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from dora_isaac_sim_ucx import release_stop as _rs
from dora_isaac_sim_ucx.release_stop import (
    ARM_JOINTS, FOLLOW, HELD, INIT, REFUSED, STOPPING, ReleaseSession,
)
from dora_isaac_sim_ucx.transport import CameraFrame, ImuSample, JointSample, UcxTransport
from dora_isaac_sim_ucx.wire_codec import fnv1a_32

DEFAULT_JOINT_MAP = Path(__file__).resolve().parents[2] / "scenes" / "g1_23_dex1_joint_map.yaml"
DEFAULT_SCENE_METADATA = DEFAULT_JOINT_MAP.parent / "generated" / "g1_shelf.meta.json"
LEG_COUNT = 12
BODY_COUNT = 23
JOINT_NAMES_25 = (
    "left_hip_pitch",
    "left_hip_roll",
    "left_hip_yaw",
    "left_knee",
    "left_ankle_pitch",
    "left_ankle_roll",
    "right_hip_pitch",
    "right_hip_roll",
    "right_hip_yaw",
    "right_knee",
    "right_ankle_pitch",
    "right_ankle_roll",
    "waist_yaw",
    "left_shoulder_pitch",
    "left_shoulder_roll",
    "left_shoulder_yaw",
    "left_elbow",
    "left_wrist_roll",
    "right_shoulder_pitch",
    "right_shoulder_roll",
    "right_shoulder_yaw",
    "right_elbow",
    "right_wrist_roll",
    "left_dex1_gripper",
    "right_dex1_gripper",
)
CAMERA_NAMES = ("head_rgb", "left_wrist_rgb", "right_wrist_rgb")
CAMERA_TAGS = {name: fnv1a_32(f"isaac.Image.{name}") for name in CAMERA_NAMES}
WATCHDOG_NS = 100_000_000
MAX_RATE_RAD_S = 4.0  # following moves a joint at most this fast (design §4.8)
STEP_CAP_NS = 20_000_000  # one step spends at most this much of the time since the last set_command
MAX_DELTA = MAX_RATE_RAD_S * STEP_CAP_NS / 1e9  # 0.08 rad: the most one step moves a joint
STATUS_PERIOD_NS = 200_000_000
_RELEASE_HELD = (STOPPING, HELD, REFUSED)  # an arm that writes its own command, not the target or measurement
_GUARD_CHANGED_RAD = 1e-6
_ABSENT = object()
_INT_END = 2**63
log = logging.getLogger(__name__)


@dataclass(frozen=True)
class StreamSample:
    value: np.ndarray
    metadata: dict[str, str | int]


def load_joint_map(path=DEFAULT_JOINT_MAP) -> dict:
    with Path(path).open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if tuple(config["joint_names"]) != JOINT_NAMES_25 or tuple(config["cameras"]) != CAMERA_NAMES:
        raise ValueError("Joint map does not match the G1 Dora streaming contract")
    return config


class G1IsaacBridge:
    """Translate between the frozen Dora vector and 27 driven PhysX DOFs."""

    def __init__(
        self, transport, *, joint_map=None, physx_dof_names=None, source_id="g1_23_dex1_isaac",
        producer_wall_time=False, mono_ns=time.monotonic_ns, utc_ns=time.time_ns,
    ):
        self.config = load_joint_map() if joint_map is None else joint_map
        self.transport = transport
        self.source_id = source_id
        self._clock = mono_ns
        self._producer_wall_time = producer_wall_time
        self._wire_names = tuple(self.config["ucx_joint_names"])
        self._physx_dof_names = tuple(physx_dof_names) if physx_dof_names is not None else self._wire_names
        self._bounds = np.asarray([*self.config["limits_rad"], [0, 1], [0, 1]])
        grippers = [self.config["grippers"][name] for name in JOINT_NAMES_25[BODY_COUNT:]]
        self._open = np.array([g["open_m"] for g in grippers])
        self._stroke = self._open - np.array([g["closed_m"] for g in grippers])
        self._receive_order = self._send_order = None
        self._sample_names = None
        self._stance = None
        self._command = None
        self._target = None
        self._last_action_ns = None
        self._last_event_ns = None
        self._estopped = False
        self._estop_reason = None
        self._estop_id = None
        self._release_id = None
        # Actions stamped at or before this were captured before the last release.
        self._release_floor_ns = None
        self._utc_ns = utc_ns
        self._seen: dict[str, int] = {}
        # Stop on Grip release: the boot fixed by the first identified frame, the largest forward_gen let through,
        # the session (None before any frame), whether it has the gate's identity, the counts of sessions already
        # replaced and of frames dropped before any session saw them, the adopted frame's clutch, keys and target
        # for phase (ii), each arm's last followed target, and a replaced session's status still to send (R5).
        self._forward_boot: str | None = None
        self._gen_max: int | None = None
        self._release: ReleaseSession | None = None
        self._identified = False
        self._retired_scope: str | None = None  # the scope an estop ended (P1-c)
        self._release_counts = {"stops": 0, "refusals": 0, "malformed": 0, "stale": 0}
        self._adopted = None
        self._arm_targets: list[np.ndarray | None] = [None, None]
        self._dropped_status: dict | None = None
        # The last write's decide and return times, command and budget, and the command before it (§4.3): the
        # follow budget, the law's T_d' and T_r', and v0.
        self._last_decide_ns: int | None = None
        self._last_write_ns: int | None = None
        self._written: np.ndarray | None = None
        self._prev_written: np.ndarray | None = None
        self._last_budget_ns = 0

    def _ordered_position(self, sample: JointSample) -> np.ndarray:
        names = sample.names or self._physx_dof_names
        if (sample.position.shape != (len(self._wire_names),)
                or not np.isfinite(sample.position).all()):
            raise ValueError("Invalid G1 UCX joint sample")
        if self._sample_names is None:
            if len(names) != len(self._wire_names) or set(names) != set(self._wire_names):
                raise ValueError("G1 UCX joint names do not match the configured articulation")
            self._receive_order = [names.index(name) for name in self._wire_names]
            self._send_order = np.argsort(self._receive_order)
            self._sample_names = names
        elif names != self._sample_names:
            raise ValueError("G1 UCX articulation order changed during playback")
        return sample.position[self._receive_order]

    def _decode_position(self, wire: np.ndarray) -> np.ndarray:
        fingers = wire[BODY_COUNT:].reshape(2, 2).mean(axis=1)
        closure = np.clip((self._open - fingers) / self._stroke, 0, 1)
        return np.concatenate((wire[:BODY_COUNT], closure))

    def _send(self, wire: np.ndarray, decide_ns: int, *, step: bool = True) -> None:
        """Write ``wire`` (``self._command`` already holds it), decided at ``decide_ns``. ``step``: it is a
        commanded step from the last write, so it can give v0; a hold re-read from the measurement is not."""
        self.transport.set_command(wire[self._send_order])
        self._wrote(decide_ns, step)

    def _wrote(self, decide_ns: int, step: bool) -> None:
        """The write returned: its times, command and budget, and each released arm's stop record (§4.3)."""
        written_ns = self._clock()
        self._last_budget_ns = self._budget_ns(decide_ns)
        prev, self._written = self._written, self._command.copy()
        self._prev_written = prev if step else None
        self._last_decide_ns, self._last_write_ns = decide_ns, written_ns
        release = self._release_on()
        if release is None:
            return
        for index, arm in enumerate(release.arms):
            stop = arm.stop
            if stop is None or arm.state not in _RELEASE_HELD:
                continue
            joints = ARM_JOINTS[index]
            moved = prev is not None and bool(np.any(self._written[joints] != prev[joints]))
            stop.record_write(decide_ns, written_ns, moved, end_reached=stop.held_ns == decide_ns)

    def _budget_ns(self, now_ns: int) -> int:
        """The time a step decided at ``now_ns`` may spend: since the last write returned, at most 20 ms."""
        if self._last_write_ns is None:
            return STEP_CAP_NS
        return min(max(now_ns - self._last_write_ns, 0), STEP_CAP_NS)

    def _hold_position(
        self, sample: JointSample, *, preserve_preload=False, decide_ns=None, measure_release_arms=False, send=True,
    ) -> np.ndarray:
        """Write the measured pose (legs at the stance) and return the wire. A STOPPING, HELD or REFUSED arm keeps
        its command (§4.8), unless ``measure_release_arms`` (an estop freezes everything at the measured pose).
        Without ``send`` the caller writes it."""
        decide_ns = self._clock() if decide_ns is None else decide_ns
        wire = self._ordered_position(sample)
        if self._stance is None:
            self._stance = wire[:LEG_COUNT].copy()
        wire[:LEG_COUNT] = self._stance
        if preserve_preload and self._command is not None and sample.velocity.shape == wire.shape:
            jaw_speed = sample.velocity[self._receive_order][BODY_COUNT:]
            jaw_target = np.repeat(self._open - self._stroke * self._command[BODY_COUNT:], 2)
            jaws = wire[BODY_COUNT:]
            # A stationary jaw that has stopped short of its target still needs
            # a closing drive error to maintain contact with the object.
            blocked = (np.abs(jaw_speed) < 0.001) & (jaws - jaw_target > 0.0005)
            jaws[blocked] = jaw_target[blocked]
        if self._command is not None and not measure_release_arms:
            for joints in self._release_held_joints():
                wire[joints] = self._command[joints]
        self._command = self._decode_position(wire)
        if send:
            self._send(wire, decide_ns, step=False)
        return wire

    def _hold(
        self, *, preserve_preload=True, decide_ns=None, measure_release_arms=False, sample=None, send=True,
    ) -> np.ndarray | None:
        self._target = None
        self._last_action_ns = None
        self._adopted = None
        sample = self.transport.latest_sample() if sample is None else sample
        wire = None
        if sample is not None:
            wire = self._hold_position(
                sample, preserve_preload=preserve_preload, decide_ns=decide_ns,
                measure_release_arms=measure_release_arms, send=send,
            )
        if measure_release_arms:
            self._hold_release_arms_here()
        return wire

    def estop(self, reason: str = "estop", estop_id: str | None = None) -> None:
        """Latch a position brake until `release`.

        A repeated estop while latched keeps the first reason, but a given `estop_id`
        always replaces the previous one so the gate can confirm its newest request.
        """
        if estop_id is not None:
            self._estop_id = estop_id
        if not self._estopped:
            self._estopped = True
            self._estop_reason = reason
            release = self._release_on()
            dropped = False
            for arm in () if release is None else release.arms:
                if arm.state == STOPPING and arm.stop is not None and arm.stop.end is None:
                    arm.stop.end = "dropped"  # as the driver's estop drops its grant's stops
                    dropped = True
            self._hold(preserve_preload=False, measure_release_arms=True)
            if dropped:  # the dropped stop goes out once, before the estop's own status (R5)
                self._dropped_status = self.robot_status()
            self._retire_session()

    def release(self, release_id: str) -> None:
        """Clear the latch and hold. Motion resumes only on an action captured after this call.

        Without a latch this only records the id.
        """
        self._release_id = release_id
        if not self._estopped:
            return
        self._estopped = False
        self._estop_reason = None
        self._estop_id = None
        # Drop actions buffered before the release (strictly later stamps only).
        self._release_floor_ns = self._clock()
        self._hold(preserve_preload=False, measure_release_arms=True)

    def robot_status(self) -> dict:
        fault = self.transport.fault_reason() or None
        if self._estopped:
            state = "ESTOPPED"
        elif fault:
            state = "FAULT"
        elif self._target is not None:
            state = "RUNNING"
        else:
            state = "HOLDING"
        release = self._release
        return {
            "state": state, "estop_reason": self._estop_reason, "estop_id": self._estop_id,
            "release_id": self._release_id, "fault": fault, "ts_ns": self._utc_ns(),
            **self.release_fields(),
            "limits": {
                f"release_{name}": total + (0 if release is None else getattr(release, name))
                for name, total in self._release_counts.items()
            },
        }

    def release_fields(self) -> dict:
        """§4.1/§4.2/§4.8: the capability, the session's mode and reason, its two arms ``[left, right]`` and its
        identity ``{"boot", "scope", "gen"}``, which the gate matches (null without a session, or for a session of
        frames that carried no identity)."""
        release = self._release
        if release is None:
            return {
                "release_hold": dict(_rs.CAPABILITY), "release_mode": None, "release_mode_reason": None,
                "arms": None, "release_session": None,
            }
        return {
            "release_hold": dict(_rs.CAPABILITY), "release_mode": release.mode,
            "release_mode_reason": release.reason, "arms": self._arms_view(release),
            "release_session": (
                {"boot": release.boot, "scope": release.session, "gen": self._gen_max} if self._identified else None
            ),
        }

    def _utc_offset(self) -> int:
        """UTC minus monotonic, read now: for each status and each frame, as the driver's rnc1.py reads
        ``mono_to_utc_ns`` for each status (final review M7), so a slewed wall clock moves both alike."""
        return self._utc_ns() - self._clock()

    def release_key(self) -> str:
        """What of the release fields forces a status: everything but the stops' clock offset, which moves with
        every reading of the two clocks (the driver's ``_release_key``)."""
        return json.dumps(_without_clock_offset(self.release_fields()), sort_keys=True)

    def _arms_view(self, release: ReleaseSession) -> list[dict]:
        mono_to_utc_ns = self._utc_offset()
        return [
            {
                "state": arm.state, "gen": arm.key[0], "release_seq": arm.key[1],
                "held": None if arm.held is None else [float(value) for value in arm.held],
                "stop": None if arm.stop is None else arm.stop.as_status(mono_to_utc_ns),
            }
            for arm in release.arms
        ]

    def take_dropped_status(self) -> dict | None:
        """The status of a session replaced while an arm was stopping, to be sent once before the new one (R5)."""
        status, self._dropped_status = self._dropped_status, None
        return status

    def xr_gesture(self, value) -> bool:
        """Latch the brake on the frozen XR stop gesture."""
        try:
            gesture = json.loads(value)
        except (TypeError, ValueError):
            return False
        if (isinstance(gesture, dict) and gesture.get("gesture") == "BOTH_PALMS_STOP"
                and gesture.get("target_type") == "stop"):
            self.estop()
            return True
        return False

    def action_joint(self, value, metadata) -> bool:
        """Accept a fresh OK tracking frame. Freeze on invalid or lost tracking.

        In this order: a frame whose identity is known stale (another boot, an older generation, another scope of
        the same generation, a retired scope) is dropped first, whatever its content, and touches nothing; then an
        invalid frame (the driver's ``_action_valid``) freezes the followers and commits nothing; then a frame
        with a malformed identity is dropped; every other frame goes through phase (i), which may only stop an
        arm and may drop it too, before today's adoption checks."""
        if self._estopped:
            return False
        stamp = metadata.get("capture_monotonic_ns")
        now = self._clock()
        kind, identity = self._classify_identity(metadata)
        if kind == "stale":
            # Known stale by its identity alone (R61): dropped before its content is judged, so even a malformed
            # one never holds the current session's arms. No write, no state change.
            self._release_counts["stale"] += 1
            return False
        if not self._well_formed(value, metadata):
            # Never adopted, and it fixes no boot, starts no session and latches nothing; the followers freeze,
            # as on any invalid frame today.
            if self._target is not None:
                self._hold()
            return False
        if kind == "malformed":
            self._release_counts["malformed"] += 1
            if self._release is not None and self._release.mode == "pending":
                self._release.reason = "malformed"  # §4.1: the reason records the latest drop
            return False
        if not self._phase_one(metadata, identity, now):
            return False
        if not 0 <= now - stamp <= WATCHDOG_NS:
            if self._target is not None:
                self._hold()
            return False
        if self._last_event_ns is not None and stamp <= self._last_event_ns:
            return False
        if self._release_floor_ns is not None and stamp <= self._release_floor_ns:
            return False
        self._last_event_ns = stamp
        if metadata["tracking_state"] != "OK":
            if self._target is not None:
                self._hold()
            return False
        joint = np.asarray(value, dtype=np.float32)

        # Kept unclipped, as the driver keeps its adopted target: the joint limits are the write's guard, so a
        # stopping step past a limit is cut there and holds the arm (``limit``, R29).
        self._target = joint
        self._last_action_ns = stamp
        release = self._release_on()
        if release is not None:  # phase (ii) uses these at the tick, not the metadata (R1)
            gen, seq = metadata["forward_gen"], metadata["release_seq"]
            self._adopted = (
                (int(metadata["clutch"][0]), int(metadata["clutch"][1])),
                ((gen, int(seq[0])), (gen, int(seq[1]))),
                self._target,
            )
        return True

    # -- stop on Grip release --------------------------------------------------------------------------

    def _release_on(self) -> ReleaseSession | None:
        """The session if it is `on`; a `legacy` or `pending` one changes nothing (today's behaviour)."""
        release = self._release
        return release if release is not None and release.mode == "on" else None

    def _release_held_joints(self) -> list[slice]:
        release = self._release_on()
        if release is None:
            return []
        return [ARM_JOINTS[index] for index, arm in enumerate(release.arms) if arm.state in _RELEASE_HELD]

    @staticmethod
    def _well_formed(value, metadata) -> bool:
        """The driver's ``_action_valid`` (rnc1.py at f1323c0), checked before anything else: a non-empty
        ``source_id``, a string ``calibration_id``, ``tracking_state`` OK, DEGRADED or LOST, int capture times
        (bools are not), 25 values; and, as the bridge always required, finite ones. Not tracking, age or order."""
        try:
            joint = np.asarray(value, dtype=np.float32)
        except (TypeError, ValueError):
            return False
        source = metadata.get("source_id")
        return (
            isinstance(source, str) and bool(source)
            and isinstance(metadata.get("calibration_id"), str)
            and metadata.get("tracking_state") in ("OK", "DEGRADED", "LOST")
            and type(metadata.get("capture_monotonic_ns")) is int
            and type(metadata.get("capture_utc_ns")) is int
            and joint.shape == (len(JOINT_NAMES_25),) and bool(np.isfinite(joint).all())
        )

    def _classify_identity(self, metadata) -> tuple[str, tuple]:
        """The frame's identity from its gate keys alone, read defensively and without side effects (P3, R61):

        - ``("stale", ())``: known stale. Another boot (or no identity once a boot is fixed), an older generation,
          the same generation of another scope, or the scope an estop retired;
        - ``("malformed", ())``: the keys are partial or of the wrong type, so the frame is not known stale;
        - ``("ok", (boot, scope, gen))``, or ``("ok", ())`` for a frame with no identity (an old gate, or no
          forwarding start) while no boot is fixed."""
        values = [metadata.get(key, _ABSENT) for key in ("forward_boot", "forward_scope", "forward_gen")]
        if all(value is _ABSENT for value in values):
            return ("ok", ()) if self._forward_boot is None else ("stale", ())
        boot, scope, gen = values
        if not (
            isinstance(boot, str) and boot and isinstance(scope, str)
            and type(gen) is int and 0 <= gen < _INT_END
        ):
            return "malformed", ()
        if self._forward_boot is not None and boot != self._forward_boot:
            return "stale", ()
        current = self._release.session if self._identified else None
        if self._gen_max is not None and (gen < self._gen_max or (gen == self._gen_max and scope != current)):
            return "stale", ()
        if scope == self._retired_scope:  # an estop ended it: only a new Enable (a new scope) drives again
            return "stale", ()
        return "ok", (boot, scope, gen)

    def _phase_one(self, metadata, identity: tuple, now_ns: int) -> bool:
        """Take the frame's identity (a new session if its scope is new) and run phase (i) on it. Returns
        whether the frame may go on to the adoption checks."""
        if identity:
            boot, scope, gen = identity
            if not self._identified or scope != self._release.session:
                self._new_session(scope, boot)
            self._forward_boot = boot
            self._gen_max = gen if self._gen_max is None else max(self._gen_max, gen)
        elif self._release is None:
            self._release = ReleaseSession("", "")  # frames without identity: a session no gate can match
        return self._release.on_frame(metadata, now_ns, lambda index: self._arm_v0(index, now_ns))

    def _new_session(self, scope: str, boot: str) -> None:
        """Replace the session. A stop still decelerating ends ``dropped`` and that status is kept to be sent
        once (R5); the old session's counts carry on. The old session's target goes with it (the driver's grant
        change clears its pending action): until a frame of the new one is adopted nothing follows, and a pending
        session's arms stay where they were written last.

        v0: as the driver's ``_forget_writes``, the last two writes are forgotten, so neither a latch before the new
        session's first write nor one right after it takes a v0 from the old session's motion; the time base (the
        last write's decide and return) stays, so the follow and the law still count time from it."""
        old = self._release
        if old is not None:
            dropped = False
            for arm in old.arms:
                if arm.state == STOPPING and arm.stop is not None and arm.stop.end is None:
                    arm.stop.end = "dropped"
                    dropped = True
            if dropped:
                self._dropped_status = self.robot_status()
            for name in self._release_counts:
                self._release_counts[name] += getattr(old, name)
        self._release = ReleaseSession(scope, boot)
        self._identified = True
        self._arm_targets = [None, None]
        self._adopted = None
        self._target = None
        self._last_action_ns = None
        self._written = self._prev_written = None

    def _retire_session(self) -> None:
        """An estop ends the session, as the driver's estop drops its grant (the caller ended its stops). Its
        counts carry on; an identified session's scope is retired, so its later frames are dropped as stale
        whatever their generation, and only a new scope starts a session again. Without identity the next frame
        starts a new session (frames captured before the release are dropped by the release floor, as today)."""
        old = self._release
        if old is None:
            return
        for name in self._release_counts:
            self._release_counts[name] += getattr(old, name)
        if self._identified:
            self._retired_scope = old.session
        self._release = None
        self._identified = False
        self._arm_targets = [None, None]
        self._adopted = None
        self._written = self._prev_written = None

    def _arm_v0(self, index: int, now_ns: int) -> np.ndarray:
        """v0 of arm ``index`` at a latch at ``now_ns`` (§4.3): the last write's step of its five joints over that
        write's budget; 0 if that write returned more than 40 ms before, or was no commanded step."""
        last, prev, budget_ns = self._written, self._prev_written, self._last_budget_ns
        if (
            last is None or prev is None or budget_ns <= 0 or self._last_write_ns is None
            or now_ns - self._last_write_ns > _rs.V0_MAX_AGE_NS
        ):
            return np.zeros(5)
        joints = ARM_JOINTS[index]
        return (last[joints] - prev[joints]) / (budget_ns / 1e9)

    def _hold_release_arms_here(self) -> None:
        """After a hold of everything at the measured pose (estop, release): a STOPPING arm is HELD there (its stop
        already ended), a HELD or REFUSED arm holds there from now on, so nothing jumps back."""
        release = self._release_on()
        if release is None or self._command is None:
            return
        for index, arm in enumerate(release.arms):
            at = self._command[ARM_JOINTS[index]]
            if arm.state == STOPPING:
                arm.hold(at, "dropped", self._last_decide_ns)
            elif arm.state in (HELD, REFUSED):
                arm.held = np.array(at, dtype=float)

    def _plan_stops(self, release: ReleaseSession | None, now_ns: int) -> dict[int, tuple]:
        """§4.3 for each STOPPING arm, once per tick, decided at ``now_ns``: its next five joint commands from the
        command it holds now, and the law's end or None."""
        if release is None:
            return {}
        stops = {}
        for index, arm in enumerate(release.arms):
            if arm.state != STOPPING:
                continue
            prev_decide = arm.law.latch_ns if self._last_decide_ns is None else self._last_decide_ns
            prev_return = arm.law.latch_ns if self._last_write_ns is None else self._last_write_ns
            stops[index] = arm.law.step(
                now_ns, prev_decide, prev_return, self._command[ARM_JOINTS[index]], self._arm_targets[index],
            )
        return stops

    def _compose(self, command: np.ndarray, release: ReleaseSession, stops: dict, now_ns: int) -> None:
        """§4.2 step 9: INIT and FOLLOW arms keep the followed target, a STOPPING arm takes the law's step through
        the guard (the joint limits; an arm it changes holds whole there, R29), a HELD or REFUSED arm its held
        position. An arm whose stop ended is HELD before the write."""
        for index, arm in enumerate(release.arms):
            joints = ARM_JOINTS[index]
            if arm.state in (INIT, FOLLOW):
                if self._target is not None:
                    self._arm_targets[index] = np.asarray(self._target[joints], dtype=float)
            elif index in stops:
                planned, end = stops[index]
                guarded = np.clip(planned, self._bounds[joints, 0], self._bounds[joints, 1])
                if np.any(np.abs(guarded - planned) > _GUARD_CHANGED_RAD):
                    end = "limit"
                command[joints] = guarded
                if end is not None:
                    arm.hold(guarded, end, now_ns)
            else:
                command[joints] = arm.held

    def _move(self, state: JointSample, now_ns: int, hold_wire: np.ndarray | None = None) -> None:
        """This tick's one write, decided at ``now_ns``: the follow step and each released arm's command. After the
        watchdog's hold (``hold_wire``, not yet sent) that hold is the write, with the released arms' commands."""
        if self._command is None:
            self._hold_position(state, decide_ns=now_ns)
            return
        if self._estopped:
            return
        release = self._release_on()
        stops = self._plan_stops(release, now_ns)
        if self._target is None and hold_wire is None and not self._release_held_joints():
            return
        command = self._command.copy()
        if self._target is not None:
            goal = np.clip(self._target, self._bounds[:, 0], self._bounds[:, 1])  # never past a joint limit
            limit = MAX_RATE_RAD_S * self._budget_ns(now_ns) / 1e9  # dt = 0: no step
            command[LEG_COUNT:] += np.clip(goal[LEG_COUNT:] - command[LEG_COUNT:], -limit, limit)
        if release is not None:
            self._compose(command, release, stops, now_ns)
        self._command = command
        if hold_wire is not None:  # no target after a hold: only the released arms differ from it
            wire = hold_wire.copy()
            wire[:BODY_COUNT] = command[:BODY_COUNT]
            self._send(wire, now_ns, step=False)
            return
        fingers = np.repeat(self._open - self._stroke * self._command[BODY_COUNT:], 2)
        # The drive retains its commanded closure even when contact blocks the fingers.
        self._send(np.concatenate((self._command[:BODY_COUNT], fingers)), now_ns)

    def _hold_stopping_arms(self, end: str, now_ns: int) -> None:
        """No joint sample: every STOPPING arm holds its last command at once (§4.3 rule 7), and while an arm holds
        its own command the last command is written again, decided now (the driver's ``hold_during_dropout``)."""
        release = self._release_on()
        if release is None or self._command is None or self._estopped:
            return
        for index, arm in enumerate(release.arms):
            if arm.state == STOPPING:
                arm.hold(self._command[ARM_JOINTS[index]], end, now_ns)
        if self._release_held_joints():
            fingers = np.repeat(self._open - self._stroke * self._command[BODY_COUNT:], 2)
            self._send(np.concatenate((self._command[:BODY_COUNT], fingers)), now_ns)

    def _publish(self, outputs, port, value, read_ns, sample_ns, **extra) -> None:
        if sample_ns <= self._seen.get(port, -1):
            return
        self._seen[port] = sample_ns
        offset = self._utc_offset()  # read for each frame, as the stops' offset is for each status (M7)
        capture_ns = sample_ns - offset if self._producer_wall_time else read_ns
        outputs[port] = StreamSample(value, {
            "source_id": self.source_id,
            "capture_monotonic_ns": capture_ns,
            "capture_utc_ns": capture_ns + offset,
            **extra,
        })

    def tick(self, dt_s=0.02) -> dict[str, StreamSample]:
        fault = self.transport.fault_reason()
        if fault:
            raise ConnectionError(fault)
        now = self._clock()  # T_d: every step of this tick is decided now
        state = self.transport.latest_sample()
        hold_wire = None
        if self._last_action_ns is not None and now - self._last_action_ns > WATCHDOG_NS:
            # Written below as this tick's one write, with this tick's stop steps.
            hold_wire = self._hold(decide_ns=now, sample=state, send=False)
        adopted, self._adopted = self._adopted, None
        release = self._release_on()
        if release is not None and adopted is not None:
            release.on_adopted(*adopted)  # phase (ii), §4.2 step 8
        if state is not None:
            self._move(state, now, hold_wire)
        else:
            self._hold_stopping_arms("dropout", now)
        self.transport.step_if_sync(dt_s)

        outputs = {}
        state = self.transport.latest_sample()
        if state is not None:
            joint = self._decode_position(self._ordered_position(state)).astype(np.float32)
            self._publish(outputs, "joint_state", joint, state.read_mono_ns, state.sim_time_ns)
        imu = self.transport.latest_imu()
        if imu is not None:
            value = np.asarray(
                (*imu.orientation_xyzw, *imu.angular_velocity, *imu.linear_acceleration),
                dtype=np.float32,
            )
            self._publish(outputs, "imu_state", value, imu.read_mono_ns, imu.sim_time_ns)
        for name, tag in CAMERA_TAGS.items():
            frame = self.transport.pop_tagged_camera_frame(tag)
            if frame is None or frame.encoding not in {"rgb8", "rgba8", "bgr8", "bgra8"}:
                continue
            channels = len(frame.encoding) - 1
            value = np.frombuffer(frame.data, dtype=np.uint8)
            if value.size != frame.width * frame.height * channels:
                continue
            rgb = value.reshape(-1, channels)[:, :3]
            if frame.encoding.startswith("bgr"):
                rgb = rgb[:, ::-1]
            self._publish(
                outputs, name, np.ascontiguousarray(rgb).ravel(), frame.read_mono_ns,
                frame.sim_time_ns, width=frame.width, height=frame.height, encoding="rgb8",
            )
        return outputs


class _FakeTransport:
    def __init__(self, config, clock, contacts):
        self.config = config
        self.clock = clock
        self.contacts = contacts
        self.names = tuple(config["ucx_joint_names"])
        self.position = np.zeros(len(self.names))
        self.grippers = [config["grippers"][key] for key in JOINT_NAMES_25[BODY_COUNT:]]
        for index, gripper in enumerate(self.grippers):
            self.position[BODY_COUNT + index * 2:BODY_COUNT + index * 2 + 2] = gripper["open_m"]
        self.command = self.position.copy()
        self.sim_ns = 0
        self.capture_ns = clock()
        self.frames = {}
        self.camera_due_ns = {name: 0 for name in CAMERA_NAMES}

    def set_command(self, value):
        self.command = value.copy()

    def step_if_sync(self, dt_s):
        self.sim_ns += int(dt_s * 1e9)
        self.capture_ns = self.clock()
        self.position = self.command.copy()
        for index, name in enumerate(JOINT_NAMES_25[BODY_COUNT:]):
            gripper = self.grippers[index]
            max_closure = self.contacts.get(name, 1.0)
            endpoint = gripper["open_m"] - max_closure * (gripper["open_m"] - gripper["closed_m"])
            fingers = self.position[BODY_COUNT + index * 2:BODY_COUNT + index * 2 + 2]
            np.maximum(fingers, endpoint, out=fingers)
        for index, (name, tag) in enumerate(CAMERA_TAGS.items()):
            if self.sim_ns < self.camera_due_ns[name]:
                continue
            cam = self.config["cameras"][name]
            width, height = cam["width"], cam["height"]
            color = bytes((50 * (index + 1), (self.sim_ns // 1_000_000) % 255, 160))
            self.frames[tag] = CameraFrame(
                width, height, "rgb8", self.sim_ns, self.capture_ns, color * (width * height),
            )
            period = round(1e9 / cam["fps"])
            self.camera_due_ns[name] = (self.sim_ns // period + 1) * period

    def fault_reason(self):
        return None

    def latest_sample(self):
        zero = np.zeros_like(self.position)
        return JointSample(self.position, zero, zero, self.sim_ns, self.capture_ns, self.names)

    def latest_imu(self):
        return ImuSample(
            (0, 0, 0, 1), np.zeros(3), np.array([0, 0, 9.81]), 0, self.sim_ns, self.capture_ns,
        )

    def pop_tagged_camera_frame(self, tag):
        return self.frames.pop(tag, None)


class G1FakeSim(G1IsaacBridge):
    """Deterministic CPU-only G1 joint and sensor simulator."""

    def __init__(
        self, *, joint_map=None, mono_ns=time.monotonic_ns, utc_ns=time.time_ns,
        contact_closure=None,
    ):
        config = load_joint_map() if joint_map is None else joint_map
        self.contact_closure = dict(contact_closure or {})
        super().__init__(
            _FakeTransport(config, mono_ns, self.contact_closure), joint_map=config,
            source_id="g1_23_dex1_fake", mono_ns=mono_ns, utc_ns=utc_ns,
        )


def _without_clock_offset(view: dict) -> dict:
    """``view`` without the stops' ``mono_to_utc_ns``, which moves with every reading of the two clocks (the
    driver's rnc1.py ``_without_clock_offset``)."""
    arms = view.get("arms")
    if not arms:
        return view
    return {**view, "arms": [
        {**arm, "stop": None if arm["stop"] is None else {
            k: v for k, v in arm["stop"].items() if k != "mono_to_utc_ns"
        }} for arm in arms
    ]}


def _payload_json_field(pa, value, key, default=None):
    """Read `key` from a JSON payload carried as a string or uint8 Arrow array."""
    try:
        if pa.types.is_uint8(value.type):
            raw = value.to_numpy(zero_copy_only=False).tobytes()
        else:
            raw = value[0].as_py()
        field = json.loads(raw).get(key)
    except (TypeError, ValueError, IndexError, AttributeError):
        return default
    return field if isinstance(field, str) and field else default


def _send_dropped(bridge, send_status) -> bool:
    """Send, once and forced, the status of a session that ended while an arm was stopping (R5)."""
    dropped = bridge.take_dropped_status()
    if dropped is not None:
        send_status(dropped, True)
    return dropped is not None


def handle_input(bridge, port, value, metadata, *, pa, send_status, send_output):
    """Apply one dora INPUT event to `bridge`, publishing status and sensor outputs."""
    if port == "estop":
        bridge.estop(
            _payload_json_field(pa, value, "reason", "estop"), _payload_json_field(pa, value, "id"),
        )
        _send_dropped(bridge, send_status)
        send_status(bridge.robot_status(), True)
    elif port == "release":
        release_id = _payload_json_field(pa, value, "id")
        if release_id is None:
            log.warning("Ignoring malformed release payload: no string 'id'")
        else:
            bridge.release(release_id)
            send_status(bridge.robot_status(), True)
    elif port == "xr_gesture":
        if pa.types.is_uint8(value.type):
            bridge.xr_gesture(value.to_numpy(zero_copy_only=False).tobytes())
        elif len(value) == 1:
            bridge.xr_gesture(value[0].as_py())
        if _send_dropped(bridge, send_status):  # the gesture's estop dropped a stop
            send_status(bridge.robot_status(), True)
    elif port == "action_joint":
        # A frame that changed the release session or an arm (a latch on receipt) is published at once (§4.2);
        # a stop its new session dropped goes out first (R5).
        before = bridge.release_key()
        bridge.action_joint(value, metadata)
        dropped = _send_dropped(bridge, send_status)
        if dropped or bridge.release_key() != before:
            send_status(bridge.robot_status(), True)
    elif port == "tick":
        try:
            outputs = bridge.tick()
        except ConnectionError as exc:
            send_status({**bridge.robot_status(), "state": "FAULT", "fault": str(exc)}, True)
            raise
        send_status(bridge.robot_status(), False)
        for name, sample in outputs.items():
            output = f"image_{name}" if name in CAMERA_NAMES else name
            send_output(output, pa.array(sample.value), sample.metadata)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("fake", "ucx"), default="fake")
    parser.add_argument("--joint-map", default=os.environ.get("G1_JOINT_MAP", DEFAULT_JOINT_MAP))
    parser.add_argument(
        "--scene-metadata", type=Path,
        default=os.environ.get("G1_SCENE_METADATA", DEFAULT_SCENE_METADATA),
        help="Scene builder's .meta.json sidecar for the live PhysX joint order",
    )
    parser.add_argument("--host", default=os.environ.get("ISAAC_UCX_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=os.environ.get("ISAAC_UCX_PORT", 50008))
    parser.add_argument(
        "--camera-port", type=int, default=os.environ.get("ISAAC_UCX_CAMERA_PORT"),
        help="Isaac Sim's UCX listener for camera frames (default: --port + 1)",
    )
    args = parser.parse_args(argv)
    if args.camera_port is None:
        args.camera_port = args.port + 1
    if args.camera_port == args.port:
        parser.error("--camera-port must differ from --port")
    return args


def ucx_transport(args, config):
    """Joint state, clock, IMU and commands on ``--port``; camera frames on ``--camera-port``."""
    return UcxTransport(
        args.host, args.port, camera_port=args.camera_port, num_joints=len(config["ucx_joint_names"]),
        drain_camera=False, drain_imu=True, extra_camera_tags=tuple(CAMERA_TAGS.values()),
        settle_s=0,
    )


def main(argv=None):
    args = parse_args(argv)

    import pyarrow as pa
    from dora import Node

    config = load_joint_map(args.joint_map)
    live = args.backend == "ucx"
    if live:
        with args.scene_metadata.open(encoding="utf-8") as stream:
            scene = json.load(stream)
        transport = ucx_transport(args, config)
        bridge = G1IsaacBridge(
            transport, joint_map=config, physx_dof_names=scene["physx_dof_names"],
            producer_wall_time=scene.get("timestamp_clock") == "utc",
        )
    else:
        bridge = G1FakeSim(joint_map=config)
    node = Node()
    last_status = None
    last_status_ns = 0

    def send_status(status, force=False):
        nonlocal last_status, last_status_ns
        now = time.monotonic_ns()
        # The release counters ride along with the next status; they never force one. Nor does the stops'
        # clock offset, read for each status (M7): like the driver's rnc1.py, the key leaves it out (R77).
        key = _without_clock_offset({k: v for k, v in status.items() if k not in ("ts_ns", "limits")})
        if force or key != last_status or now - last_status_ns >= STATUS_PERIOD_NS:
            node.send_output("robot_status", pa.array([json.dumps(status)]))
            last_status, last_status_ns = key, now

    def send_output(output, array, metadata=None):
        node.send_output(output, array, metadata=metadata)

    try:
        if live:
            transport.start()
        for event in node:
            if event["type"] == "STOP":
                break
            if event["type"] != "INPUT":
                continue
            handle_input(
                bridge, event["id"], event["value"], event["metadata"], pa=pa,
                send_status=send_status, send_output=send_output,
            )
    finally:
        if live:
            transport.close()


if __name__ == "__main__":
    main()
