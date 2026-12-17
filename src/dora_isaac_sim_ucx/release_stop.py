# SPDX-License-Identifier: Apache-2.0
# Byte-identical copy of unitree_g1_node/release_stop.py from github.com/dorobot-org/unitree-g1-dora-node at
# f1323c098e132937c5971dfed8096eb19c88f286 (f1323c0). Never edit it here: change the driver's file and copy it
# again. Everything below this four-line header is that file unchanged (stop-on-release ruling R20).
"""Stop on Grip release: the per-arm release-stop logic, the session table and the stop law.

Design: stop-on-release r4 with the r4.1 and r4.2 additions, §4.1–§4.3. Pure numpy; it imports neither dora nor the
node, so the Isaac bridge carries a byte-identical copy.

- ``decide_session`` is §4.1's first-frame table: the XR keys (``clutch``, ``release_seq``) and the gate's
  ``forward_gen`` each are absent, valid or malformed, which gives 12 exclusive classes and one outcome each.
- ``ReleaseSession`` is one grant (RNC/1: ``session = grant_id``, ``boot = boot_id``) or one Isaac session
  (``session = forward_scope``, ``boot = forward_boot``; the design calls the session ``grant_id`` or scope).
  ``on_frame`` is phase (i) (§4.2 steps 3–6) on every frame of the session: it only ever pushes an arm toward
  STOPPING or HELD. ``on_adopted`` is phase (ii) (step 8) on the one frame a tick adopted: the only way back to FOLLOW.
- ``ArmRelease.enter_stopping`` is the only entry into STOPPING. It freezes the stop's identity (r4.2).
- ``StopLaw`` is §4.3's law, judged by decide times: s = max(0, 1 - A (T_d - T_L) / V),
  b = min(max(T_d - max(T_r', T_L), 0), 20 ms), step = s v0 b. It ends with ``v0``, ``gap``, ``clock``, ``rest`` or
  ``target``; ``limit``, ``workspace``, ``dropout`` and ``dropped`` are the caller's to judge.

Times are nanoseconds on the caller's monotonic clock. Arm order is always [left, right].
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Literal

import numpy as np

DECEL_RAD_S2 = 40.0  # A: the deceleration of the arm's fastest joint
GAP_NS = 60_000_000  # a longer interval between two decides ends the stop at once
REENGAGE_RAD = 0.1  # a press re-engages a HELD arm only if every joint's target is this close to the held position
V0_MAX_AGE_NS = 40_000_000  # v0 is the last write's step only if that write returned this soon before the latch
BUDGET_CAP_NS = 20_000_000  # one step spends at most this much time
CAPABILITY: dict = {
    "version": 1,
    "decel_rad_s2": DECEL_RAD_S2,
    "gap_ms": GAP_NS // 1_000_000,
    "reengage_rad": REENGAGE_RAD,
}
# The arm states, as published in ``robot_status.arms[i].state``.
INIT, FOLLOW, STOPPING, HELD, REFUSED = "init", "follow", "stopping", "held", "refused"
ARMS = ("left", "right")
# Each arm's five joints in the 25-value action stream.
ARM_JOINTS = (slice(13, 18), slice(18, 23))

Key = tuple[int, int]  # (forward_gen, release_seq), compared lexicographically
Identity = tuple[str, str, int, str, int]  # (session, boot, gen, arm, seq), frozen at the latch

_ABSENT = object()
_INT_END = 2**63


def _valid_list(value, allowed: Callable[[int], bool]) -> bool:
    """dora delivers ``ListInt`` as a list; a tuple of the same ints is the same value (strings and bytes never)."""
    return (
        isinstance(value, (list, tuple)) and len(value) == 2
        and all(type(item) is int and allowed(item) for item in value)
    )


def _valid_clutch(value) -> bool:
    return _valid_list(value, lambda item: item in (0, 1))


def _valid_seq(value) -> bool:
    return _valid_list(value, lambda item: 0 <= item < _INT_END)


def _valid_gen(value) -> bool:
    return type(value) is int and 0 <= value < _INT_END


def frame_classes(metadata: Mapping) -> tuple[str, str]:
    """The XR class (X2 both keys valid, X0 both absent, X1 exactly one present and valid, XM any malformed) and the
    gate class (GP ``forward_gen`` valid, GA absent, GM malformed). Valid: ``clutch`` a length-2 list (or tuple) of
    0/1 ints, ``release_seq`` a length-2 list (or tuple) of ints in [0, 2^63), ``forward_gen`` an int in [0, 2^63);
    bools are not ints."""
    clutch = metadata.get("clutch", _ABSENT)
    seq = metadata.get("release_seq", _ABSENT)
    gen = metadata.get("forward_gen", _ABSENT)
    if (clutch is not _ABSENT and not _valid_clutch(clutch)) or (seq is not _ABSENT and not _valid_seq(seq)):
        xr = "XM"
    else:
        xr = {2: "X2", 1: "X1", 0: "X0"}[(clutch is not _ABSENT) + (seq is not _ABSENT)]
    gate = "GA" if gen is _ABSENT else ("GP" if _valid_gen(gen) else "GM")
    return xr, gate


_TABLE: dict[tuple[str, str], tuple[str, str | None]] = {
    ("X2", "GP"): ("on", None),
    ("X2", "GA"): ("legacy", "no_forward_gen"),  # new XR, old gate
    ("X0", "GP"): ("legacy", "no_clutch_keys"),  # old XR, new gate
    ("X0", "GA"): ("legacy", "no_clutch_keys"),  # old XR, old gate
    ("X1", "GP"): ("drop", "partial_clutch_keys"),
    ("X1", "GA"): ("drop", "partial_clutch_keys"),
}


def decide_session(metadata: Mapping) -> tuple[Literal["on", "legacy", "drop"], str | None]:
    """§4.1's first-frame table, on the metadata alone (not tracking, age or order)."""
    return _TABLE.get(frame_classes(metadata), ("drop", "malformed"))


_IDENTITY_FIELDS = frozenset({"session", "boot", "gen", "arm", "seq", "cause", "from_state"})


@dataclass(eq=False)
class StopRecord:
    """One release's stop, from the latch on (§4.3's six times). The identity is frozen at the latch (r4.2)."""

    session: str
    boot: str
    gen: int
    arm: str
    seq: int
    cause: str  # "seq" (a larger release_seq) or "gen" (a generation switch)
    from_state: str  # the arm's state just before the latch
    latch_ns: int
    v0_max: float
    last_move_decide_ns: int | None = None
    last_move_return_ns: int | None = None
    held_ns: int | None = None
    first_zero_return_ns: int | None = None
    end: str | None = None
    max_return_ns: int = 0

    def __setattr__(self, name, value):
        if name in _IDENTITY_FIELDS and name in self.__dict__:
            raise AttributeError(f"StopRecord.{name} is frozen at the latch")
        object.__setattr__(self, name, value)

    def record_write(self, decide_ns: int, return_ns: int, moved: bool, end_reached: bool) -> None:
        """One write of this arm, decided at ``decide_ns`` and returned at ``return_ns``; ``moved``: it changed the
        arm's command; ``end_reached``: it is the write decided at HELD (``hold`` already stamped the end).

        The release's writes are those decided in [T_L, HELD], the HELD write included: the last of them that moved
        gives ``last_move_*``, and the longest one ``max_return_ns``. The first write decided at or after HELD that
        did not move gives ``first_zero_return_ns``: usually the HELD write, a later one after ``end == "target"``
        (the HELD write itself moved). A zero-budget write while still STOPPING does not move either, but it is not
        the zero write that ends the stop (§4.3 rule 5). A write decided before the latch is not this stop's."""
        if decide_ns < self.latch_ns:
            return
        if self.end is None or end_reached:
            self.max_return_ns = max(self.max_return_ns, return_ns - decide_ns)
            if moved:
                self.last_move_decide_ns, self.last_move_return_ns = decide_ns, return_ns
        if (
            not moved and self.first_zero_return_ns is None
            and self.held_ns is not None and decide_ns >= self.held_ns
        ):
            self.first_zero_return_ns = return_ns

    def as_status(self, mono_to_utc_ns: int) -> dict:
        return {
            "session": self.session,
            "boot": self.boot,
            "gen": self.gen,
            "arm": self.arm,
            "seq": self.seq,
            "cause": self.cause,
            "from_state": self.from_state,
            "latch_ns": self.latch_ns,
            "v0_max": self.v0_max,
            "last_move_decide_ns": self.last_move_decide_ns,
            "last_move_return_ns": self.last_move_return_ns,
            "held_ns": self.held_ns,
            "first_zero_return_ns": self.first_zero_return_ns,
            "end": self.end,
            "max_return_ms": self.max_return_ns / 1e6,
            "mono_to_utc_ns": mono_to_utc_ns,
        }


class StopLaw:
    """§4.3 for one arm's STOPPING: a shared scale s on the arm's v0, so the joint-space direction never changes."""

    def __init__(self, v0: np.ndarray, latch_ns: int):
        self.v0 = np.array(v0, dtype=float)
        self.latch_ns = latch_ns
        self.v0_max = float(np.abs(self.v0).max()) if self.v0.size else 0.0
        self._sign = np.sign(self.v0)
        self._moving = self.v0 != 0  # a joint that stopped (on or past its target) never moves again

    def step(
        self,
        decide_ns: int,
        prev_decide_ns: int,
        prev_return_ns: int,
        current: np.ndarray,
        last_target: np.ndarray | None,
    ) -> tuple[np.ndarray, str | None]:
        """This tick's five joint commands from ``current`` (the last command written) and the end reason, or None
        while still STOPPING. Every argument is a time the caller already knows at the decide: the previous write's
        decide and return, never this write's return."""
        current = np.array(current, dtype=float)
        if self.v0_max == 0:
            return current, "v0"
        if decide_ns < prev_decide_ns or decide_ns < self.latch_ns:
            return current, "clock"
        if decide_ns - prev_decide_ns > GAP_NS:
            return current, "gap"
        since_latch_ns = decide_ns - self.latch_ns
        if DECEL_RAD_S2 * since_latch_ns >= self.v0_max * 1e9:  # s = 0 exactly at T_L + V/A
            return current, "rest"
        s = max(0.0, 1.0 - DECEL_RAD_S2 * (since_latch_ns / 1e9) / self.v0_max)
        budget_ns = min(max(decide_ns - max(prev_return_ns, self.latch_ns), 0), BUDGET_CAP_NS)
        nxt = current + self._sign * (s * np.abs(self.v0) * self._moving) * (budget_ns / 1e9)
        if last_target is not None:
            target = np.asarray(last_target, dtype=float)
            ahead = self._sign * (target - current) > 0
            behind = self._moving & ~ahead  # the target reversed: this joint stops where it is
            nxt[behind] = current[behind]
            reached = self._moving & ahead & (self._sign * (nxt - target) >= 0)
            nxt[reached] = target[reached]
            self._moving &= ~(behind | reached)
            if not self._moving.any():
                return nxt, "target"
        return nxt, None


class ArmRelease:
    """One arm's state in one session (§4.2): INIT, FOLLOW, STOPPING, HELD or REFUSED, and its key."""

    def __init__(self, arm: Literal["left", "right"], *, session: str, boot: str):
        self.arm = arm
        self.session, self.boot = session, boot
        self.state: str = INIT
        self.key: Key = (0, 0)
        self.refused: Key | None = None
        self.held: np.ndarray | None = None
        self.stop: StopRecord | None = None
        self.law: StopLaw | None = None

    # phase (i): it only ever stops

    def on_generation(self, gen: int, seq: int, now_ns: int, v0: np.ndarray) -> None:
        """§4.2 step 5: the key becomes (gen, 0). FOLLOW stops (``cause = gen``; the stop records ``seq``, the new
        generation's first frame's release_seq); REFUSED unlocks to HELD; INIT, STOPPING and HELD stay."""
        self.key = (gen, 0)
        if self.state == FOLLOW:
            self.enter_stopping("gen", now_ns, v0, (self.session, self.boot, gen, self.arm, seq))
        elif self.state == REFUSED:
            self.state = HELD

    def on_key(self, key: Key, now_ns: int, v0: np.ndarray) -> None:
        """§4.2 step 6: a larger key latches. INIT and FOLLOW stop (``cause = seq``); REFUSED unlocks to HELD;
        STOPPING and HELD only take the key. A key that is not larger changes nothing."""
        if key <= self.key:
            return
        self.key = key
        if self.state in (INIT, FOLLOW):
            self.enter_stopping("seq", now_ns, v0, (self.session, self.boot, key[0], self.arm, key[1]))
        elif self.state == REFUSED:
            self.state = HELD

    def enter_stopping(self, cause: str, t_ns: int, v0: np.ndarray, identity: Identity) -> None:
        """The only entry into STOPPING: T_L = ``t_ns``, a new law on ``v0`` and a new stop record. A key change
        while already STOPPING must not call it (T_L, v0 and the deadline stay)."""
        session, boot, gen, arm, seq = identity
        law = StopLaw(v0, t_ns)
        self.stop = StopRecord(
            session=session, boot=boot, gen=gen, arm=arm, seq=seq, cause=cause, from_state=self.state,
            latch_ns=t_ns, v0_max=law.v0_max,
        )
        self.law = law
        self.state = STOPPING

    # phase (ii): the adopted frame only

    def on_adopted(self, clutch: int, key: Key, target: np.ndarray) -> None:
        """§4.2 step 8 on the frame this tick adopted (``target`` is this arm's five joints). INIT engages on an
        engaged frame with the arm's key; HELD re-engages only if the press was never refused and every joint is
        within 0.1 rad of the held position, otherwise it is REFUSED with this key. A smaller key is unusable."""
        if clutch != 1 or key != self.key:
            return
        if self.state == INIT:
            self.state = FOLLOW
        elif self.state == HELD:
            near = bool(np.all(np.abs(np.asarray(target, dtype=float) - self.held) <= REENGAGE_RAD))
            if self.refused != key and near:
                self.state, self.held = FOLLOW, None
            else:
                self.state, self.refused = REFUSED, key

    def hold(self, at: np.ndarray, end: str, decide_ns: int) -> None:
        """Into HELD at ``at`` (the command written at ``decide_ns``). The stop records its end and HELD time once."""
        self.state = HELD
        self.held = np.array(at, dtype=float)
        self.law = None
        if self.stop is not None and self.stop.end is None:
            self.stop.end, self.stop.held_ns = end, decide_ns


class ReleaseSession:
    """One grant's (or one Isaac session's) release mode, generation and two arms."""

    def __init__(self, session: str, boot: str):
        self.session, self.boot = session, boot
        self.mode: str = "pending"
        self.reason: str | None = None
        self.gen_max: int | None = None
        self.arms: tuple[ArmRelease, ArmRelease] = (
            ArmRelease("left", session=session, boot=boot),
            ArmRelease("right", session=session, boot=boot),
        )
        self.malformed = 0
        self.stale = 0
        self.stops = 0
        self.refusals = 0

    def on_frame(self, metadata: Mapping, now_ns: int, v0_of: Callable[[int], np.ndarray]) -> bool:
        """Phase (i), §4.2 steps 3–6, on receipt of a frame that passed the session and format checks. Returns
        whether the frame may go on to the adoption checks; a dropped frame touches no arm."""
        if self.mode == "pending":
            outcome, reason = decide_session(metadata)
            self.reason = reason
            if outcome == "drop":
                self.malformed += 1
                return False
            self.mode = outcome
        if self.mode == "legacy":  # keys are never looked at: today's behaviour, never upgraded
            return True
        if frame_classes(metadata) != ("X2", "GP"):  # an `on` session is never downgraded
            self.malformed += 1
            return False
        gen = metadata["forward_gen"]
        seqs = metadata["release_seq"]
        if self.gen_max is None:  # the session's first frame fixes the generation
            self.gen_max = gen
            for arm in self.arms:
                arm.key = (gen, 0)
        elif gen < self.gen_max:  # step 4: an older generation is dropped before it touches anything
            self.stale += 1
            return False
        elif gen > self.gen_max:  # step 5
            self.gen_max = gen
            for index, arm in enumerate(self.arms):
                self._counted(arm, arm.on_generation, gen, seqs[index], now_ns, v0_of(index))
        if any((gen, seqs[index]) < arm.key for index, arm in enumerate(self.arms)):
            self.malformed += 1  # release_seq went down in the same generation (xr restarted)
            return False
        for index, arm in enumerate(self.arms):  # step 6
            key = (gen, seqs[index])
            if key > arm.key:
                self._counted(arm, arm.on_key, key, now_ns, v0_of(index))
        return True

    def on_adopted(self, clutch: tuple[int, int], keys: tuple[Key, Key], target: np.ndarray) -> None:
        """Phase (ii), §4.2 step 8, with the values kept from the frame this tick adopted. ``target`` is the
        25-value action stream; each arm reads its own five joints."""
        if self.mode != "on" or clutch is None or keys is None:
            return
        target = np.asarray(target, dtype=float)
        for index, arm in enumerate(self.arms):
            was = arm.state
            arm.on_adopted(clutch[index], keys[index], target[ARM_JOINTS[index]])
            if was == HELD and arm.state == REFUSED:
                self.refusals += 1

    def _counted(self, arm: ArmRelease, method, *args) -> None:
        stop = arm.stop
        method(*args)
        if arm.stop is not stop:
            self.stops += 1
