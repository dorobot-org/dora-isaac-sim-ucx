# SPDX-License-Identifier: Apache-2.0
"""Dora streaming bridge for the fixed-base G1-23 and two Dex1-1 grippers."""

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
MAX_DELTA = 0.08
STATUS_PERIOD_NS = 200_000_000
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
        self._utc_offset = utc_ns() - mono_ns()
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

    def _send(self, wire: np.ndarray) -> None:
        self.transport.set_command(wire[self._send_order])

    def _hold_position(self, sample: JointSample, *, preserve_preload=False) -> None:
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
        self._command = self._decode_position(wire)
        self._send(wire)

    def _hold(self, *, preserve_preload=True) -> None:
        self._target = None
        self._last_action_ns = None
        sample = self.transport.latest_sample()
        if sample is not None:
            self._hold_position(sample, preserve_preload=preserve_preload)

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
            self._hold(preserve_preload=False)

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
        self._hold(preserve_preload=False)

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
        return {
            "state": state, "estop_reason": self._estop_reason, "estop_id": self._estop_id,
            "release_id": self._release_id, "fault": fault, "ts_ns": self._utc_ns(),
        }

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
        """Accept a fresh OK tracking frame. Freeze on invalid or lost tracking."""
        if self._estopped:
            return False
        stamp = metadata.get("capture_monotonic_ns")
        now = self._clock()
        if type(stamp) is not int or not 0 <= now - stamp <= WATCHDOG_NS:
            if self._target is not None:
                self._hold()
            return False
        if self._last_event_ns is not None and stamp <= self._last_event_ns:
            return False
        if self._release_floor_ns is not None and stamp <= self._release_floor_ns:
            return False
        self._last_event_ns = stamp
        try:
            joint = np.asarray(value, dtype=np.float32)
        except (TypeError, ValueError):
            joint = np.empty(0)
        if (
            joint.shape != (len(JOINT_NAMES_25),)
            or not np.isfinite(joint).all()
            or metadata.get("tracking_state") != "OK"
            or type(metadata.get("capture_utc_ns")) is not int
            or not all(isinstance(metadata.get(key), str) for key in ("source_id", "calibration_id"))
        ):
            if self._target is not None:
                self._hold()
            return False

        self._target = np.clip(joint, self._bounds[:, 0], self._bounds[:, 1])
        self._last_action_ns = stamp
        return True

    def _move(self, state: JointSample) -> None:
        if self._command is None:
            self._hold_position(state)
        if self._target is None:
            return

        self._command[LEG_COUNT:] += np.clip(
            self._target[LEG_COUNT:] - self._command[LEG_COUNT:], -MAX_DELTA, MAX_DELTA,
        )
        fingers = np.repeat(self._open - self._stroke * self._command[BODY_COUNT:], 2)
        # The drive retains its commanded closure even when contact blocks the fingers.
        self._send(np.concatenate((self._command[:BODY_COUNT], fingers)))

    def _publish(self, outputs, port, value, read_ns, sample_ns, **extra) -> None:
        if sample_ns <= self._seen.get(port, -1):
            return
        self._seen[port] = sample_ns
        capture_ns = sample_ns - self._utc_offset if self._producer_wall_time else read_ns
        outputs[port] = StreamSample(value, {
            "source_id": self.source_id,
            "capture_monotonic_ns": capture_ns,
            "capture_utc_ns": capture_ns + self._utc_offset,
            **extra,
        })

    def tick(self, dt_s=0.02) -> dict[str, StreamSample]:
        fault = self.transport.fault_reason()
        if fault:
            raise ConnectionError(fault)
        if self._last_action_ns is not None and self._clock() - self._last_action_ns > WATCHDOG_NS:
            self._hold()
        state = self.transport.latest_sample()
        if state is not None:
            self._move(state)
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


def handle_input(bridge, port, value, metadata, *, pa, send_status, send_output):
    """Apply one dora INPUT event to `bridge`, publishing status and sensor outputs."""
    if port == "estop":
        bridge.estop(
            _payload_json_field(pa, value, "reason", "estop"), _payload_json_field(pa, value, "id"),
        )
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
    elif port == "action_joint":
        bridge.action_joint(value, metadata)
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
        key = {k: v for k, v in status.items() if k != "ts_ns"}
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
