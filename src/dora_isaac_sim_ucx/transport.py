# SPDX-License-Identifier: Apache-2.0
"""UCX transport layer for Isaac Sim 6.2+ and an in-process wire-faithful mock transport.

Design invariants:
  - ``UcxTransport`` sets ``UCX_CM_USE_ALL_DEVICES=n`` and primes the CUDA primary
    context before constructing ``UCXContext`` (required by Isaac Sim 6.2.0.1 / UCX 1.19+).
  - A dedicated background pump thread continuously drains ``isaac.JointState``,
    ``isaac.Time``, and 2-stage ``isaac.Image``, and immediately replies with the
    latest atomic ``isaac.JointCommand`` (``"IJCM"``). This guarantees
    ``UCXSubscribeJointCommand(timeoutMs=UINT32_MAX)`` never deadlocks physics during
    idle, ``stop``, or ``estop``, and completely decouples camera FPS from control rate.
  - Peer disconnect is treated as a fatal backend fault (Isaac Sim resets the entire
    USD stage on disconnect and never supports mid-run reconnect).
  - ``MockUcxTransport`` exercises the exact same FlatBuffers wire codec in-process
    against a deterministic kinematic/PD plant so L1 and ``arm-exec`` conformance run
    on CPU-only hosts without requiring a GPU or Isaac Sim container.
"""

from __future__ import annotations

import collections
import json
import math
import os
import socket
import struct
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Tuple

import numpy as np

from dora_isaac_sim_ucx.wire_codec import (
    TAG_IMAGE,
    TAG_IMAGE_WRIST,
    TAG_IMU,
    TAG_JOINT_COMMAND,
    TAG_JOINT_STATE,
    TAG_ODOMETRY,
    TAG_TIME,
    WireDecodeError,
    decode_image_meta,
    decode_imu,
    decode_joint_command,
    decode_joint_state,
    decode_odometry,
    decode_time,
    encode_imu,
    encode_joint_command,
    encode_joint_state,
    encode_odometry,
    encode_time,
)


@dataclass(frozen=True)
class JointSample:
    position: np.ndarray  # float64 (N,)
    velocity: np.ndarray  # float64 (N,)
    effort: np.ndarray  # float64 (0,) or (N,)
    sim_time_ns: int
    read_mono_ns: int
    names: Tuple[str, ...]


@dataclass(frozen=True)
class CameraFrame:
    width: int
    height: int
    encoding: str
    sim_time_ns: int
    read_mono_ns: int
    data: bytes


@dataclass(frozen=True)
class OdometrySample:
    position: np.ndarray  # float64 (3,)
    orientation_xyzw: Tuple[float, float, float, float]
    linear_velocity: np.ndarray  # float64 (3,) body frame
    angular_velocity: np.ndarray  # float64 (3,) body frame
    sim_time_ns: int
    read_mono_ns: int


@dataclass(frozen=True)
class ImuSample:
    orientation_xyzw: Tuple[float, float, float, float]
    angular_velocity: np.ndarray  # float64 (3,) rad/s
    linear_acceleration: np.ndarray  # float64 (3,) m/s^2
    flags: int
    sim_time_ns: int
    read_mono_ns: int
    frame_id: str = "base_link"


class SimTransport(Protocol):
    @property
    def num_joints(self) -> int: ...

    def start(self) -> None: ...
    def step_if_sync(self, dt_s: float) -> None: ...
    def set_command(self, position: np.ndarray, velocity: Optional[np.ndarray] = None) -> None: ...
    def latest_sample(self) -> Optional[JointSample]: ...
    def pop_camera_frame(self) -> Optional[CameraFrame]: ...
    def fault_reason(self) -> Optional[str]: ...
    def close(self) -> None: ...


# ------------------------------------------------------------------ live UCX transport


class UcxTransport:
    """Real UCX client connected to Isaac Sim 6.2+'s ``isaac_sim_ucx.py`` listener."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 50008,
        *,
        num_joints: int = 6,
        enable_camera: bool = False,
        drain_camera: bool = True,
        enable_wrist_camera: bool = False,
        drain_wrist_camera: bool = False,
        drain_odometry: bool = False,
        drain_imu: bool = False,
        connect_timeout_s: float = 30.0,
        connect_retry_s: float = 0.5,
        settle_s: float = 0.5,
        initial_hold_ki: float = 2.5,
        initial_hold_trim_max: float = 0.12,
        mono_ns: Callable[[], int] = time.monotonic_ns,
    ) -> None:
        self.host = host
        self.port = int(port)
        self._num_joints = int(num_joints)
        self.enable_camera = bool(enable_camera)
        self.drain_camera = bool(drain_camera or enable_camera)
        self.enable_wrist_camera = bool(enable_wrist_camera)
        self.drain_wrist_camera = bool(drain_wrist_camera or enable_wrist_camera)
        self.drain_odometry = bool(drain_odometry)
        self.drain_imu = bool(drain_imu)
        self.connect_timeout_s = float(connect_timeout_s)
        self.connect_retry_s = float(connect_retry_s)
        self.settle_s = max(0.0, float(settle_s))
        self.initial_hold_ki = float(initial_hold_ki)
        self.initial_hold_trim_max = float(initial_hold_trim_max)
        self._mono_ns = mono_ns

        self._lock = threading.Lock()
        self._first_sample_evt = threading.Event()
        self._stop_evt = threading.Event()
        self._latest_sample: Optional[JointSample] = None
        self._latest_sim_time_ns: int = 0
        self._latest_camera: Optional[CameraFrame] = None
        self._latest_wrist_camera: Optional[CameraFrame] = None
        self._latest_odometry: Optional[OdometrySample] = None
        self._latest_imu: Optional[ImuSample] = None
        self._cmd_pos: Optional[np.ndarray] = None
        self._cmd_vel: Optional[np.ndarray] = None
        self._fault: Optional[str] = None
        self._initial_trim: Optional[np.ndarray] = None

        self._ctx = None
        self._worker = None
        self._ep = None
        self._thread: Optional[threading.Thread] = None

    @property
    def num_joints(self) -> int:
        return self._num_joints

    @property
    def initial_trim(self) -> Optional[np.ndarray]:
        with self._lock:
            return None if self._initial_trim is None else self._initial_trim.copy()

    def start(self) -> None:
        # Must be set before loading libucp / creating UCXContext.
        os.environ.setdefault("UCX_CM_USE_ALL_DEVICES", "n")
        need_cuda_copy = self.drain_camera or self.drain_wrist_camera
        os.environ.setdefault("UCX_TLS", "tcp,cuda_copy,self" if need_cuda_copy else "tcp,self")
        os.environ.setdefault("UCX_NET_DEVICES", "all")

        import rmm  # noqa: PLC0415
        import ucxx._lib.libucxx as lib  # noqa: PLC0415

        # Prime CUDA driver primary context before UCX probes devices.
        prime = rmm.DeviceBuffer(size=64)
        del prime

        self._ctx = lib.UCXContext()
        self._worker = lib.UCXWorker(self._ctx, False, False)
        self._worker.start_progress_thread(False)

        deadline = time.monotonic() + self.connect_timeout_s
        last_err: Optional[Exception] = None
        while time.monotonic() < deadline:
            try:
                ep = self._worker.create_endpoint_from_hostname(self.host, self.port, True)
                self._ep = ep
                break
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                time.sleep(self.connect_retry_s)
        if self._ep is None:
            self.close()
            raise ConnectionError(f"Failed to connect to Isaac Sim UCX at {self.host}:{self.port}: {last_err}")

        self._thread = threading.Thread(target=self._pump_loop, name="isaac-ucx-pump", daemon=True)
        self._thread.start()

        # Wait for the first real JointState sample from Isaac Sim.
        if not self._first_sample_evt.wait(timeout=self.connect_timeout_s):
            reason = self.fault_reason() or "timed out waiting for first isaac.JointState"
            self.close()
            raise TimeoutError(f"Isaac Sim UCX handshake incomplete: {reason}")
        if self.fault_reason() is not None:
            reason = self.fault_reason()
            self.close()
            raise ConnectionError(f"Isaac Sim UCX failed during startup: {reason}")

        # Brief settle window so gravity sag converges before the Dora node emits its first state.
        if self.settle_s > 0.0:
            self._run_connect_settle()

    def _run_connect_settle(self) -> None:
        first = self.latest_sample()
        if first is None:
            return
        # Hold the initial joint vector constant while PhysX settles into static gravity
        # equilibrium (wait for >= 0.50s of sim time, bounded by settle_s wall time), then
        # capture the exact equilibrium offset (hold_ref - q_eq) as initial_trim so
        # transitioning to Dora control changes the UCX target by 0.0 rad.
        hold_ref = first.position.copy()
        t0_sim_ns = first.sim_time_ns
        min_sim_ns = 750_000_000  # 0.75 s of physics time for floor touchdown & gravity settle
        self.set_command(hold_ref)
        t_end = time.monotonic() + max(self.settle_s, 2.0)
        while time.monotonic() < t_end and not self._stop_evt.is_set():
            if self.fault_reason() is not None:
                return
            cur = self.latest_sample()
            if cur is not None and (cur.sim_time_ns - t0_sim_ns) >= min_sim_ns:
                break
            time.sleep(0.01)
        settled = self.latest_sample()
        if settled is not None:
            trim = np.clip(
                hold_ref - settled.position,
                -self.initial_hold_trim_max,
                self.initial_hold_trim_max,
            )
            with self._lock:
                self._initial_trim = trim.copy()

    def _pump_loop(self) -> None:
        import rmm  # noqa: PLC0415
        from ucxx._lib.arr import Array  # noqa: PLC0415
        import ucxx._lib.libucxx as lib  # noqa: PLC0415

        assert self._ep is not None
        ep = self._ep

        js_buf = np.empty(65536, dtype=np.uint8)
        time_buf = np.empty(4096, dtype=np.uint8)
        odom_buf = np.empty(16384, dtype=np.uint8) if self.drain_odometry else None
        imu_buf = np.empty(8192, dtype=np.uint8) if self.drain_imu else None
        img_meta_buf = np.empty(65536, dtype=np.uint8)
        img_gpu_buf = rmm.DeviceBuffer(size=640 * 480 * 4) if self.drain_camera else None
        wimg_meta_buf = np.empty(65536, dtype=np.uint8) if self.drain_wrist_camera else None
        wimg_gpu_buf = rmm.DeviceBuffer(size=640 * 480 * 4) if self.drain_wrist_camera else None

        js_req = ep.tag_recv(Array(js_buf), lib.UCXXTag(TAG_JOINT_STATE))
        time_req = ep.tag_recv(Array(time_buf), lib.UCXXTag(TAG_TIME))
        odom_req = ep.tag_recv(Array(odom_buf), lib.UCXXTag(TAG_ODOMETRY)) if odom_buf is not None else None
        imu_req = ep.tag_recv(Array(imu_buf), lib.UCXXTag(TAG_IMU)) if imu_buf is not None else None
        img_meta_req = ep.tag_recv(Array(img_meta_buf), lib.UCXXTag(TAG_IMAGE)) if self.drain_camera else None
        img_tensor_req = None
        pending_img_meta = None
        wimg_meta_req = (
            ep.tag_recv(Array(wimg_meta_buf), lib.UCXXTag(TAG_IMAGE_WRIST))
            if (self.drain_wrist_camera and wimg_meta_buf is not None)
            else None
        )
        wimg_tensor_req = None
        pending_wimg_meta = None
        inflight_sends = []

        try:
            while not self._stop_evt.is_set():
                if not ep.alive:
                    raise ConnectionError("UCX peer disconnected")
                ep.raise_on_error()

                # Reap completed sends
                inflight_sends = [(r, b) for (r, b) in inflight_sends if not r.completed]

                if js_req.completed:
                    js_req.check_error()
                    read_ns = self._mono_ns()
                    wire = decode_joint_state(js_buf.tobytes())
                    pos = wire.position.astype(np.float64)
                    vel = wire.velocity.astype(np.float64)
                    eff = wire.effort.astype(np.float64)
                    sample = JointSample(
                        position=pos,
                        velocity=vel,
                        effort=eff,
                        sim_time_ns=wire.timestamp_ns,
                        read_mono_ns=read_ns,
                        names=wire.names,
                    )
                    with self._lock:
                        self._num_joints = pos.size
                        self._latest_sample = sample
                        if self._cmd_pos is None:
                            self._cmd_pos = pos.copy()
                            self._cmd_vel = np.zeros_like(pos)
                        cmd_pos = self._cmd_pos.copy()
                        cmd_vel = np.zeros_like(cmd_pos) if self._cmd_vel is None else self._cmd_vel.copy()
                    self._first_sample_evt.set()

                    # Continuous hold/setpoint reply on every JointState so Isaac Sim never deadlocks.
                    if len(inflight_sends) < 32:
                        cmd_raw = encode_joint_command(
                            cmd_pos,
                            wire.timestamp_ns,
                            velocity=cmd_vel,
                            effort=np.zeros(cmd_pos.size, dtype=np.float32),
                        )
                        cmd_arr = np.frombuffer(cmd_raw, dtype=np.uint8).copy()
                        sreq = ep.tag_send(Array(cmd_arr), lib.UCXXTag(TAG_JOINT_COMMAND))
                        inflight_sends.append((sreq, cmd_arr))

                    js_req = ep.tag_recv(Array(js_buf), lib.UCXXTag(TAG_JOINT_STATE))

                if time_req.completed:
                    time_req.check_error()
                    try:
                        wt = decode_time(time_buf.tobytes())
                        with self._lock:
                            self._latest_sim_time_ns = wt.time_ns
                    except WireDecodeError:
                        pass
                    time_req = ep.tag_recv(Array(time_buf), lib.UCXXTag(TAG_TIME))

                if odom_req is not None and odom_buf is not None and odom_req.completed:
                    odom_req.check_error()
                    try:
                        wo = decode_odometry(odom_buf.tobytes())
                        osample = OdometrySample(
                            position=wo.position.astype(np.float64),
                            orientation_xyzw=wo.orientation_xyzw,
                            linear_velocity=wo.linear_velocity.astype(np.float64),
                            angular_velocity=wo.angular_velocity.astype(np.float64),
                            sim_time_ns=wo.timestamp_ns,
                            read_mono_ns=self._mono_ns(),
                        )
                        with self._lock:
                            self._latest_odometry = osample
                    except WireDecodeError:
                        pass
                    odom_req = ep.tag_recv(Array(odom_buf), lib.UCXXTag(TAG_ODOMETRY))

                if imu_req is not None and imu_buf is not None and imu_req.completed:
                    imu_req.check_error()
                    try:
                        wi = decode_imu(imu_buf.tobytes())
                        isample = ImuSample(
                            orientation_xyzw=tuple(float(x) for x in wi.orientation_xyzw),
                            angular_velocity=wi.angular_velocity.astype(np.float64),
                            linear_acceleration=wi.linear_acceleration.astype(np.float64),
                            flags=wi.flags,
                            sim_time_ns=wi.timestamp_ns,
                            read_mono_ns=self._mono_ns(),
                            frame_id=wi.frame_id or "base_link",
                        )
                        with self._lock:
                            self._latest_imu = isample
                    except WireDecodeError:
                        pass
                    imu_req = ep.tag_recv(Array(imu_buf), lib.UCXXTag(TAG_IMU))

                if self.drain_camera and img_meta_req is not None:
                    if img_tensor_req is None and img_meta_req.completed:
                        img_meta_req.check_error()
                        try:
                            pending_img_meta = decode_image_meta(img_meta_buf.tobytes())
                            nbytes = pending_img_meta.expected_bytes
                            if img_gpu_buf is None or nbytes > img_gpu_buf.size:
                                img_gpu_buf = rmm.DeviceBuffer(size=max(nbytes, 1))
                            img_tensor_req = ep.tag_recv(Array(img_gpu_buf), lib.UCXXTag(TAG_IMAGE))
                        except WireDecodeError:
                            img_meta_req = ep.tag_recv(Array(img_meta_buf), lib.UCXXTag(TAG_IMAGE))
                    elif img_tensor_req is not None and img_tensor_req.completed:
                        img_tensor_req.check_error()
                        if self.enable_camera and pending_img_meta is not None and img_gpu_buf is not None:
                            read_ns = self._mono_ns()
                            host_raw = bytes(img_gpu_buf.copy_to_host()[: pending_img_meta.expected_bytes])
                            frame = CameraFrame(
                                width=pending_img_meta.width,
                                height=pending_img_meta.height,
                                encoding=pending_img_meta.encoding,
                                sim_time_ns=pending_img_meta.timestamp_ns,
                                read_mono_ns=read_ns,
                                data=host_raw,
                            )
                            with self._lock:
                                self._latest_camera = frame
                        img_tensor_req = None
                        pending_img_meta = None
                        img_meta_req = ep.tag_recv(Array(img_meta_buf), lib.UCXXTag(TAG_IMAGE))

                if self.drain_wrist_camera and wimg_meta_req is not None and wimg_meta_buf is not None:
                    if wimg_tensor_req is None and wimg_meta_req.completed:
                        wimg_meta_req.check_error()
                        try:
                            pending_wimg_meta = decode_image_meta(wimg_meta_buf.tobytes())
                            nbytes = pending_wimg_meta.expected_bytes
                            if wimg_gpu_buf is None or nbytes > wimg_gpu_buf.size:
                                wimg_gpu_buf = rmm.DeviceBuffer(size=max(nbytes, 1))
                            wimg_tensor_req = ep.tag_recv(Array(wimg_gpu_buf), lib.UCXXTag(TAG_IMAGE_WRIST))
                        except WireDecodeError:
                            wimg_meta_req = ep.tag_recv(Array(wimg_meta_buf), lib.UCXXTag(TAG_IMAGE_WRIST))
                    elif wimg_tensor_req is not None and wimg_tensor_req.completed:
                        wimg_tensor_req.check_error()
                        if self.enable_wrist_camera and pending_wimg_meta is not None and wimg_gpu_buf is not None:
                            read_ns = self._mono_ns()
                            host_raw = bytes(wimg_gpu_buf.copy_to_host()[: pending_wimg_meta.expected_bytes])
                            frame = CameraFrame(
                                width=pending_wimg_meta.width,
                                height=pending_wimg_meta.height,
                                encoding=pending_wimg_meta.encoding,
                                sim_time_ns=pending_wimg_meta.timestamp_ns,
                                read_mono_ns=read_ns,
                                data=host_raw,
                            )
                            with self._lock:
                                self._latest_wrist_camera = frame
                        wimg_tensor_req = None
                        pending_wimg_meta = None
                        wimg_meta_req = ep.tag_recv(Array(wimg_meta_buf), lib.UCXXTag(TAG_IMAGE_WRIST))

                time.sleep(0.0005)
        except Exception as exc:  # noqa: BLE001
            if not self._stop_evt.is_set():
                with self._lock:
                    self._fault = f"{type(exc).__name__}: {exc}"
                self._first_sample_evt.set()

    def step_if_sync(self, dt_s: float) -> None:
        # Live Isaac Sim runs asynchronously on the GPU.
        return

    def set_command(self, position: np.ndarray, velocity: Optional[np.ndarray] = None) -> None:
        pos = np.asarray(position, dtype=np.float64).copy()
        vel = np.zeros_like(pos) if velocity is None else np.asarray(velocity, dtype=np.float64).copy()
        with self._lock:
            self._cmd_pos = pos
            self._cmd_vel = vel

    def latest_sample(self) -> Optional[JointSample]:
        with self._lock:
            return self._latest_sample

    def pop_camera_frame(self) -> Optional[CameraFrame]:
        with self._lock:
            frame = self._latest_camera
            self._latest_camera = None
            return frame

    def pop_wrist_camera_frame(self) -> Optional[CameraFrame]:
        with self._lock:
            frame = self._latest_wrist_camera
            self._latest_wrist_camera = None
            return frame

    def latest_odometry(self) -> Optional[OdometrySample]:
        with self._lock:
            return self._latest_odometry

    def latest_imu(self) -> Optional[ImuSample]:
        with self._lock:
            return self._latest_imu

    def fault_reason(self) -> Optional[str]:
        with self._lock:
            return self._fault

    def close(self) -> None:
        self._stop_evt.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None
        if self._worker is not None:
            try:
                self._worker.cancel_inflight_requests()
            except Exception:  # noqa: BLE001
                pass
        if self._ep is not None:
            try:
                self._ep.close_blocking(100, 5)
            except Exception:  # noqa: BLE001
                pass
            self._ep = None
        if self._worker is not None:
            try:
                self._worker.stop_progress_thread()
            except Exception:  # noqa: BLE001
                pass
            self._worker = None
        self._ctx = None


# ------------------------------------------------------------------ wire-faithful mock transport


class MockUcxTransport:
    """In-process simulator that exchanges real FlatBuffers ``JointCommand`` / ``JointState`` wire bytes.

    Used by ``so101_isaac_fake`` (L1 and ``arm-exec`` conformance on CPU-only hosts) and
    unit tests so 100% of ``wire_codec`` + ``controller`` + ``node`` is exercised without a GPU.
    """

    def __init__(
        self,
        initial_position: Sequence[float],
        max_velocity: Sequence[float],
        max_acceleration: Sequence[float],
        *,
        joint_names: Sequence[str] = (),
        gripper_index: Optional[int] = None,
        gripper_indices: Sequence[int] = (),
        wheel_indices: Optional[Tuple[int, int, int, int]] = None,
        wheel_radius_m: float = 0.065,
        track_width_m: float = 0.2624,
        gripper_tau_s: float = 0.15,
        mono_ns: Callable[[], int] = time.monotonic_ns,
        sim_dt: float = 0.005,
        enable_camera: bool = False,
    ) -> None:
        self._q = np.asarray(initial_position, dtype=np.float64).copy()
        self._v = np.zeros_like(self._q)
        self._v_max = np.asarray(max_velocity, dtype=np.float64).copy()
        self._a_max = np.asarray(max_acceleration, dtype=np.float64).copy()
        self._names = tuple(joint_names)
        g_set = set(int(i) for i in gripper_indices)
        if gripper_index is not None:
            g_set.add(int(gripper_index))
        self._gripper_indices = frozenset(g_set)
        self._wheel_indices = tuple(int(i) for i in wheel_indices) if wheel_indices is not None else None
        self._wheel_index_set = frozenset(self._wheel_indices) if self._wheel_indices is not None else frozenset()
        self._wheel_radius_m = float(wheel_radius_m)
        self._track_width_m = float(track_width_m)
        self._gripper_tau_s = float(gripper_tau_s)
        self._mono_ns = mono_ns
        self._sim_dt = float(sim_dt)
        self._enable_camera = bool(enable_camera)

        self._sim_time_ns: int = 0
        self._cmd_wire: bytes = encode_joint_command(self._q, 0)
        self._latest_sample: Optional[JointSample] = None
        self._latest_camera: Optional[CameraFrame] = None
        self._latest_wrist_camera: Optional[CameraFrame] = None
        self._latest_odometry: Optional[OdometrySample] = None
        self._latest_imu: Optional[ImuSample] = None
        self._base_x: float = 0.0
        self._base_y: float = 0.0
        self._base_yaw: float = 0.0
        self._fault: Optional[str] = None
        self._debt: float = 0.0
        self._frame_seq: int = 0

    @property
    def num_joints(self) -> int:
        return int(self._q.size)

    def start(self) -> None:
        self._publish_wire_state()

    def inject_fault(self, reason: str) -> None:
        """Simulate a UCX peer disconnect in unit tests."""
        self._fault = reason

    def set_command(self, position: np.ndarray, velocity: Optional[np.ndarray] = None) -> None:
        pos = np.asarray(position, dtype=np.float64)
        vel = np.zeros_like(pos) if velocity is None else np.asarray(velocity, dtype=np.float64)
        # Round-trip through real FlatBuffers ("IJCM") on every command!
        self._cmd_wire = encode_joint_command(
            pos,
            self._sim_time_ns,
            velocity=vel,
            effort=np.zeros(pos.size, dtype=np.float32),
        )

    def _step_physics(self, h: float) -> None:
        cmd = decode_joint_command(self._cmd_wire)
        target = cmd.position.astype(np.float64)
        vel_target = cmd.velocity.astype(np.float64)
        for i in range(self._q.size):
            if i in self._wheel_index_set:
                # First-order velocity-driven wheel actuator
                alpha = 1.0 - math.exp(-h / 0.04)
                self._v[i] = self._v[i] + (vel_target[i] - self._v[i]) * alpha
                self._q[i] += self._v[i] * h
            elif i in self._gripper_indices:
                alpha = 1.0 - math.exp(-h / max(self._gripper_tau_s, 1e-3))
                prev_q = self._q[i]
                self._q[i] = prev_q + (target[i] - prev_q) * alpha
                self._v[i] = (self._q[i] - prev_q) / h if h > 0 else 0.0
            else:
                # Servo-level PD actuator dynamics (tau=0.05s, matching SimArm / PhysX drive):
                # smooth trajectory acceleration is shaped by DriveProfile in controller.py,
                # while hold/estop braking decelerates promptly at servo capability.
                tau = 0.05
                servo_a = max(float(self._a_max[i]), float(self._v_max[i]) / tau)
                e = target[i] - self._q[i]
                v_des = max(-self._v_max[i], min(self._v_max[i], e / tau))
                if abs(e) <= 1e-6 and abs(self._v[i]) <= servo_a * h:
                    self._q[i] = target[i]
                    self._v[i] = 0.0
                else:
                    dv = max(-servo_a * h, min(servo_a * h, v_des - self._v[i]))
                    self._v[i] = max(-self._v_max[i], min(self._v_max[i], self._v[i] + dv))
                    self._q[i] += self._v[i] * h
        if self._wheel_indices is not None:
            fl, fr, rl, rr = self._wheel_indices
            v_l = 0.5 * (self._v[fl] + self._v[rl]) * self._wheel_radius_m
            v_r = 0.5 * (self._v[fr] + self._v[rr]) * self._wheel_radius_m
            v_x = 0.5 * (v_l + v_r)
            w_z = (v_r - v_l) / self._track_width_m
            mid_yaw = self._base_yaw + 0.5 * w_z * h
            self._base_x += v_x * math.cos(mid_yaw) * h
            self._base_y += v_x * math.sin(mid_yaw) * h
            self._base_yaw = math.atan2(math.sin(self._base_yaw + w_z * h), math.cos(self._base_yaw + w_z * h))
        self._sim_time_ns += int(round(h * 1e9))

    def _publish_wire_state(self) -> None:
        # Round-trip through real FlatBuffers JointState + Time wire formats!
        js_wire = encode_joint_state(
            self._q,
            self._v,
            self._sim_time_ns,
            effort=np.zeros_like(self._q),
            names=self._names if self._names else None,
        )
        t_wire = encode_time(self._sim_time_ns)
        _ = decode_time(t_wire)
        wire = decode_joint_state(js_wire)
        self._latest_sample = JointSample(
            position=wire.position.astype(np.float64),
            velocity=wire.velocity.astype(np.float64),
            effort=wire.effort.astype(np.float64),
            sim_time_ns=wire.timestamp_ns,
            read_mono_ns=self._mono_ns(),
            names=wire.names,
        )
        if self._wheel_indices is not None:
            fl, fr, rl, rr = self._wheel_indices
            v_l = 0.5 * (self._v[fl] + self._v[rl]) * self._wheel_radius_m
            v_r = 0.5 * (self._v[fr] + self._v[rr]) * self._wheel_radius_m
            v_x = 0.5 * (v_l + v_r)
            w_z = (v_r - v_l) / self._track_width_m
            half = 0.5 * self._base_yaw
            qw, qz = math.cos(half), math.sin(half)
            odom_raw = encode_odometry(
                [self._base_x, self._base_y, 0.0],
                [qw, 0.0, 0.0, qz],
                [v_x, 0.0, 0.0],
                [0.0, 0.0, w_z],
                self._sim_time_ns,
            )
            wo = decode_odometry(odom_raw)
            self._latest_odometry = OdometrySample(
                position=wo.position.astype(np.float64),
                orientation_xyzw=wo.orientation_xyzw,
                linear_velocity=wo.linear_velocity.astype(np.float64),
                angular_velocity=wo.angular_velocity.astype(np.float64),
                sim_time_ns=wo.timestamp_ns,
                read_mono_ns=self._latest_sample.read_mono_ns,
            )
            imu_raw = encode_imu(
                [0.0, 0.0, qz, qw],
                [0.0, 0.0, w_z],
                [0.0, 0.0, 9.81],
                self._sim_time_ns,
            )
            wi = decode_imu(imu_raw)
            self._latest_imu = ImuSample(
                orientation_xyzw=tuple(float(x) for x in wi.orientation_xyzw),
                angular_velocity=wi.angular_velocity.astype(np.float64),
                linear_acceleration=wi.linear_acceleration.astype(np.float64),
                flags=wi.flags,
                sim_time_ns=wi.timestamp_ns,
                read_mono_ns=self._latest_sample.read_mono_ns,
                frame_id=wi.frame_id,
            )
        if self._enable_camera:
            self._frame_seq += 1
            self._latest_camera = CameraFrame(
                width=64,
                height=48,
                encoding="rgb8",
                sim_time_ns=wire.timestamp_ns,
                read_mono_ns=self._latest_sample.read_mono_ns,
                data=bytes([self._frame_seq % 256]) * (64 * 48 * 3),
            )
            self._latest_wrist_camera = CameraFrame(
                width=64,
                height=48,
                encoding="rgb8",
                sim_time_ns=wire.timestamp_ns,
                read_mono_ns=self._latest_sample.read_mono_ns,
                data=bytes([(self._frame_seq * 3) % 256]) * (64 * 48 * 3),
            )

    def step_if_sync(self, dt_s: float) -> None:
        if self._fault is not None:
            return
        dt = max(0.0, min(float(dt_s), 0.05))
        self._debt += dt
        n = int(self._debt / self._sim_dt + 1e-6)
        self._debt = max(0.0, self._debt - n * self._sim_dt)
        for _ in range(n):
            self._step_physics(self._sim_dt)
        self._publish_wire_state()

    def latest_sample(self) -> Optional[JointSample]:
        return self._latest_sample

    def pop_camera_frame(self) -> Optional[CameraFrame]:
        f = self._latest_camera
        self._latest_camera = None
        return f

    def pop_wrist_camera_frame(self) -> Optional[CameraFrame]:
        f = self._latest_wrist_camera
        self._latest_wrist_camera = None
        return f

    def latest_odometry(self) -> Optional[OdometrySample]:
        return self._latest_odometry

    def latest_imu(self) -> Optional[ImuSample]:
        return self._latest_imu

    def fault_reason(self) -> Optional[str]:
        return self._fault

    def close(self) -> None:
        return


# ------------------------------------------------------------------ UDP sidecar receiver


_XYZI_CHUNK_HDR = struct.Struct("<4sIHH")


class SidecarUdpReceiver:
    """Receives RTX LiDAR (``cloud.XYZI/v1``), ``sim.truth``, and ``DPT1`` TF over loopback UDP."""

    def __init__(self, host: str = "127.0.0.1", port: int = 50009) -> None:
        self.host = host
        self.port = int(port)
        self._sock: Optional[socket.socket] = None
        self._stop_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._latest_truth: Optional[Dict[str, Any]] = None
        self._latest_eval: Optional[Dict[str, Any]] = None
        self._latest_cloud_xyzi: Optional[bytes] = None
        self._dpt1_queue: collections.deque[bytes] = collections.deque(maxlen=64)
        self._pending_seq: int = -1
        self._pending_total: int = 0
        self._pending_chunks: Dict[int, bytes] = {}

    def start(self) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
        except OSError:
            pass
        sock.bind((self.host, self.port))
        sock.settimeout(0.1)
        self._sock = sock
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._rx_loop, name="isaac-sidecar-udp", daemon=True)
        self._thread.start()

    def _rx_loop(self) -> None:
        assert self._sock is not None
        while not self._stop_evt.is_set():
            try:
                data, _ = self._sock.recvfrom(65535)
            except socket.timeout:
                continue
            except OSError:
                break
            if len(data) < 4:
                continue
            magic = data[:4]
            if magic == b"DPT1":
                with self._lock:
                    self._dpt1_queue.append(data)
            elif magic == b"TRTH":
                try:
                    obj = json.loads(data[4:].decode("utf-8"))
                    with self._lock:
                        self._latest_truth = obj
                except Exception:
                    pass
            elif magic == b"EVAL":
                try:
                    obj = json.loads(data[4:].decode("utf-8"))
                    with self._lock:
                        self._latest_eval = obj
                except Exception:
                    pass
            elif magic == b"XYZI" and len(data) >= _XYZI_CHUNK_HDR.size:
                _, seq, idx, total = _XYZI_CHUNK_HDR.unpack_from(data, 0)
                chunk = data[_XYZI_CHUNK_HDR.size :]
                if total == 0:
                    continue
                if seq != self._pending_seq:
                    self._pending_seq = seq
                    self._pending_total = total
                    self._pending_chunks = {idx: chunk}
                else:
                    self._pending_chunks[idx] = chunk
                if len(self._pending_chunks) == self._pending_total:
                    full = b"".join(self._pending_chunks[i] for i in range(self._pending_total))
                    with self._lock:
                        self._latest_cloud_xyzi = full
                    self._pending_chunks = {}

    def pop_truth(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            val = self._latest_truth
            self._latest_truth = None
            return val

    def pop_eval(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            val = self._latest_eval
            self._latest_eval = None
            return val

    def latest_truth(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            return self._latest_truth

    def pop_cloud_xyzi(self) -> Optional[bytes]:
        with self._lock:
            val = self._latest_cloud_xyzi
            self._latest_cloud_xyzi = None
            return val

    def pop_dpt1_packets(self) -> List[bytes]:
        with self._lock:
            out = list(self._dpt1_queue)
            self._dpt1_queue.clear()
            return out

    def close(self) -> None:
        self._stop_evt.set()
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self._thread = None
