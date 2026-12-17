# SPDX-License-Identifier: Apache-2.0
import gc
import importlib.util
import itertools
import json
import os
from pathlib import Path
import random
import sys
import time
from typing import NamedTuple
import weakref

import numpy as np
import pyarrow as pa
import pytest
import yaml

from dora_isaac_sim_ucx import g1_23_dex1_bridge as g1_bridge
from dora_isaac_sim_ucx import release_stop as rs
from dora_isaac_sim_ucx.transport import CameraFrame, ImuSample, JointSample

MAP = yaml.safe_load(
    (Path(__file__).resolve().parents[1] / "scenes/g1_23_dex1_joint_map.yaml").read_text()
)


@pytest.fixture
def bridge_module():
    assert importlib.util.find_spec("dora_isaac_sim_ucx.g1_23_dex1_bridge") is not None
    from dora_isaac_sim_ucx import g1_23_dex1_bridge

    return g1_23_dex1_bridge


class Clock:
    ns = 1_000_000_000

    def __call__(self):
        return self.ns

    def advance(self, ms=20):
        self.ns += ms * 1_000_000

    def action_meta(self, tracking="OK"):
        return {
            "source_id": "test_xr",
            "capture_monotonic_ns": self.ns,
            "capture_utc_ns": self.ns + 1_700_000_000_000_000_000,
            "tracking_state": tracking,
            "calibration_id": "test",
        }


def sample(sim, clock, target=None, tracking="OK"):
    clock.advance()
    if target is not None:
        assert sim.action_joint(target, clock.action_meta(tracking)) == (tracking == "OK")
    return sim.tick()["joint_state"].value


def test_fake_joint_clamp_stance_and_estop(bridge_module):
    clock = Clock()
    sim = bridge_module.G1FakeSim(mono_ns=clock)
    assert tuple(MAP["joint_names"]) == bridge_module.JOINT_NAMES_25
    initial = sample(sim, clock)
    target = np.full(25, 100, dtype=np.float32)
    target[24] = -100
    moving = sample(sim, clock, target)
    assert 0 < moving[12] - initial[12] <= 0.080001
    for _ in range(60):
        q = sample(sim, clock, target)
    np.testing.assert_array_equal(q[:12], initial[:12])
    np.testing.assert_allclose(q[12:23], np.asarray(MAP["limits_rad"])[12:, 1], atol=1e-5)
    np.testing.assert_array_equal(q[23:], [1, 0])

    q = sample(sim, clock, np.zeros(25, dtype=np.float32))
    sim.estop()
    for _ in range(20):
        assert not sim.action_joint(target, clock.action_meta())
        stopped = sample(sim, clock)
        assert np.max(np.abs(stopped - q)) < 0.001


def test_fake_tracking_and_watchdog_hold(bridge_module):
    clock = Clock()
    sim = bridge_module.G1FakeSim(mono_ns=clock)
    target = np.ones(25, dtype=np.float32)
    first = sample(sim, clock, target)
    np.testing.assert_array_equal(sample(sim, clock, target, "LOST"), first)
    assert not sim.action_joint(np.ones(24), clock.action_meta())
    assert not sim.action_joint(np.full(25, np.nan), clock.action_meta())
    next_position = sample(sim, clock, target)
    clock.advance(101)
    assert not sim.action_joint(target, {**clock.action_meta(), "capture_monotonic_ns": clock.ns - 101_000_000})
    np.testing.assert_array_equal(sample(sim, clock), next_position)

    moving = sample(sim, clock, target)
    clock.advance(101)
    np.testing.assert_array_equal(sample(sim, clock), moving)


def test_fake_blocked_fingers_keep_preload_until_released(bridge_module):
    clock = Clock()
    contacts = {"left_dex1_gripper": 0.4}
    sim = bridge_module.G1FakeSim(mono_ns=clock, contact_closure=contacts)
    target = np.ones(25, dtype=np.float32)
    for _ in range(16):
        q = sample(sim, clock, target)
    np.testing.assert_allclose(q[23:], [0.4, 1.0])
    # Remove the obstruction while the last command is still fresh.
    sim.contact_closure.clear()
    assert sample(sim, clock)[23] > 0.4
    q = sample(sim, clock)
    sim.estop()
    np.testing.assert_allclose(sample(sim, clock), q)


def test_fake_frozen_sensor_payloads_and_capture_metadata(bridge_module):
    clock = Clock()
    sim = bridge_module.G1FakeSim(mono_ns=clock, utc_ns=lambda: clock() + 10_000_000)
    first = sim.tick()
    clock.advance(40)
    second = sim.tick()
    expected = {"joint_state", "imu_state", *MAP["cameras"]}
    assert first.keys() == second.keys() == expected
    for port in expected:
        meta = first[port].metadata
        assert {"source_id", "capture_monotonic_ns", "capture_utc_ns"} <= meta.keys()
        assert meta["capture_utc_ns"] == meta["capture_monotonic_ns"] + 10_000_000
        assert second[port].metadata["capture_monotonic_ns"] > meta["capture_monotonic_ns"]
    assert first["joint_state"].value.dtype == np.float32
    assert first["joint_state"].value.shape == (25,)
    imu = first["imu_state"].value
    assert imu.dtype == np.float32 and imu.shape == (10,)
    np.testing.assert_allclose(imu, [0, 0, 0, 1, 0, 0, 0, 0, 0, 9.81])
    for name in MAP["cameras"]:
        frame = first[name]
        assert frame.value.dtype == np.uint8 and frame.value.size == 640 * 480 * 3
        assert frame.metadata["encoding"] == "rgb8"
        assert (frame.metadata["width"], frame.metadata["height"]) == (640, 480)


@pytest.mark.parametrize("producer_wall_time", [False, True])
def test_live_maps_named_ucx_state_and_three_images(bridge_module, producer_wall_time):
    clock = Clock()
    offset = 1_700_000_000_000_000_000
    captured = clock() - 120_000_000
    wire_timestamp = offset + captured if producer_wall_time else 10
    names = tuple(reversed(MAP["ucx_joint_names"]))
    # In canonical order the two finger pairs are half closed and fully open.
    joints = np.array([0.0] * 23 + [0.02, 0.02, 0.0375, 0.0375])[::-1]

    class Backend:
        def latest_sample(self):
            return JointSample(joints, np.zeros(27), np.zeros(27), wire_timestamp, clock(), names)

        def set_command(self, value):
            self.command = value

        def step_if_sync(self, dt_s):
            pass

        def fault_reason(self):
            return None

        def latest_imu(self):
            return ImuSample((0, 0, 0, 1), np.ones(3), np.arange(3), 0, wire_timestamp, clock())

        def pop_tagged_camera_frame(self, tag):
            return CameraFrame(1, 1, "rgba8", wire_timestamp, clock(), b"\x01\x02\x03\xff")

    backend = Backend()
    sim = bridge_module.G1IsaacBridge(
        backend, mono_ns=clock, utc_ns=lambda: clock() + offset,
        producer_wall_time=producer_wall_time,
    )
    first = sim.tick()
    np.testing.assert_allclose(first["joint_state"].value[23:], [0.5, 0])
    np.testing.assert_array_equal(first["imu_state"].value, [0, 0, 0, 1, 1, 1, 1, 0, 1, 2])
    for name in MAP["cameras"]:
        np.testing.assert_array_equal(first[name].value, [1, 2, 3])
    for stream in first.values():
        expected_ns = captured if producer_wall_time else clock()
        assert stream.metadata["capture_monotonic_ns"] == expected_ns
        assert stream.metadata["capture_utc_ns"] == expected_ns + offset
    np.testing.assert_allclose(backend.command, joints)
    target = np.ones(25, dtype=np.float32)
    clock.advance()
    assert sim.action_joint(target, clock.action_meta())
    sim.tick()
    np.testing.assert_allclose(backend.command[-12:], 0)
    np.testing.assert_allclose(backend.command[:4], [0.0347, 0.0347, 0.0172, 0.0172])


def test_action_received_before_first_tick_still_expires(bridge_module):
    clock = Clock()
    sim = bridge_module.G1FakeSim(mono_ns=clock)
    before_expiry = sample(sim, clock, np.ones(25, dtype=np.float32))
    clock.advance(101)
    np.testing.assert_array_equal(sample(sim, clock), before_expiry)


@pytest.mark.parametrize("fence", ["tracking_loss", "watchdog"])
def test_tracking_freeze_preserves_blocked_gripper_preload(bridge_module, fence):
    clock = Clock()
    sim = bridge_module.G1FakeSim(
        mono_ns=clock, contact_closure={"left_dex1_gripper": 0.4},
    )
    target = np.ones(25, dtype=np.float32)
    for _ in range(8):
        blocked = sample(sim, clock, target)
    if fence == "tracking_loss":
        sample(sim, clock, target, "LOST")
    else:
        clock.advance(101)
        sample(sim, clock)
    sim.contact_closure.clear()
    held = sample(sim, clock)
    assert held[23] > blocked[23]
    np.testing.assert_array_equal(held[:23], blocked[:23])


def test_frozen_xr_stop_gesture_latches_brake(bridge_module):
    clock = Clock()
    sim = bridge_module.G1FakeSim(mono_ns=clock)
    target = np.ones(25, dtype=np.float32)
    initial = sample(sim, clock, target)
    assert not sim.xr_gesture(b'{"gesture":"PINCH","target_type":"gripper"}')
    assert not sim.xr_gesture(b"invalid")
    assert sim.xr_gesture(b'{"gesture":"BOTH_PALMS_STOP","target_type":"stop"}')
    clock.advance()
    assert not sim.action_joint(target, clock.action_meta())
    np.testing.assert_array_equal(sim.tick()["joint_state"].value, initial)


def test_live_uses_measured_physx_order_when_ucx_omits_names(bridge_module):
    clock = Clock()
    backend = type("Backend", (), {"set_command": lambda self, value: None})()
    order = tuple(reversed(MAP["ucx_joint_names"]))
    sim = bridge_module.G1IsaacBridge(backend, physx_dof_names=order, mono_ns=clock)
    unnamed = JointSample(np.arange(27), np.zeros(27), np.zeros(27), 10, clock(), ())
    np.testing.assert_array_equal(sim._ordered_position(unnamed), np.arange(27)[::-1])


def test_release_clears_latch_and_holds_until_new_action(bridge_module):
    clock = Clock()
    sim = bridge_module.G1FakeSim(mono_ns=clock)
    target = np.ones(25, dtype=np.float32)
    sample(sim, clock, target)
    assert sim.robot_status()["state"] == "RUNNING"
    stale = clock.action_meta()
    sim.estop("operator")
    status = sim.robot_status()
    assert (status["state"], status["estop_reason"]) == ("ESTOPPED", "operator")
    clock.advance()
    sim.release("r1")
    status = sim.robot_status()
    assert (status["state"], status["release_id"], status["estop_reason"]) == ("HOLDING", "r1", None)
    held = sim.tick()["joint_state"].value
    # An action buffered before the release must not resume motion.
    assert not sim.action_joint(target, stale)
    for _ in range(10):
        clock.advance()
        np.testing.assert_array_equal(sim.tick()["joint_state"].value, held)
    assert sim.robot_status()["state"] == "HOLDING"
    clock.advance()
    assert sim.action_joint(target, clock.action_meta())
    assert sim.robot_status()["state"] == "RUNNING"
    clock.advance()
    assert np.max(np.abs(sim.tick()["joint_state"].value - held)) > 0


def test_release_without_latch_only_records_id(bridge_module):
    clock = Clock()
    sim = bridge_module.G1FakeSim(mono_ns=clock)
    sample(sim, clock, np.ones(25, dtype=np.float32))
    sim.release("r0")
    status = sim.robot_status()
    assert (status["state"], status["release_id"]) == ("RUNNING", "r0")
    assert sample(sim, clock, np.ones(25, dtype=np.float32)) is not None


def test_watchdog_timeout_reports_holding(bridge_module):
    clock = Clock()
    sim = bridge_module.G1FakeSim(mono_ns=clock)
    sample(sim, clock, np.ones(25, dtype=np.float32))
    assert sim.robot_status()["state"] == "RUNNING"
    clock.advance(101)
    sim.tick()
    assert sim.robot_status()["state"] == "HOLDING"


def test_fault_reports_fault(bridge_module):
    clock = Clock()
    sim = bridge_module.G1FakeSim(mono_ns=clock)
    sim.transport.fault_reason = lambda: "ucx down"
    status = sim.robot_status()
    assert (status["state"], status["fault"]) == ("FAULT", "ucx down")
    assert set(status) == {
        "state", "estop_reason", "estop_id", "release_id", "fault", "ts_ns",
        "release_hold", "release_mode", "release_mode_reason", "arms", "release_session", "limits",
    }
    sim.estop()
    assert sim.robot_status()["state"] == "ESTOPPED"


def test_estop_reason_recorded(bridge_module):
    sim = bridge_module.G1FakeSim(mono_ns=Clock())
    assert sim.robot_status()["estop_reason"] is None
    sim.estop()
    assert sim.robot_status()["estop_reason"] == "estop"
    sim.estop("later")
    assert sim.robot_status()["estop_reason"] == "estop"
    sim.release("r")
    sim.estop("operator")
    assert sim.robot_status()["estop_reason"] == "operator"


def test_payload_json_field_tolerates_malformed(bridge_module):
    import pyarrow as pa

    field = bridge_module._payload_json_field
    assert field(pa, pa.array(['{"reason": "x"}']), "reason", "estop") == "x"
    assert field(pa, pa.array(list(b'{"id": "r2"}'), pa.uint8()), "id") == "r2"
    for bad in (pa.array(["nope"]), pa.array([]), pa.array(["[1]"]), pa.array(['{"id": 3}'])):
        assert field(pa, bad, "id", "d") == "d"


def make_fake_bridge(bridge_module):
    return bridge_module.G1FakeSim(mono_ns=Clock())


def feed_input(bridge_module, bridge, port, payload, statuses, outputs=None, metadata=None):
    bridge_module.handle_input(
        bridge, port, pa.array([payload]), metadata or {}, pa=pa,
        send_status=lambda status, force: statuses.append((status, force)),
        send_output=lambda name, value, meta=None: outputs.append(name) if outputs is not None else None,
    )


def test_estop_and_release_send_status_immediately(bridge_module):
    bridge, statuses = make_fake_bridge(bridge_module), []
    feed_input(bridge_module, bridge, "estop", '{"reason": "ws_stop"}', statuses)
    assert statuses[-1][0]["state"] == "ESTOPPED" and statuses[-1][1] is True
    feed_input(bridge_module, bridge, "release", '{"id": "r1"}', statuses)
    assert statuses[-1][0]["state"] == "HOLDING" and statuses[-1][0]["release_id"] == "r1"
    assert statuses[-1][1] is True


def test_malformed_release_sends_no_status(bridge_module):
    bridge, statuses = make_fake_bridge(bridge_module), []
    feed_input(bridge_module, bridge, "estop", '{"reason": "ws_stop"}', [])
    feed_input(bridge_module, bridge, "release", '{"reason": "no id"}', statuses)
    assert statuses == []
    assert bridge.robot_status()["state"] == "ESTOPPED"


def test_tick_still_sends_samples_and_periodic_status(bridge_module):
    bridge, statuses, outputs = make_fake_bridge(bridge_module), [], []
    feed_input(bridge_module, bridge, "tick", "{}", statuses, outputs)
    assert "joint_state" in outputs
    assert sum(name.startswith("image_") for name in outputs) == 3
    assert statuses and statuses[-1][1] is False


def test_estop_id_is_echoed_and_the_latest_wins(bridge_module):
    bridge, statuses = make_fake_bridge(bridge_module), []
    feed_input(bridge_module, bridge, "estop", '{"reason": "ws_stop", "id": "e1"}', statuses)
    assert statuses[-1][0]["state"] == "ESTOPPED" and statuses[-1][0]["estop_id"] == "e1"
    feed_input(bridge_module, bridge, "estop", '{"reason": "vendor", "id": "e2"}', statuses)
    assert statuses[-1][0]["estop_id"] == "e2" and statuses[-1][0]["estop_reason"] == "ws_stop"
    feed_input(bridge_module, bridge, "release", '{"id": "r1"}', statuses)
    assert statuses[-1][0]["state"] == "HOLDING" and statuses[-1][0]["estop_id"] is None


def test_estop_without_id_latches_with_null_estop_id(bridge_module):
    bridge, statuses = make_fake_bridge(bridge_module), []
    feed_input(bridge_module, bridge, "estop", '{"reason": "x"}', statuses)
    assert statuses[-1][0]["state"] == "ESTOPPED" and statuses[-1][0]["estop_id"] is None
    assert "estop_id" in bridge.robot_status()


def test_non_string_estop_id_is_treated_as_no_id(bridge_module):
    bridge, statuses = make_fake_bridge(bridge_module), []
    feed_input(bridge_module, bridge, "estop", '{"reason": "x", "id": 7}', statuses)
    assert statuses[-1][0]["state"] == "ESTOPPED" and statuses[-1][0]["estop_id"] is None


def test_xr_gesture_latch_sets_no_estop_id(bridge_module):
    bridge = make_fake_bridge(bridge_module)
    assert bridge.xr_gesture('{"gesture": "BOTH_PALMS_STOP", "target_type": "stop"}')
    status = bridge.robot_status()
    assert status["state"] == "ESTOPPED" and status["estop_id"] is None


# ------------------------------------------------------------------ camera endpoint (UCX fakes)

FIXTURES = Path(__file__).resolve().parent / "fixtures"


class FakeRequest:
    def __init__(self, completed):
        self.completed = completed

    def check_error(self):
        pass


class FakeEndpoint:
    def __init__(self, worker, port):
        self.worker, self.port = worker, port
        self.alive = True
        self.closed = False
        self.payloads = {}  # tag -> [bytes, ...] delivered to the next receives, in order
        self.recv_tags = []
        self.send_tags = []
        self.posted = []  # (weakref to the receive buffer, request) for receives still pending

    def raise_on_error(self):
        pass

    def tag_recv(self, array, tag):
        self.recv_tags.append(tag.value)
        queue = self.payloads.get(tag.value)
        if not queue:
            request = FakeRequest(False)
            self.posted.append((weakref.ref(array.obj), request))
            return request
        data = queue.pop(0)
        buffer = array.obj
        if isinstance(buffer, np.ndarray):
            buffer[:len(data)] = np.frombuffer(data, dtype=np.uint8)
        else:
            buffer.data = data
        return FakeRequest(True)

    def tag_send(self, array, tag):
        self.send_tags.append(tag.value)
        return FakeRequest(True)

    def close_blocking(self, period, max_attempts):
        self.closed = True


class FakeUcx:
    """Stands in for rmm and ucxx's libucxx so UcxTransport's wiring runs without UCX or a GPU."""

    def __init__(self, refuse_ports=()):
        self.refuse_ports = set(refuse_ports)
        self.workers = []
        self.endpoints = {}
        self.payloads = {}  # port -> {tag: [bytes, ...]}
        fake = self

        class DeviceBuffer:
            def __init__(self, size):
                self.size = size
                self.data = b""

            def copy_to_host(self):
                return np.frombuffer(self.data, dtype=np.uint8)

        class Worker:
            def __init__(self, ctx, *flags):
                self.progress = False
                self.cancelled = False
                self.endpoints = []
                self.freed_while_posted = None  # receive buffers already freed when progress stopped
                fake.workers.append(self)

            def start_progress_thread(self, polling):
                self.progress = True

            def stop_progress_thread(self):
                # Until here a real progress thread may still write into every posted receive buffer.
                self.freed_while_posted = sum(
                    ref() is None for endpoint in self.endpoints for ref, request in endpoint.posted
                    if not request.completed
                )
                self.progress = False

            def cancel_inflight_requests(self):
                self.cancelled = True

            def create_endpoint_from_hostname(self, host, port, error_handling):
                if port in fake.refuse_ports:
                    raise RuntimeError(f"connection refused on {port}")
                endpoint = FakeEndpoint(self, port)
                endpoint.payloads = fake.payloads.get(port, {})
                self.endpoints.append(endpoint)
                fake.endpoints[port] = endpoint
                return endpoint

        class Array:
            def __init__(self, obj):
                self.obj = obj

        class Tag:
            def __init__(self, value):
                self.value = value

        self.rmm = type(sys)("rmm")
        self.rmm.DeviceBuffer = DeviceBuffer
        self.libucxx = type(sys)("ucxx._lib.libucxx")
        self.libucxx.UCXContext = lambda: object()
        self.libucxx.UCXWorker = Worker
        self.libucxx.UCXXTag = Tag
        self.arr = type(sys)("ucxx._lib.arr")
        self.arr.Array = Array
        self.ucxx = type(sys)("ucxx")
        self.lib = type(sys)("ucxx._lib")
        self.ucxx._lib = self.lib
        self.lib.libucxx, self.lib.arr = self.libucxx, self.arr

    def install(self, monkeypatch):
        for name, module in (("rmm", self.rmm), ("ucxx", self.ucxx), ("ucxx._lib", self.lib),
                             ("ucxx._lib.libucxx", self.libucxx), ("ucxx._lib.arr", self.arr)):
            monkeypatch.setitem(sys.modules, name, module)
        for name in ("UCX_CM_USE_ALL_DEVICES", "UCX_TLS", "UCX_NET_DEVICES"):
            monkeypatch.setenv(name, os.environ.get(name, "test"))


def _wait_for(predicate, timeout_s=2.0):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return predicate()


def _live_transport(bridge_module, **kwargs):
    from dora_isaac_sim_ucx.transport import UcxTransport

    return UcxTransport(
        num_joints=27, drain_camera=False, drain_imu=True,
        extra_camera_tags=tuple(bridge_module.CAMERA_TAGS.values()), settle_s=0,
        connect_timeout_s=1.0, connect_retry_s=0.01, **kwargs,
    )


def _script_isaac(fake, bridge_module, control_port, camera_port):
    from dora_isaac_sim_ucx.wire_codec import TAG_JOINT_STATE, encode_joint_state

    head = bridge_module.CAMERA_TAGS["head_rgb"]
    pixels = bytes(range(256)) * 3600  # 640 x 480 x 3
    fake.payloads[control_port] = {TAG_JOINT_STATE: [encode_joint_state(np.zeros(27), np.zeros(27), 1_000)]}
    meta = (FIXTURES / "image_meta.bin").read_bytes()
    fake.payloads.setdefault(camera_port, {})[head] = [meta, pixels]
    return head, pixels


def test_camera_port_gets_its_own_worker_and_endpoint(bridge_module, monkeypatch):
    from dora_isaac_sim_ucx.wire_codec import TAG_IMU, TAG_JOINT_COMMAND, TAG_JOINT_STATE, TAG_TIME

    fake = FakeUcx()
    fake.install(monkeypatch)
    head, pixels = _script_isaac(fake, bridge_module, 50008, 50009)
    transport = _live_transport(bridge_module, port=50008, camera_port=50009)
    transport.start()
    try:
        assert _wait_for(lambda: transport._latest_cameras.get(head) is not None)
        frame = transport.pop_tagged_camera_frame(head)
    finally:
        transport.close()

    control, camera = fake.endpoints[50008], fake.endpoints[50009]
    assert control.worker is not camera.worker and len(fake.workers) == 2
    # Joint state, clock, IMU and the command replies stay on the control endpoint ...
    assert set(control.recv_tags) == {TAG_JOINT_STATE, TAG_TIME, TAG_IMU}
    assert set(control.send_tags) == {TAG_JOINT_COMMAND}
    # ... and every image receive (metadata and tensor) goes to the camera endpoint.
    assert set(camera.recv_tags) == set(bridge_module.CAMERA_TAGS.values())
    assert camera.recv_tags.count(head) == 3  # metadata, tensor, next metadata
    assert camera.send_tags == []
    assert (frame.width, frame.height, frame.encoding) == (640, 480, "rgb8")
    assert frame.data == pixels
    assert control.closed and camera.closed
    assert all(worker.cancelled and not worker.progress for worker in fake.workers)


def test_without_camera_port_images_share_the_control_endpoint(bridge_module, monkeypatch):
    fake = FakeUcx()
    fake.install(monkeypatch)
    head, pixels = _script_isaac(fake, bridge_module, 50008, 50008)
    transport = _live_transport(bridge_module, port=50008)
    transport.start()
    try:
        assert _wait_for(lambda: transport._latest_cameras.get(head) is not None)
        assert transport.pop_tagged_camera_frame(head).data == pixels
    finally:
        transport.close()
    assert list(fake.endpoints) == [50008] and len(fake.workers) == 1
    assert set(bridge_module.CAMERA_TAGS.values()) <= set(fake.endpoints[50008].recv_tags)


@pytest.mark.parametrize("camera_port", [50009, None], ids=["split", "shared"])
def test_close_keeps_posted_buffers_alive_until_the_progress_threads_stop(
    bridge_module, monkeypatch, camera_port,
):
    fake = FakeUcx()
    fake.install(monkeypatch)
    head, _ = _script_isaac(fake, bridge_module, 50008, camera_port or 50008)
    transport = _live_transport(bridge_module, port=50008, camera_port=camera_port)
    transport.start()
    assert _wait_for(lambda: transport._latest_cameras.get(head) is not None)
    posted = [ref for endpoint in fake.endpoints.values() for ref, request in endpoint.posted
              if not request.completed]
    assert len(posted) >= 3 + len(bridge_module.CAMERA_TAGS)  # JointState, Time, IMU and each camera
    transport.close()
    # Freed only after the workers stopped progressing (the shutdown SIGSEGV was a use-after-free).
    assert [worker.freed_while_posted for worker in fake.workers] == [0] * len(fake.workers)
    gc.collect()
    assert all(ref() is None for ref in posted)


def test_camera_endpoint_disconnect_is_a_fault(bridge_module, monkeypatch):
    fake = FakeUcx()
    fake.install(monkeypatch)
    _script_isaac(fake, bridge_module, 50008, 50009)
    transport = _live_transport(bridge_module, port=50008, camera_port=50009)
    transport.start()
    try:
        fake.endpoints[50009].alive = False
        assert _wait_for(lambda: transport.fault_reason() is not None)
        assert "camera" in transport.fault_reason()
        # The pump has returned, but the workers still run: its buffers must still be held.
        assert _wait_for(lambda: not transport._thread.is_alive())
        assert transport._pump_refs is not None
    finally:
        transport.close()
    assert transport._pump_refs is None


def test_unreachable_camera_port_fails_start_and_closes_both(bridge_module, monkeypatch):
    fake = FakeUcx(refuse_ports={50009})
    fake.install(monkeypatch)
    _script_isaac(fake, bridge_module, 50008, 50009)
    transport = _live_transport(bridge_module, port=50008, camera_port=50009)
    transport.connect_timeout_s = 0.05
    with pytest.raises(ConnectionError, match="camera.*50009"):
        transport.start()
    assert fake.endpoints[50008].closed
    assert all(not worker.progress for worker in fake.workers)


def test_camera_port_must_differ_from_the_control_port(bridge_module):
    with pytest.raises(ValueError, match="camera"):
        _live_transport(bridge_module, port=50008, camera_port=50008)


@pytest.fixture
def no_port_env(monkeypatch):
    monkeypatch.delenv("ISAAC_UCX_PORT", raising=False)
    monkeypatch.delenv("ISAAC_UCX_CAMERA_PORT", raising=False)
    return monkeypatch


def test_bridge_camera_port_defaults_to_the_port_after_the_control_port(bridge_module, no_port_env):
    args = bridge_module.parse_args(["--backend", "ucx"])
    assert (args.port, args.camera_port) == (50008, 50009)
    args = bridge_module.parse_args(["--backend", "ucx", "--port", "50100"])
    assert (args.port, args.camera_port) == (50100, 50101)
    no_port_env.setenv("ISAAC_UCX_PORT", "50200")
    assert bridge_module.parse_args([]).camera_port == 50201


def test_bridge_camera_port_from_env_or_flag(bridge_module, no_port_env):
    no_port_env.setenv("ISAAC_UCX_CAMERA_PORT", "50300")
    assert bridge_module.parse_args([]).camera_port == 50300
    assert bridge_module.parse_args(["--camera-port", "50400"]).camera_port == 50400


def test_bridge_rejects_camera_port_equal_to_control_port(bridge_module, no_port_env, capsys):
    with pytest.raises(SystemExit):
        bridge_module.parse_args(["--port", "50008", "--camera-port", "50008"])
    assert "--camera-port" in capsys.readouterr().err


def test_bridge_live_transport_connects_cameras_on_the_camera_port(bridge_module, no_port_env):
    args = bridge_module.parse_args(["--backend", "ucx", "--host", "10.0.0.2"])
    transport = bridge_module.ucx_transport(args, MAP)
    assert (transport.host, transport.port, transport.camera_port) == ("10.0.0.2", 50008, 50009)
    assert transport.num_joints == len(MAP["ucx_joint_names"])
    assert set(transport._camera_tags) == set(bridge_module.CAMERA_TAGS.values())
    assert transport.drain_imu


# ------------------------------------------------------------------ stop on Grip release (design §4.8)
#
# The real bridge on its fake sim, a fake monotonic clock and a backend that keeps every set_command with two
# times: the decide time (the clock when the write entered the backend: nothing moves the clock between a tick's
# start and its write) and the return time (the clock after it; later only when a test makes that write slow).
# Every case is judged on those writes and on robot_status(), as the driver's tests are
# (unitree-g1-dora-node tests/test_rnc1_release_stop.py, whose helpers and checks these follow).

MS = 1_000_000
TICK_MS = 20
LEFT, RIGHT, ARMS = slice(13, 18), slice(18, 23), slice(13, 23)
A = rs.DECEL_RAD_S2
EPS = 2e-6  # float32 targets
BOOT = "boot-1"
ABSENT = object()


class Write(NamedTuple):
    pose: np.ndarray  # the 27 wire values: the 23 body joints (canonical order in the fake), then the fingers
    decide_ns: int
    return_ns: int


class Rig:
    """The fake sim with a recording backend; ``delays_ms`` maps a write's index to the time spent inside it."""

    def __init__(self):
        self.clock = Clock()
        self.sim = g1_bridge.G1FakeSim(mono_ns=self.clock)
        self.log: list[Write] = []
        self.delays_ms: dict[int, float] = {}
        self.latched_at = None
        self.last_capture = -1
        set_command = self.sim.transport.set_command

        def recorded(value):
            decide = self.clock.ns
            self.clock.ns += round(self.delays_ms.get(len(self.log), 0) * MS)
            set_command(value)
            self.log.append(Write(np.array(value, dtype=float), decide, self.clock.ns))

        self.sim.transport.set_command = recorded
        self.sim.tick()  # the first write: the measured pose

    def advance(self, ms):
        self.clock.ns += round(ms * MS)

    def tick(self, gap_ms=0.0):
        self.advance(gap_ms)
        self.sim.tick()

    @property
    def status(self):
        return self.sim.robot_status()


def frame(rig, target=None, *, clutch=(1, 1), seq=(0, 0), gen=5, scope="B", boot=BOOT, age_ms=0, tracking="OK"):
    """One action_joint frame received now, its keys as dora gives them (lists); ``ABSENT`` leaves a key out. A
    fresh frame at the clock reading of the last one comes 1 ms later, so that its capture is newer, as xr's are."""
    if age_ms == 0 and rig.clock.ns <= rig.last_capture:
        rig.advance(1)
    capture = rig.clock.ns - round(age_ms * MS)
    rig.last_capture = max(capture, rig.last_capture)
    metadata = {
        "source_id": "test_xr", "calibration_id": "test", "tracking_state": tracking,
        "capture_monotonic_ns": capture, "capture_utc_ns": capture + 1_700_000_000_000_000_000,
    }
    for name, value in (
        ("clutch", clutch), ("release_seq", seq), ("forward_gen", gen), ("forward_scope", scope),
        ("forward_boot", boot),
    ):
        if value is not ABSENT:
            metadata[name] = list(value) if isinstance(value, tuple) else value
    target = here(rig) if target is None else target
    return rig.sim.action_joint(np.asarray(target, dtype=np.float32), metadata)


def here(rig):
    """The command written last as the 25-value stream (grippers open, where the fake starts)."""
    target = np.zeros(25)
    target[:23] = rig.log[-1].pose[:23]
    return target


def arms(rig):
    return rig.status["arms"]


def states(rig):
    return [arm["state"] for arm in arms(rig)]


def status_counts(rig):
    limits = rig.status["limits"]
    return {name: limits[f"release_{name}"] for name in ("stops", "refusals", "malformed", "stale")}


def engaged(rig, *, ticks=3, **keys):
    """Both arms engaged where they are: the session is `on`, both arms FOLLOW."""
    for _ in range(ticks):
        rig.advance(TICK_MS)
        assert frame(rig, **keys)
        rig.tick()
    assert rig.status["release_mode"] == "on" and states(rig) == ["follow", "follow"], rig.status
    return rig


def drive(rig, v, ticks=3, *, lag=(4,), right=None, **keys):
    """Follow with the left arm's joints at ``v`` rad/s, one 20 ms tick per frame: the ``lag`` joints chase a
    target far ahead at the 4 rad/s limit, the others land on targets ``v`` x 20 ms ahead."""
    v = np.asarray(v, dtype=float)
    for _ in range(ticks):
        rig.advance(TICK_MS)
        target = here(rig)
        target[LEFT] += v * TICK_MS / 1000
        for joint in lag:
            target[13 + joint] += np.sign(v[joint]) * 1.0
        if right is not None:
            target[RIGHT] += right
        frame(rig, target, **keys)
        rig.tick()
    return rig


def release(rig, *, seq=(1, 0), clutch=(0, 1), phase_ms=7.0, target=None, **keys):
    """The left arm's release frame ``phase_ms`` after now: returns its receipt time, the latch T_L. The writes
    from ``rig.latched_at`` on are the ones after it."""
    rig.advance(phase_ms)
    rig.latched_at = len(rig.log)
    frame(rig, target, clutch=clutch, seq=seq, **keys)
    return rig.clock.ns


def released_ticks(rig, ticks, *, seq=(1, 0), frames=True, gap_ms=TICK_MS, **keys):
    """Ticks after a release; each gets a frame first in which the released left arm's target is far away (the
    bridge must not look at it) and the right arm holds."""
    for _ in range(ticks):
        rig.advance(gap_ms)
        if frames:
            target = here(rig)
            target[LEFT] += 0.5
            frame(rig, target, clutch=(0, 1), seq=seq, **keys)
        rig.tick()


def held_rig(*, seq=1, **keys):
    """The left arm followed at 4 rad/s, was released and is HELD (scope B, generation 5 unless ``keys`` say)."""
    rig = engaged(Rig(), **keys)
    drive(rig, [0, 0, 0, 0, 4], 2, **keys)
    release(rig, seq=(seq, 0), **keys)
    released_ticks(rig, 8, seq=(seq, 0), **keys)
    assert states(rig)[0] == "held", arms(rig)
    held = np.array(arms(rig)[0]["held"])
    np.testing.assert_array_equal(here(rig)[LEFT], held)
    return rig, held


def assert_left_at(writes, held):
    assert writes, "expected writes"
    for write in writes:
        np.testing.assert_array_equal(write.pose[LEFT], held)


# -- following, by time


@pytest.mark.parametrize("keys", ["on", "none"])
def test_follow_is_time_limited(keys):
    """§4.8: each step <= 4 rad/s x min(dt, 20 ms), dt since the last set_command; dt = 0 moves nothing."""
    session = {} if keys == "on" else {
        "clutch": ABSENT, "seq": ABSENT, "gen": ABSENT, "scope": ABSENT, "boot": ABSENT,
    }
    rig = Rig()
    far = here(rig)
    far[12:23] += 2.0
    far[23:] = 1.0
    for gap_ms, steps in ((5, 12), (20, 6), (50, 2)):
        for _ in range(steps):
            rig.advance(gap_ms)
            assert frame(rig, far, **session)
            rig.tick()
        for before, after in itertools.pairwise(rig.log[-steps:]):
            step = np.abs(after.pose[12:23] - before.pose[12:23])
            dt_s = min(after.decide_ns - before.return_ns, 20 * MS) / 1e9
            assert np.all(step <= 4.0 * dt_s + EPS), (gap_ms, step)
            assert np.all(step >= 4.0 * dt_s - EPS), (gap_ms, step)  # and it does follow at the full rate
            assert (after.return_ns - before.return_ns) / 1e9 * 4.0 >= step.max() - EPS
    rig.advance(TICK_MS)
    assert frame(rig, far, **session)
    rig.tick()
    index = len(rig.log)
    rig.tick()  # dt = 0: the command does not change (it may be sent again)
    rig.tick()
    for write in rig.log[index:]:
        np.testing.assert_array_equal(write.pose, rig.log[index - 1].pose)
    assert rig.status["release_mode"] == ("on" if keys == "on" else "legacy")


# -- the law, on the writes (same law, same checks as the driver)


def check_writes(rig, latch, *, arm=LEFT, stop=None):
    """G1–G4 (§4.3) on the writes of one released arm, and its published stop against them."""
    log = rig.log
    pre, post = log[:rig.latched_at], log[rig.latched_at:]
    stop = arms(rig)[0]["stop"] if stop is None else stop
    budget = min(pre[-1].decide_ns - pre[-2].return_ns, 20 * MS)
    v0 = (pre[-1].pose[arm] - pre[-2].pose[arm]) / (budget / 1e9)
    if pre[-1].return_ns < latch - rs.V0_MAX_AGE_NS:
        v0 = np.zeros(5)
    V = np.abs(v0).max()
    assert stop["latch_ns"] == latch and stop["v0_max"] == pytest.approx(V, abs=1e-3)
    held_ns = stop["held_ns"]
    assert held_ns is not None and stop["end"] is not None
    start = pre[-1].pose[arm]
    prev, prev_decide, prev_return, prev_plan = pre[-1].pose[arm], pre[-1].decide_ns, pre[-1].return_ns, np.abs(v0)
    moving = []
    for w in post:
        step = w.pose[arm] - prev
        s = 0.0 if V == 0 else max(0.0, 1 - A * (w.decide_ns - latch) / 1e9 / V)
        plan = s * np.abs(v0)
        if np.abs(step).max() > EPS:
            moving.append(w)
            assert w.decide_ns <= held_ns, "G2: no motion after HELD"
            assert w.decide_ns - prev_decide <= rs.GAP_NS, "G2: no motion after a gap"
            assert (w.decide_ns - latch) * A < V * 1e9, "G1: decided before T_L + V/A"
            assert np.all(step * np.sign(v0) >= -EPS), "only along v0"
            dt = (w.return_ns - prev_return) / 1e9
            assert np.all(np.abs(step) <= plan * dt + EPS), "G4: actual rate <= this step's plan"
            assert np.all(np.abs(step) <= prev_plan * dt + EPS), "G4: <= the last step's plan"
        assert np.all(plan <= prev_plan + 1e-12)
        prev, prev_decide, prev_return, prev_plan = w.pose[arm], w.decide_ns, w.return_ns, plan
    total = np.abs(post[-1].pose[arm] - start) if post else np.zeros(5)
    assert np.all(total <= np.abs(v0) * V / (2 * A) + EPS), "G3"
    in_stop = [w for w in post if w.decide_ns <= held_ns]
    assert stop["max_return_ms"] == pytest.approx(max(w.return_ns - w.decide_ns for w in in_stop) / 1e6)
    if moving:
        assert (stop["last_move_decide_ns"], stop["last_move_return_ns"]) == (
            moving[-1].decide_ns, moving[-1].return_ns,
        )
    else:
        assert stop["last_move_decide_ns"] is None
    poses = [pre[-1].pose[arm], *[w.pose[arm] for w in post]]
    zero = [w for w, a, b in zip(post, poses, poses[1:]) if w.decide_ns >= held_ns and np.abs(b - a).max() <= EPS]
    assert stop["first_zero_return_ns"] == (zero[0].return_ns if zero else None)
    assert any(w.decide_ns == held_ns for w in post)
    return v0, moving


def _s42():
    rng = random.Random(42)
    return [(TICK_MS, 0.0)] + [(rng.choice([0, 1, 3, 8, 12, 20, 20, 25, 35, 45]), 0.0) for _ in range(14)]


def _s44():
    rng = random.Random(44)
    return [(TICK_MS, rng.randint(1, 19) if rng.random() < 0.35 else 0.0) for _ in range(15)]


SCHEDULES = {
    "normal": [(TICK_MS, 0.0)] * 6,
    "dense_after_a_stall": [(65, 0.0)] + [(5, 0.0)] * 5,
    "s42": _s42(),  # random intervals, a zero one among them (b = 0)
    "s44": _s44(),  # 20 ms ticks, a third of the writes 1-19 ms slow inside the backend
}


def _case_one_joint():
    return drive(engaged(Rig()), [0, 0, 0, 0, 4], 3), "rest"


def _case_five_joints():
    return drive(engaged(Rig()), [4, 1, 0.3, -2, 0.5], 3, lag=(0,)), "rest"


def _case_all_five_lead():
    return drive(engaged(Rig()), [4, -4, 4, -4, 4], 2, lag=range(5)), "rest"


def _case_target_reverses():
    """The fourth joint's last target turned back onto the command: it stops at once, the first decelerates."""
    rig = drive(engaged(Rig()), [4, 0, 0, -2, 0], 2, lag=(0,))
    rig.advance(TICK_MS)
    target = here(rig)
    target[13] += 1.0
    target[16] += 0.01
    frame(rig, target)
    rig.tick()
    return rig, "rest"


def _case_target():
    """The last target 0.02 rad ahead: the arm stops on it."""
    rig = drive(engaged(Rig()), [0, 0, 0, 0, 4], 2)
    rig.advance(TICK_MS)
    target = here(rig)
    target[17] += 0.1
    frame(rig, target)
    rig.tick()
    return rig, "target"


def _case_joint_limit():
    """0.04 rad short of the wrist's limit, its target beyond: the law's step crosses the limit, the guard cuts it
    and the arm holds whole there (R29), as on the driver."""
    rig = engaged(Rig())
    limit = MAP["limits_rad"][17][1]
    while here(rig)[17] < limit - 0.12 - 1e-9:
        rig.advance(TICK_MS)
        target = here(rig)
        target[17] = limit - 0.12
        frame(rig, target)
        rig.tick()
    return drive(rig, [0, 0, 0, 0, 4], 1), "limit"


CASES = {
    "one_joint": _case_one_joint, "five_joints": _case_five_joints, "all_five_lead": _case_all_five_lead,
    "target_reverses": _case_target_reverses, "target": _case_target, "joint_limit": _case_joint_limit,
}


def run_schedule(rig, schedule, *, phase_ms=7.0, frames=True, more=30):
    """Release the left arm ``phase_ms`` after the last write, then tick by ``schedule`` (gap from the last
    write's return, in-write delay), then every 20 ms until it is HELD. Returns T_L."""
    phase_ms = min(phase_ms, schedule[0][0] - 1)
    latch = release(rig, phase_ms=phase_ms)
    for i, (gap, delay) in enumerate([*schedule, *[(TICK_MS, 0.0)] * more]):
        if states(rig)[0] == "held" and i >= len(schedule):
            break
        if delay:
            rig.delays_ms[len(rig.log)] = delay
        rig.advance(gap - (phase_ms if i == 0 else 0))
        if frames:
            target = here(rig)
            target[LEFT] += 0.5
            frame(rig, target, clutch=(0, 1), seq=(1, 0))
        rig.tick()
    return latch


@pytest.mark.parametrize("schedule", SCHEDULES)
@pytest.mark.parametrize("case", CASES)
def test_release_stop_matches_driver_law(case, schedule):
    """G1–G4 on the writes, as the driver: the same module, the same law, the same checks."""
    rig, end = CASES[case]()
    latch = run_schedule(rig, SCHEDULES[schedule])
    assert states(rig) == ["held", "follow"], arms(rig)
    v0, moving = check_writes(rig, latch)
    stop = arms(rig)[0]["stop"]
    assert (stop["session"], stop["boot"], stop["gen"], stop["arm"], stop["seq"], stop["cause"]) == (
        "B", BOOT, 5, "left", 1, "seq",
    )
    if schedule == "normal":
        assert stop["end"] == end
        assert moving  # it did decelerate before it held
    elif schedule == "dense_after_a_stall":
        assert stop["end"] == "gap" and not moving  # the first decide 65 ms after the last: held where it is
    else:
        assert stop["end"] in {end, "rest", "gap"}
    if end == "target" and stop["end"] == "target":
        assert moving[-1].decide_ns == stop["held_ns"]  # the HELD write lands on the target
    if case == "five_joints":
        np.testing.assert_allclose(v0, [4, 1, 0.3, -2, 0.5], atol=1e-4)
    if case == "all_five_lead":
        np.testing.assert_allclose(v0, [4, -4, 4, -4, 4], rtol=1e-5)
        post = rig.log[rig.latched_at - 1:]
        for before, after in itertools.pairwise(post):
            step = after.pose[LEFT] - before.pose[LEFT]
            if np.abs(step).max() > EPS:
                times = step / v0  # one shared scale: every joint the same time at its own latch velocity
                assert np.all(times > 0) and times.max() - times.min() < 1e-8, times
    if case == "joint_limit":
        assert all(w.pose[17] <= MAP["limits_rad"][17][1] for w in rig.log)
    if case in ("target_reverses", "five_joints"):
        post = [w for w in rig.log if w.decide_ns >= latch]
        for joint in (1, 2, 3, 4) if case == "five_joints" else (3,):  # on their targets: they never move
            assert len({float(w.pose[13 + joint]) for w in post}) <= 1
    # HELD is not an estop: the actions go on, the right arm still follows
    assert rig.status["state"] == "RUNNING"


def test_release_stop_edges_match_driver_law():
    # V = 0: the last write before the latch did not move the arm (dt = 0): HELD at the first tick, nothing moves
    rig = drive(engaged(Rig()), [0, 0, 0, 0, 4], 2)
    rig.tick()  # a write that holds
    latch = release(rig)
    index = len(rig.log)
    released_ticks(rig, 1)
    stop = arms(rig)[0]["stop"]
    assert (states(rig)[0], stop["end"], stop["held_ns"], stop["v0_max"]) == ("held", "v0", latch + 20 * MS, 0.0)
    assert_left_at(rig.log[index - 1:], here(rig)[LEFT])
    # v0 is 0 when the last write returned more than 40 ms before the latch
    rig = drive(engaged(Rig()), [0, 0, 0, 0, 4], 2)
    release(rig, phase_ms=41)
    index = len(rig.log)
    released_ticks(rig, 1, gap_ms=1)
    stop = arms(rig)[0]["stop"]
    assert (states(rig)[0], stop["end"], stop["v0_max"]) == ("held", "v0", 0.0)
    assert_left_at(rig.log[index - 1:], here(rig)[LEFT])
    # a gap: the first decide 61 ms after the last write's decide holds where it is
    rig = drive(engaged(Rig()), [0, 0, 0, 0, 4], 2)
    latch = release(rig, phase_ms=7)
    index = len(rig.log)
    released_ticks(rig, 1, gap_ms=54)
    stop = arms(rig)[0]["stop"]
    assert (states(rig)[0], stop["end"], stop["v0_max"]) == ("held", "gap", pytest.approx(4.0))
    assert_left_at(rig.log[index - 1:], here(rig)[LEFT])
    check_writes(rig, latch)
    # b = 0: two ticks read the same clock: the second step is zero and the arm is still STOPPING
    rig = drive(engaged(Rig()), [0, 0, 0, 0, 4], 2)
    latch = release(rig)
    released_ticks(rig, 1, gap_ms=13)
    rig.tick()
    assert states(rig)[0] == "stopping"
    np.testing.assert_array_equal(rig.log[-1].pose, rig.log[-2].pose)
    assert arms(rig)[0]["stop"]["first_zero_return_ns"] is None
    released_ticks(rig, 8)
    check_writes(rig, latch)
    # the joint samples stopped: a stopping arm holds at once at its last command
    rig = drive(engaged(Rig()), [0, 0, 0, 0, 4], 2)
    release(rig)
    released_ticks(rig, 1, gap_ms=13)
    index = len(rig.log)
    rig.sim.transport.latest_sample = lambda: None
    rig.tick(TICK_MS)
    stop = arms(rig)[0]["stop"]
    assert (states(rig)[0], stop["end"], stop["held_ns"]) == ("held", "dropout", rig.clock.ns)
    # the last command again, written at HELD (the driver's hold_during_dropout): the stop's first zero write
    assert len(rig.log) == index + 1
    np.testing.assert_array_equal(rig.log[-1].pose, rig.log[-2].pose)
    assert rig.log[-1].decide_ns == stop["held_ns"] and stop["first_zero_return_ns"] == rig.log[-1].return_ns


def test_a_joint_past_its_limit_holds_the_whole_arm():
    """Two joints lead at 4 rad/s; the wrist 0.03 rad short of its limit with its target beyond it. The followed
    target is kept unclipped (the clip is the write's guard), so the first stopping step that crosses the limit
    is cut there and the whole arm holds (``limit``, R29): the shoulder does not decelerate on alone."""
    rig = engaged(Rig())
    limit = MAP["limits_rad"][17][1]
    while here(rig)[17] < limit - 0.03 - 1e-9:
        rig.advance(TICK_MS)
        target = here(rig)
        target[17] = limit - 0.03
        frame(rig, target)
        rig.tick()
    rig.advance(TICK_MS)
    target = here(rig)
    target[13] += 1.0
    target[17] += 1.0
    frame(rig, target)
    rig.tick()
    assert here(rig)[17] == pytest.approx(limit)  # following never passes the limit
    latch = release(rig)
    released_ticks(rig, 10)
    stop = arms(rig)[0]["stop"]
    post = rig.log[rig.latched_at:]
    assert (states(rig)[0], stop["end"], stop["held_ns"]) == ("held", "limit", post[0].decide_ns)
    assert all(w.pose[17] <= limit for w in rig.log)
    for write in post:
        np.testing.assert_array_equal(write.pose[LEFT], post[0].pose[LEFT])
    # one stopping step at most (b = 20 ms, s = 0.8): the shoulder does not go on alone
    assert post[0].pose[13] - rig.log[rig.latched_at - 1].pose[13] == pytest.approx(0.8 * 4.0 * 0.020, abs=EPS)
    check_writes(rig, latch)


def test_slow_write_100ms_after_decide():
    """The spec's sample: latched at 0, a step of 0.064 rad decided at 20 ms returns at 120 ms; the next decide
    sees the 100 ms gap and holds where it is."""
    rig = drive(engaged(Rig()), [0, 0, 0, 0, 4], 3)
    rig.advance(1)  # the release frame's capture is newer than the last one
    latch = release(rig, phase_ms=0)
    for k in range(1, 9):
        if states(rig)[0] == "held":
            break
        if k == 1:
            rig.delays_ms[len(rig.log)] = 100
        rig.clock.ns = max(latch + k * TICK_MS * MS, rig.clock.ns)
        rig.tick()
    stop = arms(rig)[0]["stop"]
    first = rig.log[rig.latched_at:]
    assert first[0].decide_ns == latch + 20 * MS and first[0].return_ns == latch + 120 * MS
    assert first[0].pose[17] - rig.log[rig.latched_at - 1].pose[17] == pytest.approx(0.8 * 4.0 * 0.020, abs=1e-6)
    np.testing.assert_array_equal(first[1].pose, first[0].pose)
    relative = {
        name: (stop[f"{name}_ns"] - latch) / MS
        for name in ("last_move_decide", "last_move_return", "held", "first_zero_return")
    }
    assert relative == {"last_move_decide": 20, "last_move_return": 120, "held": 120, "first_zero_return": 120}
    assert (stop["end"], stop["max_return_ms"]) == ("gap", 100)
    check_writes(rig, latch)


# -- the two phases and holding


def test_two_phases_use_only_the_adopted_frame():
    # a stale near press cannot re-engage a HELD arm; the fresh far press that follows is REFUSED, nothing moves
    rig, held = held_rig()
    index = len(rig.log)
    near = here(rig)
    near[LEFT] += 0.05
    far = here(rig)
    far[LEFT] += 0.5
    rig.advance(TICK_MS)
    assert not frame(rig, near, clutch=(1, 1), seq=(1, 0), age_ms=150)
    rig.tick()
    assert states(rig)[0] == "held"
    rig.advance(TICK_MS)
    assert frame(rig, far, clutch=(1, 1), seq=(1, 0))
    rig.tick()
    assert states(rig)[0] == "refused" and status_counts(rig)["refusals"] == 1
    released_ticks(rig, 3)
    assert_left_at(rig.log[index:], held)
    # a stale far press cannot refuse; the fresh near press after it re-engages
    rig, held = held_rig()
    rig.advance(TICK_MS)
    assert not frame(rig, far, clutch=(1, 1), seq=(1, 0), age_ms=150)
    rig.tick()
    assert states(rig)[0] == "held"
    rig.advance(TICK_MS)
    assert frame(rig, near, clutch=(1, 1), seq=(1, 0))
    rig.tick()
    assert states(rig)[0] == "follow"
    # phase (i) runs on every frame: a release frame with tracking lost (never adopted) latches on receipt
    rig = drive(engaged(Rig()), [0, 0, 0, 0, 4], 2)
    rig.advance(7)
    latch = rig.clock.ns
    assert not frame(rig, clutch=(0, 1), seq=(1, 0), tracking="LOST")
    assert states(rig)[0] == "stopping" and arms(rig)[0]["stop"]["latch_ns"] == latch
    # and so does a stale one
    rig = drive(engaged(Rig()), [0, 0, 0, 0, 4], 2)
    rig.advance(7)
    latch = rig.clock.ns
    assert not frame(rig, clutch=(0, 1), seq=(1, 0), age_ms=150)
    assert states(rig)[0] == "stopping" and arms(rig)[0]["stop"]["latch_ns"] == latch


@pytest.mark.parametrize("fence", ["tracking_loss", "watchdog"])
def test_hold_writes_command_not_measurement(fence):
    """§4.8: holding writes the command, not the measurement. The measured left arm sags 0.03 rad below the held
    position (and the right arm 0.02 rad below its command): a hold re-reads the measured pose for the following
    right arm, as today, but the HELD left arm keeps its held position."""
    rig, held = held_rig()
    if fence == "watchdog":
        rig.advance(TICK_MS)
        assert frame(rig, clutch=(0, 1), seq=(1, 0))
        rig.tick()
    index = len(rig.log)
    measured = rig.sim.transport.position.copy()
    measured[LEFT] -= 0.03
    measured[RIGHT] -= 0.02
    rig.sim.transport.position[:] = measured
    if fence == "tracking_loss":
        rig.advance(TICK_MS)
        assert not frame(rig, clutch=(0, 1), seq=(1, 0), tracking="LOST")
    else:
        rig.tick(101)
    assert len(rig.log) > index
    assert_left_at(rig.log[index:], held)
    np.testing.assert_allclose(rig.log[index].pose[RIGHT], measured[RIGHT])
    released_ticks(rig, 3, frames=False)
    assert_left_at(rig.log[index:], held)
    # a STOPPING arm also steps on from its command, never from the measurement
    rig = drive(engaged(Rig()), [0, 0, 0, 0, 4], 3)
    latch = release(rig)
    released_ticks(rig, 1)
    command = rig.log[-1].pose[LEFT].copy()
    rig.sim.transport.position[LEFT] -= 0.03
    rig.advance(5)
    index = len(rig.log)
    assert not frame(rig, clutch=(0, 1), seq=(1, 0), tracking="LOST")
    np.testing.assert_array_equal(rig.log[index].pose[LEFT], command)
    released_ticks(rig, 8)
    assert states(rig)[0] == "held"
    check_writes(rig, latch)


def test_estop_during_stopping_ends_the_stop_dropped():
    """An estop freezes everything at the measured pose (§4.4) and retires the scope, as the driver's estop drops
    its grant: the stop ends `dropped` there and that status goes out once, before the estop's own; the scope's
    later frames never drive the arm again."""
    rig = drive(engaged(Rig()), [0, 0, 0, 0, 4], 3)
    release(rig)
    released_ticks(rig, 1)
    rig.sim.transport.position[LEFT] -= 0.01
    measured = rig.sim.transport.position[LEFT].copy()
    rig.advance(5)
    statuses = []
    g1_bridge.handle_input(
        rig.sim, "estop", pa.array(['{"reason": "operator"}']), {}, pa=pa,
        send_status=lambda status, force: statuses.append((status, force)), send_output=lambda *a, **k: None,
    )
    (dropped, forced), (current, _) = statuses
    stop = dropped["arms"][0]["stop"]
    assert forced and dropped["release_session"] == {"boot": BOOT, "scope": "B", "gen": 5}
    assert (dropped["arms"][0]["state"], stop["end"], stop["held_ns"]) == ("held", "dropped", None)
    np.testing.assert_array_equal(dropped["arms"][0]["held"], measured)
    assert (current["state"], current["release_mode"], current["release_session"], current["arms"]) == (
        "ESTOPPED", None, None, None,
    )
    assert current["limits"]["release_stops"] == 1
    index = len(rig.log)
    for _ in range(3):
        rig.tick(TICK_MS)
    assert len(rig.log) == index  # nothing is sent while estopped
    rig.sim.release("r1")
    released_ticks(rig, 3)
    assert_left_at(rig.log[index:], measured)


def test_estop_retires_the_scope():
    """After an estop and its release, no frame of the scope it stopped drives an arm, whatever its generation;
    a new Enable (a new scope) takes over and is followed."""
    rig = engaged(Rig())
    rig.sim.estop("operator")
    assert (rig.status["release_mode"], rig.status["release_session"]) == (None, None)
    rig.advance(TICK_MS)
    rig.sim.release("r1")
    start = here(rig)
    old = start.copy()
    old[ARMS] += 0.4
    stale = status_counts(rig)["stale"]
    for gen in (5, 6):
        rig.advance(TICK_MS)
        assert not frame(rig, old, gen=gen)
        rig.tick()
    assert status_counts(rig)["stale"] == stale + 2
    for write in rig.log:
        assert np.all(np.abs(write.pose[ARMS] - old[ARMS]) > 0.3)
    np.testing.assert_array_equal(rig.sim.transport.command[ARMS], start[ARMS])
    new = start.copy()
    new[ARMS] += 0.1
    rig.advance(TICK_MS)
    assert frame(rig, new, gen=7, scope="C")
    for _ in range(3):
        rig.tick()
        rig.advance(TICK_MS)
        assert frame(rig, new, gen=7, scope="C")
    rig.tick()
    assert rig.status["release_session"] == {"boot": BOOT, "scope": "C", "gen": 7}
    assert states(rig) == ["follow", "follow"]
    np.testing.assert_allclose(rig.log[-1].pose[ARMS], new[ARMS], atol=EPS)


def test_estop_ends_a_session_without_identity_too():
    """Frames without the gate's identity (an old gate): an estop ends that session as well. After the release a
    frame captured before it is never adopted (the release floor, as today; with no identity it is not told apart
    from a new one, so phase (i) may decide the new session on it, as on any such frame), and later ones follow."""
    keys = {"clutch": ABSENT, "seq": ABSENT, "gen": ABSENT, "scope": ABSENT, "boot": ABSENT}
    rig = Rig()
    rig.advance(TICK_MS)
    assert frame(rig, **keys)
    rig.tick()
    assert rig.status["release_mode"] == "legacy"
    rig.sim.estop()
    assert rig.status["release_mode"] is None
    rig.advance(TICK_MS)
    before = rig.clock.ns - 1
    rig.sim.release("r1")
    target = here(rig)
    target[ARMS] += 0.1
    rig.last_capture = -1
    rig.advance(1)
    index = len(rig.log)
    assert not rig.sim.action_joint(np.asarray(target, dtype=np.float32), {
        **Clock.action_meta(rig.clock), "capture_monotonic_ns": before,
    })
    rig.tick()
    assert rig.status["state"] == "HOLDING"  # never adopted: nothing follows it
    for write in rig.log[index - 1:]:
        np.testing.assert_array_equal(write.pose[ARMS], rig.log[index - 1].pose[ARMS])
    for _ in range(3):
        rig.advance(TICK_MS)
        assert frame(rig, target, **keys)
        rig.tick()
    assert (rig.status["release_mode"], rig.status["release_mode_reason"]) == ("legacy", "no_clutch_keys")
    np.testing.assert_allclose(rig.log[-1].pose[ARMS], target[ARMS], atol=EPS)


def test_release_right_after_a_new_sessions_first_write_has_no_v0():
    """The driver forgets the last two writes when a grant changes, so the first write of a new session is no
    step for v0: a release right after it holds where it is. From the session's second write on, v0 is real."""
    rig = drive(engaged(Rig()), [0, 0, 0, 0, 4], 2)
    rig.advance(TICK_MS)
    target = here(rig)
    target[17] += 0.6
    assert frame(rig, target, gen=6, scope="C")
    rig.tick()  # C's first write: the left arm steps 0.08 toward its target
    assert rig.log[-1].pose[17] - rig.log[-2].pose[17] == pytest.approx(0.08)
    release(rig, phase_ms=5, gen=6, scope="C")
    released_ticks(rig, 5, gen=6, scope="C")
    stop = arms(rig)[0]["stop"]
    assert (states(rig)[0], stop["end"], stop["v0_max"]) == ("held", "v0", 0.0)
    assert_left_at(rig.log[rig.latched_at:], rig.log[rig.latched_at - 1].pose[LEFT])
    # the second write of a session is a step: v0 = 4 rad/s
    rig = drive(engaged(Rig()), [0, 0, 0, 0, 4], 2)
    for _ in range(2):
        rig.advance(TICK_MS)
        target = here(rig)
        target[17] += 0.6
        assert frame(rig, target, gen=6, scope="C")
        rig.tick()
    latch = release(rig, phase_ms=5, gen=6, scope="C")
    released_ticks(rig, 8, gen=6, scope="C")
    assert arms(rig)[0]["stop"]["v0_max"] == pytest.approx(4.0)
    check_writes(rig, latch)


_INVALID = {
    "empty_source": {"source_id": ""},
    "no_source": {"source_id": ABSENT},
    "calibration_not_str": {"calibration_id": 3},
    "tracking_bogus": {"tracking_state": "bogus"},
    "utc_not_int": {"capture_utc_ns": "now"},
    "monotonic_bool": {"capture_monotonic_ns": True},
}


def _invalid_frame(rig, target, change, **keys):
    """A frame like ``frame``'s whose metadata breaks one of the driver's ``_action_valid`` rules."""
    if rig.clock.ns <= rig.last_capture:
        rig.advance(1)
    metadata = {
        "source_id": "test_xr", "calibration_id": "test", "tracking_state": "OK",
        "capture_monotonic_ns": rig.clock.ns, "capture_utc_ns": rig.clock.ns + 1_700_000_000_000_000_000,
        "clutch": [1, 1], "release_seq": [0, 0], "forward_gen": 5, "forward_scope": "B", "forward_boot": BOOT,
        **keys,
    }
    for name, value in change.items():
        if value is ABSENT:
            metadata.pop(name)
        else:
            metadata[name] = value
    return rig.sim.action_joint(np.asarray(target, dtype=np.float32), metadata)


@pytest.mark.parametrize("change", _INVALID.values(), ids=_INVALID.keys())
def test_malformed_frame_commits_nothing(change):
    """The driver's ``_action_valid`` rules come first: a frame that breaks one is never adopted, and it fixes no
    boot, starts no session and latches nothing."""
    rig = engaged(Rig())
    start = here(rig)
    far = start.copy()
    far[LEFT] += 0.4
    rig.advance(TICK_MS)
    assert not _invalid_frame(rig, far, change)
    assert not _invalid_frame(rig, far, change, clutch=[0, 0], release_seq=[1, 1])  # no latch either
    rig.tick()
    assert states(rig) == ["follow", "follow"]
    np.testing.assert_array_equal(rig.sim.transport.command[LEFT], start[LEFT])
    # a new bridge: the invalid first frame of another boot fixes nothing; the legal first frame then starts B
    rig = Rig()
    rig.advance(TICK_MS)
    assert not _invalid_frame(rig, here(rig), change, forward_boot="badboot", forward_scope="bad")
    status = rig.status
    assert (status["release_mode"], status["release_session"]) == (None, None)
    assert set(status["limits"].values()) == {0}
    rig.advance(TICK_MS)
    assert frame(rig)
    status = rig.status
    assert status["release_session"] == {"boot": BOOT, "scope": "B", "gen": 5} and status["release_mode"] == "on"
    assert set(status["limits"].values()) == {0}


# -- session identity (P3): boot, generation, scope


def test_late_old_generation_frame_keeps_held():
    """Same scope: after generation 6 started, a late engaged frame of generation 5 near the held position is
    dropped before it touches anything; a press of generation 6 re-engages."""
    rig, held = held_rig()
    rig.advance(TICK_MS)
    assert frame(rig, clutch=(0, 1), seq=(0, 0), gen=6)  # a new start: HELD stays HELD across generations
    rig.tick()
    right = arms(rig)[1]
    assert states(rig) == ["held", "held"] and (right["stop"]["cause"], right["stop"]["end"]) == ("gen", "v0")
    assert rig.status["release_session"] == {"boot": BOOT, "scope": "B", "gen": 6}
    stale = status_counts(rig)["stale"]
    index = len(rig.log)
    near = here(rig)
    near[LEFT] += 0.05
    rig.advance(TICK_MS)
    assert not frame(rig, near, clutch=(1, 1), seq=(1, 0), gen=5)
    rig.tick()
    assert states(rig)[0] == "held" and arms(rig)[0]["gen"] == 6
    assert status_counts(rig)["stale"] == stale + 1
    assert_left_at(rig.log[index:], held)
    rig.advance(TICK_MS)
    assert frame(rig, near, clutch=(1, 1), seq=(0, 0), gen=6)
    rig.tick()
    assert states(rig)[0] == "follow"


def _late_scope_a(gen_a):
    """Scope B (generation 5): the left arm is HELD. Then the first frame the bridge ever sees of scope A, engaged,
    its target 0.5 rad away on every arm joint. Returns the rig, the held position, A's target and the index of
    the first write after A's frame."""
    rig, held = held_rig()
    stale = status_counts(rig)["stale"]
    old = here(rig)
    old[ARMS] += 0.5
    index = len(rig.log)
    rig.advance(TICK_MS)
    assert not frame(rig, old, clutch=(1, 1), seq=(0, 0), gen=gen_a, scope="A")
    assert status_counts(rig)["stale"] == stale + 1
    released_ticks(rig, 3)
    released_ticks(rig, 8, frames=False)  # and the watchdog's hold after the frames stop
    return rig, held, old, index


@pytest.mark.parametrize("gen_a", [3, 5], ids=["older_gen", "same_gen"])
def test_late_first_frame_of_old_scope_keeps_b_held(gen_a):
    rig, held, _, index = _late_scope_a(gen_a)
    assert rig.status["release_session"] == {"boot": BOOT, "scope": "B", "gen": 5}
    assert rig.status["release_mode"] == "on" and states(rig)[0] == "held"
    assert_left_at(rig.log[index:], held)


def _new_scope_c(keys):
    rig, held = held_rig()
    target = here(rig)
    target[LEFT] += 0.05
    target[RIGHT] -= 0.03
    rig.advance(TICK_MS)
    assert frame(rig, target, gen=6, scope="C", **keys)
    status = rig.status
    for _ in range(3):
        rig.tick()
        rig.advance(TICK_MS)
        assert frame(rig, target, gen=6, scope="C", **keys)
    rig.tick()
    return rig, status, target


@pytest.mark.parametrize(("keys", "mode", "reason"), [
    ({}, "on", None),
    ({"clutch": ABSENT, "seq": ABSENT}, "legacy", "no_clutch_keys"),
], ids=["on", "legacy"])
def test_b_to_new_c_starts_new_session(keys, mode, reason):
    """A larger generation with another scope is a new session: both arms INIT, the mode decided again from its
    first frame; C's target is followed."""
    rig, first, target = _new_scope_c(keys)
    assert first["release_session"] == {"boot": BOOT, "scope": "C", "gen": 6}
    assert (first["release_mode"], first["release_mode_reason"]) == (mode, reason)
    assert [arm["state"] for arm in first["arms"]] == ["init", "init"]
    assert [arm["stop"] for arm in first["arms"]] == [None, None]
    assert first["limits"]["release_stops"] == 1  # B's stop is still counted
    np.testing.assert_allclose(rig.log[-1].pose[ARMS], target[ARMS], atol=EPS)
    if mode == "on":
        assert states(rig) == ["follow", "follow"]


def _refused_then_new_pending_scope():
    """Scope B is `on` and its left arm REFUSED a press 0.5 rad away (B's last target). Then scope C's first frame
    (generation 6) carries only ``clutch``: a new session, pending, and its frame dropped. Returns the rig, the held
    position, B's refused target and the index of the first write after C's frame."""
    rig, held = held_rig()
    rig.advance(TICK_MS)
    refused = here(rig)
    refused[LEFT] += 0.5
    assert frame(rig, refused, clutch=(1, 1), seq=(1, 0))
    rig.tick()
    assert states(rig)[0] == "refused"
    index = len(rig.log)
    rig.advance(5)
    assert not frame(rig, clutch=(0, 0), seq=ABSENT, gen=6, scope="C")
    status = rig.status
    assert (status["release_mode"], status["release_mode_reason"]) == ("pending", "partial_clutch_keys")
    assert status["release_session"]["scope"] == "C" and states(rig) == ["init", "init"]
    for _ in range(6):
        rig.tick(TICK_MS)
        # on every tick, written or not: zero drift from the held position (the drive holds the last command)
        np.testing.assert_array_equal(rig.sim.transport.command[LEFT], held)
        for write in rig.log[index:]:
            np.testing.assert_array_equal(write.pose[LEFT], held)
    return rig, held, refused, index


def test_new_session_never_follows_the_old_target():
    """§4.1/§5: a dropped frame leaves the arm where it was written last; a pending session does not move, least
    of all toward the previous session's target (the driver's grant change clears its pending action)."""
    rig, held, _, index = _refused_then_new_pending_scope()  # (a): checked on every tick in there
    assert rig.status["state"] == "HOLDING"
    # (b) the first valid frame of C decides `on` and its target is followed: the bridge did not just freeze
    target = here(rig)
    target[LEFT] = held + np.array([0.2, -0.1, 0.05, 0.15, -0.2])
    target[RIGHT] += 0.1
    rig.advance(TICK_MS)
    assert frame(rig, target, gen=6, scope="C")
    assert (rig.status["release_mode"], states(rig)) == ("on", ["init", "init"])
    first = len(rig.log)
    for _ in range(4):
        rig.tick()
        rig.advance(TICK_MS)
        assert frame(rig, target, gen=6, scope="C")
    rig.tick()
    assert states(rig) == ["follow", "follow"]
    steps = [w.pose[LEFT] for w in rig.log[first - 1:]]
    assert np.abs(steps[1] - steps[0]).max() == pytest.approx(0.08)  # it moves at once, at the full rate
    np.testing.assert_allclose(rig.log[-1].pose[ARMS], target[ARMS], atol=EPS)  # and reaches C's target


def test_old_target_never_written():
    rig, held, refused, index = _refused_then_new_pending_scope()
    for write in rig.log[index:]:
        assert np.all(np.abs(write.pose[LEFT] - refused[LEFT]) > 0.4), write  # B's refused target never approached
    for gen_a in (3, 5):
        rig, _, old, index = _late_scope_a(gen_a)
        rig.advance(TICK_MS)
        target = here(rig)
        target[ARMS] += 0.05
        assert frame(rig, target, gen=6, scope="C")
        for _ in range(4):
            rig.tick(TICK_MS)
            assert frame(rig, target, gen=6, scope="C")
        rig.tick()
        assert rig.status["release_session"]["scope"] == "C"
        np.testing.assert_allclose(rig.log[-1].pose[ARMS], target[ARMS], atol=EPS)  # C's target is reached
        for write in rig.log[index:]:
            assert np.all(np.abs(write.pose[ARMS] - old[ARMS]) > 0.4), write  # A's never approached


def test_foreign_boot_dropped():
    """The first frame fixes forward_boot: another boot's frames, and frames with no identity at all, are dropped
    before they touch anything and counted stale, whatever their generation or scope."""
    rig = engaged(Rig())
    index = len(rig.log)
    far = here(rig)
    far[ARMS] += 0.5
    stale = status_counts(rig)["stale"]
    for keys in (
        {"boot": "boot-2"}, {"boot": "boot-2", "gen": 9, "scope": "Z"}, {"boot": "boot-2", "seq": (1, 1)},
        {"boot": ABSENT, "gen": ABSENT, "scope": ABSENT},
    ):
        rig.advance(TICK_MS)
        assert not frame(rig, far, **keys)
        rig.advance(TICK_MS)
        assert frame(rig)
        rig.tick()
    assert status_counts(rig)["stale"] == stale + 4
    assert rig.status["release_session"] == {"boot": BOOT, "scope": "B", "gen": 5}
    assert states(rig) == ["follow", "follow"]
    for write in rig.log[index:]:
        np.testing.assert_allclose(write.pose[ARMS], rig.log[index - 1].pose[ARMS], atol=EPS)


def test_malformed_identity_is_dropped():
    rig = engaged(Rig())
    malformed = status_counts(rig)["malformed"]
    for keys in ({"gen": "5"}, {"gen": True}, {"gen": -1}, {"scope": ABSENT}, {"boot": 7}, {"boot": ABSENT}):
        rig.advance(TICK_MS)
        assert not frame(rig, clutch=(0, 0), seq=(1, 1), **keys)
    assert status_counts(rig)["malformed"] == malformed + 6
    assert states(rig) == ["follow", "follow"]


@pytest.mark.parametrize("keys", [{"gen": "6"}, {"boot": 7}, {"scope": ABSENT}], ids=["gen", "boot", "scope"])
def test_malformed_identity_while_pending_is_the_reason(keys):
    """§4.1: while pending, ``release_mode_reason`` records the latest drop, a malformed gate key included."""
    rig = Rig()
    rig.advance(TICK_MS)
    assert not frame(rig, seq=ABSENT)
    assert rig.status["release_mode_reason"] == "partial_clutch_keys"
    rig.advance(TICK_MS)
    assert not frame(rig, **keys)
    status = rig.status
    assert (status["release_mode"], status["release_mode_reason"]) == ("pending", "malformed")
    assert status["limits"]["release_malformed"] == 2


# -- status


def test_status_release_fields():
    rig = Rig()
    status = rig.status
    assert status["release_hold"] == {"version": 1, "decel_rad_s2": 40.0, "gap_ms": 60, "reengage_rad": 0.1}
    assert (status["release_mode"], status["release_mode_reason"], status["arms"], status["release_session"]) == (
        None, None, None, None,
    )
    assert status["limits"] == {
        "release_stops": 0, "release_refusals": 0, "release_malformed": 0, "release_stale": 0,
    }
    # a frame of an old gate (no identity) decides a session the gate can never match
    rig.advance(TICK_MS)
    assert frame(rig, clutch=ABSENT, seq=ABSENT, gen=ABSENT, scope=ABSENT, boot=ABSENT)
    status = rig.status
    assert (status["release_mode"], status["release_mode_reason"], status["release_session"]) == (
        "legacy", "no_clutch_keys", None,
    )
    # a pending session drops a frame with one xr key only, and stays pending
    rig = Rig()
    rig.advance(TICK_MS)
    assert not frame(rig, seq=ABSENT)
    status = rig.status
    assert (status["release_mode"], status["release_mode_reason"]) == ("pending", "partial_clutch_keys")
    assert status["release_session"] == {"boot": BOOT, "scope": "B", "gen": 5}
    assert status["limits"]["release_malformed"] == 1
    rig, held = held_rig()
    status = rig.status
    assert status["release_session"] == {"boot": BOOT, "scope": "B", "gen": 5}
    left, right = status["arms"]
    assert (left["state"], left["gen"], left["release_seq"], left["held"]) == ("held", 5, 1, list(held))
    assert right == {"state": "follow", "gen": 5, "release_seq": 0, "held": None, "stop": None}
    assert set(left["stop"]) == {
        "session", "boot", "gen", "arm", "seq", "cause", "from_state", "latch_ns", "v0_max",
        "last_move_decide_ns", "last_move_return_ns", "held_ns", "first_zero_return_ns", "end", "max_return_ms",
        "mono_to_utc_ns",
    }
    assert status["limits"]["release_stops"] == 1
    assert json.loads(json.dumps(status)) == status


def _feed_action(bridge, metadata_keys, statuses, clock, target=None):
    meta = {
        **clock.action_meta(),
        **{k: v for k, v in {
            "clutch": [1, 1], "release_seq": [0, 0], "forward_gen": 5, "forward_scope": "B", "forward_boot": BOOT,
        }.items()},
        **metadata_keys,
    }
    value = pa.array(np.zeros(25, dtype=np.float32) if target is None else target, type=pa.float32())
    g1_bridge.handle_input(
        bridge, "action_joint", value, meta, pa=pa,
        send_status=lambda status, force: statuses.append((status, force)), send_output=lambda *a, **k: None,
    )


def test_a_frame_that_changes_the_release_fields_sends_a_status_at_once():
    clock = Clock()
    bridge, statuses = g1_bridge.G1FakeSim(mono_ns=clock), []
    bridge.tick()
    clock.advance()
    _feed_action(bridge, {}, statuses, clock)
    assert statuses and statuses[-1][1] is True and statuses[-1][0]["release_mode"] == "on"
    sent = len(statuses)
    clock.advance()
    _feed_action(bridge, {}, statuses, clock)  # nothing of the release fields changed
    assert len(statuses) == sent
    clock.advance()
    _feed_action(bridge, {"forward_gen": 4}, statuses, clock)  # a counter alone never forces one
    assert len(statuses) == sent and bridge.robot_status()["limits"]["release_stale"] == 1


def test_a_stop_dropped_by_a_new_session_is_sent_once_before_it():
    """A new scope while an arm decelerates: the stop ends `dropped` and that status goes out before the new
    session's (as the driver does when a grant goes, R5)."""
    clock = Clock()
    bridge, statuses = g1_bridge.G1FakeSim(mono_ns=clock), []
    bridge.tick()
    target = np.zeros(25, dtype=np.float32)
    for _ in range(3):
        clock.advance()
        target[17] += 0.08
        _feed_action(bridge, {}, statuses, clock, target)
        bridge.tick()
    clock.advance(7)
    _feed_action(bridge, {"clutch": [0, 1], "release_seq": [1, 0]}, statuses, clock, target)
    assert statuses[-1][0]["arms"][0]["state"] == "stopping"
    sent = len(statuses)
    clock.advance(5)
    _feed_action(bridge, {"forward_gen": 6, "forward_scope": "C"}, statuses, clock, target)
    (dropped, force), (current, _) = statuses[sent:]
    assert force and dropped["release_session"]["scope"] == "B"
    assert dropped["arms"][0]["stop"]["end"] == "dropped" and dropped["arms"][0]["stop"]["held_ns"] is None
    assert current["release_session"]["scope"] == "C" and [a["state"] for a in current["arms"]] == ["init"] * 2
    assert current["limits"]["release_stops"] == dropped["limits"]["release_stops"] == 1


# R61: a frame whose identity is already known stale is dropped before its content is judged, so a malformed one
# can never hold (freeze) the current session's arms; a malformed identity is not "known stale".

_KNOWN_STALE = {
    "older_gen_other_scope": {"forward_gen": 4, "forward_scope": "A"},
    "same_gen_other_scope": {"forward_scope": "A"},
    "foreign_boot": {"forward_boot": "boot-2", "forward_gen": 9, "forward_scope": "Z"},
    "no_identity": {"forward_boot": ABSENT, "forward_gen": ABSENT, "forward_scope": ABSENT},
}
_BAD_CONTENT = {
    "tracking_bogus": {"tracking_state": "bogus"},
    "empty_source": {"source_id": ""},
    "utc_not_int": {"capture_utc_ns": "now"},
}


@pytest.mark.parametrize("bad", _BAD_CONTENT.values(), ids=_BAD_CONTENT.keys())
@pytest.mark.parametrize("stale", _KNOWN_STALE.values(), ids=_KNOWN_STALE.keys())
def test_known_stale_frame_with_bad_content_never_holds(stale, bad):
    """dorobot-review #437: B follows (j17 moving), its measurement lagging 0.03 rad behind the command; 1 ms
    later a frame of an identity already known stale arrives with bad content. It is counted stale and dropped:
    no write, no motion, still RUNNING."""
    rig = drive(engaged(Rig()), [0, 0, 0, 0, 4], 3)
    last = rig.log[-1].pose.copy()
    writes = len(rig.log)
    rig.sim.transport.position[17] -= 0.03
    stale_count = status_counts(rig)["stale"]
    before = rig.status
    rig.advance(1)
    assert not _invalid_frame(rig, here(rig), {**stale, **bad})
    status = rig.status
    assert len(rig.log) == writes and status["state"] == "RUNNING"
    assert status_counts(rig)["stale"] == stale_count + 1
    assert (status["release_session"], status["arms"]) == (before["release_session"], before["arms"])
    rig.advance(TICK_MS - 1)
    rig.tick()  # and B goes on following from its command, not from the lagging measurement
    assert rig.log[-1].pose[17] - last[17] == pytest.approx(0.08)


def test_stale_identity_or_no_session_with_bad_content():
    """The two counterexamples together. (1) A retired scope's frame with bad content, while a new scope
    follows: dropped as stale, no hold. (2) No session yet, an invalid first frame of some boot: nothing is
    committed, and the legal first frame then starts its session. (3) A malformed identity is not known stale:
    with bad content it gets the invalid frame's handling (the followers freeze), and commits nothing either."""
    rig = engaged(Rig())
    rig.sim.estop()
    rig.advance(TICK_MS)
    rig.sim.release("r1")
    for _ in range(3):
        rig.advance(TICK_MS)
        assert frame(rig, gen=6, scope="C")
        rig.tick()
    writes, stale = len(rig.log), status_counts(rig)["stale"]
    rig.advance(1)
    assert not _invalid_frame(rig, here(rig), {"tracking_state": "bogus"})  # scope B, retired by the estop
    assert (len(rig.log), rig.status["state"], status_counts(rig)["stale"]) == (writes, "RUNNING", stale + 1)
    # (2)
    fresh = Rig()
    fresh.advance(TICK_MS)
    assert not _invalid_frame(fresh, here(fresh), {"tracking_state": "bogus", "forward_boot": "badboot"})
    status = fresh.status
    assert (status["release_mode"], status["release_session"], set(status["limits"].values())) == (None, None, {0})
    fresh.advance(TICK_MS)
    assert frame(fresh) and fresh.status["release_session"] == {"boot": BOOT, "scope": "B", "gen": 5}
    assert status_counts(fresh)["stale"] == 0
    # (3)
    rig.advance(TICK_MS)
    session = rig.status["release_session"]
    assert not _invalid_frame(rig, here(rig), {"tracking_state": "bogus", "forward_gen": "4"})
    assert rig.status["state"] == "HOLDING" and rig.status["release_session"] == session
    assert status_counts(rig)["stale"] == stale + 1


# Final review M7: the bridge reads the UTC offset for each status and each frame, as the driver's rnc1.py does
# (``mono_to_utc_ns = utc() - clock()`` per status; ``capture_utc_ns`` read at capture), so a slewed clock moves
# the stops and the frames alike instead of drifting against the recorder's offset.


def test_the_utc_offset_is_read_for_each_status_and_frame():
    rig, _ = held_rig()
    offset = [1_700_000_000_000_000_000]
    rig.sim._utc_ns = lambda: rig.clock.ns + offset[0]
    for slew in (0, 15 * MS, -40 * MS):  # NTP slews the wall clock between two statuses
        offset[0] += slew
        (stop, *_) = [arm["stop"] for arm in arms(rig) if arm["stop"] is not None]
        assert stop["mono_to_utc_ns"] == offset[0]
        rig.advance(20)
        joint = rig.sim.tick()["joint_state"].metadata
        assert joint["capture_utc_ns"] - joint["capture_monotonic_ns"] == offset[0]


def test_a_moving_utc_offset_alone_never_forces_a_status():
    """Two readings of the two clocks never give the same offset; like the driver's ``_release_key``, the frame
    rule ignores the stops' ``mono_to_utc_ns`` when it asks whether the release fields changed."""
    clock, reads = Clock(), [0]

    def utc():
        reads[0] += 1  # every reading of the wall clock moves the offset by 1 ns
        return clock() + 1_700_000_000_000_000_000 + reads[0]

    bridge, statuses = g1_bridge.G1FakeSim(mono_ns=clock, utc_ns=utc), []
    bridge.tick()
    target = np.zeros(25, dtype=np.float32)
    for _ in range(3):
        clock.advance()
        target[17] += 0.08
        _feed_action(bridge, {}, statuses, clock, target)
        bridge.tick()
    clock.advance(7)
    released = {"clutch": [0, 1], "release_seq": [1, 0]}
    _feed_action(bridge, released, statuses, clock, target)
    assert statuses[-1][0]["arms"][0]["stop"] is not None
    sent = len(statuses)
    clock.advance(1)
    _feed_action(bridge, released, statuses, clock, target)  # nothing of the release fields changed
    assert len(statuses) == sent


def test_a_stop_does_not_raise_the_status_rate(monkeypatch):
    """R77 (N1): ``main()`` sends a status on a tick only when its key changed or the 200 ms period is due. With
    a HELD stop and nothing else changing, the stop's ``mono_to_utc_ns``, which moves with every reading of the
    two clocks (M7), must not change that key: consecutive ticks send no status, as the driver's rnc1.py does."""
    rig, _ = held_rig()
    rig.sim._utc_ns = time.time_ns  # the real wall clock against the rig's monotonic one: the offset moves
    sent = []

    class Node:
        def __iter__(self):
            for _ in range(5):  # 5 ticks, 20 ms apart: about 0.1 ms of real time, far within the period
                rig.advance(20)
                yield {"type": "INPUT", "id": "tick", "value": pa.array([0]), "metadata": {}}

        def send_output(self, output, value, metadata=None):
            if output == "robot_status":
                sent.append(json.loads(value[0].as_py()))

    monkeypatch.setitem(sys.modules, "dora", type(sys)("dora"))
    sys.modules["dora"].Node = Node
    monkeypatch.setattr(g1_bridge, "G1FakeSim", lambda **_: rig.sim)
    g1_bridge.main(["--backend", "fake"])
    assert all(status["arms"][0]["stop"] is not None for status in sent)
    assert len(sent) == 1, [status["arms"][0]["stop"]["mono_to_utc_ns"] for status in sent]
