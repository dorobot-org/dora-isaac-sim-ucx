# SPDX-License-Identifier: Apache-2.0
import gc
import importlib.util
import os
from pathlib import Path
import sys
import time
import weakref

import numpy as np
import pyarrow as pa
import pytest
import yaml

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
    assert set(status) == {"state", "estop_reason", "estop_id", "release_id", "fault", "ts_ns"}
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
