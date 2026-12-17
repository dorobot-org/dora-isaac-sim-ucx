# SPDX-License-Identifier: Apache-2.0
import importlib.util
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
BUILDER = ROOT / "tools" / "build_g1_23_dex1_usd.py"
LAUNCHER = ROOT / "tools" / "run_g1_shelf_sim.sh"
FLOW = ROOT / "examples" / "dataflow-g1-23-dex1-isaac-record.yml"
CAMERAS = ["head_rgb", "left_wrist_rgb", "right_wrist_rgb"]


@pytest.fixture(scope="module")
def builder():
    """Import the scene builder without Isaac Sim (its Isaac imports are function-local)."""
    tools = str(ROOT / "tools")
    sys.path.insert(0, tools)
    try:
        spec = importlib.util.spec_from_file_location("g1_shelf_builder_under_test", BUILDER)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(tools)
    return module


class FakeClock:
    """Wall clock for the pacer: sleeping advances it exactly, work advances it on demand."""

    def __init__(self):
        self.now = 100.0
        self.sleeps = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        assert seconds > 0
        self.sleeps.append(seconds)
        self.now += seconds

    def work(self, seconds):
        self.now += seconds


def test_physics_runs_on_cpu_with_fabric_at_120_hz(builder):
    calls = []

    class Sim:
        def set_physics_dt(self, dt):
            calls.append(("dt", dt))

        def set_device(self, device):
            calls.append(("device", device))

        def enable_fabric(self, enabled):
            calls.append(("fabric", enabled))

    builder.configure_physics(Sim())
    assert calls == [("dt", pytest.approx(1 / 120)), ("device", "cpu"), ("fabric", True)]


def test_physics_scene_itself_is_authored_for_120_hz_cpu_dynamics(builder):
    # Authored on the stage, so every play of it runs on the CPU: also the play right after
    # build() in --build-and-play (the launcher default), not only scenes SimulationManager tracks.
    calls = []

    class SceneApi:
        def __getattr__(self, name):
            return lambda value: calls.append((name, value))

    builder.author_physics_scene(SceneApi())
    assert calls == [
        ("CreateTimeStepsPerSecondAttr", 120),
        ("CreateEnableGPUDynamicsAttr", False),
        ("CreateBroadphaseTypeAttr", "MBP"),
    ]


def test_physics_summary_reports_what_the_frame_loop_runs_with(builder):
    class Sim:
        get_device = staticmethod(lambda: "cpu")
        is_fabric_enabled = staticmethod(lambda: True)
        get_physics_dt = staticmethod(lambda: 1 / 120)

    class Attribute:
        def __init__(self, value):
            self.value = value

        def __bool__(self):
            return self.value is not None

        def Get(self):
            return self.value

    class Scene:
        values = {"physxScene:enableGPUDynamics": False, "physxScene:broadphaseType": "MBP"}

        def GetAttribute(self, name):
            return Attribute(self.values.get(name))

    settings = {"/physics/updateToUsd": False, "/physics/suppressReadback": False}
    line = builder.physics_summary(Sim(), Scene(), settings.get)
    assert line == (
        "G1 physics: device=cpu fabric=True gpu_dynamics=False broadphase=MBP "
        "update_to_usd=False suppress_readback=False dt=1/120"
    )
    Scene.values = {}
    assert "gpu_dynamics=None broadphase=None" in builder.physics_summary(Sim(), Scene(), settings.get)


def test_one_frame_is_four_120_hz_steps_and_one_30_hz_wall_period(builder):
    assert builder.PHYSICS_HZ == 120 and builder.RENDER_HZ == 30
    assert builder.STEPS_PER_FRAME == 4
    # One frame advances exactly the sim time the pacer gives it in wall time: RTF 1.0.
    assert builder.STEPS_PER_FRAME / builder.PHYSICS_HZ == pytest.approx(1 / builder.RENDER_HZ)


def test_pacer_holds_a_fast_loop_to_the_period_without_drift(builder):
    clock = FakeClock()
    pacer = builder.WallClockPacer(1 / 30, clock=clock, sleep=clock.sleep)
    start = clock()
    pacer.start()
    for _ in range(300):
        clock.work(0.024)
        pacer.wait()
    assert clock() - start == pytest.approx(10.0)
    assert clock.sleeps == pytest.approx([1 / 30 - 0.024] * 300)


def test_pacer_catches_up_a_late_frame_within_one_period(builder):
    clock = FakeClock()
    pacer = builder.WallClockPacer(1 / 30, clock=clock, sleep=clock.sleep)
    start = clock()
    pacer.start()
    for work in (0.040, 0.020, 0.020, 0.020):  # 6.7 ms late, then on time
        clock.work(work)
        pacer.wait()
    # The late frame does not sleep; the next one sleeps less, so 4 frames still take 4 periods.
    assert clock.sleeps == pytest.approx([2 / 30 - 0.060, 1 / 30 - 0.020, 1 / 30 - 0.020])
    assert clock() - start == pytest.approx(4 / 30)


def test_pacer_drops_the_backlog_after_a_stall_instead_of_bursting(builder):
    clock = FakeClock()
    pacer = builder.WallClockPacer(1 / 30, clock=clock, sleep=clock.sleep)
    pacer.start()
    clock.work(0.200)  # a stall of several periods (e.g. first RTX frame, shader compile)
    pacer.wait()
    assert clock.sleeps == []
    resumed = clock()
    for _ in range(3):
        clock.work(0.010)
        pacer.wait()
    # Every frame after the stall is paced to a full period; none run back to back.
    assert clock.sleeps == pytest.approx([1 / 30 - 0.010] * 3)
    assert clock() - resumed == pytest.approx(3 / 30)


def test_frame_loop_steps_four_physics_steps_then_renders_once_per_paced_frame(builder):
    clock = FakeClock()
    pacer = builder.WallClockPacer(1 / 30, clock=clock, sleep=clock.sleep)
    events = []

    def step(steps):
        events.append(("step", steps))
        clock.work(0.006)

    def render():
        events.append(("render", None))
        clock.work(0.023)

    start = clock()
    frames = builder.run_frames(lambda: True, step, render, pacer, max_frames=30)
    assert frames == 30
    assert events == [("step", 4), ("render", None)] * 30
    # 29 paced periods plus the last frame's own work: the loop is held to 30 Hz wall clock.
    assert clock() - start == pytest.approx(29 / 30 + 0.029)


def test_frame_loop_stops_when_the_bridge_disconnects(builder):
    clock = FakeClock()
    pacer = builder.WallClockPacer(1 / 30, clock=clock, sleep=clock.sleep)
    connected = iter([True, True, False])
    frames = builder.run_frames(lambda: next(connected), lambda steps: None, lambda: None, pacer)
    assert frames == 2


def test_dry_run_specs_the_articulation_and_shelf_without_isaac(tmp_path):
    assert BUILDER.is_file()
    out = tmp_path / "shelf.usda"
    result = subprocess.run(
        [sys.executable, str(BUILDER), "--dry-run", "--out", str(out)],
        check=True, capture_output=True, text=True,
    )
    spec = json.loads(result.stdout)
    assert not out.exists()
    assert spec["fixed_base"] is True
    assert spec["robot_source"] == "procedural"
    assert spec["dora_joint_count"] == 25
    assert spec["timestamp_clock"] == "utc"
    assert len(spec["ucx_joint_names"]) == 27
    assert list(spec["cameras"]) == CAMERAS
    # The procedural wrist shell extends 37.5 mm ahead of the link origin.
    for name in CAMERAS[1:]:
        assert spec["cameras"][name]["xyz_m"][0] > 0.0375
    assert spec["imu"]["layout"] == ["quat[4]", "gyro[3]", "accel[3]"]
    shelf = spec["shelf"]
    assert len(shelf["deck_top_z_m"]) >= 2
    assert 0.3 < shelf["center_x_m"] < 0.85
    for bottle in spec["bottles"]:
        x, y, z = bottle["center_m"]
        assert bottle["mass_kg"] > 0 and bottle["dynamic"]
        assert abs(x - shelf["center_x_m"]) < shelf["depth_m"] / 2
        assert abs(y) < shelf["width_m"] / 2
        assert z - bottle["height_m"] / 2 == pytest.approx(shelf["deck_top_z_m"][0])
    assert len(spec["bottles"]) >= 2
    assert spec["handover"]["center_m"][0] < shelf["center_x_m"]


def test_dry_run_rejects_missing_explicit_urdf(tmp_path):
    assert BUILDER.is_file()
    result = subprocess.run(
        [sys.executable, str(BUILDER), "--dry-run", "--urdf", str(tmp_path / "missing.urdf")],
        capture_output=True, text=True,
    )
    assert result.returncode == 2
    assert "URDF file" in result.stderr


def test_dora_recording_flow_wires_frozen_ports():
    assert FLOW.is_file()
    nodes = {node["id"]: node for node in yaml.safe_load(FLOW.read_text())["nodes"]}
    bridge = nodes["isaac_g1"]
    xr = nodes["xr_teleop"]
    recorder = nodes["recorder"]
    streams = {"joint_state", "imu_state", *(f"image_{name}" for name in CAMERAS)}
    assert set(bridge["outputs"]) == {*streams, "robot_status"}
    assert bridge["inputs"]["action_joint"] == "robot_gate/action_joint"
    assert bridge["inputs"]["xr_gesture"] == "xr_teleop/xr_gesture"
    assert "--source mock" in xr["args"]
    for name in streams:
        assert recorder["inputs"][name.removeprefix("image_")] == f"isaac_g1/{name}"
    assert "--action-definition gate_forwarded" in recorder["args"]
    assert recorder["inputs"]["action_joint"] == "robot_gate/action_joint"
    assert recorder["inputs"]["intent_joint"] == "xr_teleop/action_joint"
    for name in ("action_joint", "xr_pose_keypoints", "xr_gesture", "tracking_status"):
        assert name in xr["outputs"]
    for name in ("xr_pose_keypoints", "xr_gesture", "tracking_status"):
        assert recorder["inputs"][name] == f"xr_teleop/{name}"


def test_launcher_is_executable_and_supports_dry_run():
    assert LAUNCHER.is_file() and os.access(LAUNCHER, os.X_OK)
    subprocess.run(["bash", "-n", str(LAUNCHER)], check=True)
    result = subprocess.run([str(LAUNCHER), "--dry-run"], check=True, capture_output=True, text=True)
    assert json.loads(result.stdout)["dora_joint_count"] == 25
    help_result = subprocess.run([str(LAUNCHER), "--help"], check=True, capture_output=True, text=True)
    assert "--gui" in help_result.stdout
    assert "--camera-port" in help_result.stdout


def test_launcher_passes_both_ucx_ports_into_the_container():
    text = LAUNCHER.read_text()
    assert "--env ISAAC_UCX_PORT " in text
    assert "--env ISAAC_UCX_CAMERA_PORT " in text


def test_camera_helpers_get_the_camera_port_and_other_ucx_nodes_the_control_port(builder):
    ucx = "isaacsim.ucx.nodes."
    assert builder.ucx_port_for(ucx + "UCXCameraHelper", 50008, 50009) == 50009
    for node in ("UCXPublishJointState", "UCXPublishClock", "UCXPublishImu", "UCXSubscribeJointCommand"):
        assert builder.ucx_port_for(ucx + node, 50008, 50009) == 50008
    for node_type in ("omni.graph.action.OnPlaybackTick", "isaacsim.core.nodes.IsaacCreateRenderProduct", ""):
        assert builder.ucx_port_for(node_type, 50008, 50009) is None


@pytest.fixture
def no_port_env(monkeypatch):
    monkeypatch.delenv("ISAAC_UCX_PORT", raising=False)
    monkeypatch.delenv("ISAAC_UCX_CAMERA_PORT", raising=False)
    return monkeypatch


def test_builder_camera_port_defaults_to_the_port_after_the_control_port(builder, no_port_env):
    args = builder.parse_args([])
    assert (args.port, args.camera_port) == (50008, 50009)
    args = builder.parse_args(["--play", "--port", "50100"])
    assert (args.port, args.camera_port) == (50100, 50101)
    no_port_env.setenv("ISAAC_UCX_PORT", "50200")
    assert builder.parse_args([]).camera_port == 50201


def test_builder_camera_port_from_env_or_flag(builder, no_port_env):
    no_port_env.setenv("ISAAC_UCX_CAMERA_PORT", "50300")
    assert builder.parse_args([]).camera_port == 50300
    assert builder.parse_args(["--camera-port", "50400"]).camera_port == 50400


def test_builder_rejects_camera_port_equal_to_control_port(builder, no_port_env, capsys):
    with pytest.raises(SystemExit):
        builder.parse_args(["--port", "50008", "--camera-port", "50008"])
    assert "--camera-port" in capsys.readouterr().err


def wrist_follow_metrics(grip_open, grip_closed, arm_moved, *, changed=40, dark=60):
    """Compare three frames of one wrist camera; returns (finger pixels, fingers kept, rest changed).

    grip_open -> grip_closed: arm still, gripper closing. Pixels that turn dark are its fingers.
    grip_closed -> arm_moved: gripper still, arm moving. A camera that follows its link keeps the
    fingers on the same pixels while the rest of the view changes; a camera stuck at its initial
    pose sees the fingers move away; a frozen image changes nowhere.
    """
    grip_open, grip_closed, arm_moved = (
        np.asarray(frame, dtype=np.int16).reshape(480, 640, 3) for frame in (grip_open, grip_closed, arm_moved)
    )
    fingers = (np.abs(grip_closed - grip_open).max(axis=2) > changed) & (grip_closed.mean(axis=2) < dark)
    moved = np.abs(arm_moved - grip_closed).max(axis=2) > changed
    kept = float(1 - moved[fingers].mean()) if fingers.any() else 0.0
    return int(fingers.sum()), kept, float(moved[~fingers].mean())


def assert_wrist_follows(grip_open, grip_closed, arm_moved):
    fingers, kept, rest = wrist_follow_metrics(grip_open, grip_closed, arm_moved)
    assert fingers >= 200, f"gripper fingers not found in the wrist view ({fingers} px)"
    assert kept >= 0.8, f"fingers moved in the wrist view: camera does not follow its link (kept {kept:.3f})"
    assert rest >= 0.02, f"wrist view did not change while the arm moved (changed {rest:.3f})"


def _wrist_frame(shift=0, fingers=((240, 300), (520, 580))):
    """Synthetic wrist view: textured scene (shifted as the camera turns) and two dark fingertips."""
    y, x = np.mgrid[0:480, 0:640]
    scene = (110 + 70 * np.sin((x + shift) / 9.0) * np.cos(y / 13.0)).astype(np.uint8)
    frame = np.repeat(scene[..., None], 3, axis=2)
    for left, right in fingers:
        frame[420:, left:right] = 12
    return frame.reshape(-1)


def test_wrist_check_passes_when_the_camera_follows_its_link():
    grip_open, grip_closed = _wrist_frame(), _wrist_frame(fingers=((280, 340), (480, 540)))
    arm_moved = _wrist_frame(shift=40, fingers=((280, 340), (480, 540)))
    fingers, kept, rest = wrist_follow_metrics(grip_open, grip_closed, arm_moved)
    assert fingers >= 200 and kept > 0.95 and rest > 0.3
    assert_wrist_follows(grip_open, grip_closed, arm_moved)


def test_wrist_check_fails_for_a_camera_stuck_at_its_initial_pose():
    grip_open, grip_closed = _wrist_frame(), _wrist_frame(fingers=((280, 340), (480, 540)))
    # The scene stays put and the raised hand carries the fingers out of the view.
    arm_moved = _wrist_frame(fingers=())
    with pytest.raises(AssertionError, match="does not follow its link"):
        assert_wrist_follows(grip_open, grip_closed, arm_moved)


def test_wrist_check_fails_for_a_frozen_image_or_unseen_fingers():
    grip_open, grip_closed = _wrist_frame(), _wrist_frame(fingers=((280, 340), (480, 540)))
    with pytest.raises(AssertionError, match="did not change"):
        assert_wrist_follows(grip_open, grip_closed, grip_closed)
    with pytest.raises(AssertionError, match="fingers not found"):
        assert_wrist_follows(grip_open, grip_open, _wrist_frame(shift=40))


@pytest.mark.skipif(
    os.environ.get("G1_RUN_LIVE_SMOKE") != "1",
    reason="set G1_RUN_LIVE_SMOKE=1 to exercise the local RTX Isaac Sim runtime",
)
def test_live_isaac_build_and_stream(pytestconfig):
    from dora_isaac_sim_ucx.g1_23_dex1_bridge import CAMERA_TAGS, G1IsaacBridge
    from dora_isaac_sim_ucx.transport import UcxTransport

    # Keep generated files under the checkout so the launcher can mount them in Docker.
    cache = pytestconfig.cache.mkdir("g1-live")
    with tempfile.TemporaryDirectory(dir=cache, prefix="g1-live-") as directory:
        output = Path(directory) / "shelf.usda"
        if os.environ.get("G1_LIVE_SMOKE_PORT"):
            port = int(os.environ["G1_LIVE_SMOKE_PORT"])
            camera_port = port + 1
        else:
            with socket.socket() as sock, socket.socket() as camera_sock:
                sock.bind(("127.0.0.1", 0))
                camera_sock.bind(("127.0.0.1", 0))
                port, camera_port = sock.getsockname()[1], camera_sock.getsockname()[1]
        log = Path(directory) / "isaac.log"
        transport = UcxTransport(
            port=port, camera_port=camera_port, num_joints=27, drain_camera=False, drain_imu=True,
            extra_camera_tags=tuple(CAMERA_TAGS.values()), connect_timeout_s=15, settle_s=0,
        )
        with log.open("w", encoding="utf-8") as stream:
            runtime = subprocess.Popen(
                [str(LAUNCHER), "--build-and-play", "--out", str(output),
                 "--port", str(port), "--camera-port", str(camera_port)],
                stdout=stream, stderr=subprocess.STDOUT,
            )
        try:
            deadline = time.monotonic() + 150
            while "G1 shelf ready" not in log.read_text(errors="replace"):
                assert runtime.poll() is None, log.read_text(errors="replace")[-6000:]
                assert time.monotonic() < deadline, log.read_text(errors="replace")[-6000:]
                time.sleep(0.25)
            assert output.is_file()
            spec = json.loads(output.with_suffix(".meta.json").read_text())
            assert spec["ucx_action_graph"]
            assert set(spec["physx_dof_names"]) == set(spec["ucx_joint_names"])

            transport.start()
            bridge = G1IsaacBridge(
                transport, physx_dof_names=spec["physx_dof_names"], producer_wall_time=True,
            )
            first = bridge.tick()["joint_state"].value
            streams, history = {}, []

            def drive(target, until=lambda: True, frames=0, timeout_s=60.0):
                """Command target every tick until until() holds and each camera sent `frames` more frames."""
                counted = None
                deadline = time.monotonic() + timeout_s
                while time.monotonic() < deadline:
                    bridge.action_joint(target, {
                        "source_id": "live-smoke", "tracking_state": "OK", "calibration_id": "test",
                        "capture_monotonic_ns": time.monotonic_ns(), "capture_utc_ns": time.time_ns(),
                    })
                    new = bridge.tick()
                    streams.update(new)
                    if "joint_state" in new:
                        history.append((time.monotonic(), new["joint_state"].value))
                    if counted is None and "joint_state" in streams and until():
                        counted = dict.fromkeys(CAMERAS, 0)
                    if counted is not None:
                        for name in CAMERAS:
                            counted[name] += name in new
                        if min(counted.values()) >= frames:
                            return
                    time.sleep(0.02)
                pytest.fail(
                    f"no progress in {timeout_s:.0f} s (condition met: {counted is not None}, new frames: {counted})\n"
                    + log.read_text(errors="replace")[-3000:]
                )

            def joint(index):
                return streams["joint_state"].value[index]

            def settled(index, window_s=0.3, tolerance=0.003):
                now = time.monotonic()
                recent = [value[index] for stamp, value in history if now - stamp <= window_s]
                return history[0][0] < now - window_s and len(recent) >= 5 and np.ptp(recent) < tolerance

            # 1. Hold still until each camera sent about 1 s of frames: the first path-traced frames
            #    are noisy, and on a cold RTX cache the first frame can take minutes.
            drive(first, frames=30, timeout_s=480)
            grip_open = streams["left_wrist_rgb"].value
            # 2. Arm still, close the left gripper (index 23) until it stops: its fingers turn up as
            #    the pixels that turn dark.
            target = first.copy()
            target[23] = 0.75
            drive(target, until=lambda: joint(23) > first[23] + 0.1 and settled(23), frames=10)
            grip_closed = streams["left_wrist_rgb"].value
            # 3. Gripper still, raise the left arm (shoulder pitch, index 13). Physics runs in Fabric
            #    (no USD write-back): the wrist camera must still follow its link.
            target[13] -= 0.25
            drive(target, until=lambda: joint(13) < first[13] - 0.1, frames=5)
            arm_moved = streams["left_wrist_rgb"].value

            assert set(streams) == {"joint_state", "imu_state", *CAMERAS}, log.read_text(errors="replace")[-6000:]
            last = streams["joint_state"].value
            assert last[13] < first[13] - 0.07
            assert last[23] > first[23] + 0.1
            np.testing.assert_allclose(last[:12], first[:12], atol=0.015)
            imu = streams["imu_state"].value
            assert imu.shape == (10,) and np.isfinite(imu).all()
            for stream in streams.values():
                assert 0 <= time.time_ns() - stream.metadata["capture_utc_ns"] < 5_000_000_000
            for name in CAMERAS:
                assert streams[name].value.size == 640 * 480 * 3
                assert np.ptp(streams[name].value) > 0
            assert_wrist_follows(grip_open, grip_closed, arm_moved)
        finally:
            transport.close()
            try:
                runtime.wait(timeout=10)
            except subprocess.TimeoutExpired:
                runtime.terminate()
                runtime.wait(timeout=15)
