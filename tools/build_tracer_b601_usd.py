#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build the unified Tracer Mini + ReBot B601-RS + D415 + D405 + RTX LiDAR Isaac Sim 6.2+ USD scene.

Run inside the NVIDIA Isaac Sim 6.2+ container:
    /isaac-sim/python.sh tools/build_tracer_b601_usd.py \
        --urdf /work/scenes/generated/urdf_bundle/tracer_b601_rs.urdf \
        --out  /work/scenes/generated/tracer_b601_ucx.usd
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path


def fnv1a_32(name: str) -> int:
    h = 0x811C9DC5
    for b in name.encode("utf-8"):
        h ^= b
        h = (h * 0x01000193) & 0xFFFFFFFF
    return h


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Import Tracer Mini + B601-RS URDF and author Isaac Sim 6.2 UCX USD scene.")
    p.add_argument("--urdf", required=True, type=Path, help="Merged tracer_b601_rs.urdf path")
    p.add_argument("--out", required=True, type=Path, help="Output USD path (.usd or .usda)")
    return p.parse_args(argv)


def _create_box(stage, path: str, size_xyz, pos_xyz, color_rgb, *, collision: bool = True):
    from pxr import Gf, UsdGeom, UsdPhysics

    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    xf = UsdGeom.XformCommonAPI(cube)
    xf.SetTranslate(Gf.Vec3d(*pos_xyz))
    xf.SetScale(Gf.Vec3f(*size_xyz))
    cube.CreateDisplayColorAttr([Gf.Vec3f(*color_rgb)])
    if collision:
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    return cube


def _build_room_environment(stage) -> None:
    from pxr import Gf, PhysxSchema, UsdGeom, UsdLux, UsdPhysics

    UsdGeom.Xform.Define(stage, "/World/Environment")

    # Lighting (bright indoor studio lighting so D415 and D405 render crisp RGB)
    dome = UsdLux.DomeLight.Define(stage, "/World/Environment/DomeLight")
    dome.CreateIntensityAttr(650.0)
    sun = UsdLux.DistantLight.Define(stage, "/World/Environment/KeyLight")
    sun.CreateIntensityAttr(1500.0)
    UsdGeom.XformCommonAPI(sun).SetRotate(Gf.Vec3f(-45.0, 25.0, 0.0))

    # Physics scene (200 Hz)
    scene = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0.0, 0.0, -1.0))
    scene.CreateGravityMagnitudeAttr(9.81)
    physx_scene = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
    physx_scene.CreateTimeStepsPerSecondAttr(200)

    # Ground slab (14m x 12m, top surface at z = 0.0)
    _create_box(stage, "/World/Environment/Floor", (14.0, 12.0, 0.10), (0.0, 0.0, -0.05), (0.55, 0.56, 0.58))

    # 4 perimeter room walls (12m x 10m interior, 3.0m tall) for 360-deg RTX LiDAR returns
    wall_c = (0.78, 0.77, 0.74)
    _create_box(stage, "/World/Environment/WallNorth", (12.4, 0.2, 3.0), (0.0, 5.1, 1.5), wall_c)
    _create_box(stage, "/World/Environment/WallSouth", (12.4, 0.2, 3.0), (0.0, -5.1, 1.5), wall_c)
    _create_box(stage, "/World/Environment/WallEast", (0.2, 10.0, 3.0), (6.1, 0.0, 1.5), wall_c)
    _create_box(stage, "/World/Environment/WallWest", (0.2, 10.0, 3.0), (-6.1, 0.0, 1.5), wall_c)

    # Navigation obstacles (pillars / crates visible to LiDAR + front D415)
    _create_box(stage, "/World/Environment/ObstacleCrateA", (0.8, 0.8, 1.2), (2.8, 1.8, 0.6), (0.62, 0.45, 0.28))
    _create_box(stage, "/World/Environment/ObstacleCrateB", (0.7, 1.2, 1.4), (-2.4, -1.6, 0.7), (0.32, 0.48, 0.62))
    _create_box(stage, "/World/Environment/ObstaclePillarC", (0.5, 0.5, 2.0), (3.2, -2.2, 1.0), (0.50, 0.52, 0.55))

    # Pick-and-place tabletop in front of robot (x=1.4m, y=0.0m, height=0.45m) with colored cubes
    _create_box(stage, "/World/Environment/WorkTable", (0.65, 1.1, 0.45), (1.45, 0.0, 0.225), (0.70, 0.62, 0.52))
    _create_box(stage, "/World/Environment/TargetRed", (0.06, 0.06, 0.06), (1.30, -0.15, 0.48), (0.85, 0.15, 0.15))
    _create_box(stage, "/World/Environment/TargetGreen", (0.06, 0.06, 0.06), (1.30, 0.00, 0.48), (0.15, 0.78, 0.22))
    _create_box(stage, "/World/Environment/TargetBlue", (0.06, 0.06, 0.06), (1.30, 0.15, 0.48), (0.15, 0.35, 0.88))


def _configure_drives_and_materials(stage, robot_root: str) -> None:
    from pxr import UsdPhysics, UsdShade

    wheel_joints = {"fl_wheel_joint", "fr_wheel_joint", "rl_wheel_joint", "rr_wheel_joint"}
    arm_base_joints = {"joint1", "joint2", "joint3"}
    arm_wrist_joints = {"joint4", "joint5", "joint6"}
    gripper_joints = {"gripper_joint1", "gripper_joint2"}

    # High-friction physics material for Tracer Mini tires
    mat_path = f"{robot_root}/WheelMaterial"
    mat = UsdShade.Material.Define(stage, mat_path)
    pmat = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    pmat.CreateStaticFrictionAttr(1.2)
    pmat.CreateDynamicFrictionAttr(1.0)
    pmat.CreateRestitutionAttr(0.0)

    for prim in stage.Traverse():
        path = prim.GetPath().pathString
        if not path.startswith(robot_root):
            continue
        name = prim.GetName()
        if name in wheel_joints:
            drive = UsdPhysics.DriveAPI.Apply(prim, "angular")
            drive.CreateTypeAttr("force")
            drive.CreateStiffnessAttr(0.0)
            drive.CreateDampingAttr(40.0)
            drive.CreateMaxForceAttr(200.0)
        elif name in arm_base_joints:
            drive = UsdPhysics.DriveAPI.Apply(prim, "angular")
            drive.CreateTypeAttr("force")
            # USD angular DriveAPI stiffness is in N*m/deg (120 N*m/deg = 6875 N*m/rad):
            # <0.001 rad gravity sag, fast crisp braking, zero high-frequency ringing at 200 Hz.
            drive.CreateStiffnessAttr(120.0)
            drive.CreateDampingAttr(6.0)
            drive.CreateMaxForceAttr(150.0)
        elif name in arm_wrist_joints:
            drive = UsdPhysics.DriveAPI.Apply(prim, "angular")
            drive.CreateTypeAttr("force")
            # Lighter wrist links (0.03-0.66 kg) stay critically damped and ringing-free at 40/2.5.
            drive.CreateStiffnessAttr(40.0)
            drive.CreateDampingAttr(2.5)
            drive.CreateMaxForceAttr(60.0)
        elif name in gripper_joints:
            drive = UsdPhysics.DriveAPI.Apply(prim, "linear")
            drive.CreateTypeAttr("force")
            drive.CreateStiffnessAttr(2000.0)
            drive.CreateDampingAttr(80.0)
            drive.CreateMaxForceAttr(100.0)


def _find_prim_by_name(stage, root_prefix: str, target_name: str) -> str | None:
    for prim in stage.Traverse():
        p = prim.GetPath().pathString
        if p.startswith(root_prefix) and prim.GetName() == target_name:
            return p
    return None


def _attach_sensors_and_ucx_graph(stage, robot_root: str) -> dict:
    import omni.graph.core as og
    from isaacsim.sensors.experimental.rtx import Lidar
    from pxr import Gf, Sdf, UsdGeom

    base_link_path = _find_prim_by_name(stage, robot_root, "base_link")
    laser_frame_path = _find_prim_by_name(stage, robot_root, "laser_frame")
    d415_path = _find_prim_by_name(stage, robot_root, "front_d415")
    d405_path = _find_prim_by_name(stage, robot_root, "wrist_d405_link")
    if not all([base_link_path, laser_frame_path, d415_path, d405_path]):
        raise RuntimeError(
            f"Missing expected links under {robot_root}: "
            f"base={base_link_path}, laser={laser_frame_path}, d415={d415_path}, d405={d405_path}"
        )

    # Locate the articulation root prim for IsaacReadJointState / IsaacArticulationController
    from pxr import UsdPhysics
    art_root = None
    for prim in stage.Traverse():
        p = prim.GetPath().pathString
        if p.startswith(robot_root) and prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            art_root = p
            break
    if art_root is None:
        art_root = base_link_path

    # USD cameras look along -Z with +Y up. Rotate (-Z -> +X, +Y -> +Z) = quat (w=0.5, x=0.5, y=-0.5, z=-0.5)
    # Verify: q * (0,0,-1) * q^-1 = (+1,0,0), q * (0,1,0) * q^-1 = (0,0,+1)
    q_cam = Gf.Quatf(0.5, 0.5, -0.5, -0.5)

    def add_camera(parent_path: str, cam_name: str, focal_mm: float = 18.0) -> str:
        cpath = f"{parent_path}/{cam_name}"
        cam = UsdGeom.Camera.Define(stage, cpath)
        cam.CreateFocalLengthAttr(focal_mm)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 50.0))
        xform = UsdGeom.Xformable(cam.GetPrim())
        xform.ClearXformOpOrder()
        xform.AddOrientOp().Set(q_cam)
        return cpath

    front_cam_path = add_camera(d415_path, "front_d415_camera", focal_mm=18.0)
    wrist_cam_path = add_camera(d405_path, "wrist_d405_camera", focal_mm=15.0)

    # RTX LiDAR under laser_frame (16-ring 360-deg 10 Hz generic rotary lidar)
    lidar_path = f"{laser_frame_path}/rtx_lidar"
    lidar_prim = stage.DefinePrim(lidar_path, "OmniLidar")
    lidar_prim.ApplyAPI("OmniSensorGenericLidarCoreAPI")
    _lidar = Lidar(lidar_path, tick_rate=10.0)

    # PhysX IMU sensor under base_link
    from isaacsim.sensors.experimental.physics import IMU

    imu_path = f"{base_link_path}/imu_sensor"
    IMU.create(imu_path)
    imu_prim = stage.GetPrimAtPath(imu_path)
    if imu_prim.IsValid():
        filt = imu_prim.GetAttribute("linearAccelerationFilterWidth")
        if filt and filt.IsValid():
            filt.Set(5)

    # Wire stock isaacsim.ucx.nodes ActionGraph
    graph_path = f"{robot_root}/ActionGraph"
    keys = og.Controller.Keys
    tag_odom = fnv1a_32("isaac.Odometry")
    tag_imu = fnv1a_32("isaac.Imu")
    tag_front_img = fnv1a_32("isaac.Image")
    tag_wrist_img = fnv1a_32("isaac.Image.wrist")

    og.Controller.edit(
        {"graph_path": graph_path, "evaluator_name": "execution"},
        {
            keys.CREATE_NODES: [
                ("on_playback_tick", "omni.graph.action.OnPlaybackTick"),
                ("sim_time", "isaacsim.core.nodes.IsaacReadSimulationTime"),
                ("read_joint_state", "isaacsim.sensors.physics.IsaacReadJointState"),
                ("ucx_pub_joint_state", "isaacsim.ucx.nodes.UCXPublishJointState"),
                ("ucx_pub_clock", "isaacsim.ucx.nodes.UCXPublishClock"),
                ("compute_odom", "isaacsim.core.nodes.IsaacComputeOdometry"),
                ("ucx_pub_odom", "isaacsim.ucx.nodes.UCXPublishOdometry"),
                ("read_imu", "isaacsim.sensors.physics.IsaacReadIMU"),
                ("ucx_pub_imu", "isaacsim.ucx.nodes.UCXPublishImu"),
                ("ucx_sub_joint_cmd", "isaacsim.ucx.nodes.UCXSubscribeJointCommand"),
                ("articulation_ctrl", "isaacsim.core.nodes.IsaacArticulationController"),
                ("rp_front", "isaacsim.core.nodes.IsaacCreateRenderProduct"),
                ("ucx_cam_front", "isaacsim.ucx.nodes.UCXCameraHelper"),
                ("rp_wrist", "isaacsim.core.nodes.IsaacCreateRenderProduct"),
                ("ucx_cam_wrist", "isaacsim.ucx.nodes.UCXCameraHelper"),
            ],
            keys.SET_VALUES: [
                ("read_joint_state.inputs:prim", [Sdf.Path(art_root)]),
                ("articulation_ctrl.inputs:targetPrim", [Sdf.Path(art_root)]),
                ("compute_odom.inputs:chassisPrim", [Sdf.Path(base_link_path)]),
                ("read_imu.inputs:imuPrim", [Sdf.Path(imu_path)]),
                ("ucx_pub_joint_state.inputs:timeoutMs", 4294967295),
                ("ucx_pub_clock.inputs:timeoutMs", 4294967295),
                ("ucx_pub_odom.inputs:tag", tag_odom),
                ("ucx_pub_odom.inputs:timeoutMs", 4294967295),
                ("ucx_pub_imu.inputs:tag", tag_imu),
                ("ucx_pub_imu.inputs:frameId", "base_link"),
                ("ucx_pub_imu.inputs:timeoutMs", 4294967295),
                ("ucx_sub_joint_cmd.inputs:timeoutMs", 4294967295),
                ("rp_front.inputs:cameraPrim", [Sdf.Path(front_cam_path)]),
                ("rp_front.inputs:width", 640),
                ("rp_front.inputs:height", 480),
                ("rp_front.inputs:enabled", True),
                ("ucx_cam_front.inputs:sendCudaBuffer", True),
                ("ucx_cam_front.inputs:tag", tag_front_img),
                ("ucx_cam_front.inputs:resetSimulationTimeOnStop", True),
                ("ucx_cam_front.inputs:useSystemTime", False),
                ("rp_wrist.inputs:cameraPrim", [Sdf.Path(wrist_cam_path)]),
                ("rp_wrist.inputs:width", 640),
                ("rp_wrist.inputs:height", 480),
                ("rp_wrist.inputs:enabled", True),
                ("ucx_cam_wrist.inputs:sendCudaBuffer", True),
                ("ucx_cam_wrist.inputs:tag", tag_wrist_img),
                ("ucx_cam_wrist.inputs:resetSimulationTimeOnStop", True),
                ("ucx_cam_wrist.inputs:useSystemTime", False),
            ],
            keys.CONNECT: [
                # Sequential control/telemetry chain
                ("on_playback_tick.outputs:tick", "read_joint_state.inputs:execIn"),
                ("read_joint_state.outputs:execOut", "ucx_pub_joint_state.inputs:execIn"),
                ("ucx_pub_joint_state.outputs:execOut", "ucx_pub_clock.inputs:execIn"),
                ("ucx_pub_clock.outputs:execOut", "compute_odom.inputs:execIn"),
                ("compute_odom.outputs:execOut", "ucx_pub_odom.inputs:execIn"),
                ("ucx_pub_odom.outputs:execOut", "read_imu.inputs:execIn"),
                ("read_imu.outputs:execOut", "ucx_pub_imu.inputs:execIn"),
                ("ucx_pub_imu.outputs:execOut", "ucx_sub_joint_cmd.inputs:execIn"),
                ("ucx_sub_joint_cmd.outputs:execOut", "articulation_ctrl.inputs:execIn"),
                # Joint state & command data
                ("read_joint_state.outputs:jointPositions", "ucx_pub_joint_state.inputs:jointPositions"),
                ("read_joint_state.outputs:jointVelocities", "ucx_pub_joint_state.inputs:jointVelocities"),
                ("read_joint_state.outputs:jointEfforts", "ucx_pub_joint_state.inputs:jointEfforts"),
                ("read_joint_state.outputs:jointNames", "articulation_ctrl.inputs:jointNames"),
                ("sim_time.outputs:simulationTime", "ucx_pub_joint_state.inputs:timeStamp"),
                ("sim_time.outputs:simulationTime", "ucx_pub_clock.inputs:timeStamp"),
                ("sim_time.outputs:simulationTime", "ucx_pub_odom.inputs:timeStamp"),
                ("sim_time.outputs:simulationTime", "ucx_pub_imu.inputs:timeStamp"),
                # Odometry data (OgnUCXPublishOdometry expects world-frame velocity and rotates to body frame)
                ("compute_odom.outputs:position", "ucx_pub_odom.inputs:position"),
                ("compute_odom.outputs:orientation", "ucx_pub_odom.inputs:orientation"),
                ("compute_odom.outputs:globalLinearVelocity", "ucx_pub_odom.inputs:linearVelocity"),
                ("compute_odom.outputs:angularVelocity", "ucx_pub_odom.inputs:angularVelocity"),
                # IMU data
                ("read_imu.outputs:orientation", "ucx_pub_imu.inputs:orientation"),
                ("read_imu.outputs:angVel", "ucx_pub_imu.inputs:angularVelocity"),
                ("read_imu.outputs:linAcc", "ucx_pub_imu.inputs:linearAcceleration"),
                # Joint command -> articulation controller
                ("ucx_sub_joint_cmd.outputs:positionCommand", "articulation_ctrl.inputs:positionCommand"),
                ("ucx_sub_joint_cmd.outputs:velocityCommand", "articulation_ctrl.inputs:velocityCommand"),
                ("ucx_sub_joint_cmd.outputs:effortCommand", "articulation_ctrl.inputs:effortCommand"),
                # Cameras
                ("on_playback_tick.outputs:tick", "rp_front.inputs:execIn"),
                ("rp_front.outputs:execOut", "ucx_cam_front.inputs:execIn"),
                ("rp_front.outputs:renderProductPath", "ucx_cam_front.inputs:renderProductPath"),
                ("on_playback_tick.outputs:tick", "rp_wrist.inputs:execIn"),
                ("rp_wrist.outputs:execOut", "ucx_cam_wrist.inputs:execIn"),
                ("rp_wrist.outputs:renderProductPath", "ucx_cam_wrist.inputs:renderProductPath"),
            ],
        },
    )

    return {
        "robot_root": robot_root,
        "articulation_root": art_root,
        "base_link": base_link_path,
        "laser_frame": laser_frame_path,
        "rtx_lidar": lidar_path,
        "front_d415": d415_path,
        "front_d415_camera": front_cam_path,
        "wrist_d405_link": d405_path,
        "wrist_d405_camera": wrist_cam_path,
        "imu_sensor": imu_path,
        "tags": {
            "joint_state": hex(fnv1a_32("isaac.JointState")),
            "joint_command": hex(fnv1a_32("isaac.JointCommand")),
            "time": hex(fnv1a_32("isaac.Time")),
            "odometry": hex(tag_odom),
            "imu": hex(tag_imu),
            "front_image": hex(tag_front_img),
            "wrist_image": hex(tag_wrist_img),
        },
    }


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    urdf_path = args.urdf.resolve()
    out_path = args.out.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Avoid passing our CLI args to Kit
    saved_argv = sys.argv
    sys.argv = [sys.argv[0]]
    from isaacsim import SimulationApp

    sim_app = SimulationApp(
        {
            "headless": True,
            "extra_args": [
                "--enable", "isaacsim.asset.importer.urdf",
                "--enable", "isaacsim.ucx.nodes",
                "--enable", "isaacsim.sensors.experimental.rtx",
                "--enable", "isaacsim.sensors.physics",
            ],
        }
    )
    sys.argv = saved_argv

    try:
        import omni.usd
        from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig
        from isaacsim.core.experimental.utils import app as app_utils
        from isaacsim.core.simulation_manager import SimulationManager
        from pxr import Gf, UsdGeom

        # 1. Convert merged URDF into an intermediate USD asset via Isaac Sim 6.2 URDFImporter
        urdf_out_dir = out_path.parent / "urdf_imported"
        urdf_out_dir.mkdir(parents=True, exist_ok=True)
        import_config = URDFImporterConfig(
            urdf_path=str(urdf_path),
            usd_path=str(urdf_out_dir),
            merge_fixed_joints=False,
            merge_mesh=False,
            collision_type="Convex Hull",
            allow_self_collision=False,
            fix_base=False,
            run_asset_transformer=False,
            run_multi_physics_conversion=True,
        )
        importer = URDFImporter(import_config)
        imported_usd = importer.import_urdf()
        print(f"Converted URDF to USD: {imported_usd}", flush=True)

        # 2. Compose the full room + robot scene referencing the imported robot USD
        omni.usd.get_context().new_stage()
        omni.usd.get_context().save_as_stage(str(out_path))
        stage = omni.usd.get_context().get_stage()
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        stage.SetStartTimeCode(0)
        stage.SetEndTimeCode(1000000)

        _build_room_environment(stage)

        robot_root = "/World/TracerB601"
        robot_prim = UsdGeom.Xform.Define(stage, robot_root).GetPrim()
        rel_ref = Path(imported_usd).resolve().relative_to(out_path.parent.resolve())
        robot_prim.GetReferences().AddReference(f"./{rel_ref.as_posix()}")
        # Lift robot slightly so wheel bottoms rest cleanly on z=0
        UsdGeom.XformCommonAPI(robot_prim).SetTranslate(Gf.Vec3d(0.0, 0.0, 0.005))
        print(f"Referenced robot at prim: {robot_root} (ref ./{rel_ref.as_posix()})", flush=True)

        _configure_drives_and_materials(stage, robot_root)
        meta = _attach_sensors_and_ucx_graph(stage, robot_root)

        # Save stage BEFORE stepping so initial poses stay clean
        stage.GetRootLayer().Save()
        print(f"Saved USD scene: {out_path}", flush=True)

        # Step once (with ActionGraph disabled) to query exact PhysX articulation DOF order!
        import omni.graph.core as og

        g = og.get_graph_by_path(f"{robot_root}/ActionGraph")
        if g is not None and g.is_valid():
            g.set_disabled(True)

        app_utils.play()
        SimulationManager.step(steps=1)

        from isaacsim.core.prims import SingleArticulation

        art = SingleArticulation(prim_path=meta["articulation_root"])
        art.initialize()
        dof_names = list(art.dof_names or [])
        meta["dof_names"] = dof_names
        print(f"PhysX articulation DOF order ({len(dof_names)}): {dof_names}", flush=True)
        app_utils.stop()

        meta_path = out_path.with_suffix(".meta.json")
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote scene metadata: {meta_path}", flush=True)
    finally:
        sim_app.close()


if __name__ == "__main__":
    main()
