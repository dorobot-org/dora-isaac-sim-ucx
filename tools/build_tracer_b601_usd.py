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


def _create_box(
    stage,
    path: str,
    size_xyz,
    pos_xyz,
    color_rgb,
    *,
    collision: bool = True,
    dynamic_mass: float | None = None,
    physics_material=None,
):
    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, UsdShade

    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    xf = UsdGeom.XformCommonAPI(cube)
    xf.SetTranslate(Gf.Vec3d(*pos_xyz))
    xf.SetScale(Gf.Vec3f(*size_xyz))
    cube.CreateDisplayColorAttr([Gf.Vec3f(*color_rgb)])
    prim = cube.GetPrim()
    if collision:
        UsdPhysics.CollisionAPI.Apply(prim)
    if dynamic_mass is not None:
        UsdPhysics.RigidBodyAPI.Apply(prim)
        mass_api = UsdPhysics.MassAPI.Apply(prim)
        mass_api.CreateMassAttr(float(dynamic_mass))
        rb_physx = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
        rb_physx.CreateLinearDampingAttr(0.25)
        rb_physx.CreateAngularDampingAttr(0.5)
        rb_physx.CreateSolverPositionIterationCountAttr(16)
        rb_physx.CreateSolverVelocityIterationCountAttr(4)
    if physics_material is not None:
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(
            physics_material, UsdShade.Tokens.strongerThanDescendants, "physics"
        )
    return cube


def _make_physics_material(
    stage,
    path: str,
    *,
    static_friction: float,
    dynamic_friction: float,
    restitution: float = 0.0,
    friction_combine: str = "average",
    restitution_combine: str = "min",
):
    from pxr import PhysxSchema, UsdPhysics, UsdShade

    mat = UsdShade.Material.Define(stage, path)
    pmat = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    pmat.CreateStaticFrictionAttr(float(static_friction))
    pmat.CreateDynamicFrictionAttr(float(dynamic_friction))
    pmat.CreateRestitutionAttr(float(restitution))
    px = PhysxSchema.PhysxMaterialAPI.Apply(mat.GetPrim())
    px.CreateFrictionCombineModeAttr(friction_combine)
    px.CreateRestitutionCombineModeAttr(restitution_combine)
    return mat


def _build_room_environment(stage) -> dict:
    from pxr import Gf, PhysxSchema, UsdGeom, UsdLux, UsdPhysics

    UsdGeom.Xform.Define(stage, "/World/Environment")

    # Lighting (bright indoor studio lighting so D415, D405, and Overview render crisp RGB)
    dome = UsdLux.DomeLight.Define(stage, "/World/Environment/DomeLight")
    dome.CreateIntensityAttr(700.0)
    sun = UsdLux.DistantLight.Define(stage, "/World/Environment/KeyLight")
    sun.CreateIntensityAttr(1600.0)
    UsdGeom.XformCommonAPI(sun).SetRotate(Gf.Vec3f(-48.0, 28.0, 0.0))

    # Physics scene (200 Hz, stabilized zero-bounce contact solver)
    scene = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0.0, 0.0, -1.0))
    scene.CreateGravityMagnitudeAttr(9.81)
    physx_scene = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
    physx_scene.CreateTimeStepsPerSecondAttr(200)
    physx_scene.CreateEnableStabilizationAttr(True)
    physx_scene.CreateBounceThresholdAttr(10.0)

    floor_mat = _make_physics_material(
        stage,
        "/World/Environment/FloorMaterial",
        static_friction=1.2,
        dynamic_friction=1.0,
        restitution=0.0,
        friction_combine="average",
        restitution_combine="min",
    )
    grip_mat = _make_physics_material(
        stage,
        "/World/Environment/GripMaterial",
        static_friction=2.2,
        dynamic_friction=2.0,
        restitution=0.0,
        friction_combine="max",
        restitution_combine="min",
    )

    # Thick ground slab (14m x 12m x 0.50m, top surface at exact z = 0.0)
    _create_box(
        stage,
        "/World/Environment/Floor",
        (14.0, 12.0, 0.50),
        (0.0, 0.0, -0.25),
        (0.42, 0.44, 0.47),
        physics_material=floor_mat,
    )

    # 4 perimeter room walls (12m x 10m interior, 3.0m tall) for 360-deg RTX LiDAR returns
    wall_c = (0.76, 0.77, 0.79)
    _create_box(stage, "/World/Environment/WallNorth", (12.4, 0.2, 3.0), (0.0, 5.1, 1.5), wall_c)
    _create_box(stage, "/World/Environment/WallSouth", (12.4, 0.2, 3.0), (0.0, -5.1, 1.5), wall_c)
    _create_box(stage, "/World/Environment/WallEast", (0.2, 10.0, 3.0), (6.1, 0.0, 1.5), wall_c)
    _create_box(stage, "/World/Environment/WallWest", (0.2, 10.0, 3.0), (-6.1, 0.0, 1.5), wall_c)

    # Navigation obstacles (pillars / crates visible to LiDAR + front D415)
    _create_box(stage, "/World/Environment/ObstacleCrateA", (0.8, 0.8, 1.2), (2.8, 1.8, 0.6), (0.56, 0.40, 0.24))
    _create_box(stage, "/World/Environment/ObstacleCrateB", (0.7, 1.2, 1.4), (-2.4, -1.6, 0.7), (0.28, 0.42, 0.56))
    _create_box(stage, "/World/Environment/ObstaclePillarC", (0.5, 0.5, 2.0), (3.2, -2.2, 1.0), (0.48, 0.50, 0.54))

    # Realistic 4-legged dark-slate workbench in front of robot (top surface at exact z = 0.450 m)
    UsdGeom.Xform.Define(stage, "/World/Environment/WorkTable")
    _create_box(
        stage,
        "/World/Environment/WorkTable/TableTop",
        (0.65, 1.10, 0.04),
        (1.45, 0.0, 0.43),
        (0.24, 0.26, 0.30),
        physics_material=floor_mat,
    )
    leg_c = (0.14, 0.15, 0.18)
    for tag, lx, ly in (
        ("LegFL", 1.16, -0.50),
        ("LegFR", 1.16, 0.50),
        ("LegRL", 1.74, -0.50),
        ("LegRR", 1.74, 0.50),
    ):
        _create_box(stage, f"/World/Environment/WorkTable/{tag}", (0.045, 0.045, 0.41), (lx, ly, 0.205), leg_c)

    # Subtle visual drop-zone mat on tabletop showing target place location (1.24, +0.22)
    _create_box(
        stage,
        "/World/Environment/WorkTable/PlaceZonePad",
        (0.11, 0.11, 0.002),
        (1.24, 0.22, 0.4505),
        (0.14, 0.34, 0.24),
        collision=False,
    )

    # Dynamic rigid-body graspable 4.8 cm cubes resting flush on tabletop (z = 0.450 + 0.024 = 0.474 m)
    _create_box(
        stage,
        "/World/Environment/TargetRed",
        (0.048, 0.048, 0.048),
        (1.34, -0.26, 0.474),
        (0.86, 0.16, 0.16),
        dynamic_mass=0.06,
        physics_material=grip_mat,
    )
    _create_box(
        stage,
        "/World/Environment/TargetGreen",
        (0.048, 0.048, 0.048),
        (1.26, 0.00, 0.474),
        (0.14, 0.80, 0.24),
        dynamic_mass=0.06,
        physics_material=grip_mat,
    )
    _create_box(
        stage,
        "/World/Environment/TargetBlue",
        (0.048, 0.048, 0.048),
        (1.34, 0.38, 0.474),
        (0.16, 0.38, 0.88),
        dynamic_mass=0.06,
        physics_material=grip_mat,
    )

    return {"floor_mat": floor_mat, "grip_mat": grip_mat}


def _configure_drives_and_materials(stage, robot_root: str, env_mats: dict) -> None:
    from pxr import PhysxSchema, UsdPhysics, UsdShade

    wheel_joints = {"fl_wheel_joint", "fr_wheel_joint", "rl_wheel_joint", "rr_wheel_joint"}
    wheel_links = {"fl_wheel_link", "fr_wheel_link", "rl_wheel_link", "rr_wheel_link", "base_link"}
    finger_links = {"gripper_left", "gripper_right"}
    arm_base_joints = {"joint1", "joint2", "joint3"}
    arm_wrist_joints = {"joint4", "joint5", "joint6"}
    gripper_joints = {"gripper_joint1", "gripper_joint2"}

    # Zero-restitution high-friction physics material for Tracer Mini tires
    wheel_mat = _make_physics_material(
        stage,
        f"{robot_root}/WheelMaterial",
        static_friction=1.2,
        dynamic_friction=1.0,
        restitution=0.0,
        friction_combine="average",
        restitution_combine="min",
    )
    grip_mat = env_mats["grip_mat"]

    for prim in stage.Traverse():
        path = prim.GetPath().pathString
        if not path.startswith(robot_root):
            continue
        name = prim.GetName()
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            px_art = PhysxSchema.PhysxArticulationAPI.Apply(prim)
            px_art.CreateSolverPositionIterationCountAttr(32)
            px_art.CreateSolverVelocityIterationCountAttr(4)
            px_art.CreateEnabledSelfCollisionsAttr(False)
        if name in wheel_links:
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                wheel_mat, UsdShade.Tokens.strongerThanDescendants, "physics"
            )
        elif name in finger_links:
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                grip_mat, UsdShade.Tokens.strongerThanDescendants, "physics"
            )
        if name in wheel_joints:
            drive = UsdPhysics.DriveAPI.Apply(prim, "angular")
            drive.CreateTypeAttr("force")
            # USD angular DriveAPI units are N*m/deg & N*m*s/deg (0.35 = 20 N*m*s/rad):
            # critically damped on 2 kg wheels without TGS solver chatter or bouncing.
            drive.CreateStiffnessAttr(0.0)
            drive.CreateDampingAttr(0.35)
            drive.CreateMaxForceAttr(75.0)
        elif name in arm_base_joints:
            drive = UsdPhysics.DriveAPI.Apply(prim, "angular")
            drive.CreateTypeAttr("force")
            # 120 N*m/deg = 6875 N*m/rad, 6.0 N*m*s/deg = 344 N*m*s/rad:
            # <0.001 rad gravity sag, crisp IK accuracy, zero ringing at 200 Hz.
            drive.CreateStiffnessAttr(120.0)
            drive.CreateDampingAttr(6.0)
            drive.CreateMaxForceAttr(150.0)
        elif name in arm_wrist_joints:
            drive = UsdPhysics.DriveAPI.Apply(prim, "angular")
            drive.CreateTypeAttr("force")
            # 30 N*m/deg = 1719 N*m/rad, 1.6 N*m*s/deg = 91.7 N*m*s/rad:
            # crisp wrist tracking with zero ringing.
            drive.CreateStiffnessAttr(30.0)
            drive.CreateDampingAttr(1.6)
            drive.CreateMaxForceAttr(55.0)
        elif name in gripper_joints:
            drive = UsdPhysics.DriveAPI.Apply(prim, "linear")
            drive.CreateTypeAttr("force")
            # Critically damped on 0.12 kg fingers at 200 Hz (damping*dt/m = 0.91 << 2.0)
            # with strong 50 N max pinch force for slip-free grasping of dynamic cubes.
            drive.CreateStiffnessAttr(400.0)
            drive.CreateDampingAttr(22.0)
            drive.CreateMaxForceAttr(50.0)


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
    link6_path = _find_prim_by_name(stage, robot_root, "link6")
    if not all([base_link_path, laser_frame_path, d415_path, link6_path]):
        raise RuntimeError(
            f"Missing expected links under {robot_root}: "
            f"base={base_link_path}, laser={laser_frame_path}, d415={d415_path}, link6={link6_path}"
        )

    # Pure kinematic Xforms rigidly childed under link6 (no extra PhysX fixed joint):
    #   link6 -> gripper_end (xyz=[0, 0, 0.16621], rpy=[pi, -pi/2, 0])
    #   gripper_end -> wrist_d405_link (xyz=[-0.10, 0.0, 0.05], rpy=[0, +22 deg, 0])
    ge_path = f"{link6_path}/gripper_end"
    ge_xf = UsdGeom.Xform.Define(stage, ge_path)
    ge_xformable = UsdGeom.Xformable(ge_xf.GetPrim())
    ge_xformable.ClearXformOpOrder()
    ge_xformable.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.16621))
    s2 = math.sqrt(0.5)
    ge_xformable.AddOrientOp().Set(Gf.Quatf(0.0, s2, 0.0, s2))

    d405_path = f"{ge_path}/wrist_d405_link"
    d405_xf = UsdGeom.Xform.Define(stage, d405_path)
    d405_xformable = UsdGeom.Xformable(d405_xf.GetPrim())
    d405_xformable.ClearXformOpOrder()
    d405_xformable.AddTranslateOp().Set(Gf.Vec3d(-0.10, 0.0, 0.05))
    half_pitch = math.radians(22.0) * 0.5
    d405_xformable.AddOrientOp().Set(Gf.Quatf(math.cos(half_pitch), 0.0, math.sin(half_pitch), 0.0))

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

    def add_camera(
        parent_path: str,
        cam_name: str,
        focal_mm: float = 18.0,
        offset_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> str:
        cpath = f"{parent_path}/{cam_name}"
        cam = UsdGeom.Camera.Define(stage, cpath)
        cam.CreateFocalLengthAttr(focal_mm)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.02, 50.0))
        xform = UsdGeom.Xformable(cam.GetPrim())
        xform.ClearXformOpOrder()
        if offset_xyz != (0.0, 0.0, 0.0):
            xform.AddTranslateOp().Set(Gf.Vec3d(*offset_xyz))
        xform.AddOrientOp().Set(q_cam)
        return cpath

    front_cam_path = add_camera(d415_path, "front_d415_camera", focal_mm=18.0, offset_xyz=(0.015, 0.0, 0.0))
    wrist_cam_path = add_camera(d405_path, "wrist_d405_camera", focal_mm=15.0, offset_xyz=(0.016, 0.0, 0.0))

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

    exit_code = 0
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

        env_mats = _build_room_environment(stage)

        robot_root = "/World/TracerB601"
        robot_prim = UsdGeom.Xform.Define(stage, robot_root).GetPrim()
        rel_ref = Path(imported_usd).resolve().relative_to(out_path.parent.resolve())
        robot_prim.GetReferences().AddReference(f"./{rel_ref.as_posix()}")
        # Wheel bottoms sit at exact z = 0.000 (zero drop bounce on start)
        UsdGeom.XformCommonAPI(robot_prim).SetTranslate(Gf.Vec3d(0.0, 0.0, 0.0))
        print(f"Referenced robot at prim: {robot_root} (ref ./{rel_ref.as_posix()})", flush=True)

        _configure_drives_and_materials(stage, robot_root, env_mats)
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
    except Exception:
        import traceback

        traceback.print_exc(file=sys.stdout)
        sys.stdout.flush()
        exit_code = 1
    finally:
        sim_app.close()
        if exit_code != 0:
            sys.exit(exit_code)


if __name__ == "__main__":
    main()
