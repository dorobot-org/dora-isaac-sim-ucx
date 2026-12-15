#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build or play the fixed-base G1-23 + Dex1-1 retail shelf scene in Isaac Sim."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

import yaml

from build_tracer_b601_usd import fnv1a_32

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "scenes" / "generated" / "g1_shelf.usda"
JOINT_MAP = ROOT / "scenes" / "g1_23_dex1_joint_map.yaml"
ROBOT = "/World/G1"
GRAPH = f"{ROBOT}/ActionGraph"
PHYSICS_SCENE = "/World/Physics"
PHYSICS_HZ = 120
RENDER_HZ = 30
# Each frame runs this many physics steps, then one app update (graph tick, control exchange, render).
STEPS_PER_FRAME = PHYSICS_HZ // RENDER_HZ
UCX_NODES = "isaacsim.ucx.nodes."
CAMERA_HELPER = f"{UCX_NODES}UCXCameraHelper"
# Seconds to wait for the bridge's camera endpoint once its control endpoint has connected.
CAMERA_CONNECT_TIMEOUT_S = 30


def scene_spec(urdf: Path | None) -> dict:
    with JOINT_MAP.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    shelf = {
        "center_x_m": 0.61,
        "depth_m": 0.31,
        "width_m": 0.86,
        "deck_top_z_m": [0.92, 1.24, 1.56],
        "deck_thickness_m": 0.035,
    }
    bottles = []
    for label, y, color in (
        ("MintBottle", 0.17, (0.05, 0.56, 0.35)),
        ("AmberBottle", -0.17, (0.81, 0.36, 0.07)),
    ):
        height = 0.13
        bottles.append({
            "name": label, "center_m": [0.52, y, shelf["deck_top_z_m"][0] + height / 2],
            "height_m": height, "radius_m": 0.023, "mass_kg": 0.08,
            "dynamic": True, "color": color,
        })
    return {
        **config,
        "robot_source": str(urdf) if urdf else "procedural",
        "fixed_base": True,
        "dora_joint_count": len(config["joint_names"]),
        "ucx_tags": {
            "imu_state": fnv1a_32("isaac.Imu"),
            **{name: fnv1a_32(f"isaac.Image.{name}") for name in config["cameras"]},
        },
        "shelf": shelf,
        "bottles": bottles,
        "handover": {"center_m": [0.38, -0.48, 0.88], "size_m": [0.26, 0.24, 0.035]},
        "ucx_action_graph": GRAPH,
        "timestamp_clock": "utc",
    }


def box(stage, path, center, size, color, *, collision=True):
    from pxr import Gf, UsdGeom, UsdPhysics

    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1)
    cube.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    transform = UsdGeom.XformCommonAPI(cube)
    transform.SetTranslate(Gf.Vec3d(*center))
    transform.SetScale(Gf.Vec3f(*size))
    prim = cube.GetPrim()
    if collision:
        UsdPhysics.CollisionAPI.Apply(prim)
    return prim


def friction_material(stage, path, coefficient):
    from pxr import UsdPhysics, UsdShade

    material = UsdShade.Material.Define(stage, path)
    physics = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    physics.CreateStaticFrictionAttr(coefficient)
    physics.CreateDynamicFrictionAttr(coefficient)
    return material


def attach_friction(prim, material):
    from pxr import UsdShade

    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, materialPurpose="physics")


def author_store(stage, spec, grip_material):
    from pxr import Gf, UsdGeom, UsdLux, UsdPhysics

    root = "/World/Store"
    UsdGeom.Xform.Define(stage, root)
    box(stage, f"{root}/Floor", (0, 0, -0.055), (12, 12, 0.10), (0.39, 0.38, 0.35))
    box(stage, f"{root}/Wall", (1.3, 0, 1.5), (0.08, 12, 3), (0.50, 0.56, 0.58))
    box(stage, f"{root}/SideWall", (0, 1.7, 1.5), (12, 0.08, 3), (0.48, 0.51, 0.52))
    shelf = spec["shelf"]
    x, depth, width = shelf["center_x_m"], shelf["depth_m"], shelf["width_m"]
    thickness = shelf["deck_thickness_m"]
    for index, top in enumerate(shelf["deck_top_z_m"]):
        box(stage, f"{root}/Deck{index}", (x, 0, top - thickness / 2),
            (depth, width, thickness), (0.35, 0.26, 0.16))
        box(stage, f"{root}/Trim{index}", (x - depth / 2, 0, top - thickness / 2),
            (0.009, width, thickness), (0.03, 0.45, 0.45), collision=False)
    for side, sign in (("Left", 1), ("Right", -1)):
        box(stage, f"{root}/{side}Upright", (x, sign * width / 2, 0.82),
            (depth, 0.028, 1.64), (0.14, 0.17, 0.18))
    box(stage, f"{root}/ShelfBack", (x + depth / 2, 0, 0.82),
        (0.02, width, 1.64), (0.36, 0.38, 0.37))
    handover = spec["handover"]
    tx, ty, tz = handover["center_m"]
    box(stage, f"{root}/HandoverTray", (tx, ty, tz), handover["size_m"], (0.10, 0.55, 0.43))
    box(stage, f"{root}/TrayPedestal", (tx, ty, tz / 2), (0.10, 0.10, tz),
        (0.20, 0.22, 0.23))
    for bottle in spec["bottles"]:
        path = f"{root}/{bottle['name']}"
        body = UsdGeom.Xform.Define(stage, path)
        UsdGeom.XformCommonAPI(body).SetTranslate(Gf.Vec3d(*bottle["center_m"]))
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        UsdPhysics.MassAPI.Apply(body.GetPrim()).CreateMassAttr(bottle["mass_kg"])
        height, radius = bottle["height_m"], bottle["radius_m"]
        cylinder = UsdGeom.Cylinder.Define(stage, f"{path}/Body")
        cylinder.CreateRadiusAttr(radius)
        cylinder.CreateHeightAttr(height * 0.8)
        cylinder.CreateDisplayColorAttr([Gf.Vec3f(*bottle["color"])])
        UsdGeom.XformCommonAPI(cylinder).SetTranslate(Gf.Vec3d(0, 0, -height * 0.1))
        UsdPhysics.CollisionAPI.Apply(cylinder.GetPrim())
        attach_friction(cylinder.GetPrim(), grip_material)
        cap = UsdGeom.Cylinder.Define(stage, f"{path}/Cap")
        cap.CreateRadiusAttr(radius * 0.64)
        cap.CreateHeightAttr(height * 0.2)
        cap.CreateDisplayColorAttr([Gf.Vec3f(0.82, 0.84, 0.80)])
        UsdGeom.XformCommonAPI(cap).SetTranslate(Gf.Vec3d(0, 0, height * 0.4))

    dome = UsdLux.DomeLight.Define(stage, "/World/AmbientLight")
    dome.CreateIntensityAttr(380)
    for name, origin, rotation, intensity in (
        ("Key", (-0.9, -0.7, 2.6), (18, -20, -15), 2400),
        ("Fill", (0.40, 0.7, 2.1), (25, 10, 0), 1600),
    ):
        light = UsdLux.RectLight.Define(stage, f"/World/{name}")
        light.CreateWidthAttr(1.2)
        light.CreateHeightAttr(0.7)
        light.CreateIntensityAttr(intensity)
        transform = UsdGeom.XformCommonAPI(light)
        transform.SetTranslate(Gf.Vec3d(*origin))
        transform.SetRotate(Gf.Vec3f(*rotation))


def drive(prim, kind, stiffness, damping, force, target=0):
    from pxr import UsdPhysics

    api = UsdPhysics.DriveAPI.Apply(prim, kind)
    api.CreateTypeAttr("force")
    api.CreateStiffnessAttr(stiffness)
    api.CreateDampingAttr(damping)
    api.CreateMaxForceAttr(force)
    api.CreateTargetPositionAttr(target)


def author_procedural_robot(stage, spec, grip_material):
    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics

    UsdGeom.Xform.Define(stage, ROBOT)
    UsdGeom.Scope.Define(stage, f"{ROBOT}/Joints")
    positions = {}
    silver = (0.62, 0.67, 0.69)
    black = (0.09, 0.12, 0.14)
    blue = (0.12, 0.28, 0.36)

    def link(name, position, *, size=None, offset=(0, 0, 0), mass=0.28, color=silver):
        path = f"{ROBOT}/{name}"
        body = UsdGeom.Xform.Define(stage, path)
        UsdGeom.XformCommonAPI(body).SetTranslate(Gf.Vec3d(*position))
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        mass_api = UsdPhysics.MassAPI.Apply(body.GetPrim())
        mass_api.CreateMassAttr(mass)
        if size:
            box(stage, f"{path}/Shell", offset, size, color)
        else:
            mass_api.CreateDiagonalInertiaAttr(Gf.Vec3f(0.001))
        positions[name] = Gf.Vec3f(*position)
        return body.GetPrim()

    names = spec["joint_names"][:23]
    limits = dict(zip(names, spec["limits_rad"]))

    def revolute(name, parent, child, axis, *, leg=False):
        joint = UsdPhysics.RevoluteJoint.Define(stage, f"{ROBOT}/Joints/{name}_joint")
        joint.CreateBody0Rel().SetTargets([f"{ROBOT}/{parent}"])
        joint.CreateBody1Rel().SetTargets([f"{ROBOT}/{child}"])
        joint.CreateLocalPos0Attr(positions[child] - positions[parent])
        joint.CreateLocalPos1Attr(Gf.Vec3f(0))
        joint.CreateAxisAttr(axis)
        lo, hi = limits[name]
        joint.CreateLowerLimitAttr(math.degrees(lo))
        joint.CreateUpperLimitAttr(math.degrees(hi))
        drive(joint.GetPrim(), "angular", 42 if leg else 22, 2.8 if leg else 1.5, 260 if leg else 120)

    pelvis = (0, 0, 0.73)
    link("pelvis", pelvis, size=(0.19, 0.28, 0.13), mass=5, color=black)
    anchor = UsdPhysics.FixedJoint.Define(stage, f"{ROBOT}/Joints/StandAnchor")
    anchor.CreateBody1Rel().SetTargets([f"{ROBOT}/pelvis"])
    anchor.CreateLocalPos0Attr(Gf.Vec3f(*pelvis))
    UsdPhysics.ArticulationRootAPI.Apply(anchor.GetPrim())
    physics = PhysxSchema.PhysxArticulationAPI.Apply(anchor.GetPrim())
    physics.CreateEnabledSelfCollisionsAttr(False)
    physics.CreateSolverPositionIterationCountAttr(32)
    physics.CreateSolverVelocityIterationCountAttr(8)

    link("torso_link", (0, 0, 0.79), size=(0.19, 0.29, 0.31), offset=(0, 0, 0.17),
         mass=6, color=blue)
    revolute("waist_yaw", "pelvis", "torso_link", "Z")
    box(stage, f"{ROBOT}/torso_link/Head", (0, 0, 0.42), (0.16, 0.17, 0.15), silver)
    box(stage, f"{ROBOT}/torso_link/Visor", (0.082, 0, 0.437), (0.024, 0.15, 0.072), black,
        collision=False)

    for side, sign in (("left", 1), ("right", -1)):
        hip = (0, sign * 0.102, 0.68)
        knee = (0, hip[1], 0.375)
        ankle = (0, hip[1], 0.078)
        parent = "pelvis"
        for name, point, axis, size, offset, mass in (
            ("hip_pitch", hip, "Y", None, (0, 0, 0), 0.28),
            ("hip_roll", hip, "X", None, (0, 0, 0), 0.28),
            ("hip_yaw", hip, "Z", (0.109, 0.106, 0.27), (0, 0, -0.147), 2.0),
            ("knee", knee, "Y", (0.089, 0.087, 0.263), (0, 0, -0.148), 1.5),
            ("ankle_pitch", ankle, "Y", None, (0, 0, 0), 0.24),
            ("ankle_roll", ankle, "X", (0.23, 0.11, 0.073), (0.043, 0, -0.038), 0.6),
        ):
            joint_name = f"{side}_{name}"
            child = f"{joint_name}_link"
            link(child, point, size=size, offset=offset, mass=mass, color=black if name == "ankle_roll" else silver)
            revolute(joint_name, parent, child, axis, leg=True)
            parent = child

        shoulder = (0, sign * 0.195, 1.12)
        elbow = (0, shoulder[1], 0.88)
        wrist = (0, shoulder[1], 0.665)
        parent = "torso_link"
        for name, point, axis, size, offset, mass in (
            ("shoulder_pitch", shoulder, "Y", None, (0, 0, 0), 0.23),
            ("shoulder_roll", shoulder, "X", None, (0, 0, 0), 0.23),
            ("shoulder_yaw", shoulder, "Z", (0.088, 0.09, 0.205), (0, 0, -0.106), 1.0),
            ("elbow", elbow, "Y", (0.075, 0.076, 0.18), (0, 0, -0.093), 0.75),
            ("wrist_roll", wrist, "X", (0.075, 0.095, 0.065), (0, 0, -0.025), 0.35),
        ):
            joint_name = f"{side}_{name}"
            child = f"{joint_name}_link"
            link(child, point, size=size, offset=offset, mass=mass, color=black if name == "wrist_roll" else silver)
            revolute(joint_name, parent, child, axis)
            parent = child

        gripper = spec["grippers"][f"{side}_dex1_gripper"]
        # Rotate the slider frame of the opposing jaw by 180° so both use positive travel.
        for name, direction in zip([gripper["joint"], *gripper["mimic_joints"]], (1, -1)):
            child = name.removesuffix("_joint") + "_link"
            fingertip = (wrist[0], wrist[1] + direction * gripper["open_m"], wrist[2] - 0.057)
            finger = link(child, fingertip, size=(0.022, 0.012, 0.092), offset=(0, 0, -0.045),
                          mass=0.065, color=black)
            attach_friction(finger.GetChild("Shell"), grip_material)
            joint = UsdPhysics.PrismaticJoint.Define(stage, f"{ROBOT}/Joints/{name}")
            joint.CreateBody0Rel().SetTargets([f"{ROBOT}/{parent}"])
            joint.CreateBody1Rel().SetTargets([finger.GetPath()])
            joint.CreateLocalPos0Attr(Gf.Vec3f(0, 0, -0.057))
            joint.CreateLocalPos1Attr(Gf.Vec3f(0))
            if direction < 0:
                flipped = Gf.Quatf(0, 0, 0, 1)
                joint.CreateLocalRot0Attr(flipped)
                joint.CreateLocalRot1Attr(flipped)
            joint.CreateAxisAttr("Y")
            joint.CreateLowerLimitAttr(gripper["closed_m"])
            joint.CreateUpperLimitAttr(gripper["open_m"])
            drive(joint.GetPrim(), "linear", 1800, 70, 30, gripper["open_m"])

    return str(anchor.GetPath())


def import_robot(stage, urdf, out):
    from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig
    from pxr import UsdGeom, UsdPhysics

    asset_dir = out.parent / f"{out.stem}_robot"
    asset_dir.mkdir(parents=True, exist_ok=True)
    config = URDFImporterConfig(
        urdf_path=str(urdf), usd_path=str(asset_dir), merge_fixed_joints=False,
        merge_mesh=False, collision_type="Convex Hull", allow_self_collision=False,
        fix_base=True, run_asset_transformer=False, run_multi_physics_conversion=True,
    )
    imported = Path(URDFImporter(config).import_urdf()).resolve()
    root = UsdGeom.Xform.Define(stage, ROBOT)
    root.GetPrim().GetReferences().AddReference(f"./{imported.relative_to(out.parent).as_posix()}")
    UsdGeom.XformCommonAPI(root).SetTranslate((0, 0, 0.74))
    roots = [
        prim.GetPath() for prim in stage.Traverse()
        if prim.GetPath().HasPrefix(root.GetPath()) and prim.HasAPI(UsdPhysics.ArticulationRootAPI)
    ]
    if len(roots) != 1:
        raise RuntimeError(f"Expected one fixed G1 articulation in {imported}")
    return str(roots[0])


def author_sensors(stage, spec):
    from isaacsim.sensors.experimental.physics import IMU
    from pxr import Gf, Sdf, UsdGeom

    links = {
        prim.GetName(): prim.GetPath() for prim in stage.Traverse()
        if prim.GetPath().HasPrefix(Sdf.Path(ROBOT))
    }
    camera_paths = {}
    for name, config in spec["cameras"].items():
        path = links[config["parent_link"]].AppendChild(name)
        camera = UsdGeom.Camera.Define(stage, path)
        camera.CreateFocalLengthAttr(17 if name == "head_rgb" else 14)
        camera.CreateClippingRangeAttr(Gf.Vec2f(0.018, 40))
        transform = UsdGeom.XformCommonAPI(camera)
        transform.SetTranslate(Gf.Vec3d(*config["xyz_m"]))
        transform.SetRotate(Gf.Vec3f(*config["rpy_deg"]))
        camera.GetPrim().CreateAttribute("omni:sensor:tickRate", Sdf.ValueTypeNames.Double).Set(config["fps"])
        camera_paths[name] = path

    imu = spec["imu"]
    imu_path = links[imu["parent_link"]].AppendChild(imu["name"])
    IMU.create(str(imu_path), translations=[imu["xyz_m"]])
    return camera_paths, imu_path


def ucx_port_for(node_type, port, camera_port):
    """Camera frames get their own UCX listener so they never queue ahead of the control traffic."""
    if node_type == CAMERA_HELPER:
        return camera_port
    return port if node_type.startswith(UCX_NODES) else None


def author_ucx_graph(art_root, camera_paths, imu_path, spec, port, camera_port):
    import omni.graph.core as og
    from pxr import Sdf

    ucx = "isaacsim.ucx.nodes"
    core = "isaacsim.core.nodes"
    physics = "isaacsim.sensors.physics"
    nodes = [
        ("tick", "omni.graph.action.OnPlaybackTick"),
        ("time", f"{core}.IsaacReadSystemTime"),
        ("joints", f"{physics}.IsaacReadJointState"),
        ("state", f"{ucx}.UCXPublishJointState"),
        ("clock", f"{ucx}.UCXPublishClock"),
        ("read_imu", f"{physics}.IsaacReadIMU"),
        ("imu", f"{ucx}.UCXPublishImu"),
        ("command", f"{ucx}.UCXSubscribeJointCommand"),
        ("control", f"{core}.IsaacArticulationController"),
    ]
    values = [(f"{name}.inputs:port", port) for name in ("state", "clock", "imu", "command")]
    values.extend([
        ("joints.inputs:prim", [Sdf.Path(art_root)]),
        ("control.inputs:targetPrim", [Sdf.Path(art_root)]),
        ("read_imu.inputs:imuPrim", [imu_path]),
        ("imu.inputs:frameId", "imu_state"),
        ("imu.inputs:tag", spec["ucx_tags"]["imu_state"]),
        ("command.inputs:timeoutMs", 1000),
    ])
    connects = [("tick.outputs:tick", "joints.inputs:execIn")]
    chain = ("joints", "state", "clock", "read_imu", "imu", "command", "control")
    connects.extend((f"{src}.outputs:execOut", f"{dst}.inputs:execIn") for src, dst in zip(chain, chain[1:]))
    connects.extend((f"joints.outputs:{field}", f"state.inputs:{field}") for field in (
        "jointPositions", "jointVelocities", "jointEfforts",
    ))
    connects.extend((f"time.outputs:systemTime", f"{dst}.inputs:timeStamp") for dst in ("state", "clock", "imu"))
    connects.extend([
        ("joints.outputs:jointNames", "control.inputs:jointNames"),
        ("read_imu.outputs:orientation", "imu.inputs:orientation"),
        ("read_imu.outputs:angVel", "imu.inputs:angularVelocity"),
        ("read_imu.outputs:linAcc", "imu.inputs:linearAcceleration"),
        ("command.outputs:positionCommand", "control.inputs:positionCommand"),
        ("command.outputs:velocityCommand", "control.inputs:velocityCommand"),
    ])
    for name, path in camera_paths.items():
        render, camera = f"render_{name}", f"ucx_{name}"
        nodes.extend([
            (render, f"{core}.IsaacCreateRenderProduct"),
            (camera, f"{ucx}.UCXCameraHelper"),
        ])
        values.extend([
            (f"{render}.inputs:cameraPrim", [path]),
            (f"{render}.inputs:width", spec["cameras"][name]["width"]),
            (f"{render}.inputs:height", spec["cameras"][name]["height"]),
            (f"{render}.inputs:enabled", True),
            (f"{camera}.inputs:port", camera_port),
            (f"{camera}.inputs:tag", spec["ucx_tags"][name]),
            (f"{camera}.inputs:sendCudaBuffer", True),
            (f"{camera}.inputs:useSystemTime", True),
            (f"{camera}.inputs:resetSimulationTimeOnStop", False),
        ])
        connects.extend([
            ("tick.outputs:tick", f"{render}.inputs:execIn"),
            (f"{render}.outputs:execOut", f"{camera}.inputs:execIn"),
            (f"{render}.outputs:renderProductPath", f"{camera}.inputs:renderProductPath"),
        ])

    keys = og.Controller.Keys
    graph, *_ = og.Controller.edit(
        {"graph_path": GRAPH, "evaluator_name": "execution"},
        {keys.CREATE_NODES: nodes, keys.SET_VALUES: values, keys.CONNECT: connects},
    )
    return graph


def build(out, urdf, port, camera_port, spec):
    import omni.usd
    from isaacsim.core.experimental.utils import app as app_utils
    from isaacsim.core.prims import SingleArticulation
    from isaacsim.core.simulation_manager import SimulationManager
    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics

    out.parent.mkdir(parents=True, exist_ok=True)
    context = omni.usd.get_context()
    context.new_stage()
    stage = context.get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    physics_scene = UsdPhysics.Scene.Define(stage, PHYSICS_SCENE)
    physics_scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    physics_scene.CreateGravityMagnitudeAttr(9.81)
    author_physics_scene(PhysxSchema.PhysxSceneAPI.Apply(physics_scene.GetPrim()))
    material = friction_material(stage, "/World/GripMaterial", 1.1)
    author_store(stage, spec, material)
    # Set the stage identifier before resolving a referenced URDF asset.
    context.save_as_stage(str(out))
    stage = context.get_stage()
    art_root = import_robot(stage, urdf, out) if urdf else author_procedural_robot(stage, spec, material)
    cameras, imu = author_sensors(stage, spec)
    graph = author_ucx_graph(art_root, cameras, imu, spec, port, camera_port)
    stage.GetRootLayer().Save()

    # The native UCX state publisher omits DOF names. Record the exact order once
    # from PhysX and pass it to the bridge on startup.
    # The scene is authored CPU-only. Fabric stays off here: enabling it before play() reopens the
    # stage left the renderer without body poses (the wrist cameras stopped following the arms).
    graph.set_disabled(True)
    app_utils.play()
    SimulationManager.step(steps=1)
    articulation = SingleArticulation(prim_path=art_root)
    articulation.initialize()
    dof_names = list(articulation.dof_names)
    expected = spec["ucx_joint_names"]
    if set(dof_names) != set(expected) or len(dof_names) != len(expected):
        raise RuntimeError(f"Expected articulation DOFs {expected}, got {dof_names}")
    app_utils.stop()
    spec.update(articulation_root=art_root, physx_dof_names=dof_names)
    out.with_suffix(".meta.json").write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    print(f"Built {out} with {len(dof_names)} PhysX DOFs and three UCX cameras.", flush=True)


def author_physics_scene(scene_api):
    """120 Hz PhysX with CPU dynamics and broadphase, authored on the scene prim itself.

    SimulationManager.set_device("cpu") only edits the physics scenes it is tracking. Authoring the
    scene makes every play of the stage CPU-only, including the play that follows build() in the
    same process (--build-and-play, the launcher default) and scenes built before this setting.
    """
    scene_api.CreateTimeStepsPerSecondAttr(PHYSICS_HZ)
    scene_api.CreateEnableGPUDynamicsAttr(False)
    scene_api.CreateBroadphaseTypeAttr("MBP")


def physics_summary(simulation_manager, scene_prim, setting):
    """One line with the physics device, Fabric state and scene settings the frame loop runs with."""

    def attr(name):
        attribute = scene_prim.GetAttribute(name)
        return attribute.Get() if attribute else None

    return (
        f"G1 physics: device={simulation_manager.get_device()} fabric={simulation_manager.is_fabric_enabled()} "
        f"gpu_dynamics={attr('physxScene:enableGPUDynamics')} broadphase={attr('physxScene:broadphaseType')} "
        f"update_to_usd={setting('/physics/updateToUsd')} suppress_readback={setting('/physics/suppressReadback')} "
        f"dt=1/{round(1 / simulation_manager.get_physics_dt())}"
    )


def configure_physics(simulation_manager):
    """Run PhysX on the CPU and keep results in Fabric, without USD write-back.

    A ~30-body scene does not need GPU dynamics. Left at the schema defaults, every step pays a GPU
    sync and readback plus USD write-back (about 35 ms per frame), so the sim ran at 0.44x real time.
    The cameras still follow the arm: the RTX renderer reads link poses from Fabric.
    """
    simulation_manager.set_physics_dt(1 / PHYSICS_HZ)
    simulation_manager.set_device("cpu")
    simulation_manager.enable_fabric(True)


class WallClockPacer:
    """Holds a loop to one iteration per ``period_s`` of wall time.

    A late iteration is made up by the following ones as long as the loop is at most one period
    behind. After a longer stall the backlog is dropped instead of running frames back to back.
    """

    def __init__(self, period_s, *, clock=time.perf_counter, sleep=time.sleep):
        self.period_s = float(period_s)
        self._clock = clock
        self._sleep = sleep
        self._deadline = None

    def start(self):
        self._deadline = self._clock() + self.period_s

    def wait(self):
        now = self._clock()
        if self._deadline is None:
            self._deadline = now
        if self._deadline > now:
            self._sleep(self._deadline - now)
        elif now - self._deadline > self.period_s:
            self._deadline = now
        self._deadline += self.period_s


def run_frames(is_running, step, render, pacer, max_frames=0):
    """Advance the sim one frame (STEPS_PER_FRAME physics steps, one render) per pacer period."""
    frames = 0
    pacer.start()
    while is_running():
        step(STEPS_PER_FRAME)
        render()
        frames += 1
        if max_frames and frames >= max_frames:
            break
        pacer.wait()
    return frames


def play(app, out, port, camera_port, max_frames, headless):
    import carb
    import omni.graph.core as og
    import omni.usd
    from isaacsim.core.experimental.utils import app as app_utils
    from isaacsim.core.rendering_manager import RenderingManager
    from isaacsim.core.simulation_manager import SimulationManager
    from isaacsim.core.utils.stage import is_stage_loading, open_stage
    from isaacsim.ucx.core import add_listener, remove_listener
    from pxr import PhysxSchema

    if not open_stage(str(out)):
        raise RuntimeError(f"Could not open {out}")
    while is_stage_loading():
        app.update()
    stage = omni.usd.get_context().get_stage()
    # In memory only (play never saves): also covers scenes built before CPU physics was authored.
    author_physics_scene(PhysxSchema.PhysxSceneAPI.Apply(stage.GetPrimAtPath(PHYSICS_SCENE)))
    for prim in stage.Traverse():
        node_port = ucx_port_for(prim.GetAttribute("node:type").Get() or "", port, camera_port)
        if node_port is not None:
            prim.GetAttribute("inputs:port").Set(node_port)
    graph = og.get_graph_by_path(GRAPH)
    graph.set_disabled(True)
    if headless:
        # Nothing reads the headless 1280x720 viewport; rendering it costs a few ms per frame.
        from omni.kit.viewport.utility import get_active_viewport

        viewport = get_active_viewport()
        if viewport is not None:
            viewport.updates_enabled = False
    configure_physics(SimulationManager)
    app_utils.play()
    SimulationManager.step(steps=1)
    RenderingManager.render()
    app_utils.pause()

    listener = add_listener(port)
    camera_listener = None
    try:
        camera_listener = add_listener(camera_port)
        print(
            f"G1 shelf ready on UCX port {listener.get_port()} (cameras on {camera_listener.get_port()}). "
            "Waiting for the Dora bridge.", flush=True,
        )
        while app.is_running() and not listener.wait_for_connection(timeout_ms=100):
            app.update()
        if not listener.is_connected():
            return
        deadline = time.monotonic() + CAMERA_CONNECT_TIMEOUT_S
        while app.is_running() and not camera_listener.wait_for_connection(timeout_ms=100):
            app.update()
            if time.monotonic() > deadline:
                raise RuntimeError(
                    f"The Dora bridge connected on UCX port {port} but not on the camera port {camera_port}; "
                    "give both processes the same --camera-port / ISAAC_UCX_CAMERA_PORT."
                )
        if not camera_listener.is_connected():
            return
        graph.set_disabled(False)
        app_utils.play()
        print(physics_summary(
            SimulationManager, stage.GetPrimAtPath(PHYSICS_SCENE), carb.settings.get_settings().get,
        ), flush=True)
        # Real time: one frame (1 / RENDER_HZ of sim time) per 1 / RENDER_HZ of wall time.
        run_frames(
            lambda: app.is_running() and listener.is_connected(),
            lambda steps: SimulationManager.step(steps=steps),
            RenderingManager.render,
            WallClockPacer(1 / RENDER_HZ),
            max_frames,
        )
    finally:
        graph.set_disabled(True)
        listener.stop_progress_thread()
        listener.shutdown()
        remove_listener(port)
        if camera_listener is not None:
            camera_listener.shutdown()
            remove_listener(camera_port)
        app_utils.stop()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--urdf", type=Path, default=os.environ.get("G1_URDF"))
    parser.add_argument("--port", type=int, default=os.environ.get("ISAAC_UCX_PORT", 50008))
    parser.add_argument(
        "--camera-port", type=int, default=os.environ.get("ISAAC_UCX_CAMERA_PORT"),
        help="UCX listener for the camera frames (default: --port + 1)",
    )
    parser.add_argument("--frames", type=int, default=0, help="Stop after this many rendered frames")
    parser.add_argument("--gui", action="store_true", help="Open the Isaac Sim viewport")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--build-only", action="store_true")
    mode.add_argument("--play", action="store_true", help="Play an already built scene")
    mode.add_argument("--build-and-play", action="store_true")
    args = parser.parse_args(argv)
    if args.urdf is not None and not args.urdf.is_file():
        parser.error(f"URDF file does not exist: {args.urdf}")
    if args.camera_port is None:
        args.camera_port = args.port + 1
    if args.camera_port == args.port:
        parser.error("--camera-port must differ from --port")
    return args


def main(argv=None):
    args = parse_args(argv)
    local_urdf = ROOT / "scenes" / "assets" / "g1_23_dex1.urdf"
    urdf = args.urdf or (local_urdf if local_urdf.is_file() else None)
    spec = scene_spec(urdf)
    if args.dry_run:
        print(json.dumps(spec, indent=2))
        return

    sys.argv = sys.argv[:1]
    from isaacsim import SimulationApp

    extensions = ["isaacsim.ucx.nodes", "isaacsim.sensors.experimental.physics", "isaacsim.sensors.physics"]
    if urdf:
        extensions.append("isaacsim.asset.importer.urdf")
    extra_args = [value for name in extensions for value in ("--enable", name)]
    app = SimulationApp({"headless": not args.gui, "extra_args": extra_args})
    try:
        out = args.out.resolve()
        if not args.play:
            build(out, urdf.resolve() if urdf else None, args.port, args.camera_port, spec)
        if args.play or args.build_and_play:
            play(app, out, args.port, args.camera_port, args.frames, headless=not args.gui)
    except Exception:
        traceback.print_exc()
        app.close(exit_code=1)
        raise
    else:
        app.close()


if __name__ == "__main__":
    main()
