#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Assemble a unified Tracer Mini + ReBot B601-RS + D415 + D405 + LiDAR URDF.

Pure Python (no ROS 2 runtime required). Resolves STL meshes into a local
``meshes/`` folder next to the output URDF so the merged URDF can be mounted
directly into the NVIDIA Isaac Sim 6.2+ container for USD conversion.

Usage:
    python3 tools/merge_tracer_b601_urdf.py \
        --tracer-dir /path/to/tracer_mini_description \
        --b601-dir /path/to/rebotarm_bringup/description \
        --out-dir scenes/generated/urdf_bundle
"""

from __future__ import annotations

import argparse
import math
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path


def _rot_from_rpy(roll: float, pitch: float, yaw: float) -> list[list[float]]:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ]


def _rpy_from_rot(m: list[list[float]]) -> tuple[float, float, float]:
    sp = max(-1.0, min(1.0, -m[2][0]))
    pitch = math.asin(sp)
    if abs(abs(sp) - 1.0) < 1e-7:
        roll = 0.0
        yaw = math.atan2(-m[0][1], m[1][1])
    else:
        roll = math.atan2(m[2][1], m[2][2])
        yaw = math.atan2(m[1][0], m[0][0])
    return roll, pitch, yaw


def _compose_origin(
    xyz1: tuple[float, float, float],
    rpy1: tuple[float, float, float],
    xyz2: tuple[float, float, float],
    rpy2: tuple[float, float, float],
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    r1 = _rot_from_rpy(*rpy1)
    r2 = _rot_from_rpy(*rpy2)
    r = [[sum(r1[i][k] * r2[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
    t = tuple(xyz1[i] + sum(r1[i][k] * xyz2[k] for k in range(3)) for i in range(3))
    return (t[0], t[1], t[2]), _rpy_from_rot(r)


def _parse_vec3(raw: str | None) -> tuple[float, float, float]:
    if not raw:
        return (0.0, 0.0, 0.0)
    parts = [float(x) for x in raw.split()]
    return (parts[0], parts[1], parts[2])


def _fmt_vec3(v: tuple[float, float, float]) -> str:
    return f"{v[0]:.6f} {v[1]:.6f} {v[2]:.6f}"


def _b601_mesh_material(mesh_name: str) -> tuple[str, str]:
    low = mesh_name.lower()
    if low.startswith("motor_"):
        return ("b601_motor_dark", "0.14 0.15 0.17 1.0")
    if "black" in low:
        return ("b601_pla_black", "0.18 0.19 0.21 1.0")
    if "green" in low:
        return ("b601_rebot_teal", "0.10 0.52 0.35 1.0")
    if low in ("pla_left.stl", "pla_right.stl"):
        return ("b601_jaw_accent", "0.88 0.42 0.10 1.0")
    if low.startswith("cnc"):
        return ("b601_cnc_silver", "0.74 0.76 0.80 1.0")
    return ("b601_body_gray", "0.58 0.61 0.65 1.0")


def _prefix_b601_links(b601_root: ET.Element, b601_dir: Path, mesh_out_dir: Path) -> tuple[list[ET.Element], list[ET.Element]]:
    """Extract B601 links & joints, merging ``gripper_end`` rigidly into ``link6``.

    In the raw SolidWorks URDF, ``link6`` (0.03 kg, inertia 4.4e-6) holds the 0.65 kg
    ``gripper_end`` via a fixed joint ``j_gripper_end``, which is a 22:1 mass ratio
    at the tip of the kinematic chain and makes PhysX's fixed-joint constraint fragile
    under gripper actuation. Rigidly composing ``gripper_end``'s geometry and mass
    directly into ``link6`` and re-parenting ``gripper_joint1``/``gripper_joint2`` onto
    ``link6`` keeps the wrist assembly rock-solid while preserving identical kinematics.
    """
    b601_mesh_dir = mesh_out_dir / "b601"
    b601_mesh_dir.mkdir(parents=True, exist_ok=True)

    link_rename = {"base_link": "arm_base"}

    def rename(name: str) -> str:
        return link_rename.get(name, name)

    raw_links: dict[str, ET.Element] = {}
    for link in b601_root.findall("link"):
        new_link = ET.fromstring(ET.tostring(link))
        lname = rename(new_link.attrib["name"])
        new_link.attrib["name"] = lname
        for vis in new_link.findall("visual"):
            mesh = vis.find(".//mesh")
            if mesh is not None:
                fn = mesh.attrib.get("filename", "")
                rel = fn
                for prefix in ("package://rebotarm_bringup/description/", "package://rebotarm_description/"):
                    if rel.startswith(prefix):
                        rel = rel[len(prefix) :]
                src = (b601_dir / rel).resolve()
                if not src.is_file():
                    raise FileNotFoundError(f"B601 mesh not found: {src} (from {fn})")
                dst = b601_mesh_dir / src.name
                if not dst.exists():
                    shutil.copy2(src, dst)
                mesh.attrib["filename"] = f"meshes/b601/{src.name}"
                mname, rgba = _b601_mesh_material(src.name)
                mat = vis.find("material")
                if mat is None:
                    mat = ET.SubElement(vis, "material")
                mat.attrib["name"] = mname
                col = mat.find("color")
                if col is None:
                    col = ET.SubElement(mat, "color")
                col.attrib["rgba"] = rgba
        for col_el in new_link.findall("collision"):
            mesh = col_el.find(".//mesh")
            if mesh is not None:
                fn = mesh.attrib.get("filename", "")
                rel = fn
                for prefix in ("package://rebotarm_bringup/description/", "package://rebotarm_description/"):
                    if rel.startswith(prefix):
                        rel = rel[len(prefix) :]
                src = (b601_dir / rel).resolve()
                if not src.is_file():
                    raise FileNotFoundError(f"B601 mesh not found: {src} (from {fn})")
                dst = b601_mesh_dir / src.name
                if not dst.exists():
                    shutil.copy2(src, dst)
                mesh.attrib["filename"] = f"meshes/b601/{src.name}"
        raw_links[lname] = new_link

    # Find j_gripper_end transform (link6 -> gripper_end)
    ge_xyz: tuple[float, float, float] = (0.0, 0.0, 0.16621)
    ge_rpy: tuple[float, float, float] = (math.pi, -math.pi / 2.0, 0.0)
    for joint in b601_root.findall("joint"):
        if joint.attrib.get("name") == "j_gripper_end":
            orig = joint.find("origin")
            if orig is not None:
                ge_xyz = _parse_vec3(orig.attrib.get("xyz"))
                ge_rpy = _parse_vec3(orig.attrib.get("rpy"))

    # Floor link5 tiny inertia so wrist joint5 stays numerically well-conditioned at 200 Hz
    link5 = raw_links.get("link5")
    if link5 is not None:
        in5 = link5.find("inertial")
        if in5 is not None:
            inertia5 = in5.find("inertia")
            if inertia5 is not None:
                inertia5.attrib.update(
                    ixx="0.0004", ixy="0.0", ixz="0.0", iyy="0.0004", iyz="0.0", izz="0.0004"
                )

    # Merge gripper_end visuals, collisions, and inertial mass into link6
    link6 = raw_links["link6"]
    gripper_end = raw_links.pop("gripper_end", None)
    if gripper_end is not None:
        # Realistic combined wrist+gripper housing mass (0.03 + 0.65 = 0.68 kg) centered at gripper body
        iner = link6.find("inertial")
        if iner is None:
            iner = ET.SubElement(link6, "inertial")
        iner.clear()
        ET.SubElement(iner, "origin", xyz="0.0 0.0 0.055", rpy="0 0 0")
        ET.SubElement(iner, "mass", value="0.68")
        ET.SubElement(
            iner,
            "inertia",
            ixx="0.0012",
            ixy="0.0",
            ixz="0.0",
            iyy="0.0012",
            iyz="0.0",
            izz="0.0010",
        )
        for tag in ("visual", "collision"):
            for elem in gripper_end.findall(tag):
                cloned = ET.fromstring(ET.tostring(elem))
                orig = cloned.find("origin")
                c_xyz = _parse_vec3(orig.attrib.get("xyz")) if orig is not None else (0.0, 0.0, 0.0)
                c_rpy = _parse_vec3(orig.attrib.get("rpy")) if orig is not None else (0.0, 0.0, 0.0)
                n_xyz, n_rpy = _compose_origin(ge_xyz, ge_rpy, c_xyz, c_rpy)
                if orig is None:
                    orig = ET.Element("origin")
                    cloned.insert(0, orig)
                orig.attrib["xyz"] = _fmt_vec3(n_xyz)
                orig.attrib["rpy"] = _fmt_vec3(n_rpy)
                link6.append(cloned)

    # Give gripper fingers stable inertial mass (>=0.12 kg) and flat parallel pad box collisions
    # (prevents convex-hull webbing across the L-shaped finger pocket and guarantees crisp pinching).
    finger_pad_boxes = {
        "gripper_left": ("0.000000 -0.023939 0.006527", "0.022 0.036 0.0128"),
        "gripper_right": ("0.000000 0.023939 0.006527", "0.022 0.036 0.0128"),
    }
    for fname, (pad_xyz, pad_size) in finger_pad_boxes.items():
        flink = raw_links.get(fname)
        if flink is None:
            continue
        finer = flink.find("inertial")
        if finer is not None:
            mass_el = finer.find("mass")
            if mass_el is not None:
                mass_el.attrib["value"] = "0.12"
            inertia_el = finer.find("inertia")
            if inertia_el is not None:
                inertia_el.attrib.update(
                    ixx="0.00008", ixy="0.0", ixz="0.0", iyy="0.00008", iyz="0.0", izz="0.00008"
                )
        for old_col in list(flink.findall("collision")):
            flink.remove(old_col)
        pad_col = ET.SubElement(flink, "collision", name=f"{fname}_pad")
        ET.SubElement(pad_col, "origin", xyz=pad_xyz, rpy="0 0 0")
        ET.SubElement(ET.SubElement(pad_col, "geometry"), "box", size=pad_size)

    # Also add dorsal wrist D405 housing visual directly onto link6 (no extra fixed joint needed)
    d405_xyz, d405_rpy = _compose_origin(ge_xyz, ge_rpy, (-0.10, 0.0, 0.05), (0.0, math.radians(22.0), 0.0))
    d405_vis = ET.SubElement(link6, "visual", name="wrist_d405_housing")
    ET.SubElement(d405_vis, "origin", xyz=_fmt_vec3(d405_xyz), rpy=_fmt_vec3(d405_rpy))
    ET.SubElement(ET.SubElement(d405_vis, "geometry"), "box", size="0.023 0.042 0.042")
    ET.SubElement(ET.SubElement(d405_vis, "material", name="d405_dark"), "color", rgba="0.22 0.24 0.27 1.0")

    joints: list[ET.Element] = []
    for joint in b601_root.findall("joint"):
        jname = joint.attrib.get("name", "")
        if jname == "j_gripper_end":
            continue
        new_joint = ET.fromstring(ET.tostring(joint))
        parent = new_joint.find("parent")
        child = new_joint.find("child")
        if parent is not None:
            p_name = rename(parent.attrib["link"])
            if p_name == "gripper_end":
                parent.attrib["link"] = "link6"
                orig = new_joint.find("origin")
                c_xyz = _parse_vec3(orig.attrib.get("xyz")) if orig is not None else (0.0, 0.0, 0.0)
                c_rpy = _parse_vec3(orig.attrib.get("rpy")) if orig is not None else (0.0, 0.0, 0.0)
                n_xyz, n_rpy = _compose_origin(ge_xyz, ge_rpy, c_xyz, c_rpy)
                if orig is None:
                    orig = ET.Element("origin")
                    new_joint.insert(0, orig)
                orig.attrib["xyz"] = _fmt_vec3(n_xyz)
                orig.attrib["rpy"] = _fmt_vec3(n_rpy)
            else:
                parent.attrib["link"] = p_name
        if child is not None:
            child.attrib["link"] = rename(child.attrib["link"])
        joints.append(new_joint)

    return list(raw_links.values()), joints


def _build_tracer_mini_elements(tracer_dir: Path, mesh_out_dir: Path) -> tuple[list[ET.Element], list[ET.Element]]:
    """Build Tracer Mini links & joints matching tracer_mini_macro.xacro (with STL visuals if present)."""
    tracer_mesh_dir = mesh_out_dir / "tracer"
    tracer_mesh_dir.mkdir(parents=True, exist_ok=True)
    src_meshes = tracer_dir / "meshes"

    wheel_radius = 0.065
    wheel_width = 0.050
    wheel_x = 0.1265
    wheel_y = 0.1312
    base_length = 0.42
    base_width = 0.32
    base_height = 0.16
    base_z = wheel_radius + base_height / 2.0

    links: list[ET.Element] = []
    joints: list[ET.Element] = []

    # base_footprint
    links.append(ET.Element("link", name="base_footprint"))

    # base_footprint -> base_link
    j_bf = ET.Element("joint", name="base_footprint_joint", type="fixed")
    ET.SubElement(j_bf, "origin", xyz=f"0 0 {wheel_radius}", rpy="0 0 0")
    ET.SubElement(j_bf, "parent", link="base_footprint")
    ET.SubElement(j_bf, "child", link="base_link")
    joints.append(j_bf)

    # base_link (box collision + optional CAD base_link.STL visual fallback to box)
    bl = ET.Element("link", name="base_link")
    iner = ET.SubElement(bl, "inertial")
    ET.SubElement(iner, "origin", xyz=f"0 0 {base_height / 2.0}", rpy="0 0 0")
    ET.SubElement(iner, "mass", value="24.4")
    ET.SubElement(iner, "inertia", ixx="0.33", ixy="0.0", ixz="0.0", iyy="0.33", iyz="0.0", izz="0.61")

    vis = ET.SubElement(bl, "visual")
    base_stl = src_meshes / "base_link.STL"
    if base_stl.is_file():
        shutil.copy2(base_stl, tracer_mesh_dir / "base_link.STL")
        # Scale Z slightly (0.80) and lift to z=0.120 so chassis skirt has 3.5 cm ground clearance
        # showing the 4 tires cleanly, while the top deck mates flush with arm_base (z=0.175).
        ET.SubElement(vis, "origin", xyz="0 0 0.120", rpy="0 0 0")
        geom = ET.SubElement(vis, "geometry")
        ET.SubElement(geom, "mesh", filename="meshes/tracer/base_link.STL", scale="1.0 1.0 0.80")
    else:
        ET.SubElement(vis, "origin", xyz=f"0 0 {base_z - wheel_radius}", rpy="0 0 0")
        geom = ET.SubElement(vis, "geometry")
        ET.SubElement(geom, "box", size=f"{base_length} {base_width} {base_height}")
    mat = ET.SubElement(vis, "material", name="tracer_gray")
    ET.SubElement(mat, "color", rgba="0.28 0.30 0.34 1.0")

    # Raised chassis collision box (bottom at z_local=+0.04 -> z_world=+0.105) so only tires touch floor
    col = ET.SubElement(bl, "collision")
    ET.SubElement(col, "origin", xyz="0 0 0.105", rpy="0 0 0")
    cgeom = ET.SubElement(col, "geometry")
    ET.SubElement(cgeom, "box", size="0.40 0.30 0.13")

    # Physical aluminum sensor mast rooted solidly into the rear deck, raised +10 cm to clear full arm motion
    mast_post = ET.SubElement(bl, "visual", name="camera_mast_post")
    ET.SubElement(mast_post, "origin", xyz="-0.16 0.0 0.445", rpy="0 0 0")
    ET.SubElement(ET.SubElement(mast_post, "geometry"), "box", size="0.032 0.032 0.65")
    ET.SubElement(ET.SubElement(mast_post, "material", name="mast_anodized"), "color", rgba="0.16 0.17 0.20 1.0")

    mast_boom = ET.SubElement(bl, "visual", name="camera_mast_boom")
    ET.SubElement(mast_boom, "origin", xyz="-0.02 0.0 0.762", rpy="0 0 0")
    ET.SubElement(ET.SubElement(mast_boom, "geometry"), "box", size="0.31 0.028 0.026")
    ET.SubElement(ET.SubElement(mast_boom, "material", name="mast_anodized_boom"), "color", rgba="0.16 0.17 0.20 1.0")

    arm_riser = ET.SubElement(bl, "visual", name="arm_mount_plate")
    ET.SubElement(arm_riser, "origin", xyz="0.16 0.0 0.165", rpy="0 0 0")
    ET.SubElement(ET.SubElement(arm_riser, "geometry"), "cylinder", radius="0.068", length="0.022")
    ET.SubElement(ET.SubElement(arm_riser, "material", name="arm_plate_dark"), "color", rgba="0.18 0.19 0.22 1.0")

    links.append(bl)

    # 4 continuous wheel joints (clean cylinder collision, realistic mass/inertia for solid rolling contact)
    wheel_mass = 2.0
    ixx_w = (wheel_mass / 12.0) * (3.0 * wheel_radius**2 + wheel_width**2)
    iyy_w = 0.5 * wheel_mass * wheel_radius**2
    wheel_defs = [
        ("fl_wheel_link", "fl_wheel_joint", wheel_x, wheel_y),
        ("fr_wheel_link", "fr_wheel_joint", wheel_x, -wheel_y),
        ("rl_wheel_link", "rl_wheel_joint", -wheel_x, wheel_y),
        ("rr_wheel_link", "rr_wheel_joint", -wheel_x, -wheel_y),
    ]
    for lname, jname, wx, wy in wheel_defs:
        wl = ET.Element("link", name=lname)
        wi = ET.SubElement(wl, "inertial")
        ET.SubElement(wi, "origin", xyz="0 0 0", rpy="0 0 0")
        ET.SubElement(wi, "mass", value=f"{wheel_mass:.2f}")
        ET.SubElement(
            wi,
            "inertia",
            ixx=f"{ixx_w:.6f}",
            ixy="0.0",
            ixz="0.0",
            iyy=f"{iyy_w:.6f}",
            iyz="0.0",
            izz=f"{ixx_w:.6f}",
        )
        for tag in ("visual", "collision"):
            elem = ET.SubElement(wl, tag)
            ET.SubElement(elem, "origin", xyz="0 0 0", rpy=f"{math.pi / 2.0:.11f} 0 0")
            g = ET.SubElement(elem, "geometry")
            ET.SubElement(g, "cylinder", radius=str(wheel_radius), length=str(wheel_width))
            if tag == "visual":
                m = ET.SubElement(elem, "material", name="tracer_black")
                ET.SubElement(m, "color", rgba="0.12 0.12 0.12 1.0")
        links.append(wl)

        wj = ET.Element("joint", name=jname, type="continuous")
        ET.SubElement(wj, "origin", xyz=f"{wx} {wy} 0", rpy="0 0 0")
        ET.SubElement(wj, "parent", link="base_link")
        ET.SubElement(wj, "child", link=lname)
        ET.SubElement(wj, "axis", xyz="0 1 0")
        ET.SubElement(wj, "limit", effort="200.0", velocity="30.0")
        joints.append(wj)

    # laser_frame (Livox Mid-360 mount: [0.10, 0, 0.20] from base_link)
    lf = ET.Element("link", name="laser_frame")
    li = ET.SubElement(lf, "inertial")
    ET.SubElement(li, "mass", value="0.265")
    ET.SubElement(li, "inertia", ixx="0.0005", ixy="0", ixz="0", iyy="0.0005", iyz="0", izz="0.0005")
    lv = ET.SubElement(lf, "visual")
    ET.SubElement(lv, "origin", xyz="0 0 0.025", rpy="0 0 0")
    ET.SubElement(ET.SubElement(lv, "geometry"), "cylinder", radius="0.035", length="0.05")
    ET.SubElement(ET.SubElement(lv, "material", name="lidar_dark"), "color", rgba="0.15 0.15 0.18 1.0")
    links.append(lf)

    lj = ET.Element("joint", name="laser_joint", type="fixed")
    ET.SubElement(lj, "origin", xyz="0.10 0 0.20", rpy="0 0 0")
    ET.SubElement(lj, "parent", link="base_link")
    ET.SubElement(lj, "child", link="laser_frame")
    joints.append(lj)

    # Mast + front_d415 mount (matches dora-pose-tree/examples/tracer_b601/frames.yaml:
    # parent=base_footprint, xyz=[0.22, 0.0, 0.72], rpy=[0.0, 0.4363, 0.0])
    d415 = ET.Element("link", name="front_d415")
    di = ET.SubElement(d415, "inertial")
    ET.SubElement(di, "mass", value="0.10")
    ET.SubElement(di, "inertia", ixx="0.0001", ixy="0", ixz="0", iyy="0.0001", iyz="0", izz="0.0001")
    dv = ET.SubElement(d415, "visual")
    ET.SubElement(dv, "origin", xyz="0 0 0", rpy="0 0 0")
    ET.SubElement(ET.SubElement(dv, "geometry"), "box", size="0.025 0.099 0.023")
    ET.SubElement(ET.SubElement(dv, "material", name="realsense_silver"), "color", rgba="0.72 0.74 0.78 1.0")
    links.append(d415)

    dj = ET.Element("joint", name="front_d415_joint", type="fixed")
    # Mounted cleanly on the raised mast boom tip (z=0.82 above floor, pitched 28 deg downward)
    ET.SubElement(dj, "origin", xyz=f"0.13 0.0 {0.82 - wheel_radius:.4f}", rpy="0.0 0.49 0.0")
    ET.SubElement(dj, "parent", link="base_link")
    ET.SubElement(dj, "child", link="front_d415")
    joints.append(dj)

    return links, joints


def merge_urdf(tracer_dir: Path, b601_dir: Path, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    mesh_out_dir = out_dir / "meshes"
    mesh_out_dir.mkdir(parents=True, exist_ok=True)

    b601_urdf_path = b601_dir / "urdf" / "00-arm-rs_asm-v3.urdf"
    if not b601_urdf_path.is_file():
        raise FileNotFoundError(f"B601-RS URDF not found: {b601_urdf_path}")

    b601_tree = ET.parse(b601_urdf_path)
    b601_root = b601_tree.getroot()

    robot = ET.Element("robot", name="tracer_mini_b601_rs")

    tracer_links, tracer_joints = _build_tracer_mini_elements(tracer_dir, mesh_out_dir)
    b601_links, b601_joints = _prefix_b601_links(b601_root, b601_dir, mesh_out_dir)

    for el in tracer_links + tracer_joints:
        robot.append(el)

    # Mount B601 arm_base onto Tracer Mini top deck (frames.yaml: xyz=[0.16, 0.0, 0.24] from base_footprint -> z=0.175 from base_link)
    j_mount = ET.Element("joint", name="arm_base_mount_joint", type="fixed")
    ET.SubElement(j_mount, "origin", xyz="0.16 0.0 0.175", rpy="0 0 0")
    ET.SubElement(j_mount, "parent", link="base_link")
    ET.SubElement(j_mount, "child", link="arm_base")
    robot.append(j_mount)

    for el in b601_links + b601_joints:
        robot.append(el)

    ET.indent(robot, space="  ")
    urdf_out = out_dir / "tracer_b601_rs.urdf"
    ET.ElementTree(robot).write(urdf_out, encoding="utf-8", xml_declaration=True)
    return urdf_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge Tracer Mini + ReBot B601-RS URDF for Isaac Sim import.")
    parser.add_argument("--tracer-dir", type=Path, required=True, help="Path to tracer_mini_description directory")
    parser.add_argument("--b601-dir", type=Path, required=True, help="Path to rebotarm_bringup/description directory")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for merged URDF + meshes")
    args = parser.parse_args()
    out = merge_urdf(args.tracer_dir, args.b601_dir, args.out_dir)
    print(f"Wrote merged URDF: {out}")


if __name__ == "__main__":
    main()
