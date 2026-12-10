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


def _prefix_b601_links(b601_root: ET.Element, b601_dir: Path, mesh_out_dir: Path) -> tuple[list[ET.Element], list[ET.Element]]:
    """Extract B601 links & joints, renaming base_link -> arm_base and copying STL meshes."""
    b601_mesh_dir = mesh_out_dir / "b601"
    b601_mesh_dir.mkdir(parents=True, exist_ok=True)

    link_rename = {"base_link": "arm_base"}

    def rename(name: str) -> str:
        return link_rename.get(name, name)

    links: list[ET.Element] = []
    for link in b601_root.findall("link"):
        new_link = ET.fromstring(ET.tostring(link))
        new_link.attrib["name"] = rename(new_link.attrib["name"])
        for mesh in new_link.findall(".//mesh"):
            fn = mesh.attrib.get("filename", "")
            # Resolve package://rebotarm_bringup/description/... -> relative path under b601_dir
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
        links.append(new_link)

    joints: list[ET.Element] = []
    for joint in b601_root.findall("joint"):
        new_joint = ET.fromstring(ET.tostring(joint))
        parent = new_joint.find("parent")
        child = new_joint.find("child")
        if parent is not None:
            parent.attrib["link"] = rename(parent.attrib["link"])
        if child is not None:
            child.attrib["link"] = rename(child.attrib["link"])
        joints.append(new_joint)

    return links, joints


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
        ET.SubElement(vis, "origin", xyz="0 0 0.05", rpy="0 0 0")
        geom = ET.SubElement(vis, "geometry")
        ET.SubElement(geom, "mesh", filename="meshes/tracer/base_link.STL")
    else:
        ET.SubElement(vis, "origin", xyz=f"0 0 {base_z - wheel_radius}", rpy="0 0 0")
        geom = ET.SubElement(vis, "geometry")
        ET.SubElement(geom, "box", size=f"{base_length} {base_width} {base_height}")
    mat = ET.SubElement(vis, "material", name="tracer_gray")
    ET.SubElement(mat, "color", rgba="0.28 0.30 0.34 1.0")

    col = ET.SubElement(bl, "collision")
    ET.SubElement(col, "origin", xyz=f"0 0 {base_z - wheel_radius}", rpy="0 0 0")
    cgeom = ET.SubElement(col, "geometry")
    ET.SubElement(cgeom, "box", size=f"{base_length} {base_width} {base_height}")
    links.append(bl)

    # 4 continuous wheel joints (clean cylinder collision for crisp PhysX rolling contact)
    ixx_w = (1.0 / 12.0) * (3.0 * wheel_radius**2 + wheel_width**2)
    iyy_w = 0.5 * wheel_radius**2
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
        ET.SubElement(wi, "mass", value="1.0")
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
    # Relative to base_link (base_link is at z=0.065 above base_footprint -> 0.72 - 0.065 = 0.655)
    ET.SubElement(dj, "origin", xyz=f"0.22 0.0 {0.72 - wheel_radius:.4f}", rpy="0.0 0.4363 0.0")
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

    # Dorsal wrist D405 mount (frames.yaml: parent=ee_link/gripper_end, xyz=[-0.10, 0.0, 0.05], rpy_deg=[0, 20, 0])
    d405 = ET.Element("link", name="wrist_d405_link")
    wi = ET.SubElement(d405, "inertial")
    ET.SubElement(wi, "mass", value="0.06")
    ET.SubElement(wi, "inertia", ixx="0.00005", ixy="0", ixz="0", iyy="0.00005", iyz="0", izz="0.00005")
    wv = ET.SubElement(d405, "visual")
    ET.SubElement(wv, "origin", xyz="0 0 0", rpy="0 0 0")
    ET.SubElement(ET.SubElement(wv, "geometry"), "box", size="0.023 0.042 0.042")
    ET.SubElement(ET.SubElement(wv, "material", name="d405_gray"), "color", rgba="0.35 0.37 0.40 1.0")
    robot.append(d405)

    j_d405 = ET.Element("joint", name="wrist_d405_joint", type="fixed")
    ET.SubElement(j_d405, "origin", xyz="-0.10 0.0 0.05", rpy=f"0.0 {math.radians(20.0):.6f} 0.0")
    ET.SubElement(j_d405, "parent", link="gripper_end")
    ET.SubElement(j_d405, "child", link="wrist_d405_link")
    robot.append(j_d405)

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
