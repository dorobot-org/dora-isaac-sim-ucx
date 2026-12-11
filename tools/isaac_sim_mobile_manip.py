#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Isaac Sim 6.2+ UCX + UDP sidecar launcher for the Tracer Mini + ReBot B601-RS mobile manipulator.

Streams:
  1. Stock Isaac Sim UCX tags on ``--port`` (default 50008):
     - ``isaac.JointState``   (12 DOFs: 4 wheels + 6 B601 arm + 2 gripper fingers)
     - ``isaac.JointCommand`` (12 DOFs: wheel velocity + arm/gripper position)
     - ``isaac.Time``
     - ``isaac.Odometry``     (chassis relative pose + body twist)
     - ``holoscan.schema.Imu`` (base_link IMU)
     - ``isaac.Image``        (front D415 640x480 RGB, GPU-direct)
     - ``isaac.Image.wrist``  (wrist D405 640x480 RGB, GPU-direct)
  2. Thin loopback UDP sidecar on ``--sidecar-host:--sidecar-port`` (default 127.0.0.1:50009):
     - ``b"TRTH"`` + UTF-8 JSON ``pose.map_base/v1`` (ground-truth map -> base_footprint)
     - ``b"DPT1"`` raw ``dora-pose-tree`` v1 binary packets (``FrameManifest``, ``StaticBatch``, ``DynamicBatch``)
     - ``b"XYZI"`` chunked ``cloud.XYZI/v1`` RTX LiDAR scans (``<4sIHH`` + chunk payload)
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
from pathlib import Path
import socket
import struct
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s %(name)s: %(message)s",
    stream=sys.stdout,
    force=True,
)
logger = logging.getLogger("isaac_sim_mobile_manip")

_POLL_TIMEOUT_MS = 100
_UDP_CHUNK_BYTES = 56000
_XYZI_CHUNK_HDR = struct.Struct("<4sIHH")
_XYZI_CLOUD_HDR = struct.Struct("<dI")

# Minimal inline DPT1 encoder so this script runs standalone inside Isaac Sim's Python.
_DPT1_HDR = struct.Struct("<4sHHII")
_DPT1_SAMPLE = struct.Struct("<QQq3d4d")
_DPT1_MANIFEST = struct.Struct("<QII64s")


def _fnv1a_64(name: str) -> int:
    h = 0xCBF29CE484222325
    for b in name.encode("utf-8"):
        h ^= b
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def _dpt1_manifest(names: List[str]) -> bytes:
    out = bytearray(_DPT1_HDR.size + len(names) * _DPT1_MANIFEST.size)
    _DPT1_HDR.pack_into(out, 0, b"DPT1", 1, 3, len(names), 0)
    off = _DPT1_HDR.size
    for n in names:
        raw = n.encode("utf-8")[:64]
        _DPT1_MANIFEST.pack_into(out, off, _fnv1a_64(n), len(raw), 0, raw + b"\x00" * (64 - len(raw)))
        off += _DPT1_MANIFEST.size
    return bytes(out)


def _dpt1_batch(samples: List[Tuple[str, str, int, Tuple[float, float, float], Tuple[float, float, float, float]]], *, static: bool) -> bytes:
    kind = 2 if static else 1
    out = bytearray(_DPT1_HDR.size + len(samples) * _DPT1_SAMPLE.size)
    _DPT1_HDR.pack_into(out, 0, b"DPT1", 1, kind, len(samples), 0)
    off = _DPT1_HDR.size
    for parent, child, stamp_ns, t_xyz, q_xyzw in samples:
        qx, qy, qz, qw = q_xyzw
        norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
        if norm < 1e-9:
            qx, qy, qz, qw = 0.0, 0.0, 0.0, 1.0
        else:
            qx, qy, qz, qw = qx / norm, qy / norm, qz / norm, qw / norm
        _DPT1_SAMPLE.pack_into(
            out,
            off,
            _fnv1a_64(parent),
            _fnv1a_64(child),
            0 if static else int(stamp_ns),
            float(t_xyz[0]),
            float(t_xyz[1]),
            float(t_xyz[2]),
            qx,
            qy,
            qz,
            qw,
        )
        off += _DPT1_SAMPLE.size
    return bytes(out)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Isaac Sim 6.2 mobile-manipulator UCX + UDP sidecar.")
    p.add_argument("-s", "--scene", required=True, help="Path to tracer_b601_ucx.usd")
    p.add_argument("--port", type=int, default=50008, help="UCX listener port (default 50008)")
    p.add_argument("--sidecar-host", default="127.0.0.1", help="UDP sidecar destination host")
    p.add_argument("--sidecar-port", type=int, default=50009, help="UDP sidecar destination port")
    p.add_argument("--sim-dt", type=float, default=None, help="Override physics timestep (s)")
    p.add_argument("--substeps", type=int, default=4, help="Physics substeps per control step (default 4 = 50 Hz at 200 Hz physics)")
    p.add_argument("--render-every", type=int, default=2, help="Render cameras + RTX LiDAR every N control steps (default 2)")
    p.add_argument("--lidar-max-points", type=int, default=20000, help="Uniformly stride RTX LiDAR cloud to <= N points per scan (default 20000, 0=unlimited)")
    p.add_argument("--disable-lidar", action="store_true", help="Disable RTX LiDAR sidecar streaming")
    p.add_argument("--disable-cameras", action="store_true", help="Disable UCX camera render products")
    p.add_argument("--record-dir", default=None, help="Optional directory to record 3rd-person overview camera PNG frames")
    p.add_argument("--randomize-cubes", action="store_true", help="Randomize tabletop cube XY positions on episode reset for VLA eval")
    p.add_argument("--seed", type=int, default=42, help="RNG seed for --randomize-cubes (default 42)")
    p.add_argument("--headless", action="store_true", help="Run headless")
    args, _ = p.parse_known_args(argv)
    return args


def _find_prim(stage: Any, root: str, name: str) -> Any:
    for prim in stage.Traverse():
        p = prim.GetPath().pathString
        if p.startswith(root) and prim.GetName() == name:
            return prim
    return None


def _matrix_to_pose(mat: Any) -> Tuple[Tuple[float, float, float], Tuple[float, float, float, float]]:
    t = mat.ExtractTranslation()
    q = mat.ExtractRotationQuat()
    im = q.GetImaginary()
    return (float(t[0]), float(t[1]), float(t[2])), (float(im[0]), float(im[1]), float(im[2]), float(q.GetReal()))


def _relative_pose(parent_mat: Any, child_mat: Any) -> Tuple[Tuple[float, float, float], Tuple[float, float, float, float]]:
    # USD Gf.Matrix4d uses row-vector convention: p_world = p_local * M_local_to_world
    # Therefore M_child_in_parent = M_child_world * M_parent_world^-1
    rel = child_mat * parent_mat.GetInverse()
    return _matrix_to_pose(rel)


def _write_rgb_png(path: Path, rgb: np.ndarray) -> None:
    import zlib

    h, w, _ = rgb.shape
    raw_rows = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw_rows, 4)) + chunk(b"IEND", b"")
    path.write_bytes(png)


class OverviewCameraRecorder:
    """Optional 3rd-person studio camera recording RTX RGB frames for demo videos."""

    def __init__(self, out_dir: Path, width: int = 960, height: int = 540) -> None:
        self.out_dir = out_dir
        self.width = int(width)
        self.height = int(height)
        self._annotator = None
        self._rp = None
        self._frame_idx = 0

    def bind_stage(self, stage: Any) -> None:
        import omni.replicator.core as rep
        from pxr import Gf, UsdGeom

        self.out_dir.mkdir(parents=True, exist_ok=True)
        for old in self.out_dir.glob("overview_*.png"):
            old.unlink(missing_ok=True)
        self._frame_idx = 0

        cam_path = "/World/OverviewCamera"
        cam = UsdGeom.Camera.Define(stage, cam_path)
        cam.CreateFocalLengthAttr(20.0)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 50.0))

        # Position camera diagonally in front-right so Tracer Mini approach, B601-RS gripper jaws,
        # and the WorkTable pick/place zone fill the frame cleanly.
        eye = Gf.Vec3d(1.65, -1.35, 0.96)
        target = Gf.Vec3d(0.78, 0.03, 0.42)
        up = Gf.Vec3d(0.0, 0.0, 1.0)
        # SetLookAt returns world-to-camera; inverse is camera-to-world transform (USD camera looks along -Z)
        view = Gf.Matrix4d().SetLookAt(eye, target, up)
        cam_to_world = view.GetInverse()
        xf = UsdGeom.Xformable(cam.GetPrim())
        xf.ClearXformOpOrder()
        xf.AddTransformOp().Set(cam_to_world)

        self._rp = rep.create.render_product(cam_path, (self.width, self.height))
        self._annotator = rep.AnnotatorRegistry.get_annotator("rgb")
        self._annotator.attach([self._rp])
        logger.info("Attached OverviewCameraRecorder (%dx%d) -> %s", self.width, self.height, self.out_dir)

    def capture(self) -> None:
        if self._annotator is None:
            return
        try:
            data = self._annotator.get_data()
            if data is None or getattr(data, "size", 0) == 0:
                return
            arr = np.asarray(data)
            if arr.ndim == 3 and arr.shape[2] >= 3:
                rgb = np.ascontiguousarray(arr[:, :, :3], dtype=np.uint8)
                self._frame_idx += 1
                _write_rgb_png(self.out_dir / f"overview_{self._frame_idx:05d}.png", rgb)
        except Exception as exc:
            logger.debug("Overview frame capture skipped: %s", exc)


class SidecarPublisher:
    """Streams RTX LiDAR clouds, sim.truth, and DPT1 TF over loopback UDP."""

    FRAMES = [
        "map",
        "base_footprint",
        "base_link",
        "laser_frame",
        "front_d415",
        "arm_base",
        "gripper_end",
        "wrist_d405_link",
    ]

    def __init__(self, host: str, port: int, *, enable_lidar: bool = True, lidar_max_points: int = 20000) -> None:
        self.addr = (host, int(port))
        self.enable_lidar = bool(enable_lidar)
        self.lidar_max_points = max(0, int(lidar_max_points))
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setblocking(False)
        self._lidar_sensor = None
        self._prims: Dict[str, Any] = {}
        self._lidar_seq = 0
        self._step_count = 0
        self._manifest_bytes = _dpt1_manifest(self.FRAMES)
        self._static_bytes: Optional[bytes] = None

    def bind_stage(self, stage: Any, robot_root: str = "/World/TracerB601") -> None:
        self._prims = {}
        self._prim_paths: Dict[str, str] = {}
        self._rt_stage = None
        try:
            import omni.usd
            import usdrt

            self._rt_stage = usdrt.Usd.Stage.Attach(omni.usd.get_context().get_stage_id())
        except Exception as exc:
            logger.debug("usdrt Fabric attach unavailable (%s); falling back to USD stage", exc)

        # IMPORTANT: Do NOT wrap articulation link prims in SingleXFormPrim while physics is live!
        # SingleXFormPrim.__init__ mutates USD xformOpOrder, which invalidates PhysX articulation
        # shapes/joints (causing tip links like link6/gripper to detach). Read Fabric matrices strictly
        # read-only via usdrt instead.
        for name in (
            "base_footprint",
            "base_link",
            "laser_frame",
            "front_d415",
            "arm_base",
            "link6",
            "gripper_end",
            "wrist_d405_link",
        ):
            prim = _find_prim(stage, robot_root, name)
            if prim is not None:
                self._prims[name] = prim
                self._prim_paths[name] = prim.GetPath().pathString
        cube_prim = stage.GetPrimAtPath("/World/Environment/TargetGreen")
        if cube_prim is not None and cube_prim.IsValid():
            self._prims["TargetGreen"] = cube_prim
            self._prim_paths["TargetGreen"] = "/World/Environment/TargetGreen"
        self._max_lift_z_m: float = 0.0
        self._place_target_xy: Tuple[float, float] = (1.24, 0.22)
        self._step_count = 0
        self._static_bytes = None
        self._lidar_sensor = None
        if self.enable_lidar:
            lidar_prim = _find_prim(stage, robot_root, "rtx_lidar")
            if lidar_prim is not None:
                try:
                    from isaacsim.sensors.experimental.rtx import Lidar, LidarSensor

                    lidar = Lidar(lidar_prim.GetPath().pathString)
                    self._lidar_sensor = LidarSensor(lidar, annotators=["generic-model-output"])
                    logger.info("Attached RTX LidarSensor at %s", lidar_prim.GetPath().pathString)
                except Exception as exc:
                    logger.warning("Failed to attach RTX LidarSensor: %s", exc)
                    self._lidar_sensor = None

    def _live_world_pose(self, name: str) -> Optional[Tuple[Tuple[float, float, float], Tuple[float, float, float, float]]]:
        """Return live PhysX/Fabric world pose ``((x,y,z), (qx,qy,qz,qw))`` strictly read-only."""
        path_str = self._prim_paths.get(name)
        if self._rt_stage is not None and path_str is not None:
            try:
                import usdrt

                rt_prim = self._rt_stage.GetPrimAtPath(usdrt.Sdf.Path(path_str))
                if rt_prim and rt_prim.IsValid():
                    mat_attr = rt_prim.GetAttribute("omni:fabric:worldMatrix")
                    if mat_attr and mat_attr.IsValid():
                        m = mat_attr.Get()
                        if m is not None:
                            return _matrix_to_pose(m)
            except Exception:
                pass
        prim = self._prims.get(name)
        if prim is not None:
            import omni.usd

            return _matrix_to_pose(omni.usd.get_world_transform_matrix(prim))
        return None

    def _send_udp(self, payload: bytes) -> None:
        try:
            self._sock.sendto(payload, self.addr)
        except OSError:
            pass

    def _compute_static_batch(self) -> Optional[bytes]:
        import omni.usd

        mats = {k: omni.usd.get_world_transform_matrix(p) for k, p in self._prims.items()}
        edges = [
            ("base_footprint", "base_link"),
            ("base_link", "laser_frame"),
            ("base_link", "front_d415"),
            ("base_link", "arm_base"),
            ("gripper_end", "wrist_d405_link"),
        ]
        samples = []
        for parent, child in edges:
            if parent in mats and child in mats:
                t, q = _relative_pose(mats[parent], mats[child])
                samples.append((parent, child, 0, t, q))
        if not samples:
            return None
        return _dpt1_batch(samples, static=True)

    def publish_tf_and_truth(self) -> None:
        import omni.usd

        if not self._prims:
            return
        now_wall = time.time()
        now_mono = time.monotonic()
        stamp_ns = time.monotonic_ns()

        # Re-emit manifest + static TF on first step and every 50 steps (~1 Hz)
        if self._step_count % 50 == 0:
            self._send_udp(self._manifest_bytes)
            if self._static_bytes is None:
                self._static_bytes = self._compute_static_batch()
            if self._static_bytes is not None:
                self._send_udp(self._static_bytes)
        self._step_count += 1

        dyn_samples = []
        # base_link is the PhysX articulation root (base_footprint sits 0.065m below base_link).
        bl_pose = self._live_world_pose("base_link")
        if bl_pose is not None:
            t_bl, q_bl = bl_pose
            # Project base_link down by wheel_radius (0.065m) along local -Z to get base_footprint
            qx, qy, qz, qw = q_bl
            zx = 2.0 * (qx * qz + qw * qy)
            zy = 2.0 * (qy * qz - qw * qx)
            zz = 1.0 - 2.0 * (qx * qx + qy * qy)
            t_bf = (t_bl[0] - 0.065 * zx, t_bl[1] - 0.065 * zy, t_bl[2] - 0.065 * zz)
            q_bf = q_bl
            dyn_samples.append(("map", "base_footprint", stamp_ns, t_bf, q_bf))
            truth = {
                "header": {
                    "timestamp": now_wall,
                    "stamp_mono": now_mono,
                    "frame_id": "map",
                    "child_frame_id": "base_footprint",
                },
                "pose": {
                    "position": {"x": t_bf[0], "y": t_bf[1], "z": t_bf[2]},
                    "orientation": {"x": q_bf[0], "y": q_bf[1], "z": q_bf[2], "w": q_bf[3]},
                },
            }
            self._send_udp(b"TRTH" + json.dumps(truth, separators=(",", ":")).encode("utf-8"))

        arm_pose = self._live_world_pose("arm_base")
        l6_pose = self._live_world_pose("link6")
        if l6_pose is not None:
            # Compose live PhysX link6 pose with exact constant link6 -> gripper_end
            # (xyz=[0, 0, 0.16621], q_xyzw=[sqrt(0.5), 0, sqrt(0.5), 0])
            t6, q6 = l6_pose
            x6, y6, z6, w6 = q6
            # Rotate (0, 0, 0.16621) by q6: z-axis of q6 * 0.16621
            oz = 0.16621
            zx6 = 2.0 * (x6 * z6 + w6 * y6)
            zy6 = 2.0 * (y6 * z6 - w6 * x6)
            zz6 = 1.0 - 2.0 * (x6 * x6 + y6 * y6)
            t_ge = (t6[0] + oz * zx6, t6[1] + oz * zy6, t6[2] + oz * zz6)
            s2 = math.sqrt(0.5)
            # q_ge = q6 * q_l6_ge, where q_l6_ge = (s2, 0, s2, 0) (xyzw)
            q_ge = (
                w6 * s2 + y6 * s2,
                z6 * s2 - x6 * s2,
                w6 * s2 - y6 * s2,
                -x6 * s2 - z6 * s2,
            )
            ee_pose: Optional[Tuple[Tuple[float, float, float], Tuple[float, float, float, float]]] = (t_ge, q_ge)
        else:
            ee_pose = self._live_world_pose("gripper_end")

        if "TargetGreen" in self._prims:
            cube_pose = self._live_world_pose("TargetGreen")
            if cube_pose is not None:
                cpos = cube_pose[0]
                if cpos[2] > self._max_lift_z_m:
                    self._max_lift_z_m = float(cpos[2])
                if self._step_count == 1 or self._step_count % 5 == 0:
                    place_err = math.hypot(cpos[0] - self._place_target_xy[0], cpos[1] - self._place_target_xy[1])
                    eval_obj = {
                        "step": self._step_count,
                        "target_green_xyz": [round(cpos[0], 4), round(cpos[1], 4), round(cpos[2], 4)],
                        "max_lift_z_m": round(self._max_lift_z_m, 4),
                        "place_target_xy": list(self._place_target_xy),
                        "place_error_m": round(place_err, 4),
                        "picked_up": bool(self._max_lift_z_m >= 0.56),
                        "placed": bool(self._max_lift_z_m >= 0.56 and place_err <= 0.04 and cpos[2] <= 0.485),
                    }
                    self._send_udp(b"EVAL" + json.dumps(eval_obj, separators=(",", ":")).encode("utf-8"))
                if self._step_count == 1 or self._step_count % 50 == 0:
                    logger.info(
                        "step=%d TargetGreen=(%.3f, %.3f, %.3f) max_z=%.3f base_z=%.4f ee=(%.3f, %.3f, %.3f)",
                        self._step_count,
                        cpos[0],
                        cpos[1],
                        cpos[2],
                        self._max_lift_z_m,
                        float(bl_pose[0][2]) if bl_pose is not None else -1.0,
                        ee_pose[0][0] if ee_pose is not None else -1.0,
                        ee_pose[0][1] if ee_pose is not None else -1.0,
                        ee_pose[0][2] if ee_pose is not None else -1.0,
                    )
        if arm_pose is not None and ee_pose is not None:
            t_a, q_a = arm_pose
            t_e, q_e = ee_pose
            # Relative pose T_a^-1 * T_e
            ax, ay, az, aw = -q_a[0], -q_a[1], -q_a[2], q_a[3]
            dx, dy, dz = t_e[0] - t_a[0], t_e[1] - t_a[1], t_e[2] - t_a[2]
            # Rotate d by q_a^-1
            tx = 2.0 * (ay * dz - az * dy)
            ty = 2.0 * (az * dx - ax * dz)
            tz = 2.0 * (ax * dy - ay * dx)
            rx = dx + aw * tx + (ay * tz - az * ty)
            ry = dy + aw * ty + (az * tx - ax * tz)
            rz = dz + aw * tz + (ax * ty - ay * tx)
            # q_rel = q_a^-1 * q_e
            ex, ey, ez, ew = q_e
            q_rel = (
                aw * ex + ax * ew + ay * ez - az * ey,
                aw * ey - ax * ez + ay * ew + az * ex,
                aw * ez + ax * ey - ay * ex + az * ew,
                aw * ew - ax * ex - ay * ey - az * ez,
            )
            dyn_samples.append(("arm_base", "gripper_end", stamp_ns, (rx, ry, rz), q_rel))

        if dyn_samples:
            self._send_udp(_dpt1_batch(dyn_samples, static=False))

    def publish_lidar(self) -> None:
        if self._lidar_sensor is None:
            return
        try:
            from isaacsim.sensors.experimental.rtx import parse_generic_model_output_data

            data, _ = self._lidar_sensor.get_data("generic-model-output")
            if data is None:
                return
            gmo = parse_generic_model_output_data(data)
            n = int(getattr(gmo, "numElements", 0))
            if n <= 0:
                return
            gx = np.asarray(gmo.x, dtype=np.float32)
            gy = np.asarray(gmo.y, dtype=np.float32)
            gz = np.asarray(gmo.z, dtype=np.float32)
            intensity = np.asarray(gmo.scalar, dtype=np.float32) if hasattr(gmo, "scalar") else np.ones(n, dtype=np.float32)

            # GenericModelOutput default coordType: SPHERICAL (az_deg, el_deg, range_m)
            coord_type = getattr(gmo, "coordType", None)
            is_spherical = True
            if coord_type is not None and "CARTESIAN" in str(coord_type).upper():
                is_spherical = False

            if is_spherical:
                valid = np.isfinite(gz) & (gz > 0.05) & (gz < 100.0)
                if not np.any(valid):
                    return
                az = np.radians(gx[valid])
                el = np.radians(gy[valid])
                r = gz[valid]
                cos_el = np.cos(el)
                px = r * cos_el * np.cos(az)
                py = r * cos_el * np.sin(az)
                pz = r * np.sin(el)
                inten = intensity[valid]
            else:
                valid = np.isfinite(gx) & np.isfinite(gy) & np.isfinite(gz)
                if not np.any(valid):
                    return
                px, py, pz, inten = gx[valid], gy[valid], gz[valid], intensity[valid]

            pts = np.stack([px, py, pz, inten], axis=1).astype("<f4", copy=False)
            if self.lidar_max_points > 0 and pts.shape[0] > self.lidar_max_points:
                stride = max(1, pts.shape[0] // self.lidar_max_points)
                pts = np.ascontiguousarray(pts[::stride][: self.lidar_max_points])
            ts_ns = int(getattr(gmo, "timestampNs", 0))
            stamp_s = ts_ns * 1e-9 if ts_ns > 0 else time.time()
            cloud = _XYZI_CLOUD_HDR.pack(float(stamp_s), int(pts.shape[0])) + pts.tobytes()

            self._lidar_seq = (self._lidar_seq + 1) & 0xFFFFFFFF
            num_chunks = max(1, (len(cloud) + _UDP_CHUNK_BYTES - 1) // _UDP_CHUNK_BYTES)
            for idx in range(num_chunks):
                chunk = cloud[idx * _UDP_CHUNK_BYTES : (idx + 1) * _UDP_CHUNK_BYTES]
                self._send_udp(_XYZI_CHUNK_HDR.pack(b"XYZI", self._lidar_seq, idx, num_chunks) + chunk)
        except Exception as exc:
            logger.debug("LiDAR read skipped: %s", exc)

    def close(self) -> None:
        try:
            self._sock.close()
        except OSError:
            pass


def _configure_stage(port: int, *, disable_cameras: bool) -> None:
    import omni.usd

    stage = omni.usd.get_context().get_stage()
    if stage is None:
        return
    for prim in stage.Traverse():
        tattr = prim.GetAttribute("node:type")
        if not tattr or not tattr.IsValid():
            continue
        ntype = tattr.Get()
        if not ntype:
            continue
        if ntype.startswith("isaacsim.ucx.nodes."):
            pattr = prim.GetAttribute("inputs:port")
            if pattr and pattr.IsValid():
                pattr.Set(int(port))
        if disable_cameras and ntype == "isaacsim.core.nodes.IsaacCreateRenderProduct":
            eattr = prim.GetAttribute("inputs:enabled")
            if eattr and eattr.IsValid():
                eattr.Set(False)


def _set_action_graphs_enabled(enabled: bool) -> None:
    import omni.graph.core as og
    import omni.usd

    stage = omni.usd.get_context().get_stage()
    if stage is None:
        return
    for prim in stage.Traverse():
        path = prim.GetPath().pathString
        if not path.endswith("/ActionGraph"):
            continue
        g = og.get_graph_by_path(path)
        if g is not None and g.is_valid():
            g.set_disabled(not enabled)


def _resolve_physics_dt(override_dt: Optional[float]) -> float:
    if override_dt is not None:
        return float(override_dt)
    import omni.usd
    from pxr import UsdPhysics

    stage = omni.usd.get_context().get_stage()
    if stage is not None:
        for prim in stage.Traverse():
            if prim.IsA(UsdPhysics.Scene):
                attr = prim.GetAttribute("physxScene:timeStepsPerSecond")
                val = attr.Get() if attr and attr.IsValid() else None
                if val:
                    return 1.0 / float(val)
    return 1.0 / 200.0


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    os.environ.setdefault("UCX_TLS", "tcp,cuda_copy,self")
    os.environ.setdefault("UCX_NET_DEVICES", "all")

    scene_path = str(Path(args.scene).resolve())
    if not Path(scene_path).exists():
        raise FileNotFoundError(f"Scene not found: {scene_path}")

    saved_argv = sys.argv
    sys.argv = [sys.argv[0]]
    from isaacsim import SimulationApp

    sim_app = SimulationApp(
        {
            "headless": bool(args.headless),
            "extra_args": [
                "--enable", "isaacsim.ucx.nodes",
                "--enable", "isaacsim.sensors.experimental.rtx",
                "--enable", "isaacsim.sensors.physics",
            ],
        }
    )
    sys.argv = saved_argv

    import isaacsim.core.experimental.utils.app as app_utils
    from isaacsim.core.rendering_manager import RenderingManager
    from isaacsim.core.simulation_manager import SimulationManager
    from isaacsim.core.utils.stage import is_stage_loading, open_stage
    from isaacsim.ucx.core import add_listener, remove_listener
    import omni.usd

    rng = np.random.default_rng(int(args.seed))

    def _maybe_randomize_cubes() -> None:
        if not args.randomize_cubes:
            return
        from pxr import Gf, UsdGeom

        stage = omni.usd.get_context().get_stage()
        if stage is None:
            return
        prim = stage.GetPrimAtPath("/World/Environment/TargetGreen")
        if prim and prim.IsValid():
            dx = float(rng.uniform(-0.02, 0.02))
            dy = float(rng.uniform(-0.025, 0.025))
            UsdGeom.XformCommonAPI(prim).SetTranslate(Gf.Vec3d(1.26 + dx, 0.0 + dy, 0.474))
            logger.info("Randomized TargetGreen -> (%.3f, %.3f, 0.474)", 1.26 + dx, dy)

    def load_and_init() -> float:
        logger.info("Opening scene: %s", scene_path)
        if not open_stage(scene_path):
            raise RuntimeError(f"Failed to open stage: {scene_path}")
        while is_stage_loading():
            sim_app.update()
        _maybe_randomize_cubes()
        _configure_stage(args.port, disable_cameras=args.disable_cameras)
        dt = _resolve_physics_dt(args.sim_dt)
        SimulationManager.set_physics_dt(dt)
        _set_action_graphs_enabled(False)
        app_utils.play()
        SimulationManager.step(steps=1)
        RenderingManager.render()
        app_utils.pause()
        RenderingManager.render()
        logger.info(
            "Stage initialized (physics %.1f Hz, control %.1f Hz, render every %d).",
            1.0 / dt,
            1.0 / (dt * max(1, args.substeps)),
            max(1, args.render_every),
        )
        return dt

    sidecar = SidecarPublisher(
        args.sidecar_host,
        args.sidecar_port,
        enable_lidar=not args.disable_lidar,
        lidar_max_points=args.lidar_max_points,
    )
    recorder = OverviewCameraRecorder(Path(args.record_dir)) if args.record_dir else None
    listener = None
    try:
        load_and_init()
        listener = add_listener(args.port)
        logger.info(
            "Listening on UCX port %d (UDP sidecar -> %s:%d). Waiting for client...",
            listener.get_port(),
            args.sidecar_host,
            args.sidecar_port,
        )

        was_connected = False
        render_counter = 0
        substeps = max(1, int(args.substeps))
        render_every = max(1, int(args.render_every))

        while sim_app.is_running():
            connected = listener.is_connected()
            if not connected:
                if was_connected:
                    logger.info("UCX client disconnected - resetting stage...")
                    app_utils.stop()
                    for _ in range(3):
                        sim_app.update()
                    load_and_init()
                    was_connected = False
                    render_counter = 0
                    logger.info("Waiting for UCX client...")
                connected = listener.wait_for_connection(timeout_ms=_POLL_TIMEOUT_MS)
                sim_app.update()
                if connected:
                    was_connected = True
                    render_counter = 0
                    logger.info("UCX client connected - starting simulation.")
                    stage = omni.usd.get_context().get_stage()
                    sidecar.bind_stage(stage)
                    if recorder is not None:
                        recorder.bind_stage(stage)
                    _set_action_graphs_enabled(True)
                    app_utils.play()
            else:
                if not was_connected:
                    was_connected = True
                    render_counter = 0
                    logger.info("UCX client connected - starting simulation.")
                    stage = omni.usd.get_context().get_stage()
                    sidecar.bind_stage(stage)
                    if recorder is not None:
                        recorder.bind_stage(stage)
                    _set_action_graphs_enabled(True)
                    app_utils.play()
                try:
                    SimulationManager.step(steps=substeps)
                    sidecar.publish_tf_and_truth()
                    if render_counter % render_every == 0:
                        RenderingManager.render()
                        sidecar.publish_lidar()
                        if recorder is not None:
                            recorder.capture()
                    render_counter += 1
                except Exception as exc:
                    logger.warning("Simulation step error: %s - resetting stage.", exc)
                    app_utils.stop()
                    for _ in range(3):
                        sim_app.update()
                    load_and_init()
                    was_connected = False
                    render_counter = 0
    finally:
        sidecar.close()
        if listener is not None:
            listener.stop_progress_thread()
            listener.shutdown()
            remove_listener(args.port)
        app_utils.stop()
        sim_app.close()


if __name__ == "__main__":
    main()
