# SPDX-License-Identifier: Apache-2.0
"""``dora-nav`` sensor, odometry, and diff-drive kinematics codecs.

Matches the frozen ``dora-nav`` v1/v2 contracts in ``SENSOR_CONTRACT.md`` and
``types/types.yaml``:
  - ``cloud.XYZI/v1``: ``<dI`` (f64 stamp_s, u32 N) + ``N x 4 x f32`` (x, y, z, intensity)
  - ``cloud.MID360/v1``: 20-byte header (``<I4BdB3B``) + ``N x 24-byte`` points (``<4fIBB2B``)
  - ``imu/v1``: JSON with ``linear_acceleration`` in **g** (``m/s^2 / 9.80665``) and ``angular_velocity`` in rad/s
  - ``odom.wheel/v2``: JSON with ``frame_id="wheel_odom"``, ``child_frame_id="wheel_base_footprint"``
  - ``pose.map_base/v1``: JSON with ``frame_id="map"``, ``child_frame_id="base_footprint"``
"""

from __future__ import annotations

import math
import struct
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

GRAVITY_M_S2: float = 9.80665

_XYZI_HEADER = struct.Struct("<dI")
_MID360_HEADER = struct.Struct("<I4BdB3B")
_MID360_POINT_DTYPE = np.dtype(
    [
        ("x", "<f4"),
        ("y", "<f4"),
        ("z", "<f4"),
        ("intensity", "<f4"),
        ("offset_ns", "<u4"),
        ("tag", "u1"),
        ("line", "u1"),
        ("_pad0", "u1"),
        ("_pad1", "u1"),
    ]
)
assert _XYZI_HEADER.size == 12
assert _MID360_HEADER.size == 20
assert _MID360_POINT_DTYPE.itemsize == 24


def diff_drive_wheel_velocities(
    linear_x_m_s: float,
    angular_z_rad_s: float,
    *,
    wheel_radius_m: float = 0.065,
    track_width_m: float = 0.2624,
) -> Tuple[float, float, float, float]:
    """Convert planar ``(v_x, omega_z)`` into 4-wheel skid-steer angular velocities ``(fl, fr, rl, rr)`` in rad/s."""
    half_track = 0.5 * float(track_width_m)
    inv_r = 1.0 / float(wheel_radius_m)
    w_left = (float(linear_x_m_s) - float(angular_z_rad_s) * half_track) * inv_r
    w_right = (float(linear_x_m_s) + float(angular_z_rad_s) * half_track) * inv_r
    return (w_left, w_right, w_left, w_right)


def wheel_velocities_to_twist(
    w_fl: float,
    w_fr: float,
    w_rl: float,
    w_rr: float,
    *,
    wheel_radius_m: float = 0.065,
    track_width_m: float = 0.2624,
) -> Tuple[float, float]:
    """Convert 4-wheel angular velocities (rad/s) back into ``(linear_x_m_s, angular_z_rad_s)``."""
    v_left = 0.5 * (float(w_fl) + float(w_rl)) * float(wheel_radius_m)
    v_right = 0.5 * (float(w_fr) + float(w_rr)) * float(wheel_radius_m)
    v_x = 0.5 * (v_left + v_right)
    omega_z = (v_right - v_left) / float(track_width_m)
    return (v_x, omega_z)


def encode_cloud_xyzi_v1(points_xyzi: np.ndarray, stamp_s: float) -> bytes:
    """Encode ``(N, 4)`` float32 array into ``cloud.XYZI/v1`` bytes."""
    pts = np.ascontiguousarray(points_xyzi, dtype="<f4")
    if pts.ndim != 2 or pts.shape[1] != 4:
        raise ValueError(f"Expected (N, 4) float32 points, got shape {pts.shape}")
    header = _XYZI_HEADER.pack(float(stamp_s), int(pts.shape[0]))
    return header + pts.tobytes()


def decode_cloud_xyzi_v1(buf: bytes | bytearray | memoryview) -> Tuple[float, np.ndarray]:
    """Decode ``cloud.XYZI/v1`` bytes into ``(stamp_s, points_xyzi[N, 4])``."""
    mv = memoryview(buf)
    if len(mv) < _XYZI_HEADER.size:
        raise ValueError(f"Truncated cloud.XYZI/v1 header: {len(mv)} bytes")
    stamp_s, n_points = _XYZI_HEADER.unpack_from(mv, 0)
    expected = _XYZI_HEADER.size + n_points * 16
    if len(mv) != expected:
        raise ValueError(f"cloud.XYZI/v1 payload length mismatch: got {len(mv)}, expected {expected}")
    if n_points == 0:
        return stamp_s, np.empty((0, 4), dtype="<f4")
    pts = np.frombuffer(mv[_XYZI_HEADER.size :], dtype="<f4").reshape((n_points, 4)).copy()
    return stamp_s, pts


def encode_cloud_mid360_v1(
    points_xyzi: np.ndarray,
    stamp_s: float,
    *,
    seq: int = 0,
    offset_ns: Optional[np.ndarray] = None,
    lines: Optional[np.ndarray] = None,
    version: int = 1,
) -> bytes:
    """Encode ``(N, 4)`` float32 points into ``cloud.MID360/v1`` bytes."""
    pts = np.ascontiguousarray(points_xyzi, dtype="<f4")
    if pts.ndim != 2 or pts.shape[1] != 4:
        raise ValueError(f"Expected (N, 4) float32 points, got shape {pts.shape}")
    n = int(pts.shape[0])
    # Magic "M360" -> bytes (0x4D, 0x33, 0x36, 0x30) or little-endian u32
    header = _MID360_HEADER.pack(
        int(seq) & 0xFFFFFFFF,
        version & 0xFF,
        0,  # flags
        0,  # lidar_type
        0,  # reserved
        float(stamp_s),
        0,  # coord_type (0 = lidar frame)
        0,
        0,
        0,
    )
    if n == 0:
        return header
    structured = np.zeros(n, dtype=_MID360_POINT_DTYPE)
    structured["x"] = pts[:, 0]
    structured["y"] = pts[:, 1]
    structured["z"] = pts[:, 2]
    structured["intensity"] = pts[:, 3]
    if offset_ns is not None:
        structured["offset_ns"] = np.asarray(offset_ns, dtype="<u4")
    if lines is not None:
        structured["line"] = np.asarray(lines, dtype="u1")
    return header + structured.tobytes()


def decode_cloud_mid360_v1(buf: bytes | bytearray | memoryview) -> Tuple[int, float, np.ndarray]:
    """Decode ``cloud.MID360/v1`` bytes into ``(seq, stamp_s, structured_points)``."""
    mv = memoryview(buf)
    if len(mv) < _MID360_HEADER.size:
        raise ValueError(f"Truncated cloud.MID360/v1 header: {len(mv)} bytes")
    seq, _ver, _flags, _ltype, _res, stamp_s, _ctype, _p0, _p1, _p2 = _MID360_HEADER.unpack_from(mv, 0)
    rem = len(mv) - _MID360_HEADER.size
    if rem % _MID360_POINT_DTYPE.itemsize != 0:
        raise ValueError(f"Invalid cloud.MID360/v1 payload size: {rem}")
    pts = np.frombuffer(mv[_MID360_HEADER.size :], dtype=_MID360_POINT_DTYPE).copy()
    return seq, stamp_s, pts


def build_imu_v1_payload(
    *,
    timestamp_s: float,
    linear_accel_m_s2: Sequence[float],
    angular_vel_rad_s: Sequence[float],
    frame_id: str = "imu_link",
) -> Dict[str, Any]:
    """Build ``dora-nav`` ``imu/v1`` JSON payload (linear acceleration in **g**)."""
    inv_g = 1.0 / GRAVITY_M_S2
    return {
        "header": {
            "timestamp": float(timestamp_s),
            "frame_id": frame_id,
        },
        "linear_acceleration": {
            "x": float(linear_accel_m_s2[0]) * inv_g,
            "y": float(linear_accel_m_s2[1]) * inv_g,
            "z": float(linear_accel_m_s2[2]) * inv_g,
        },
        "angular_velocity": {
            "x": float(angular_vel_rad_s[0]),
            "y": float(angular_vel_rad_s[1]),
            "z": float(angular_vel_rad_s[2]),
        },
    }


def build_odom_wheel_v2_payload(
    *,
    timestamp_s: float,
    stamp_mono_s: float,
    seq: int,
    position_xyz: Sequence[float],
    orientation_xyzw: Sequence[float],
    linear_xyz: Sequence[float],
    angular_xyz: Sequence[float],
    frame_id: str = "wheel_odom",
    child_frame_id: str = "wheel_base_footprint",
) -> Dict[str, Any]:
    """Build ``dora-nav`` ``odom.wheel/v2`` JSON payload."""
    return {
        "header": {
            "timestamp": float(timestamp_s),
            "stamp_mono": float(stamp_mono_s),
            "seq": int(seq),
            "frame_id": frame_id,
            "child_frame_id": child_frame_id,
        },
        "pose": {
            "position": {
                "x": float(position_xyz[0]),
                "y": float(position_xyz[1]),
                "z": float(position_xyz[2]),
            },
            "orientation": {
                "x": float(orientation_xyzw[0]),
                "y": float(orientation_xyzw[1]),
                "z": float(orientation_xyzw[2]),
                "w": float(orientation_xyzw[3]),
            },
        },
        "twist": {
            "linear": {
                "x": float(linear_xyz[0]),
                "y": float(linear_xyz[1]),
                "z": float(linear_xyz[2]),
            },
            "angular": {
                "x": float(angular_xyz[0]),
                "y": float(angular_xyz[1]),
                "z": float(angular_xyz[2]),
            },
        },
    }


def build_pose_map_base_v1_payload(
    *,
    timestamp_s: float,
    stamp_mono_s: float,
    position_xyz: Sequence[float],
    orientation_xyzw: Sequence[float],
    frame_id: str = "map",
    child_frame_id: str = "base_footprint",
) -> Dict[str, Any]:
    """Build ``dora-nav`` ``pose.map_base/v1`` (``sim.truth``) JSON payload."""
    return {
        "header": {
            "timestamp": float(timestamp_s),
            "stamp_mono": float(stamp_mono_s),
            "frame_id": frame_id,
            "child_frame_id": child_frame_id,
        },
        "pose": {
            "position": {
                "x": float(position_xyz[0]),
                "y": float(position_xyz[1]),
                "z": float(position_xyz[2]),
            },
            "orientation": {
                "x": float(orientation_xyzw[0]),
                "y": float(orientation_xyzw[1]),
                "z": float(orientation_xyzw[2]),
                "w": float(orientation_xyzw[3]),
            },
        },
    }


def yaw_to_quat_xyzw(yaw: float) -> Tuple[float, float, float, float]:
    half = 0.5 * float(yaw)
    return (0.0, 0.0, math.sin(half), math.cos(half))
