#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Perception monitor node for the Tracer Mini + ReBot B601-RS Isaac Sim demo.

Consumes live:
  - ``lidar_cloud`` (``cloud.XYZI/v1``) -> computes forward obstacle clearance in front sector
  - ``imu`` (``imu/v1``) -> monitors gravity norm and yaw rate
  - ``camera_front_rgb`` (mast D415 640x480 rgb8) -> detects green target cube + optional PNG snapshot
  - ``camera_wrist_rgb`` (dorsal D405 640x480 rgb8) -> verifies close-up target view + optional PNG snapshot

Emits ``perception_status`` JSON every update.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import struct
import zlib
from typing import Any, Dict, Optional

import numpy as np
import pyarrow as pa

from dora_isaac_sim_ucx.nav_codec import decode_cloud_xyzi_v1


def write_rgb_png(path: Path, rgb: np.ndarray) -> None:
    """Write an ``(H, W, 3)`` uint8 RGB image to PNG using only Python stdlib ``zlib``."""
    h, w, c = rgb.shape
    assert c == 3
    raw_rows = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw_rows, 6)) + chunk(b"IEND", b"")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)


def detect_green_cube(rgb: np.ndarray) -> Dict[str, Any]:
    """Detect bright green target pixels (``TargetGreen``) using green-excess thresholding."""
    r = rgb[:, :, 0].astype(np.int16)
    g = rgb[:, :, 1].astype(np.int16)
    b = rgb[:, :, 2].astype(np.int16)
    mask = (g > 110) & ((g - r) > 35) & ((g - b) > 35)
    count = int(mask.sum())
    if count < 10:
        return {"detected": False, "pixels": count}
    ys, xs = np.nonzero(mask)
    return {
        "detected": True,
        "pixels": count,
        "cx": round(float(xs.mean()), 1),
        "cy": round(float(ys.mean()), 1),
    }


def main() -> None:
    from dora import Node  # noqa: PLC0415

    snap_dir_str = (os.environ.get("DEMO_SNAPSHOT_DIR") or "").strip()
    snap_dir = Path(snap_dir_str) if snap_dir_str else None
    record_all = (os.environ.get("DEMO_RECORD_FRAMES") or "0").strip() == "1"

    node = Node()
    state: Dict[str, Any] = {
        "lidar_frames": 0,
        "lidar_points": 0,
        "front_clearance_m": None,
        "imu_frames": 0,
        "imu_z_g": None,
        "front_frames": 0,
        "front_mean": None,
        "front_green_target": {"detected": False, "pixels": 0},
        "wrist_frames": 0,
        "wrist_mean": None,
        "wrist_green_target": {"detected": False, "pixels": 0},
    }
    saved_front_init = False
    saved_wrist_init = False
    last_front_rgb: Optional[np.ndarray] = None
    last_wrist_rgb: Optional[np.ndarray] = None

    def emit() -> None:
        raw = json.dumps(state, separators=(",", ":")).encode("utf-8")
        node.send_output("perception_status", pa.array(np.frombuffer(raw, dtype=np.uint8), type=pa.uint8()))

    for event in node:
        etype = event["type"]
        if etype == "INPUT":
            pid = event["id"]
            if pid == "lidar_cloud":
                raw = bytes(event["value"].to_pylist())
                try:
                    _, pts = decode_cloud_xyzi_v1(raw)
                except Exception:
                    continue
                state["lidar_frames"] += 1
                state["lidar_points"] = int(pts.shape[0])
                # Forward safety corridor in laser_frame: x > 0.15 m, |y| < 0.25 m, z in [-0.25, 0.35] m
                fwd = pts[(pts[:, 0] > 0.15) & (np.abs(pts[:, 1]) < 0.25) & (pts[:, 2] > -0.25) & (pts[:, 2] < 0.35)]
                if fwd.shape[0] > 0:
                    state["front_clearance_m"] = round(float(np.min(fwd[:, 0])), 3)
                emit()
            elif pid == "imu":
                try:
                    obj = json.loads(bytes(event["value"].to_pylist()).decode("utf-8"))
                    state["imu_frames"] += 1
                    state["imu_z_g"] = round(float(obj["linear_acceleration"]["z"]), 3)
                except Exception:
                    pass
            elif pid == "camera_front_rgb":
                meta = event.get("metadata") or {}
                w, h = int(meta.get("width", 640)), int(meta.get("height", 480))
                raw = bytes(event["value"].to_pylist())
                if len(raw) >= w * h * 3:
                    rgb = np.frombuffer(raw[: w * h * 3], dtype=np.uint8).reshape((h, w, 3))
                    last_front_rgb = rgb.copy()
                    state["front_frames"] += 1
                    state["front_mean"] = round(float(rgb.mean()), 1)
                    state["front_green_target"] = detect_green_cube(rgb)
                    if snap_dir is not None and not saved_front_init and state["front_frames"] >= 2:
                        write_rgb_png(snap_dir / "front_d415_start.png", rgb)
                        saved_front_init = True
                    if snap_dir is not None and record_all:
                        write_rgb_png(snap_dir / "front_seq" / f"front_{state['front_frames']:05d}.png", rgb)
                    emit()
            elif pid == "camera_wrist_rgb":
                meta = event.get("metadata") or {}
                w, h = int(meta.get("width", 640)), int(meta.get("height", 480))
                raw = bytes(event["value"].to_pylist())
                if len(raw) >= w * h * 3:
                    rgb = np.frombuffer(raw[: w * h * 3], dtype=np.uint8).reshape((h, w, 3))
                    last_wrist_rgb = rgb.copy()
                    state["wrist_frames"] += 1
                    state["wrist_mean"] = round(float(rgb.mean()), 1)
                    state["wrist_green_target"] = detect_green_cube(rgb)
                    if snap_dir is not None and not saved_wrist_init and state["wrist_frames"] >= 2:
                        write_rgb_png(snap_dir / "wrist_d405_start.png", rgb)
                        saved_wrist_init = True
                    if snap_dir is not None and record_all:
                        write_rgb_png(snap_dir / "wrist_seq" / f"wrist_{state['wrist_frames']:05d}.png", rgb)
                    emit()
        elif etype in ("STOP", "INPUT_CLOSED"):
            break

    # Save final frames on clean shutdown so user sees end-of-mission camera views
    if snap_dir is not None:
        if last_front_rgb is not None:
            write_rgb_png(snap_dir / "front_d415_final.png", last_front_rgb)
        if last_wrist_rgb is not None:
            write_rgb_png(snap_dir / "wrist_d405_final.png", last_wrist_rgb)
    print(f"[perception_monitor] exiting cleanly: {json.dumps(state)}", flush=True)


if __name__ == "__main__":
    main()
