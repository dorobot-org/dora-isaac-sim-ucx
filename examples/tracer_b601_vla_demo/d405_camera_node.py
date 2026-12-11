#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Lightweight V4L2/OpenCV UVC Camera Dora Node (e.g. Intel RealSense D405 RGB).

Captures live RGB frames from a UVC video device (auto-detecting Intel RealSense D405
YUYV color stream if ``CAMERA_DEVICE`` is unset or ``auto``), stamps every frame with
local ``CLOCK_MONOTONIC`` nanoseconds at capture time (``capture_mono_ns``), and
publishes uint8 RGB bytes on ``CAMERA_OUTPUT_ID`` (default: ``camera_wrist_rgb``).
"""

from __future__ import annotations

import glob
import os
from pathlib import Path
import subprocess
import time
from typing import Optional

import cv2
import numpy as np
import pyarrow as pa


def _discover_d405_yuyv_device() -> Optional[str]:
    """Find the YUYV color /dev/videoN node belonging to an Intel RealSense D405."""
    candidates: list[str] = []
    for sys_path in sorted(glob.glob("/sys/class/video4linux/video*")):
        name_file = Path(sys_path) / "name"
        if not name_file.exists():
            continue
        name = name_file.read_text(encoding="utf-8", errors="ignore").strip()
        if "RealSense" in name or "405" in name:
            dev = f"/dev/{Path(sys_path).name}"
            candidates.append(dev)

    # Probe candidates in reverse order (D405 color YUYV is typically the highest-numbered capture node)
    for dev in reversed(candidates):
        cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap.release()
            continue
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"YUYV"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        ok, frame = cap.read()
        cap.release()
        if ok and frame is not None and frame.ndim == 3 and frame.shape[2] == 3:
            return dev
    return None


def main() -> None:
    from dora import Node  # noqa: PLC0415

    dev_cfg = (os.environ.get("CAMERA_DEVICE") or "auto").strip()
    output_id = (os.environ.get("CAMERA_OUTPUT_ID") or "camera_wrist_rgb").strip()
    width = int(os.environ.get("CAMERA_WIDTH") or "640")
    height = int(os.environ.get("CAMERA_HEIGHT") or "480")
    fps = int(os.environ.get("CAMERA_FPS") or "30")

    dev = _discover_d405_yuyv_device() if dev_cfg.lower() == "auto" else dev_cfg
    if not dev:
        raise RuntimeError("No RealSense D405 YUYV color camera found; set CAMERA_DEVICE=/dev/videoN")

    # Optional V4L2 manual exposure / brightness / gamma tuning (e.g. bright overhead D435i)
    ctrls: list[str] = []
    if os.environ.get("CAMERA_EXPOSURE"):
        ctrls.extend(["exposure_auto=1", f"exposure_absolute={int(os.environ['CAMERA_EXPOSURE'])}"])
    if os.environ.get("CAMERA_BRIGHTNESS"):
        ctrls.append(f"brightness={int(os.environ['CAMERA_BRIGHTNESS'])}")
    if os.environ.get("CAMERA_GAMMA"):
        ctrls.append(f"gamma={int(os.environ['CAMERA_GAMMA'])}")
    if ctrls:
        subprocess.run(["v4l2-ctl", "-d", dev, f"--set-ctrl={','.join(ctrls)}"], check=False)

    cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"YUYV"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open camera device {dev}")

    print(f"[d405_camera] opened {dev} -> {output_id} ({width}x{height}@{fps})", flush=True)
    node = Node()
    frames_sent = 0
    try:
        for event in node:
            etype = event["type"]
            if etype == "STOP":
                break
            if etype != "INPUT" or event["id"] != "tick":
                continue

            ok, bgr = cap.read()
            cap_ns = time.monotonic_ns()
            if not ok or bgr is None:
                continue
            rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), dtype=np.uint8)
            h, w, _ = rgb.shape
            node.send_output(
                output_id,
                pa.array(rgb.reshape(-1), type=pa.uint8()),
                metadata={
                    "width": w,
                    "height": h,
                    "encoding": "rgb8",
                    "capture_mono_ns": str(cap_ns),
                },
            )
            frames_sent += 1
    finally:
        cap.release()
        print(f"[d405_camera] closed {dev}, frames_sent={frames_sent}", flush=True)


if __name__ == "__main__":
    main()
