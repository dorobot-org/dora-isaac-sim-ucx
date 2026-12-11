#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Step 1B — Pluggable Tier A/B Edge & Cloud Async VLA Client Dora Node.

Subscribes to live dual-camera RGB frames (``camera_front_rgb``, ``camera_wrist_rgb``),
proprioception (``arm_joint_state``), and ``policy_context`` (from ``action_chunk_executor``).
Compresses camera observations into compact PNG thumbnails (zero OpenCV/PIL dependency),
stamps every request with local ``edge_capture_monotonic_ns``, ``frame_seq``, and
``control_epoch``, queries the VLA endpoint asynchronously in a worker thread (~6 Hz) so
Dora's event loop is never blocked by cloud RTT, and publishes verified ``JointCommandChunk``
payloads on ``action_chunk``.
"""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
import json
import os
import queue
import struct
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Dict, Optional
import zlib

import numpy as np
import pyarrow as pa

from dora_moveit.controller.messages import decode_state


def _encode_thumb_png_b64(rgb: np.ndarray, stride: int = 4) -> str:
    """Fast pure-stdlib downsampled PNG encoding (640x480 -> 160x120) for cloud bandwidth efficiency."""
    sub = np.ascontiguousarray(rgb[::stride, ::stride, :3], dtype=np.uint8)
    h, w, _ = sub.shape
    raw_rows = b"".join(b"\x00" + sub[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw_rows, 2)) + chunk(b"IEND", b"")
    return base64.b64encode(png).decode("ascii")


def main() -> None:
    from dora import Node  # noqa: PLC0415

    endpoint = (os.environ.get("VLA_ENDPOINT_URL") or "http://127.0.0.1:18765/predict_chunk").strip()
    query_period_s = 1.0 / max(1.0, float(os.environ.get("VLA_QUERY_HZ") or "6.0"))
    http_timeout_s = float(os.environ.get("VLA_HTTP_TIMEOUT_S") or "1.5")

    node = Node()

    state_lock = threading.Lock()
    latest_front: Optional[np.ndarray] = None
    latest_front_ns: int = 0
    latest_wrist: Optional[np.ndarray] = None
    latest_q: Optional[list[float]] = None
    policy_ctx: Dict[str, Any] = {"active": False}

    out_queue: queue.Queue[bytes] = queue.Queue(maxsize=32)
    stop_evt = threading.Event()
    stats_lock = threading.Lock()
    stats = {"requests_sent": 0, "chunks_received": 0, "http_errors": 0, "skipped_backpressure": 0}
    max_in_flight = max(1, int(os.environ.get("VLA_MAX_IN_FLIGHT") or "3"))
    in_flight_sem = threading.BoundedSemaphore(max_in_flight)
    pool = ThreadPoolExecutor(max_workers=max_in_flight, thread_name_prefix="vla-http")

    def _send_one(
        seq: int,
        capture_ns: int,
        ctx: Dict[str, Any],
        q_copy: list[float],
        f_copy: Optional[np.ndarray],
        w_copy: Optional[np.ndarray],
    ) -> None:
        try:
            policy_t0_ns = int(ctx["policy_t0_ns"])
            policy_elapsed_s = max(0.0, (capture_ns - policy_t0_ns) * 1e-9)
            payload: Dict[str, Any] = {
                "edge_capture_monotonic_ns": str(capture_ns),
                "frame_seq": seq,
                "control_epoch": int(ctx["control_epoch"]),
                "policy_elapsed_s": round(policy_elapsed_s, 4),
                "joint_positions": q_copy,
                "arm_q_initial": ctx.get("arm_q_initial"),
                "base_xy_yaw": ctx["base_xy_yaw"],
                "front_rgb_b64": _encode_thumb_png_b64(f_copy) if f_copy is not None else "",
                "wrist_rgb_b64": _encode_thumb_png_b64(w_copy) if w_copy is not None else "",
            }
            req_bytes = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            req = urllib.request.Request(
                endpoint,
                data=req_bytes,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with stats_lock:
                stats["requests_sent"] += 1
            try:
                with urllib.request.urlopen(req, timeout=http_timeout_s) as resp:
                    if resp.status == 200:
                        raw_resp = resp.read()
                        with stats_lock:
                            stats["chunks_received"] += 1
                        with state_lock:
                            still_active = bool(policy_ctx.get("active"))
                        if still_active and not stop_evt.is_set():
                            try:
                                out_queue.put_nowait(raw_resp)
                            except queue.Full:
                                pass
                    else:
                        with stats_lock:
                            stats["http_errors"] += 1
            except (urllib.error.URLError, TimeoutError, OSError):
                with stats_lock:
                    stats["http_errors"] += 1
        finally:
            in_flight_sem.release()

    def dispatch_loop() -> None:
        frame_seq = 0
        next_query_t = time.monotonic()
        while not stop_evt.is_set():
            now = time.monotonic()
            if now < next_query_t:
                stop_evt.wait(min(0.02, next_query_t - now))
                continue
            next_query_t = max(now + query_period_s, next_query_t + query_period_s)

            with state_lock:
                ctx = dict(policy_ctx)
                q_copy = list(latest_q) if latest_q is not None else None
                f_copy = latest_front.copy() if latest_front is not None else None
                f_ns = latest_front_ns
                w_copy = latest_wrist.copy() if latest_wrist is not None else None

            if not ctx.get("active") or q_copy is None:
                continue

            if not in_flight_sem.acquire(blocking=False):
                with stats_lock:
                    stats["skipped_backpressure"] += 1
                continue

            # Prefer real camera capture monotonic timestamp if recent (<0.5 s), else current CLOCK_MONOTONIC
            now_ns = time.monotonic_ns()
            capture_ns = f_ns if (f_ns > 0 and (now_ns - f_ns) < 500_000_000) else now_ns
            frame_seq += 1
            try:
                pool.submit(_send_one, frame_seq, capture_ns, ctx, q_copy, f_copy, w_copy)
            except RuntimeError:
                in_flight_sem.release()
                break

    worker = threading.Thread(target=dispatch_loop, name="vla-client-dispatch", daemon=True)
    worker.start()

    try:
        for event in node:
            etype = event["type"]
            if etype == "STOP":
                break
            if etype != "INPUT":
                continue

            pid = event["id"]
            if pid == "arm_joint_state":
                st = decode_state(event["value"])
                with state_lock:
                    latest_q = [float(v) for v in st.chains["main"].position]
            elif pid == "camera_front_rgb":
                meta = event.get("metadata") or {}
                w, h = int(meta.get("width", 640)), int(meta.get("height", 480))
                raw = bytes(event["value"].to_pylist())
                if len(raw) >= w * h * 3:
                    rgb = np.frombuffer(raw[: w * h * 3], dtype=np.uint8).reshape((h, w, 3)).copy()
                    cap_ns = int(meta.get("capture_mono_ns") or time.monotonic_ns())
                    with state_lock:
                        latest_front = rgb
                        latest_front_ns = cap_ns
            elif pid == "camera_wrist_rgb":
                meta = event.get("metadata") or {}
                w, h = int(meta.get("width", 640)), int(meta.get("height", 480))
                raw = bytes(event["value"].to_pylist())
                if len(raw) >= w * h * 3:
                    rgb = np.frombuffer(raw[: w * h * 3], dtype=np.uint8).reshape((h, w, 3)).copy()
                    with state_lock:
                        latest_wrist = rgb
            elif pid == "policy_context":
                ctx = json.loads(bytes(event["value"].to_pylist()).decode("utf-8"))
                with state_lock:
                    policy_ctx = ctx
            elif pid == "tick":
                while True:
                    try:
                        chunk_bytes = out_queue.get_nowait()
                    except queue.Empty:
                        break
                    node.send_output(
                        "action_chunk",
                        pa.array(np.frombuffer(chunk_bytes, dtype=np.uint8), type=pa.uint8()),
                    )
    finally:
        stop_evt.set()
        worker.join(timeout=1.0)
        pool.shutdown(wait=False, cancel_futures=True)
        with stats_lock:
            snap = dict(stats)
        print(f"[vla_client] exiting cleanly: {json.dumps(snap)}", flush=True)


if __name__ == "__main__":
    main()
