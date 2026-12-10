#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Dora node consuming live ``DPT1`` TF batches and publishing multi-hop SE(3) lookups.

Consumes ``dpt1_tf`` (``FrameManifest``, ``StaticBatch``, ``DynamicBatch``) from
``dora_isaac_sim_ucx.mobile_manip_node`` and emits ``tf_summary`` JSON with live
multi-hop poses (``map -> base_footprint``, ``map -> laser_frame``,
``map -> front_d415``, ``map -> gripper_end``, ``map -> wrist_d405_link``).
"""

from __future__ import annotations

import json
import math
from typing import Dict, Optional, Tuple

import numpy as np
import pyarrow as pa

from dora_isaac_sim_ucx.dpt1_codec import (
    KIND_DYNAMIC_BATCH,
    KIND_FRAME_MANIFEST,
    KIND_STATIC_BATCH,
    decode_dpt1_packet,
    fnv1a_64,
)

Pose = Tuple[Tuple[float, float, float], Tuple[float, float, float, float]]


def _quat_mul(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def _quat_rot(q: Tuple[float, float, float, float], v: Tuple[float, float, float]) -> Tuple[float, float, float]:
    qx, qy, qz, qw = q
    vx, vy, vz = v
    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)
    return (
        vx + qw * tx + (qy * tz - qz * ty),
        vy + qw * ty + (qz * tx - qx * tz),
        vz + qw * tz + (qx * ty - qy * tx),
    )


def _compose(parent: Pose, child: Pose) -> Pose:
    tp, qp = parent
    tc, qc = child
    rc = _quat_rot(qp, tc)
    q = _quat_mul(qp, qc)
    n = math.sqrt(sum(c * c for c in q)) or 1.0
    return (
        (tp[0] + rc[0], tp[1] + rc[1], tp[2] + rc[2]),
        (q[0] / n, q[1] / n, q[2] / n, q[3] / n),
    )


class LivePoseTree:
    """Minimal multi-hop SE(3) pose tree driven directly by ``DPT1`` wire packets."""

    def __init__(self) -> None:
        self.key_to_name: Dict[int, str] = {}
        # child_key -> (parent_key, pose)
        self.edges: Dict[int, Tuple[int, Pose]] = {}
        self.packet_count: int = 0

    def apply_packet(self, raw: bytes) -> None:
        kind, recs = decode_dpt1_packet(raw)
        self.packet_count += 1
        if kind == KIND_FRAME_MANIFEST:
            for key, name in recs:
                self.key_to_name[key] = name
        elif kind in (KIND_STATIC_BATCH, KIND_DYNAMIC_BATCH):
            for s in recs:
                self.edges[s.child_key] = (s.parent_key, (s.translation, s.rotation_xyzw))

    def lookup(self, root_name: str, target_name: str) -> Optional[Pose]:
        root_key = fnv1a_64(root_name)
        cur = fnv1a_64(target_name)
        chain = []
        seen = set()
        while cur != root_key:
            if cur in seen or cur not in self.edges:
                return None
            seen.add(cur)
            parent_key, pose = self.edges[cur]
            chain.append(pose)
            cur = parent_key
        acc: Pose = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
        for pose in reversed(chain):
            acc = _compose(acc, pose)
        return acc


def main() -> None:
    from dora import Node  # noqa: PLC0415

    node = Node()
    tree = LivePoseTree()
    emitted = 0

    for event in node:
        etype = event["type"]
        if etype == "INPUT" and event["id"] == "dpt1_tf":
            raw = bytes(event["value"].to_pylist())
            try:
                tree.apply_packet(raw)
            except Exception as exc:
                print(f"[pose_tree_node] bad DPT1 packet: {exc}", flush=True)
                continue

            frames_out = {}
            for target in ("base_footprint", "laser_frame", "front_d415", "gripper_end", "wrist_d405_link"):
                p = tree.lookup("map", target)
                if p is not None:
                    t, q = p
                    frames_out[target] = {
                        "position": [round(t[0], 4), round(t[1], 4), round(t[2], 4)],
                        "orientation_xyzw": [round(q[0], 4), round(q[1], 4), round(q[2], 4), round(q[3], 4)],
                    }
            if frames_out:
                emitted += 1
                summary = {
                    "packets": tree.packet_count,
                    "known_frames": sorted(tree.key_to_name.values()),
                    "map_to": frames_out,
                }
                payload = json.dumps(summary, separators=(",", ":")).encode("utf-8")
                node.send_output("tf_summary", pa.array(np.frombuffer(payload, dtype=np.uint8), type=pa.uint8()))
        elif etype in ("STOP", "INPUT_CLOSED"):
            break

    print(
        f"[pose_tree_node] exiting cleanly after {tree.packet_count} DPT1 packets ({emitted} summaries).",
        flush=True,
    )


if __name__ == "__main__":
    main()
