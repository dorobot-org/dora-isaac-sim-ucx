#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Stateless Tier A/B Edge & Cloud VLA Action-Chunk HTTP Server.

Simulates an asynchronous edge (Tier A, ~20 ms) or cloud (Tier B, ~200 ms +/- 30 ms RTT)
VLA inference endpoint implementing the ``POST /predict_chunk`` contract:

  - Accepts compressed dual-camera RGB frames (Mast D415 + Wrist D405), proprioception,
    and edge-stamped ``(edge_capture_monotonic_ns, frame_seq, control_epoch)``.
  - Echoes ``(edge_capture_monotonic_ns, frame_seq, control_epoch)`` verbatim so the
    50 Hz edge ``ActionChunkHandler`` computes latency offset strictly on local
    ``CLOCK_MONOTONIC`` (zero wall-clock skew).
  - Returns a 32-step (640 ms @ 50 Hz) ``JointCommandChunk`` trajectory using exact
    ReBot B601-RS 6-DOF IK, swappable 1:1 with a real GR00T / Pi0 / OpenVLA / Ascend 910B
    policy server speaking the same JSON schema.
  - Supports fault injection (``--drop-after-s`` for ``CLOUD_CHUNK_TIMEOUT`` and
    ``--inject-stale-epoch-every`` for ``control_epoch`` fencing verification).
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import random
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

JOINT_NAMES = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")
POSE_HOME = np.zeros(6, dtype=float)

# Exact ReBot B601-RS kinematic chain (matches arms/b601_rs.arm.yaml)
_B601_JOINTS = (
    ((-0.00034283, -0.00098683, 0.075), (0.0, 0.0, 0.0), (0.0, 0.0, -1.0), (-2.5307, 2.5307)),
    ((0.020343, 0.027237, 0.07), (-math.pi / 2.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 2.967)),
    ((-0.236, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, -1.0), (0.0, 3.14)),
    ((0.228, -0.072746, 0.0045), (0.0, 0.0, 0.0), (0.0, 0.0, -1.0), (-1.3962, 1.57)),
    ((0.087, -0.048, -0.03075), (-math.pi / 2.0, 0.0, 0.0), (0.0, 0.0, -1.0), (-1.57, 1.57)),
    ((0.0365, 0.0, 0.048), (0.0, math.pi / 2.0, 0.0), (0.0, 0.0, -1.0), (-2.2689, 2.2689)),
)
_JOINT_LB = np.array([j[3][0] for j in _B601_JOINTS], dtype=float)
_JOINT_UB = np.array([j[3][1] for j in _B601_JOINTS], dtype=float)


def _T(xyz: Tuple[float, float, float], rpy: Tuple[float, float, float]) -> np.ndarray:
    m = np.eye(4, dtype=float)
    m[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
    m[:3, 3] = xyz
    return m


_T_BASE_ARM = _T((0.16, 0.0, 0.24), (0.0, 0.0, 0.0))
_T_L6_GE = _T((0.0, 0.0, 0.16621), (math.pi, -math.pi / 2.0, 0.0))
_T_GE_TCP = _T((-0.022, 0.0, 0.0), (0.0, 0.0, 0.0))


def fk_b601(q: np.ndarray, base_xy_yaw: Tuple[float, float, float]) -> Tuple[np.ndarray, np.ndarray]:
    bx, by, byaw = base_xy_yaw
    t = _T((bx, by, 0.0), (0.0, 0.0, byaw)) @ _T_BASE_ARM
    for qi, (xyz, rpy, axis, _) in zip(q, _B601_JOINTS):
        t = t @ _T(xyz, rpy)
        tr = np.eye(4, dtype=float)
        tr[:3, :3] = Rotation.from_rotvec(np.asarray(axis, dtype=float) * float(qi)).as_matrix()
        t = t @ tr
    t_ge = t @ _T_L6_GE
    return t_ge, t_ge @ _T_GE_TCP


def solve_ik(
    target_xyz: Tuple[float, float, float],
    base_xy_yaw: Tuple[float, float, float],
    *,
    pitch_deg: float = 32.0,
    yaw_deg: float = 0.0,
    q_init: Optional[np.ndarray] = None,
) -> np.ndarray:
    target_p = np.asarray(target_xyz, dtype=float)
    q0 = np.array([0.0, 1.1, 1.1, -0.5, 0.0, 0.0], dtype=float) if q_init is None else np.asarray(q_init, dtype=float)
    q0 = np.clip(q0, _JOINT_LB + 1e-4, _JOINT_UB - 1e-4)
    p = math.radians(pitch_deg)
    y = math.radians(yaw_deg)
    x_des = np.array([math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), -math.sin(p)], dtype=float)
    y_des = np.array([-math.sin(y), math.cos(y), 0.0], dtype=float)

    def residuals(q: np.ndarray) -> np.ndarray:
        t_ge, t_tcp = fk_b601(q, base_xy_yaw)
        return np.concatenate(
            [
                (t_tcp[:3, 3] - target_p) * 20.0,
                (t_ge[:3, 0] - x_des) * 2.0,
                (t_ge[:3, 1] - y_des) * 2.0,
                (q - q0) * 0.05,
            ]
        )

    sol = least_squares(residuals, q0, bounds=(_JOINT_LB, _JOINT_UB), max_nfev=250)
    return sol.x.astype(float)


def _smoothstep(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return u * u * (3.0 - 2.0 * u)


class ScriptedPickPlaceOracle:
    """Continuous-time 6-DOF pick-and-place trajectory oracle producing 32-step VLA chunks."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cache: Dict[Tuple[float, float, float], List[Tuple[float, float, np.ndarray, np.ndarray, float]]] = {}

    def _plan(self, base_xy_yaw: Tuple[float, float, float]) -> List[Tuple[float, float, np.ndarray, np.ndarray, float]]:
        key = (round(base_xy_yaw[0], 3), round(base_xy_yaw[1], 3), round(base_xy_yaw[2], 3))
        with self._lock:
            if key in self._cache:
                return self._cache[key]

            specs = [
                ("pre_grasp", (1.268, 0.00, 0.575), 32.0, 0.0),
                ("grasp", (1.268, 0.00, 0.474), 32.0, 0.0),
                ("lift", (1.268, 0.00, 0.610), 32.0, 0.0),
                ("place_over", (1.245, 0.22, 0.610), 32.0, 18.0),
                ("place_down", (1.245, 0.22, 0.480), 32.0, 18.0),
                ("retract", (1.245, 0.22, 0.610), 32.0, 18.0),
            ]
            wp: Dict[str, np.ndarray] = {}
            seed = np.array([0.0, 1.1, 1.2, -0.6, 0.0, 0.0], dtype=float)
            for name, pt, pitch_d, yaw_d in specs:
                wp[name] = solve_ik(pt, base_xy_yaw, pitch_deg=pitch_d, yaw_deg=yaw_d, q_init=seed)
                seed = wp[name]

            # Timeline segments: (t_start, t_end, q_start, q_end, gripper_norm)
            segs_raw = [
                (2.2, POSE_HOME, wp["pre_grasp"], 1.0),       # OPEN_PRE_GRASP
                (0.4, wp["pre_grasp"], wp["pre_grasp"], 1.0),  # settle above cube
                (1.8, wp["pre_grasp"], wp["grasp"], 1.0),      # DESCEND
                (0.4, wp["grasp"], wp["grasp"], 1.0),          # settle around cube
                (1.4, wp["grasp"], wp["grasp"], 0.0),          # GRASP (close jaws firmly)
                (1.6, wp["grasp"], wp["lift"], 0.0),           # LIFT (+14 cm)
                (0.4, wp["lift"], wp["lift"], 0.0),            # hold mid-air
                (2.0, wp["lift"], wp["place_over"], 0.0),      # TRANSIT over drop pad
                (1.6, wp["place_over"], wp["place_down"], 0.0),  # PLACE_LOWER
                (1.2, wp["place_down"], wp["place_down"], 1.0),  # RELEASE (open wide)
                (1.4, wp["place_down"], wp["retract"], 1.0),   # RETRACT
                (2.0, wp["retract"], POSE_HOME, 0.25),         # STOW
            ]
            timeline: List[Tuple[float, float, np.ndarray, np.ndarray, float]] = []
            t = 0.0
            for dur, qa, qb, g in segs_raw:
                timeline.append((t, t + dur, qa, qb, g))
                t += dur

            self._cache[key] = timeline
            return timeline

    def sample_chunk(
        self,
        base_xy_yaw: Tuple[float, float, float],
        t_capture_s: float,
        *,
        horizon: int = 32,
        dt_s: float = 0.02,
    ) -> Tuple[np.ndarray, np.ndarray, bool]:
        timeline = self._plan(base_xy_yaw)
        total_dur = timeline[-1][1]
        pos = np.zeros((horizon, 6), dtype=np.float64)
        grip = np.zeros(horizon, dtype=np.float64)

        for k in range(horizon):
            tk = max(0.0, t_capture_s + k * dt_s)
            if tk >= total_dur:
                pos[k] = timeline[-1][3]
                grip[k] = timeline[-1][4]
                continue
            for t0, t1, qa, qb, g in timeline:
                if t0 <= tk <= t1:
                    u = _smoothstep((tk - t0) / max(1e-6, t1 - t0))
                    pos[k] = qa + u * (qb - qa)
                    grip[k] = g
                    break

        done = (t_capture_s + (horizon - 1) * dt_s) >= (total_dur + 0.2)
        return pos, grip, done


class BenchSafeOracle:
    """Gentle stationary bench-top B601-RS trajectory strictly inside the real workspace box.

    Starts smoothly from the arm's measured initial pose, visits ``ready`` and gentle
    left/right/up waypoints with slow gripper open/close, and returns cleanly to ``home``.
    Peak joint speed stays under ~0.28 rad/s for safe Stage 1/2 bench-top validation.
    """

    POSE_READY = np.array([0.0, 0.52, 0.36, 0.16, 0.0, 0.0], dtype=float)
    POSE_LEFT = np.array([0.18, 0.52, 0.36, 0.16, 0.0, 0.0], dtype=float)
    POSE_RIGHT = np.array([-0.18, 0.52, 0.36, 0.16, 0.0, 0.0], dtype=float)
    POSE_UP = np.array([0.0, 0.62, 0.26, 0.16, 0.0, 0.0], dtype=float)

    def sample_chunk(
        self,
        q_initial: Sequence[float],
        t_capture_s: float,
        *,
        horizon: int = 32,
        dt_s: float = 0.02,
    ) -> Tuple[np.ndarray, np.ndarray, bool]:
        q0 = np.clip(np.asarray(q_initial, dtype=float), _JOINT_LB, _JOINT_UB)
        segs_raw = [
            (2.8, q0, self.POSE_READY, 0.85),
            (0.6, self.POSE_READY, self.POSE_READY, 0.85),
            (2.0, self.POSE_READY, self.POSE_LEFT, 0.85),
            (1.4, self.POSE_LEFT, self.POSE_LEFT, 0.20),
            (2.4, self.POSE_LEFT, self.POSE_RIGHT, 0.20),
            (1.4, self.POSE_RIGHT, self.POSE_RIGHT, 0.85),
            (1.8, self.POSE_RIGHT, self.POSE_UP, 0.85),
            (1.6, self.POSE_UP, self.POSE_READY, 0.85),
            (2.8, self.POSE_READY, POSE_HOME, 0.85),
        ]
        timeline: List[Tuple[float, float, np.ndarray, np.ndarray, float]] = []
        t = 0.0
        for dur, qa, qb, g in segs_raw:
            timeline.append((t, t + dur, qa, qb, g))
            t += dur
        total_dur = timeline[-1][1]

        pos = np.zeros((horizon, 6), dtype=np.float64)
        grip = np.zeros(horizon, dtype=np.float64)
        for k in range(horizon):
            tk = max(0.0, t_capture_s + k * dt_s)
            if tk >= total_dur:
                pos[k] = timeline[-1][3]
                grip[k] = timeline[-1][4]
                continue
            for t0, t1, qa, qb, g in timeline:
                if t0 <= tk <= t1:
                    u = _smoothstep((tk - t0) / max(1e-6, t1 - t0))
                    pos[k] = qa + u * (qb - qa)
                    grip[k] = g
                    break

        done = (t_capture_s + (horizon - 1) * dt_s) >= (total_dur + 0.2)
        return pos, grip, done


def run_server(args: argparse.Namespace) -> None:
    oracle = ScriptedPickPlaceOracle()
    bench_oracle = BenchSafeOracle()
    rng = random.Random(args.seed)
    req_counter = {"n": 0}
    counter_lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *msg_args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/health":
                body = json.dumps({"ok": True, "tier": args.tier, "latency_ms": args.latency_ms}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            if self.path != "/predict_chunk":
                self.send_response(404)
                self.end_headers()
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            req = json.loads(raw.decode("utf-8"))

            with counter_lock:
                req_counter["n"] += 1
                req_num = req_counter["n"]

            t_elapsed = float(req.get("policy_elapsed_s", 0.0))

            # Optional fault injection: simulate sudden cloud outage mid-trajectory
            if args.drop_after_s is not None and t_elapsed >= args.drop_after_s:
                self.send_response(504)
                body = b'{"error":"SIMULATED_CLOUD_OUTAGE"}'
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            # Simulate edge (Tier A) or cloud (Tier B) inference + RTT latency & jitter
            delay_ms = max(0.0, args.latency_ms + rng.uniform(-args.jitter_ms, args.jitter_ms))
            if delay_ms > 0.0:
                time.sleep(delay_ms * 1e-3)

            if args.profile == "bench":
                q_init = req.get("arm_q_initial") or req.get("joint_positions") or POSE_HOME.tolist()
                pos, grip, done = bench_oracle.sample_chunk(
                    q_init, t_elapsed, horizon=args.horizon, dt_s=args.dt_s
                )
            else:
                base_xy_yaw = tuple(float(v) for v in req.get("base_xy_yaw", [0.64, 0.0, 0.0]))
                pos, grip, done = oracle.sample_chunk(
                    base_xy_yaw, t_elapsed, horizon=args.horizon, dt_s=args.dt_s
                )

            epoch_out = int(req["control_epoch"])
            if args.inject_stale_epoch_every > 0 and (req_num % args.inject_stale_epoch_every == 0):
                epoch_out = max(0, epoch_out - 1)

            resp = {
                "joint_names": list(JOINT_NAMES),
                "dt_s": float(args.dt_s),
                "positions": pos.tolist(),
                "gripper_positions": grip.tolist(),
                "edge_capture_monotonic_ns": str(int(req["edge_capture_monotonic_ns"])),
                "frame_seq": int(req["frame_seq"]),
                "control_epoch": epoch_out,
                "policy_id": f"vla_{args.tier}_oracle",
                "done": bool(done),
                "server_delay_ms": round(delay_ms, 2),
                "rx_front_bytes": len(req.get("front_rgb_b64", "")),
                "rx_wrist_bytes": len(req.get("wrist_rgb_b64", "")),
            }
            body = json.dumps(resp, separators=(",", ":")).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    class ReusableThreadingHTTPServer(ThreadingHTTPServer):
        allow_reuse_address = True

    srv = ReusableThreadingHTTPServer((args.host, args.port), Handler)
    print(
        f"[vla_chunk_server] listening on http://{args.host}:{args.port} "
        f"(profile={args.profile}, tier={args.tier}, latency={args.latency_ms}ms +/- {args.jitter_ms}ms, "
        f"horizon={args.horizon}, drop_after_s={args.drop_after_s}, "
        f"stale_every={args.inject_stale_epoch_every})",
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


def main() -> None:
    p = argparse.ArgumentParser(description="Tier A/B Edge/Cloud VLA Action-Chunk HTTP Server.")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=18765)
    p.add_argument("--tier", choices=("a", "b"), default="a")
    p.add_argument("--profile", choices=("pick_place", "bench"), default="pick_place")
    p.add_argument("--latency-ms", type=float, default=20.0)
    p.add_argument("--jitter-ms", type=float, default=5.0)
    p.add_argument("--horizon", type=int, default=32)
    p.add_argument("--dt-s", type=float, default=0.02)
    p.add_argument("--drop-after-s", type=float, default=None)
    p.add_argument("--inject-stale-epoch-every", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    run_server(p.parse_args())


if __name__ == "__main__":
    main()
