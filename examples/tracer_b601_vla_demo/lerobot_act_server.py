#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Stage 3 Real GPU/CPU LeRobot ACT Action-Chunk HTTP Server for ReBot B601-RS.

Drop-in replacement for ``vla_chunk_server.py`` speaking the exact same ``POST /predict_chunk``
and ``GET /health`` contract. Loads a trained LeRobot ``ACTPolicy`` checkpoint (e.g. trained on
ReBot B601-RS), decodes live compressed dual/wrist camera observations (JPEG/PNG), runs
``predict_action_chunk()`` on GPU (CUDA) or CPU, converts between URDF radians and Seeed
LeRobot degree/sign conventions, and echoes ``(edge_capture_monotonic_ns, frame_seq,
control_epoch)`` verbatim for local ``CLOCK_MONOTONIC`` delay compensation on the robot edge.
"""

from __future__ import annotations

import argparse
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
from pathlib import Path
import threading
import time
from typing import Any, Optional

import numpy as np
from PIL import Image
import torch

JOINT_NAMES = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")
# Seeed LeRobot B601-RS sign & gravity-sag conventions vs URDF:
#   - observation.state is recorded in URDF-sign degrees (+1 on all 6 joints), gripper in [0..269.6]
#   - action is commanded in Seeed motor-sign degrees ([+1, +1, -1, -1, -1, +1]), gripper in [0..56.6]
#   - optional affine inverse state_deg = (action_deg - c) / m compensates gravity-sag bias when
#     replaying teleop-collected datasets on a gravity-compensated controller (B601_GRAVITY=1).
STATE_DIRS = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32)
SEEED_DIRS = np.array([1.0, 1.0, -1.0, -1.0, -1.0, 1.0], dtype=np.float32)
URDF_LOWER = np.array([-2.5307, 0.0, 0.0, -1.3962, -1.57, -2.2689], dtype=np.float32)
URDF_UPPER = np.array([2.5307, 2.967, 3.14, 1.57, 1.57, 2.2689], dtype=np.float32)


def _decode_rgb_tensor(b64: str, target_hw: tuple[int, int] = (480, 640)) -> Optional[torch.Tensor]:
    if not b64:
        return None
    raw = base64.b64decode(b64)
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    h, w = target_hw
    if img.size != (w, h):
        img = img.resize((w, h), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    # CHW with batch dim -> (1, 3, H, W)
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous()


def _select_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        try:
            x = torch.zeros(2, device="cuda")
            _ = (x + 1.0).item() if x.numel() == 1 else float((x + 1.0).sum().item())
            return "cuda"
        except Exception as exc:
            print(f"[lerobot_act_server] CUDA probe failed ({exc}); falling back to cpu", flush=True)
    return "cpu"


def run_server(args: argparse.Namespace) -> None:
    from lerobot.policies.factory import make_pre_post_processors  # noqa: PLC0415

    device = _select_device(args.device)
    cfg_json = json.loads((Path(args.checkpoint) / "config.json").read_text(encoding="utf-8"))
    pol_type = cfg_json.get("type", "act") if args.policy_type == "auto" else args.policy_type
    print(
        f"[lerobot_vla_server] Loading {pol_type} checkpoint from {args.checkpoint} on device={device} ...",
        flush=True,
    )
    if pol_type == "smolvla":
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy  # noqa: PLC0415

        policy = SmolVLAPolicy.from_pretrained(args.checkpoint).to(device).eval()
    elif pol_type == "act":
        from lerobot.policies.act.modeling_act import ACTPolicy  # noqa: PLC0415

        policy = ACTPolicy.from_pretrained(args.checkpoint).to(device).eval()
    else:
        raise ValueError(f"Unsupported policy_type={pol_type!r}; use 'act' or 'smolvla'")

    pre, post = make_pre_post_processors(
        policy.config,
        pretrained_path=args.checkpoint,
        preprocessor_overrides={"device_processor": {"device": device}},
        postprocessor_overrides={"device_processor": {"device": device}},
    )

    # Detect exact image feature keys expected by the checkpoint (e.g. agentview/eye_in_hand vs camera1/camera2)
    in_feats = list(cfg_json.get("input_features", {}).keys())
    front_key = "observation.images.camera1" if "observation.images.camera1" in in_feats else "observation.images.agentview"
    wrist_key = "observation.images.camera2" if "observation.images.camera2" in in_feats else "observation.images.eye_in_hand"
    task_prompt = args.task

    # Optional 4-tag ArUco homography warp for front/agentview camera alignment to training calibration.json
    warp_ref: Optional[dict[str, tuple[float, float]]] = None
    warp_state: dict[str, Any] = {"H": None}
    if args.warp_ref:
        ref_data = json.loads(Path(args.warp_ref).read_text(encoding="utf-8"))
        cams = ref_data.get("cameras", {})
        if "agentview" in cams and len(cams["agentview"]) >= 4:
            warp_ref = {str(k): (float(v[0]), float(v[1])) for k, v in cams["agentview"].items()}
            print(f"[lerobot_vla_server] ArUco homography warp armed ({len(warp_ref)} ref landmarks)", flush=True)

    debug_dir = Path(args.debug_dir) if args.debug_dir else None
    if debug_dir is not None:
        debug_dir.mkdir(parents=True, exist_ok=True)
    req_counter = {"n": 0}

    def _maybe_warp_front(front_t: torch.Tensor) -> torch.Tensor:
        if warp_ref is None:
            return front_t
        import cv2  # noqa: PLC0415

        rgb = (front_t[0].permute(1, 2, 0).numpy() * 255.0).clip(0, 255).astype(np.uint8)
        if warp_state["H"] is None:
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            adict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
            corners, ids, _ = cv2.aruco.ArucoDetector(adict, cv2.aruco.DetectorParameters()).detectMarkers(bgr)
            if ids is not None:
                found = {str(int(m)): c[0].mean(axis=0) for c, m in zip(corners, ids.flatten())}
                common = [k for k in warp_ref if k in found]
                if len(common) >= 4:
                    src = np.array([found[k] for k in common], dtype=np.float32)
                    dst = np.array([warp_ref[k] for k in common], dtype=np.float32)
                    H, _ = cv2.findHomography(src, dst)
                    if H is not None:
                        warp_state["H"] = H
                        print(f"[lerobot_vla_server] Locked 4-tag homography using IDs {sorted(common)}", flush=True)
        H = warp_state["H"]
        if H is None:
            return front_t
        warped = cv2.warpPerspective(rgb, H, (rgb.shape[1], rgb.shape[0]), borderMode=cv2.BORDER_REPLICATE)
        return torch.from_numpy(warped.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).contiguous()

    def _build_obs(state_t: torch.Tensor, front_t: torch.Tensor, wrist_t: torch.Tensor) -> dict[str, Any]:
        obs: dict[str, Any] = {
            "observation.state": state_t,
            front_key: front_t,
            wrist_key: wrist_t,
        }
        if pol_type == "smolvla":
            obs["task"] = [task_prompt]
        return obs

    # Warm up one forward pass so first live request has no JIT/cuDNN spike
    zeros_img = torch.zeros((1, 3, 480, 640), dtype=torch.float32)
    zeros_state = torch.zeros((1, 7), dtype=torch.float32)
    with torch.inference_mode():
        wb = pre(_build_obs(zeros_state, zeros_img, zeros_img))
        t_w0 = time.monotonic()
        _ = post(policy.predict_action_chunk(wb))
        if device == "cuda":
            torch.cuda.synchronize()
        warmup_ms = (time.monotonic() - t_w0) * 1000.0
    print(
        f"[lerobot_vla_server] Model ready (type={pol_type}, device={device}, "
        f"front_key={front_key}, wrist_key={wrist_key}, warmup={warmup_ms:.1f} ms)",
        flush=True,
    )

    infer_lock = threading.Lock()
    ret_anchor: dict[str, Any] = {"q0": None}
    dt_s = 1.0 / float(args.fps)
    gripper_scale = float(args.gripper_scale)
    state_gripper_scale = float(args.state_gripper_scale)
    seeed_mode = args.joint_convention == "seeed_deg"
    act_m = (
        np.array([float(v) for v in args.state_action_m.split(",")], dtype=np.float32)
        if args.state_action_m
        else None
    )
    act_c = (
        np.array([float(v) for v in args.state_action_c.split(",")], dtype=np.float32)
        if args.state_action_c
        else None
    )
    if act_m is not None and act_c is not None:
        print(f"[lerobot_vla_server] Applying inverse state_action_map m={act_m.tolist()} c={act_c.tolist()}", flush=True)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *msg_args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/health":
                body = json.dumps(
                    {
                        "ok": True,
                        "backend": "lerobot_act",
                        "device": device,
                        "fps": args.fps,
                        "horizon": args.horizon,
                    }
                ).encode("utf-8")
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
            req = json.loads(self.rfile.read(length).decode("utf-8"))

            t_elapsed = float(req.get("policy_elapsed_s", 0.0))
            if args.drop_after_s is not None and t_elapsed >= args.drop_after_s:
                body = b'{"error":"SIMULATED_CLOUD_OUTAGE"}'
                self.send_response(504)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            q_urdf = np.asarray(req.get("joint_positions", [0.0] * 6), dtype=np.float32)
            grip_norm = float(req.get("gripper_position") if req.get("gripper_position") is not None else 0.5)
            grip_norm = max(0.0, min(1.0, grip_norm))

            # Optional smooth return-to-home tail after max_duration_s so real hardware lowers cleanly to rest
            if args.max_duration_s is not None and args.return_home_s > 0.0 and t_elapsed >= float(args.max_duration_s):
                ret_dur = float(args.return_home_s)
                t_ret = t_elapsed - float(args.max_duration_s)
                with infer_lock:
                    if ret_anchor["q0"] is None:
                        ret_anchor["q0"] = np.clip(q_urdf, URDF_LOWER, URDF_UPPER).copy()
                    q_start = ret_anchor["q0"]
                h_n = int(args.horizon)
                pos_urdf = np.zeros((h_n, 6), dtype=np.float32)
                for k in range(h_n):
                    u = max(0.0, min(1.0, (t_ret + k * dt_s) / max(1e-3, ret_dur)))
                    s = u * u * (3.0 - 2.0 * u)
                    pos_urdf[k] = (1.0 - s) * q_start
                grip_out = np.full(h_n, grip_norm, dtype=np.float32)
                done = t_ret >= ret_dur
                resp = {
                    "joint_names": list(JOINT_NAMES),
                    "dt_s": dt_s,
                    "positions": pos_urdf.astype(float).tolist(),
                    "gripper_positions": grip_out.astype(float).tolist(),
                    "edge_capture_monotonic_ns": str(int(req["edge_capture_monotonic_ns"])),
                    "frame_seq": int(req["frame_seq"]),
                    "control_epoch": int(req["control_epoch"]),
                    "policy_id": f"lerobot_act_{device}_return_home",
                    "done": bool(done),
                    "infer_ms": 0.1,
                }
                body = json.dumps(resp, separators=(",", ":")).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if seeed_mode:
                q_model = STATE_DIRS * np.degrees(q_urdf)
                g_model = grip_norm * state_gripper_scale
            else:
                q_model = q_urdf
                g_model = grip_norm
            state_vec = np.concatenate([q_model, np.array([g_model], dtype=np.float32)])
            state_t = torch.from_numpy(state_vec).unsqueeze(0)

            wrist_t = _decode_rgb_tensor(req.get("wrist_rgb_b64", ""))
            front_t = _decode_rgb_tensor(req.get("front_rgb_b64", ""))
            if wrist_t is None:
                wrist_t = zeros_img
            if front_t is None:
                front_t = wrist_t if args.missing_front == "mirror" else zeros_img
            else:
                front_t = _maybe_warp_front(front_t)

            t0 = time.monotonic()
            with infer_lock, torch.inference_mode():
                batch = pre(_build_obs(state_t, front_t, wrist_t))
                act_norm = policy.predict_action_chunk(batch)
                act = post(act_norm)
                if device == "cuda":
                    torch.cuda.synchronize()
            infer_ms = (time.monotonic() - t0) * 1000.0

            if args.extra_latency_ms > 0.0:
                time.sleep(args.extra_latency_ms * 1e-3)

            act_np = act[0].detach().cpu().numpy().astype(np.float32)
            horizon = min(int(args.horizon), int(act_np.shape[0]))
            act_np = act_np[:horizon]

            if args.log_trajectory or debug_dir is not None:
                req_counter["n"] += 1
                rn = req_counter["n"]
                if args.log_trajectory:
                    print(
                        f"[vla_traj] #{rn:02d} t={t_elapsed:5.2f}s infer={infer_ms:5.1f}ms "
                        f"st={np.round(state_vec, 1).tolist()} -> "
                        f"a0={np.round(act_np[0], 1).tolist()} aEnd={np.round(act_np[-1], 1).tolist()}",
                        flush=True,
                    )
                if debug_dir is not None and (rn == 1 or rn % 5 == 0):
                    Image.fromarray((front_t[0].permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)).save(
                        debug_dir / f"req_{rn:03d}_t{t_elapsed:04.1f}s_front.jpg", quality=85
                    )
                    Image.fromarray((wrist_t[0].permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)).save(
                        debug_dir / f"req_{rn:03d}_t{t_elapsed:04.1f}s_wrist.jpg", quality=85
                    )

            if seeed_mode:
                if act_m is not None and act_c is not None:
                    pos_urdf = np.radians((act_np[:, :6] - act_c[None, :]) / act_m[None, :])
                else:
                    pos_urdf = np.radians(act_np[:, :6]) * SEEED_DIRS[None, :]
                grip_out = np.clip(act_np[:, 6] / max(1e-3, gripper_scale), 0.0, 1.0)
            else:
                pos_urdf = act_np[:, :6]
                grip_out = np.clip(act_np[:, 6], 0.0, 1.0)
            pos_urdf = np.clip(pos_urdf, URDF_LOWER[None, :], URDF_UPPER[None, :])

            done = args.max_duration_s is not None and t_elapsed >= float(args.max_duration_s)
            resp = {
                "joint_names": list(JOINT_NAMES),
                "dt_s": dt_s,
                "positions": pos_urdf.astype(float).tolist(),
                "gripper_positions": grip_out.astype(float).tolist(),
                "edge_capture_monotonic_ns": str(int(req["edge_capture_monotonic_ns"])),
                "frame_seq": int(req["frame_seq"]),
                "control_epoch": int(req["control_epoch"]),
                "policy_id": f"lerobot_{pol_type}_{device}",
                "done": bool(done),
                "infer_ms": round(infer_ms, 2),
                "rx_wrist_bytes": len(req.get("wrist_rgb_b64", "")),
                "rx_front_bytes": len(req.get("front_rgb_b64", "")),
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
        f"[lerobot_act_server] listening on http://{args.host}:{args.port} "
        f"(device={device}, fps={args.fps}, horizon={args.horizon}, max_duration_s={args.max_duration_s})",
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


def main() -> None:
    p = argparse.ArgumentParser(description="Real GPU/CPU LeRobot ACT Action-Chunk HTTP Server.")
    p.add_argument("--checkpoint", required=True, help="Path to LeRobot pretrained_model directory.")
    p.add_argument("--policy-type", choices=("auto", "act", "smolvla"), default="auto")
    p.add_argument("--task", default="pick up the red block and place it in the bowl")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=18765)
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    p.add_argument("--fps", type=float, default=30.0)
    p.add_argument("--horizon", type=int, default=48)
    p.add_argument("--joint-convention", choices=("seeed_deg", "urdf_rad"), default="seeed_deg")
    p.add_argument("--gripper-scale", type=float, default=56.6, help="Action gripper full-open scale.")
    p.add_argument(
        "--state-gripper-scale",
        type=float,
        default=269.6,
        help="Observation state gripper full-open scale (e.g. 269.6 for B601-RS datasets).",
    )
    p.add_argument("--missing-front", choices=("zeros", "mirror"), default="zeros")
    p.add_argument("--max-duration-s", type=float, default=None)
    p.add_argument("--return-home-s", type=float, default=0.0)
    p.add_argument("--extra-latency-ms", type=float, default=0.0)
    p.add_argument("--drop-after-s", type=float, default=None)
    p.add_argument("--warp-ref", default="", help="Optional calibration.json path for 4-tag ArUco front-view warp.")
    p.add_argument("--state-action-m", default="", help="Optional 6 comma-separated slopes m for state=(action-c)/m.")
    p.add_argument("--state-action-c", default="", help="Optional 6 comma-separated offsets c for state=(action-c)/m.")
    p.add_argument("--log-trajectory", action="store_true", help="Log per-query state and predicted chunk endpoints.")
    p.add_argument("--debug-dir", default="", help="Optional directory to save sampled received front/wrist frames.")
    run_server(p.parse_args())


if __name__ == "__main__":
    main()
