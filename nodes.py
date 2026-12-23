# -*- coding: utf-8 -*-
"""ComfyUI-CinemaEyeTrack — Two-Node VFX Eye Tracking, Gaze Editing & Swap Critic Suite.

Nodes:
1. `CinemaEyeGazeTracker`         — Hybrid MediaPipe + L2CS-Net (+ opt-in FacePoints NC)
                                    eye/gaze/blink/periocular tracker, VAE-legible driving
                                    video renderer, reference eye retargeter & prompt builder.
2. `CinemaEyeGazeEditorAndCritic` — Interactive AusBoss gaze/blink/expression keyframe editor
                                    with live PromptServer frame preview + Closed-Loop Swap
                                    Critic for MiniMax H3 / FLUX Klein / Qwen Image 2.1.
"""
from __future__ import annotations

import base64
import copy
import io
import json
import logging
import math
import re
import threading
import time
import uuid
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image

from .engine_facepoints import apply_facepoints_refinement, get_facepoints_status
from .engine_l2cs import get_l2cs_status, offload_l2cs_to_cpu, predict_l2cs_gaze, unload_l2cs
from .engine_mediapipe import (
    AngleKalman2D,
    detect_face_landmarks,
    detect_profile_occlusion,
    estimate_head_pose_pnp,
    extract_eye_metrics,
    extract_periocular_expressions,
    get_mediapipe_backend_status,
    screen_vector_from_world_angles,
    world_gaze_from_eye_in_head,
)
from .renderer import (
    apply_eye_override_to_frame,
    build_eye_and_periocular_masks,
    build_eye_expression_prompt,
    render_critic_overlay,
    render_debug_overlay,
    render_h3_eye_driving,
    retarget_reference_eyes,
)

try:
    from aiohttp import web
    from server import PromptServer
except Exception:
    web = None
    PromptServer = None

logger = logging.getLogger("CinemaEyeTrack.Nodes")

# ---------------------------------------------------------------------------
# Shared In-Memory Session Cache (Single-Keyed Byte-Bounded LRU)
# ---------------------------------------------------------------------------
_CACHE_LOCK = threading.Lock()
_EYE_TRACK_CACHE: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
_SESSION_TO_NODE: Dict[str, str] = {}
_MAX_CACHED_SESSIONS = 3
_MAX_CACHE_BYTES = 1536 * 1024 * 1024  # 1.5 GiB soft cap across cached uint8 clips
_REFRESH_NONCE: Dict[str, int] = {}

ENGINE_MODES = [
    "mediapipe_hybrid_apache2",
    "mediapipe_plus_l2cs",
    "facepoints_gnm_nc",
]

RENDER_PRESETS = [
    "h3_vae_bold",
    "mediapipe_enhanced",
    "iris_gaze_rays",
    "crease_plus_eyes",
]

RETARGET_MODES = [
    "delaunay_iris_warp",
    "eye_strip_only",
    "off",
]


def _safe_id(raw: Any) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(raw or "default")).strip("._")
    return cleaned or "default"


def _estimate_session_bytes(entry: Optional[Dict[str, Any]]) -> int:
    if not isinstance(entry, dict):
        return 0
    total = 0
    for k in ("frames_u8", "ref_u8_batch", "gen_u8_batch"):
        v = entry.get(k)
        if isinstance(v, np.ndarray):
            total += int(v.nbytes)
    return total


def _put_session_cache(key: str, entry: Dict[str, Any], session_alias: Optional[str] = None) -> None:
    with _CACHE_LOCK:
        _EYE_TRACK_CACHE[key] = entry
        _EYE_TRACK_CACHE.move_to_end(key)
        if session_alias:
            _SESSION_TO_NODE[str(session_alias)] = key
        while len(_EYE_TRACK_CACHE) > _MAX_CACHED_SESSIONS:
            evicted_k, _ = _EYE_TRACK_CACHE.popitem(last=False)
            for sk in [s for s, nk in _SESSION_TO_NODE.items() if nk == evicted_k]:
                _SESSION_TO_NODE.pop(sk, None)
        while len(_EYE_TRACK_CACHE) > 1:
            total_b = sum(_estimate_session_bytes(v) for v in _EYE_TRACK_CACHE.values())
            if total_b <= _MAX_CACHE_BYTES:
                break
            evicted_k, _ = _EYE_TRACK_CACHE.popitem(last=False)
            for sk in [s for s, nk in _SESSION_TO_NODE.items() if nk == evicted_k]:
                _SESSION_TO_NODE.pop(sk, None)


def _get_session_cache(key: str) -> Optional[Dict[str, Any]]:
    with _CACHE_LOCK:
        actual = key if key in _EYE_TRACK_CACHE else _SESSION_TO_NODE.get(key)
        if actual is None:
            return None
        val = _EYE_TRACK_CACHE.get(actual)
        if val is not None:
            _EYE_TRACK_CACHE.move_to_end(actual)
        return val


def _clear_session_cache() -> int:
    with _CACHE_LOCK:
        cnt = len(_EYE_TRACK_CACHE)
        _EYE_TRACK_CACHE.clear()
        _SESSION_TO_NODE.clear()
    return cnt


def _resolve_active_output_slots(unique_id: Any, prompt: Any, wired_outputs: str, num_slots: int) -> set:
    """Resolve active downstream output slots from ComfyUI's PROMPT graph or JS-synced wired_outputs."""
    all_slots = set(range(num_slots))
    if isinstance(prompt, dict) and len(prompt) > 0 and unique_id is not None:
        uid_str = str(unique_id)
        found = set()
        for node_def in prompt.values():
            if not isinstance(node_def, dict):
                continue
            ins = node_def.get("inputs")
            if not isinstance(ins, dict):
                continue
            for val in ins.values():
                if isinstance(val, (list, tuple)) and len(val) >= 2 and str(val[0]) == uid_str:
                    try:
                        slot = int(val[1])
                    except (TypeError, ValueError):
                        continue
                    if 0 <= slot < num_slots:
                        found.add(slot)
        return found
    s = str(wired_outputs or "").strip().lower()
    if not s or s == "all":
        return all_slots
    if s == "none":
        return set()
    parsed = set()
    for tok in re.split(r"[\s,;]+", s):
        if not tok:
            continue
        try:
            idx = int(tok)
        except ValueError:
            continue
        if 0 <= idx < num_slots:
            parsed.add(idx)
    return parsed


def _tensor_to_u8_batch(img_tensor: torch.Tensor) -> np.ndarray:
    """Convert ComfyUI IMAGE tensor [B, H, W, C] float32 in [0,1] -> [B, H, W, 3] uint8
    frame-by-frame into a pre-allocated buffer (eliminates 4x full-clip float32 RAM spike)."""
    t_ten = img_tensor.detach()
    if t_ten.ndim == 3:
        t_ten = t_ten.unsqueeze(0)
    b, h, w, c = int(t_ten.shape[0]), int(t_ten.shape[1]), int(t_ten.shape[2]), int(t_ten.shape[3])
    out = np.empty((b, h, w, 3), dtype=np.uint8)
    for ti in range(b):
        fr = t_ten[ti].cpu().numpy()
        if c > 3:
            fr = fr[..., :3]
        elif c == 1:
            fr = np.repeat(fr, 3, axis=-1)
        out[ti] = np.clip(np.rint(fr * 255.0), 0.0, 255.0).astype(np.uint8)
    return out


def _u8_batch_to_tensor(batch_u8: List[np.ndarray]) -> torch.Tensor:
    b = len(batch_u8)
    h, w, c = batch_u8[0].shape
    out = np.empty((b, h, w, c), dtype=np.float32)
    for ti, fr in enumerate(batch_u8):
        out[ti] = fr.astype(np.float32) / 255.0
    return torch.from_numpy(out)


def _mask_batch_to_tensor(masks_f32: List[np.ndarray]) -> torch.Tensor:
    b = len(masks_f32)
    h, w = masks_f32[0].shape
    out = np.empty((b, h, w), dtype=np.float32)
    for ti, m in enumerate(masks_f32):
        np.clip(m, 0.0, 1.0, out=out[ti])
    return torch.from_numpy(out)


def _extract_mask_frame(mask_tensor: Optional[torch.Tensor], idx: int) -> Optional[np.ndarray]:
    if mask_tensor is None:
        return None
    if mask_tensor.ndim == 2:
        return mask_tensor.detach().cpu().numpy().astype(np.float32, copy=False)
    if mask_tensor.ndim == 3:
        ti = max(0, min(int(idx), int(mask_tensor.shape[0]) - 1))
        return mask_tensor[ti].detach().cpu().numpy().astype(np.float32, copy=False)
    return None


def _angular_diff_deg(yaw1: float, pitch1: float, yaw2: float, pitch2: float) -> float:
    """Exact 3D spherical angular distance (degrees) between two world gaze directions."""
    v1 = np.array([
        -math.sin(yaw1) * math.cos(pitch1),
        -math.sin(pitch1),
        -math.cos(yaw1) * math.cos(pitch1),
    ], dtype=np.float64)
    v2 = np.array([
        -math.sin(yaw2) * math.cos(pitch2),
        -math.sin(pitch2),
        -math.cos(yaw2) * math.cos(pitch2),
    ], dtype=np.float64)
    dot = float(np.clip(np.dot(v1, v2), -1.0, 1.0))
    return float(math.degrees(math.acos(dot)))


def _mask_bbox(mask_2d: Optional[np.ndarray], h: int, w: int) -> Optional[Tuple[int, int, int, int]]:
    if mask_2d is None:
        return None
    if mask_2d.shape[0] != h or mask_2d.shape[1] != w:
        mask_2d = cv2.resize(mask_2d.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
    ys, xs = np.where(mask_2d > 0.35)
    if len(xs) < 16:
        return None
    return (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))


def _interp_eye_dict(e0: Optional[Dict[str, Any]], e1: Optional[Dict[str, Any]], w: float) -> Optional[Dict[str, Any]]:
    if e0 is None and e1 is None:
        return None
    if e0 is None:
        return copy.deepcopy(e1)
    if e1 is None:
        return copy.deepcopy(e0)
    out = copy.deepcopy(e0)
    for k in ("iris_radius_px", "iris_to_width", "eye_width_px", "ear", "blink", "rh", "rv",
              "yaw_eye_rad", "pitch_eye_rad", "squint", "wide", "confidence"):
        if k in e0 and k in e1:
            out[k] = float((1.0 - w) * float(e0[k]) + w * float(e1[k]))
    for pk in ("iris_px", "eye_center_px"):
        if pk in e0 and pk in e1:
            out[pk] = [
                float((1.0 - w) * float(e0[pk][0]) + w * float(e1[pk][0])),
                float((1.0 - w) * float(e0[pk][1]) + w * float(e1[pk][1])),
            ]
    out["is_closed"] = bool(out.get("blink", 0.0) >= 0.65)
    return out


def _shift_frame_landmarks(frame: Dict[str, Any], dx: float, dy: float, h: int, w: int) -> Dict[str, Any]:
    out = copy.deepcopy(frame)
    if out.get("landmarks_px") is not None:
        lm = np.asarray(out["landmarks_px"], dtype=np.float32).copy()
        lm[:, 0] = np.clip(lm[:, 0] + dx, 0.0, float(w - 1))
        lm[:, 1] = np.clip(lm[:, 1] + dy, 0.0, float(h - 1))
        out["landmarks_px"] = lm
    for side in ("right_eye", "left_eye"):
        em = out.get(side)
        if isinstance(em, dict):
            for pk in ("iris_px", "eye_center_px"):
                if pk in em and em[pk] is not None:
                    em[pk] = [float(em[pk][0] + dx), float(em[pk][1] + dy)]
    if out.get("face_bbox") is not None:
        x1, y1, x2, y2 = out["face_bbox"]
        out["face_bbox"] = (
            max(0, min(w - 1, int(round(x1 + dx)))),
            max(0, min(h - 1, int(round(y1 + dy)))),
            max(1, min(w, int(round(x2 + dx)))),
            max(1, min(h, int(round(y2 + dy)))),
        )
    return out


def _fill_silhouette_gaps(
    raw_frames: List[Dict[str, Any]],
    face_mask_tensor: Optional[torch.Tensor],
    h: int,
    w: int,
    max_gap: int = 24,
) -> int:
    """Bridge missed detections on steep 78-90 deg silhouette turns via smoothstep
    landmark interpolation (or face_mask centroid-tracked hold) so h3_eye_driving_video
    never flashes black and L2CS-Net can continue tracking gaze cleanly across the gap."""
    valid_indices = [i for i, f in enumerate(raw_frames) if f.get("detected")]
    if not valid_indices:
        return 0

    filled = 0
    for ti, f in enumerate(raw_frames):
        if f.get("detected"):
            continue

        prev_v = [i for i in valid_indices if i < ti]
        next_v = [i for i in valid_indices if i > ti]
        i0 = prev_v[-1] if prev_v else None
        i1 = next_v[0] if next_v else None

        if i0 is not None and i1 is not None and (i1 - i0 - 1) <= max_gap:
            f0, f1 = raw_frames[i0], raw_frames[i1]
            t = (ti - i0) / float(max(1, i1 - i0))
            ww = t * t * (3.0 - 2.0 * t)
            lm = ((1.0 - ww) * np.asarray(f0["landmarks_px"], dtype=np.float32)
                  + ww * np.asarray(f1["landmarks_px"], dtype=np.float32))
            b0, b1 = f0["face_bbox"], f1["face_bbox"]
            fb = tuple(int(round((1.0 - ww) * b0[k] + ww * b1[k])) for k in range(4))
            expr = {
                k: float((1.0 - ww) * float(f0["expressions"].get(k, 0.0)) + ww * float(f1["expressions"].get(k, 0.0)))
                for k in set(f0["expressions"].keys()) | set(f1["expressions"].keys())
            }
            hy = float((1.0 - ww) * f0["head_yaw_deg"] + ww * f1["head_yaw_deg"])
            hp = float((1.0 - ww) * f0["head_pitch_deg"] + ww * f1["head_pitch_deg"])
            hr = float((1.0 - ww) * f0["head_roll_deg"] + ww * f1["head_roll_deg"])
            re = _interp_eye_dict(f0["right_eye"], f1["right_eye"], ww)
            le = _interp_eye_dict(f0["left_eye"], f1["left_eye"], ww)
            pinfo = copy.deepcopy(f0.get("profile_info") if ww < 0.5 else f1.get("profile_info"))
            head_R = f0["head_R"] if ww < 0.5 else f1["head_R"]

            # Refine bbox if live face_mask exists on this silhouette frame
            mb = _mask_bbox(_extract_mask_frame(face_mask_tensor, ti), h, w)
            if mb is not None:
                fb = mb

            raw_frames[ti] = {
                "frame_idx": ti,
                "detected": True,
                "gap_filled": True,
                "landmarks_px": lm,
                "face_bbox": fb,
                "head_R": copy.deepcopy(head_R),
                "head_yaw_deg": hy,
                "head_pitch_deg": hp,
                "head_roll_deg": hr,
                "right_eye": re,
                "left_eye": le,
                "expressions": expr,
                "profile_info": pinfo,
                "fp_meta": None,
                "l2cs_blended": False,
                "confidence": float(0.45 * ((1.0 - ww) * f0["confidence"] + ww * f1["confidence"])),
            }
            filled += 1
        else:
            # Edge silhouette hold (within 16 frames of nearest detected frame)
            anchor_idx = None
            if i0 is not None and (ti - i0) <= 16:
                anchor_idx = i0
            elif i1 is not None and (i1 - ti) <= 16:
                anchor_idx = i1
            if anchor_idx is None:
                continue
            af = raw_frames[anchor_idx]
            mb_cur = _mask_bbox(_extract_mask_frame(face_mask_tensor, ti), h, w)
            mb_ref = _mask_bbox(_extract_mask_frame(face_mask_tensor, anchor_idx), h, w)
            dx, dy = 0.0, 0.0
            if mb_cur is not None and mb_ref is not None:
                dx = 0.5 * ((mb_cur[0] + mb_cur[2]) - (mb_ref[0] + mb_ref[2]))
                dy = 0.5 * ((mb_cur[1] + mb_cur[3]) - (mb_ref[1] + mb_ref[3]))
            held = _shift_frame_landmarks(af, dx, dy, h, w)
            if mb_cur is not None:
                held["face_bbox"] = mb_cur
            held["frame_idx"] = ti
            held["detected"] = True
            held["gap_filled"] = True
            held["l2cs_blended"] = False
            held["confidence"] = float(af.get("confidence", 0.4) * 0.45)
            raw_frames[ti] = held
            filled += 1

    return filled


# ---------------------------------------------------------------------------
# Core Video Sequence Tracking Pipeline
# ---------------------------------------------------------------------------
def track_video_sequence(
    frames_u8: np.ndarray,
    engine_mode: str = "mediapipe_hybrid_apache2",
    gaze_calibration_frame: int = -1,
    conjugate_eye_lock: bool = True,
    blink_ear_threshold: float = 0.19,
    expression_amplify: float = 1.0,
    kalman_process_std: float = 0.85,
    kalman_meas_std: float = 0.05,
    fps: float = 24.0,
    face_mask_tensor: Optional[torch.Tensor] = None,
    profile_occlusion_guard: bool = True,
    silhouette_gap_fill: bool = True,
) -> Dict[str, Any]:
    """Run full per-frame landmark, 6-DoF head pose, hybrid gaze, W7-G2 calibration,
    optional L2CS/FacePoints fusion, conjugate eye locking, Kalman smoothing, and
    saccade/blink analysis on a [T, H, W, 3] RGB uint8 sequence."""
    t_len, h, w = int(frames_u8.shape[0]), int(frames_u8.shape[1]), int(frames_u8.shape[2])
    raw_frames: List[Dict[str, Any]] = []
    license_warnings: List[str] = []
    l2cs_used_count = 0
    fp_active_count = 0

    use_l2cs = engine_mode in ("mediapipe_plus_l2cs", "facepoints_gnm_nc")
    use_fp = engine_mode == "facepoints_gnm_nc"

    if use_fp:
        fp_st = get_facepoints_status()
        if not fp_st["available"]:
            license_warnings.append(
                "Opt-in CC BY-NC 4.0 FacePoints weights not found in models/facepoints/; "
                "using commercial-safe MediaPipe Hybrid + L2CS fallback."
            )
        else:
            license_warnings.append("NON-COMMERCIAL WARNING: FacePoints CC BY-NC 4.0 opt-in mode active.")

    # Pass 1: Detect landmarks, head pose, per-eye metrics, and expressions
    for ti in range(t_len):
        rgb = frames_u8[ti]
        fmask = _extract_mask_frame(face_mask_tensor, ti)
        det = detect_face_landmarks(rgb, face_mask=fmask)

        if det is None:
            raw_frames.append({
                "frame_idx": ti,
                "detected": False,
                "landmarks_px": None,
                "face_bbox": None,
                "head_R": None,
                "head_yaw_deg": 0.0,
                "head_pitch_deg": 0.0,
                "head_roll_deg": 0.0,
                "right_eye": None,
                "left_eye": None,
                "expressions": {},
                "yaw_world_rad": 0.0,
                "pitch_world_rad": 0.0,
                "yaw_world_deg": 0.0,
                "pitch_world_deg": 0.0,
                "gaze_dx": 0.0,
                "gaze_dy": 0.0,
                "blink_score": 0.0,
                "is_blink": False,
                "is_saccade": False,
                "ang_vel_deg_s": 0.0,
                "l2cs_blended": False,
                "confidence": 0.0,
            })
            continue

        lm_px = det["landmarks_px"]
        bs = det["blendshapes"]
        pose = estimate_head_pose_pnp(lm_px, (w, h))
        r_eye = extract_eye_metrics(lm_px, bs, "right", blink_ear_threshold=blink_ear_threshold)
        l_eye = extract_eye_metrics(lm_px, bs, "left", blink_ear_threshold=blink_ear_threshold)
        expr = extract_periocular_expressions(bs)

        # Amplify periocular expression channels if requested
        amp = float(np.clip(expression_amplify, 0.0, 2.5))
        if abs(amp - 1.0) > 1e-3:
            for k_e in list(expr.keys()):
                expr[k_e] = float(np.clip(expr[k_e] * amp, 0.0, 1.0))

        fp_meta = None
        if use_fp:
            fp_meta = apply_facepoints_refinement(rgb, det, blink_ear_threshold=blink_ear_threshold)
            if fp_meta.get("active"):
                fp_active_count += 1

        pinfo = (
            detect_profile_occlusion(lm_px, pose["head_yaw_deg"] if pose else 0.0, r_eye, l_eye)
            if profile_occlusion_guard
            else {"profile_mode": "frontal", "occluded_eye": None, "near_eye": None, "occlusion_strength": 0.0, "eyebrow_occluded": False}
        )

        raw_frames.append({
            "frame_idx": ti,
            "detected": True,
            "gap_filled": False,
            "landmarks_px": lm_px,
            "face_bbox": det["face_bbox"],
            "head_R": pose["R"] if pose else None,
            "head_yaw_deg": pose["head_yaw_deg"] if pose else 0.0,
            "head_pitch_deg": pose["head_pitch_deg"] if pose else 0.0,
            "head_roll_deg": pose["head_roll_deg"] if pose else 0.0,
            "right_eye": r_eye,
            "left_eye": l_eye,
            "expressions": expr,
            "profile_info": pinfo,
            "fp_meta": fp_meta,
            "l2cs_blended": False,
            "confidence": float(0.5 * (r_eye["confidence"] + l_eye["confidence"])),
        })

    # Pass 1B: Silhouette Gap-Fill (interpolates / tracks mask across >78 deg MediaPipe drops)
    gap_filled_count = 0
    if silhouette_gap_fill and t_len > 1:
        gap_filled_count = _fill_silhouette_gaps(raw_frames, face_mask_tensor, h, w)

    # Pass 2: W7-G2 per-shot straight-at-camera calibration (removes per-actor eye offset)
    calib = {"right": {"yaw": 0.0, "pitch": 0.0}, "left": {"yaw": 0.0, "pitch": 0.0}}
    calib_applied = False
    if gaze_calibration_frame >= 0 and t_len > 0:
        ci = max(0, min(int(gaze_calibration_frame), t_len - 1))
        cf = raw_frames[ci]
        if cf.get("detected") and cf.get("right_eye") and cf.get("left_eye"):
            calib["right"]["yaw"] = float(cf["right_eye"]["yaw_eye_rad"])
            calib["right"]["pitch"] = float(cf["right_eye"]["pitch_eye_rad"])
            calib["left"]["yaw"] = float(cf["left_eye"]["yaw_eye_rad"])
            calib["left"]["pitch"] = float(cf["left_eye"]["pitch_eye_rad"])
            calib_applied = True

    # Pass 3: Compose eye-in-head + head pose, conjugate lock, L2CS fusion & Kalman smooth
    dt = 1.0 / max(1.0, float(fps))
    kalman = AngleKalman2D(dt=dt, process_std=kalman_process_std, meas_std=kalman_meas_std)
    prev_yaw_deg: Optional[float] = None
    prev_pitch_deg: Optional[float] = None

    for ti, f in enumerate(raw_frames):
        if not f["detected"]:
            continue

        r_e = f["right_eye"]
        l_e = f["left_eye"]

        # Apply W7-G2 zeroing
        r_e["yaw_eye_rad"] = float(r_e["yaw_eye_rad"] - calib["right"]["yaw"])
        r_e["pitch_eye_rad"] = float(r_e["pitch_eye_rad"] - calib["right"]["pitch"])
        l_e["yaw_eye_rad"] = float(l_e["yaw_eye_rad"] - calib["left"]["yaw"])
        l_e["pitch_eye_rad"] = float(l_e["pitch_eye_rad"] - calib["left"]["pitch"])

        # Conjugate eye lock + Side-Profile Occlusion Guard (zero out nose-occluded far eye!)
        occ_eye = (f.get("profile_info") or {}).get("occluded_eye")
        wr = 0.0 if occ_eye == "right" else max(0.05, float(r_e["confidence"]))
        wl = 0.0 if occ_eye == "left" else max(0.05, float(l_e["confidence"]))
        w_sum = max(1e-5, wr + wl)
        conj_yaw = (wr * r_e["yaw_eye_rad"] + wl * l_e["yaw_eye_rad"]) / w_sum
        conj_pitch = (wr * r_e["pitch_eye_rad"] + wl * l_e["pitch_eye_rad"]) / w_sum
        if conjugate_eye_lock or occ_eye is not None:
            # 100% locked on occluded far eye; 85% coupled / 15% vergence on frontal pairs
            c_w = 1.0 if occ_eye is not None else 0.85
            p_w = 1.0 if occ_eye is not None else 0.90
            r_e["yaw_eye_rad"] = c_w * conj_yaw + (1.0 - c_w) * r_e["yaw_eye_rad"]
            l_e["yaw_eye_rad"] = c_w * conj_yaw + (1.0 - c_w) * l_e["yaw_eye_rad"]
            r_e["pitch_eye_rad"] = p_w * conj_pitch + (1.0 - p_w) * r_e["pitch_eye_rad"]
            l_e["pitch_eye_rad"] = p_w * conj_pitch + (1.0 - p_w) * l_e["pitch_eye_rad"]

        dx, dy, yaw_w, pitch_w = world_gaze_from_eye_in_head(conj_yaw, conj_pitch, f["head_R"])

        # Optional MIT L2CS-Net Gaze360 fusion (strong weight on steep yaw & gap-filled silhouettes!)
        if use_l2cs and f["face_bbox"] is not None:
            head_yaw_abs = abs(float(f["head_yaw_deg"]))
            eye_conf = float(f["confidence"])
            is_gap = bool(f.get("gap_filled", False))
            need_l2cs = is_gap or (head_yaw_abs >= 20.0) or (eye_conf < 0.65) or (engine_mode == "mediapipe_plus_l2cs")
            if need_l2cs:
                l2 = predict_l2cs_gaze(frames_u8[ti], f["face_bbox"])
                if l2 is not None:
                    if is_gap:
                        alpha = float(np.clip(0.85 * l2["confidence"], 0.35, 0.88))
                    else:
                        steep_w = float(np.clip((head_yaw_abs - 12.0) / 35.0, 0.0, 0.68))
                        conf_w = float(np.clip((0.72 - eye_conf) / 0.50, 0.0, 0.55))
                        alpha = float(np.clip(max(0.22, steep_w, conf_w) * l2["confidence"], 0.0, 0.75))
                    yaw_w = (1.0 - alpha) * yaw_w + alpha * l2["yaw_world_rad"]
                    pitch_w = (1.0 - alpha) * pitch_w + alpha * l2["pitch_world_rad"]
                    f["l2cs_blended"] = True
                    f["l2cs_weight"] = round(alpha, 3)
                    f["l2cs_raw_deg"] = [round(l2["yaw_world_deg"], 2), round(l2["pitch_world_deg"], 2)]
                    l2cs_used_count += 1

        # On side profiles, gate blinks strictly from the visible near-side eye
        if occ_eye == "right":
            blink_score = float(l_e["blink"])
            is_blink = bool(l_e["is_closed"] or blink_score >= 0.72)
        elif occ_eye == "left":
            blink_score = float(r_e["blink"])
            is_blink = bool(r_e["is_closed"] or blink_score >= 0.72)
        else:
            blink_score = float(0.5 * (r_e["blink"] + l_e["blink"]))
            is_blink = bool((r_e["is_closed"] and l_e["is_closed"]) or blink_score >= 0.72)

        # Coast smoothly through blinks by elevating measurement noise during eye closure
        meas_scale = 25.0 if is_blink else max(0.6, 1.4 - float(f["confidence"]))
        yaw_sm, pitch_sm = kalman.step(yaw_w, pitch_w, meas_scale=meas_scale)
        dx_sm, dy_sm = screen_vector_from_world_angles(yaw_sm, pitch_sm)

        yaw_deg = float(math.degrees(yaw_sm))
        pitch_deg = float(math.degrees(pitch_sm))

        ang_vel = 0.0
        is_saccade = False
        if prev_yaw_deg is not None and prev_pitch_deg is not None and not is_blink:
            d_ang = math.hypot(yaw_deg - prev_yaw_deg, pitch_deg - prev_pitch_deg)
            ang_vel = d_ang / dt
            is_saccade = bool(ang_vel >= 240.0 and d_ang >= 4.5)
        if not is_blink:
            prev_yaw_deg = yaw_deg
            prev_pitch_deg = pitch_deg

        f["yaw_world_rad"] = float(yaw_sm)
        f["pitch_world_rad"] = float(pitch_sm)
        f["yaw_world_deg"] = yaw_deg
        f["pitch_world_deg"] = pitch_deg
        f["gaze_dx"] = float(dx_sm)
        f["gaze_dy"] = float(dy_sm)
        f["blink_score"] = blink_score
        f["is_blink"] = is_blink
        f["is_saccade"] = is_saccade
        f["ang_vel_deg_s"] = float(ang_vel)

    valid_f = [f for f in raw_frames if f["detected"]]
    blink_indices = [f["frame_idx"] for f in valid_f if f["is_blink"]]
    saccade_indices = [f["frame_idx"] for f in valid_f if f["is_saccade"]]
    profile_indices = [f["frame_idx"] for f in valid_f if (f.get("profile_info") or {}).get("occluded_eye") is not None]
    gap_indices = [f["frame_idx"] for f in valid_f if f.get("gap_filled")]

    license_label = (
        "CC-BY-NC-4.0 (Opt-In Non-Commercial)"
        if (use_fp and fp_active_count > 0)
        else ("Apache-2.0 + MIT (Commercial-Safe)" if l2cs_used_count > 0 else "Apache-2.0 (Commercial-Safe)")
    )

    summary = {
        "frame_count": t_len,
        "detected_frames": len(valid_f),
        "profile_occluded_frames": len(profile_indices),
        "gap_filled_frames": len(gap_indices),
        "width": w,
        "height": h,
        "fps": float(fps),
        "engine_mode": engine_mode,
        "license": license_label,
        "mediapipe_backend": get_mediapipe_backend_status()["backend"],
        "l2cs_frames_blended": l2cs_used_count,
        "facepoints_frames_active": fp_active_count,
        "calibration_frame": int(gaze_calibration_frame) if calib_applied else -1,
        "mean_yaw_deg": round(float(np.mean([f["yaw_world_deg"] for f in valid_f])), 2) if valid_f else 0.0,
        "mean_pitch_deg": round(float(np.mean([f["pitch_world_deg"] for f in valid_f])), 2) if valid_f else 0.0,
        "yaw_range_deg": [
            round(float(min(f["yaw_world_deg"] for f in valid_f)), 2),
            round(float(max(f["yaw_world_deg"] for f in valid_f)), 2),
        ] if valid_f else [0.0, 0.0],
        "blink_frame_count": len(blink_indices),
        "blink_frames": blink_indices[:64],
        "saccade_frame_count": len(saccade_indices),
        "saccade_frames": saccade_indices[:64],
        "warnings": license_warnings,
    }

    # Auto-offload L2CS-Net GPU weights back to CPU RAM once sequence tracking completes (0 MB idle VRAM)
    if use_l2cs:
        offload_l2cs_to_cpu()

    return {
        "session_id": str(uuid.uuid4())[:12],
        "frames": raw_frames,
        "summary": summary,
        "defaults": {
            "render_preset": "h3_vae_bold",
            "vae_patch_scale": 1.6,
            "mask_expand_px": 6,
            "mask_feather_px": 8,
            "retarget_mode": "delaunay_iris_warp",
            "conjugate_eye_lock": bool(conjugate_eye_lock),
        },
    }


# ---------------------------------------------------------------------------
# Keyframe Override Parser & Smoothstep Interpolator (for Node 2)
# ---------------------------------------------------------------------------
def _parse_overrides_json(raw: str) -> Tuple[Dict[int, Dict[str, Any]], str]:
    try:
        parsed = json.loads(raw or "{}")
    except Exception:
        return {}, "smoothstep"
    if not isinstance(parsed, dict):
        return {}, "smoothstep"
    interp = str(parsed.get("interp", "smoothstep") or "smoothstep").lower()
    if interp not in ("smoothstep", "linear", "step"):
        interp = "smoothstep"
    raw_kfs = parsed.get("keyframes", {})
    kfs: Dict[int, Dict[str, Any]] = {}
    if isinstance(raw_kfs, dict):
        for k, v in raw_kfs.items():
            try:
                ki = int(k)
            except Exception:
                continue
            if isinstance(v, dict):
                kfs[ki] = v
    return kfs, interp


def _resolve_frame_override(
    frame_idx: int,
    kfs: Dict[int, Dict[str, Any]],
    interp: str,
    global_yaw_deg: float,
    global_pitch_deg: float,
    global_expr_gain: float,
) -> Dict[str, Any]:
    """Interpolate sparse keyframe overrides smoothly at `frame_idx` + add global trims."""
    base = {
        "dyaw_deg": float(global_yaw_deg),
        "dpitch_deg": float(global_pitch_deg),
        "l_dyaw_deg": 0.0,
        "r_dyaw_deg": 0.0,
        "l_dpitch_deg": 0.0,
        "r_dpitch_deg": 0.0,
        "blink_mode": "auto",
        "squint_add": 0.0,
        "wide_add": 0.0,
        "brow_add": 0.0,
        "expression_gain": float(global_expr_gain),
        "target_xy": None,
        "target_depth": 1.0,
    }
    if not kfs:
        return base

    num_keys = ("dyaw_deg", "dpitch_deg", "l_dyaw_deg", "r_dyaw_deg", "l_dpitch_deg", "r_dpitch_deg",
                "squint_add", "wide_add", "brow_add")

    def _valid_xy(v: Any) -> Optional[Tuple[float, float]]:
        if isinstance(v, (list, tuple)) and len(v) >= 2:
            try:
                return (float(v[0]), float(v[1]))
            except Exception:
                return None
        return None

    if frame_idx in kfs:
        kf = kfs[frame_idx]
        for nk in num_keys:
            base[nk] = base[nk] + float(kf.get(nk, 0.0) or 0.0)
        bm = str(kf.get("blink_mode", "auto") or "auto")
        if bm in ("auto", "force_open", "force_closed"):
            base["blink_mode"] = bm
        txy = _valid_xy(kf.get("target_xy"))
        if txy is not None:
            base["target_xy"] = txy
            base["target_depth"] = float(kf.get("target_depth", 1.0) or 1.0)
        return base

    sorted_idx = sorted(kfs.keys())
    prev_k = [i for i in sorted_idx if i < frame_idx]
    next_k = [i for i in sorted_idx if i > frame_idx]

    if prev_k and next_k:
        i0, i1 = prev_k[-1], next_k[0]
        k0, k1 = kfs[i0], kfs[i1]
        t = (frame_idx - i0) / float(max(1, i1 - i0))
        if interp == "step":
            w = 0.0
        elif interp == "smoothstep":
            w = t * t * (3.0 - 2.0 * t)
        else:
            w = t
        for nk in num_keys:
            v0 = float(k0.get(nk, 0.0) or 0.0)
            v1 = float(k1.get(nk, 0.0) or 0.0)
            base[nk] = base[nk] + (1.0 - w) * v0 + w * v1
        bm0 = str(k0.get("blink_mode", "auto") or "auto")
        bm1 = str(k1.get("blink_mode", "auto") or "auto")
        if bm0 != "auto" and bm0 == bm1:
            base["blink_mode"] = bm0
        xy0, xy1 = _valid_xy(k0.get("target_xy")), _valid_xy(k1.get("target_xy"))
        if xy0 is not None and xy1 is not None:
            base["target_xy"] = (
                (1.0 - w) * xy0[0] + w * xy1[0],
                (1.0 - w) * xy0[1] + w * xy1[1],
            )
            d0 = float(k0.get("target_depth", 1.0) or 1.0)
            d1 = float(k1.get("target_depth", 1.0) or 1.0)
            base["target_depth"] = (1.0 - w) * d0 + w * d1
        elif xy0 is not None:
            base["target_xy"] = xy0
            base["target_depth"] = float(k0.get("target_depth", 1.0) or 1.0)
        elif xy1 is not None:
            base["target_xy"] = xy1
            base["target_depth"] = float(k1.get("target_depth", 1.0) or 1.0)
    elif prev_k:
        kf = kfs[prev_k[-1]]
        for nk in num_keys:
            base[nk] = base[nk] + float(kf.get(nk, 0.0) or 0.0)
        txy = _valid_xy(kf.get("target_xy"))
        if txy is not None:
            base["target_xy"] = txy
            base["target_depth"] = float(kf.get("target_depth", 1.0) or 1.0)
    elif next_k:
        kf = kfs[next_k[0]]
        for nk in num_keys:
            base[nk] = base[nk] + float(kf.get(nk, 0.0) or 0.0)
        txy = _valid_xy(kf.get("target_xy"))
        if txy is not None:
            base["target_xy"] = txy
            base["target_depth"] = float(kf.get("target_depth", 1.0) or 1.0)

    return base


# ---------------------------------------------------------------------------
# Closed-Loop Swap Critic Evaluator
# ---------------------------------------------------------------------------
def evaluate_closed_loop_critic(
    target_frames: List[Dict[str, Any]],
    comp_frames: List[Dict[str, Any]],
    gaze_tol_deg: float = 6.0,
    blink_tol: float = 0.30,
    mode_label: str = "swap_critic",
) -> Dict[str, Any]:
    """Compare target/edited gaze+blink+expression sequence against generated faceswap
    sequence (or raw original track when `generated_images` is not wired)."""
    n = min(len(target_frames), len(comp_frames))
    per_frame: List[Dict[str, Any]] = []
    gaze_errs: List[float] = []
    blink_errs: List[float] = []
    expr_errs: List[float] = []
    bad_indices: List[int] = []
    warn_indices: List[int] = []

    for i in range(n):
        tf = target_frames[i]
        cf = comp_frames[i]
        if not tf.get("detected") or not cf.get("detected"):
            per_frame.append({
                "frame_idx": i,
                "status": "WARN" if tf.get("detected") else "PASS",
                "gaze_err_deg": 0.0,
                "blink_err": 0.0,
                "expr_err": 0.0,
                "note": "Face missing in generated frame" if tf.get("detected") else "No face in target",
            })
            if tf.get("detected"):
                warn_indices.append(i)
            continue

        g_err = _angular_diff_deg(
            float(tf.get("yaw_world_rad", 0.0)),
            float(tf.get("pitch_world_rad", 0.0)),
            float(cf.get("yaw_world_rad", 0.0)),
            float(cf.get("pitch_world_rad", 0.0)),
        )
        b_err = abs(float(tf.get("blink_score", 0.0)) - float(cf.get("blink_score", 0.0)))
        blink_flip = bool(tf.get("is_blink", False)) != bool(cf.get("is_blink", False))

        te = tf.get("expressions") or {}
        ce = cf.get("expressions") or {}
        e_keys = ("squint_right", "squint_left", "wide_right", "wide_left", "brow_down_right", "brow_down_left", "brow_inner_up")
        e_err = float(np.mean([abs(float(te.get(k, 0.0)) - float(ce.get(k, 0.0))) for k in e_keys]))

        gaze_errs.append(g_err)
        blink_errs.append(b_err)
        expr_errs.append(e_err)

        is_fail = (g_err > gaze_tol_deg) or (b_err > blink_tol) or blink_flip
        is_warn = (not is_fail) and ((g_err > gaze_tol_deg * 0.70) or (b_err > blink_tol * 0.70))
        st = "FAIL" if is_fail else ("WARN" if is_warn else "PASS")
        if is_fail:
            bad_indices.append(i)
        elif is_warn:
            warn_indices.append(i)

        per_frame.append({
            "frame_idx": i,
            "status": st,
            "gaze_err_deg": round(g_err, 2),
            "blink_err": round(b_err, 3),
            "blink_flip": blink_flip,
            "expr_err": round(e_err, 3),
            "target_yaw_deg": round(float(tf.get("yaw_world_deg", 0.0)), 2),
            "target_pitch_deg": round(float(tf.get("pitch_world_deg", 0.0)), 2),
            "comp_yaw_deg": round(float(cf.get("yaw_world_deg", 0.0)), 2),
            "comp_pitch_deg": round(float(cf.get("pitch_world_deg", 0.0)), 2),
        })

    mean_g = float(np.mean(gaze_errs)) if gaze_errs else 0.0
    p95_g = float(np.percentile(gaze_errs, 95)) if gaze_errs else 0.0
    max_g = float(np.max(gaze_errs)) if gaze_errs else 0.0
    mean_b = float(np.mean(blink_errs)) if blink_errs else 0.0
    mean_e = float(np.mean(expr_errs)) if expr_errs else 0.0

    overall = "PASS"
    if len(bad_indices) > 0:
        overall = "FAIL" if (len(bad_indices) / max(1, n)) > 0.10 or max_g > gaze_tol_deg * 1.5 else "WARN"
    elif len(warn_indices) > 0:
        overall = "WARN"

    return {
        "mode": mode_label,
        "verdict": overall,
        "frame_count": n,
        "gaze_tol_deg": float(gaze_tol_deg),
        "blink_tol": float(blink_tol),
        "mean_gaze_mae_deg": round(mean_g, 2),
        "p95_gaze_err_deg": round(p95_g, 2),
        "max_gaze_err_deg": round(max_g, 2),
        "mean_blink_err": round(mean_b, 3),
        "mean_expr_mae": round(mean_e, 3),
        "pass_count": n - len(bad_indices) - len(warn_indices),
        "warn_count": len(warn_indices),
        "fail_count": len(bad_indices),
        "bad_frames": bad_indices,
        "per_frame": per_frame,
    }


# ---------------------------------------------------------------------------
# Compact Timeline Serializer for Fast JS Modal Rendering
# ---------------------------------------------------------------------------
def _build_compact_timeline(
    frames: List[Dict[str, Any]],
    critic_report: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    cf_map = {}
    if critic_report and isinstance(critic_report.get("per_frame"), list):
        for entry in critic_report["per_frame"]:
            cf_map[int(entry["frame_idx"])] = entry

    out: List[Dict[str, Any]] = []
    for f in frames:
        idx = int(f["frame_idx"])
        expr = f.get("expressions") or {}
        r_e = f.get("right_eye") or {}
        l_e = f.get("left_eye") or {}
        ce = cf_map.get(idx)
        out.append({
            "f": idx,
            "ok": bool(f.get("detected")),
            "yaw": round(float(f.get("yaw_world_deg", 0.0)), 2),
            "pitch": round(float(f.get("pitch_world_deg", 0.0)), 2),
            "h_yaw": round(float(f.get("head_yaw_deg", 0.0)), 2),
            "blink": round(float(f.get("blink_score", 0.0)), 3),
            "closed": bool(f.get("is_blink", False)),
            "saccade": bool(f.get("is_saccade", False)),
            "squint": round(0.5 * (float(expr.get("squint_right", 0.0)) + float(expr.get("squint_left", 0.0))), 3),
            "wide": round(0.5 * (float(expr.get("wide_right", 0.0)) + float(expr.get("wide_left", 0.0))), 3),
            "brow": round(float(expr.get("brow_inner_up", 0.0)) - 0.5 * (float(expr.get("brow_down_right", 0.0)) + float(expr.get("brow_down_left", 0.0))), 3),
            "r_iris": r_e.get("iris_px"),
            "l_iris": l_e.get("iris_px"),
            "r_ew": round(float(r_e.get("eye_width_px", 0.0)), 1),
            "l_ew": round(float(l_e.get("eye_width_px", 0.0)), 1),
            "dx": round(float(f.get("gaze_dx", 0.0)), 4),
            "dy": round(float(f.get("gaze_dy", 0.0)), 4),
            "profile": (f.get("profile_info") or {}).get("profile_mode", "frontal"),
            "gap": bool(f.get("gap_filled", False)),
            "has_target": f.get("target_xy") is not None,
            "c_status": ce["status"] if ce else "PASS",
            "c_err": ce["gaze_err_deg"] if ce else 0.0,
        })
    return out


# ===========================================================================
# NODE 1: CinemaEyeGazeTracker
# ===========================================================================
class CinemaEyeGazeTracker:
    DESCRIPTION = (
        "Studio-grade commercial-safe eye tracking, hybrid 3D gaze estimation "
        "(MediaPipe FaceLandmarker Apache-2.0 + optional L2CS-Net MIT fallback), "
        "VAE-legible MiniMax H3 / FLUX / Qwen driving video renderer, anatomical eye & "
        "periocular masks, reference eye retargeter, and deterministic prompt builder."
    )
    SEARCH_ALIASES = [
        "eye tracker", "gaze tracking", "mediapipe eye", "h3 eye driving",
        "blink detector", "iris retarget", "faceswap eyes", "cinema eye",
    ]
    CATEGORY = "CinemaEyeTrack"
    FUNCTION = "track"

    RETURN_TYPES = (
        "IMAGE",
        "IMAGE",
        "MASK",
        "MASK",
        "STRING",
        "EYE_TRACK_DATA",
        "STRING",
        "IMAGE",
    )
    RETURN_NAMES = (
        "h3_eye_driving_video",
        "retargeted_ref_eyes",
        "eye_mask",
        "periocular_mask",
        "eye_expression_prompt",
        "eye_track_data",
        "telemetry_json",
        "debug_overlay",
    )
    OUTPUT_TOOLTIPS = (
        "VAE-legible eye & periocular driving video sized to survive 16x VAE / 32x DiT compression (plug into MiniMax H3 Fun ControlNet / <Video 2> or FLUX/Qwen ControlNet).",
        "Target reference face(s) warped to adopt the driving actor's live iris position, blink closure, and lid tension (ideal for FLUX Klein / Qwen Image 2.1 / H3 Image Edit refs).",
        "Tight anatomical eyeball + eyelid aperture mask [T, H, W].",
        "Full periocular expression mask (brows + upper/lower lids + crow's-feet + tear troughs) [T, H, W] for expressive inpaint / Differential Diffusion.",
        "Deterministic positive-phrasing viewer-perspective gaze & periocular expression cue string to append into Qwen3-VL / H3 / FLUX / Qwen prompts.",
        "Full per-frame 478-landmark, 6-DoF head pose, hybrid gaze, blendshape & session cache bundle — wire into CinemaEyeGazeEditorAndCritic.",
        "Structured JSON telemetry (engine, commercial license badge, yaw/pitch stats, blink & saccade frame indices, calibration offsets).",
        "VFX inspection overlay with eye contours, iris circles, 3D gaze vectors, and live yaw/pitch/EAR/blink HUD.",
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "driving_images": ("IMAGE", {
                    "tooltip": "Driving performance video frames [T, H, W, 3] or single portrait [1, H, W, 3].",
                }),
                "engine_mode": (ENGINE_MODES, {
                    "default": "mediapipe_hybrid_apache2",
                    "tooltip": "mediapipe_hybrid_apache2 (Apache-2.0, commercial-safe default); mediapipe_plus_l2cs (Apache-2.0 + MIT Gaze360 steep-yaw fusion); facepoints_gnm_nc (opt-in CC BY-NC 4.0 non-commercial fallback).",
                }),
                "render_preset": (RENDER_PRESETS, {
                    "default": "h3_vae_bold",
                    "tooltip": "h3_vae_bold: high-contrast sclera+iris+pupil+lids built for 16x/32x VAEs; mediapipe_enhanced: upgraded FaceMesh color palette; iris_gaze_rays: glowing 3D gaze vectors; crease_plus_eyes: dynamic palpebral crease & brow tension map.",
                }),
                "vae_patch_scale": ("FLOAT", {
                    "default": 1.6, "min": 0.5, "max": 4.0, "step": 0.1,
                    "tooltip": "Scales iris disc, pupil, and lid stroke width so eye signals survive MiniMax H3 16x spatial VAE compression.",
                }),
                "gaze_calibration_frame": ("INT", {
                    "default": -1, "min": -1, "max": 99999, "step": 1,
                    "tooltip": "W7-G2 per-shot zeroing: set to a frame index where the actor looks straight into the lens to cancel anatomical eye bias (-1 = disabled).",
                }),
                "conjugate_eye_lock": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Biologically couples left and right eye gaze vectors (confidence-weighted) to prevent cross-eyed or wall-eyed drift on shadowed profiles.",
                }),
                "blink_ear_threshold": ("FLOAT", {
                    "default": 0.19, "min": 0.08, "max": 0.38, "step": 0.01,
                    "tooltip": "Eye Aspect Ratio threshold for deterministic full-closure blink snaps.",
                }),
                "expression_amplify": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 2.5, "step": 0.05,
                    "tooltip": "Multiplies periocular expression signals (squint, wide-eye, brow furrow/raise) in prompt, masks, and crease rendering.",
                }),
                "kalman_process_std": ("FLOAT", {
                    "default": 0.85, "min": 0.05, "max": 4.0, "step": 0.05,
                    "tooltip": "4-state AngleKalman2D process noise (rad/s). Higher = faster response to rapid 300 deg/s saccades.",
                }),
                "kalman_meas_std": ("FLOAT", {
                    "default": 0.05, "min": 0.005, "max": 0.40, "step": 0.005,
                    "tooltip": "4-state AngleKalman2D measurement noise (rad). Higher = smoother gaze with less per-frame jitter.",
                }),
                "retarget_mode": (RETARGET_MODES, {
                    "default": "delaunay_iris_warp",
                    "tooltip": "Warps optional reference_face eyes to match the driving gaze & blink: delaunay_iris_warp (full face), eye_strip_only (masked periocular strip), or off.",
                }),
                "mask_expand_px": ("INT", {
                    "default": 6, "min": 0, "max": 64, "step": 1,
                    "tooltip": "Morphological dilation radius (px) applied to eye_mask and periocular_mask.",
                }),
                "mask_feather_px": ("INT", {
                    "default": 8, "min": 0, "max": 64, "step": 1,
                    "tooltip": "Gaussian feather radius (px) for soft Differential Diffusion / inpaint mask edges.",
                }),
                "fps": ("FLOAT", {
                    "default": 24.0, "min": 1.0, "max": 120.0, "step": 0.5,
                    "tooltip": "Clip frame rate used by Kalman velocity prediction and saccade angular-velocity detection.",
                }),
                "profile_occlusion_guard": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Automatically detects side-profile turns (|head_yaw| > 36 deg) and excludes the nose-occluded far eye from gaze weighting, driving video, and masks.",
                }),
                "silhouette_gap_fill": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Bridges >78 deg pure silhouette MediaPipe drop-outs via smoothstep interpolation (or face_mask centroid hold) + standalone GPU L2CS-Net gaze so driving video never flashes black.",
                }),
            },
            "optional": {
                "reference_face": ("IMAGE", {
                    "tooltip": "Optional target identity portrait(s) whose eyes will be retargeted to match the driving gaze & blink.",
                }),
                "face_mask": ("MASK", {
                    "tooltip": "Optional face or subject mask to constrain MediaPipe detection to the hero performer in crowded frames.",
                }),
                "wired_outputs": ("STRING", {
                    "default": "",
                    "tooltip": "Internal auto-synced active output slots used to skip rendering unwired heavy video outputs.",
                }),
            },
            "hidden": {
                "unique_id": "UNIQUE_ID",
                "prompt": "PROMPT",
            },
        }

    @classmethod
    def IS_CHANGED(cls, wired_outputs="", **kwargs):
        return str(wired_outputs or "")

    def track(
        self,
        driving_images: torch.Tensor,
        engine_mode: str,
        render_preset: str,
        vae_patch_scale: float,
        gaze_calibration_frame: int,
        conjugate_eye_lock: bool,
        blink_ear_threshold: float,
        expression_amplify: float,
        kalman_process_std: float,
        kalman_meas_std: float,
        retarget_mode: str,
        mask_expand_px: int,
        mask_feather_px: int,
        fps: float,
        profile_occlusion_guard: bool = True,
        silhouette_gap_fill: bool = True,
        reference_face: Optional[torch.Tensor] = None,
        face_mask: Optional[torch.Tensor] = None,
        wired_outputs: str = "",
        unique_id: Any = None,
        prompt: Any = None,
    ):
        active_slots = _resolve_active_output_slots(unique_id, prompt, wired_outputs, 8)
        need_h3 = 0 in active_slots
        need_retarget = 1 in active_slots
        need_eye_mask = 2 in active_slots
        need_peri_mask = 3 in active_slots
        need_debug = 7 in active_slots

        frames_u8 = _tensor_to_u8_batch(driving_images)
        t_len, h, w = int(frames_u8.shape[0]), int(frames_u8.shape[1]), int(frames_u8.shape[2])

        track_bundle = track_video_sequence(
            frames_u8=frames_u8,
            engine_mode=engine_mode,
            gaze_calibration_frame=gaze_calibration_frame,
            conjugate_eye_lock=conjugate_eye_lock,
            blink_ear_threshold=blink_ear_threshold,
            expression_amplify=expression_amplify,
            kalman_process_std=kalman_process_std,
            kalman_meas_std=kalman_meas_std,
            fps=fps,
            face_mask_tensor=face_mask,
            profile_occlusion_guard=profile_occlusion_guard,
            silhouette_gap_fill=silhouette_gap_fill,
        )
        track_bundle["defaults"].update({
            "render_preset": render_preset,
            "vae_patch_scale": float(vae_patch_scale),
            "mask_expand_px": int(mask_expand_px),
            "mask_feather_px": int(mask_feather_px),
            "retarget_mode": retarget_mode,
            "conjugate_eye_lock": bool(conjugate_eye_lock),
        })

        # Optional reference face analysis (once per unique ref image)
        ref_u8_batch: Optional[np.ndarray] = None
        ref_tracks: List[Optional[Dict[str, Any]]] = []
        if reference_face is not None:
            ref_u8_batch = _tensor_to_u8_batch(reference_face)
            for ri in range(ref_u8_batch.shape[0]):
                r_seq = track_video_sequence(
                    frames_u8=ref_u8_batch[ri:ri + 1],
                    engine_mode="mediapipe_hybrid_apache2",
                    blink_ear_threshold=blink_ear_threshold,
                    fps=fps,
                )
                ref_tracks.append(r_seq["frames"][0] if r_seq["frames"] else None)

        has_ref = (ref_u8_batch is not None and len(ref_tracks) > 0)
        h3_arr = np.empty((t_len, h, w, 3), dtype=np.float32) if need_h3 else None
        eye_arr = np.empty((t_len, h, w), dtype=np.float32) if need_eye_mask else None
        peri_arr = np.empty((t_len, h, w), dtype=np.float32) if need_peri_mask else None
        dbg_arr = np.empty((t_len, h, w, 3), dtype=np.float32) if need_debug else None
        ret_arr = None
        if need_retarget and has_ref:
            rh, rw = int(ref_u8_batch.shape[1]), int(ref_u8_batch.shape[2])
            ret_arr = np.empty((t_len, rh, rw, 3), dtype=np.float32)

        frames_data = track_bundle["frames"]
        for ti in range(t_len):
            f = frames_data[ti]
            if h3_arr is not None:
                h3_arr[ti] = render_h3_eye_driving(f, h, w, preset=render_preset, vae_patch_scale=vae_patch_scale).astype(np.float32) / 255.0
            if eye_arr is not None or peri_arr is not None:
                em, pm = build_eye_and_periocular_masks(f, h, w, expand_px=mask_expand_px, feather_px=mask_feather_px)
                if eye_arr is not None:
                    np.clip(em, 0.0, 1.0, out=eye_arr[ti])
                if peri_arr is not None:
                    np.clip(pm, 0.0, 1.0, out=peri_arr[ti])
            if dbg_arr is not None:
                dbg_arr[ti] = render_debug_overlay(frames_u8[ti], f, ti).astype(np.float32) / 255.0
            if ret_arr is not None:
                ri = min(ti, ref_u8_batch.shape[0] - 1)
                ret_arr[ti] = retarget_reference_eyes(ref_u8_batch[ri], ref_tracks[ri], f, retarget_mode=retarget_mode).astype(np.float32) / 255.0

        prompt_str = build_eye_expression_prompt(frames_data)
        telemetry_str = json.dumps(track_bundle["summary"], indent=2)

        # Store session once in single-keyed byte-bounded cache (with session_id alias — no duplicate slot!)
        nid = _safe_id(unique_id or track_bundle["session_id"])
        cache_entry = {
            "node_id": nid,
            "session_id": track_bundle["session_id"],
            "frames_u8": frames_u8,
            "ref_u8_batch": ref_u8_batch,
            "ref_tracks": ref_tracks,
            "gen_u8_batch": None,
            "raw_frames": frames_data,
            "edited_frames": frames_data,
            "gen_frames": None,
            "critic_report": None,
            "defaults": dict(track_bundle["defaults"]),
            "summary": dict(track_bundle["summary"]),
            "prompt": prompt_str,
            "updated_at": time.time(),
        }
        _put_session_cache(nid, cache_entry, session_alias=track_bundle["session_id"])

        # Attach reference data onto track_bundle so Node 2 has instant access even without re-wiring ref
        track_bundle["ref_tracks"] = ref_tracks
        track_bundle["prompt"] = prompt_str

        stub_img = torch.zeros((1, 1, 1, 3), dtype=torch.float32)
        stub_mask = torch.zeros((1, 1, 1), dtype=torch.float32)
        if need_retarget:
            if ret_arr is not None:
                ret_t = torch.from_numpy(ret_arr)
            else:
                # Zero-copy passthrough when no reference_face is connected
                ret_t = driving_images[..., :3].detach().float().cpu()
                if ret_t.ndim == 3:
                    ret_t = ret_t.unsqueeze(0)
        else:
            ret_t = stub_img

        return (
            torch.from_numpy(h3_arr) if h3_arr is not None else stub_img,
            ret_t,
            torch.from_numpy(eye_arr) if eye_arr is not None else stub_mask,
            torch.from_numpy(peri_arr) if peri_arr is not None else stub_mask,
            prompt_str,
            track_bundle,
            telemetry_str,
            torch.from_numpy(dbg_arr) if dbg_arr is not None else stub_img,
        )


# ===========================================================================
# NODE 2: CinemaEyeGazeEditorAndCritic
# ===========================================================================
class CinemaEyeGazeEditorAndCritic:
    DESCRIPTION = (
        "Interactive AusBoss gaze, blink, and periocular expression keyframe editor "
        "+ Closed-Loop Swap Critic. Scrub frames, drag live gaze handles, force clean "
        "blinks, and verify MiniMax H3 / FLUX Klein / Qwen 2.1 swap eye accuracy with "
        "automatic bad_frames_mask generation."
    )
    SEARCH_ALIASES = [
        "eye editor", "gaze editor", "gaze critic", "blink fix", "swap eye critic",
        "bad frames mask", "cinema eye editor",
    ]
    CATEGORY = "CinemaEyeTrack"
    FUNCTION = "edit_and_critic"
    OUTPUT_NODE = True

    RETURN_TYPES = (
        "IMAGE",
        "IMAGE",
        "MASK",
        "MASK",
        "STRING",
        "STRING",
        "MASK",
        "IMAGE",
    )
    RETURN_NAMES = (
        "h3_eye_driving_video",
        "retargeted_ref_eyes",
        "eye_mask",
        "periocular_mask",
        "eye_expression_prompt",
        "critic_report_json",
        "bad_frames_mask",
        "critic_overlay",
    )
    OUTPUT_TOOLTIPS = (
        "Edited, re-rendered VAE-legible eye driving video [T, H, W, 3] reflecting all gaze/blink/expression keyframes.",
        "Re-warped target reference eyes [T, Hr, Wr, 3] matching the edited gaze and blink timeline.",
        "Edited anatomical eye aperture mask [T, H, W].",
        "Edited periocular expression mask [T, H, W].",
        "Updated positive-phrasing viewer-perspective eye & expression prompt reflecting manual overrides.",
        "Closed-loop eye accuracy audit JSON (mean/p95/max gaze MAE in degrees, blink sync errors, expression MAE, flagged bad_frames, PASS/WARN/FAIL verdict).",
        "Temporal/spatial repair mask [T, H, W]: bright periocular mask strictly on frames failing gaze/blink tolerance, black on passing frames.",
        "Side-by-side vector verification HUD comparing target gaze (cyan) vs. generated swap gaze (coral) with per-frame delta degrees & PASS/FAIL badge.",
    )

    @classmethod
    def IS_CHANGED(cls, unique_id=None, wired_outputs="", **kwargs):
        nid = _safe_id(unique_id or "0")
        return f"{nid}:{_REFRESH_NONCE.get(nid, 0)}:{str(wired_outputs or '')}"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "eye_track_data": ("EYE_TRACK_DATA", {
                    "tooltip": "Tracked eye & gaze bundle from CinemaEyeGazeTracker.",
                }),
                "driving_images": ("IMAGE", {
                    "tooltip": "Original driving video frames [T, H, W, 3] matching eye_track_data.",
                }),
                "preview_frame_idx": ("INT", {
                    "default": 0, "min": 0, "max": 99999, "step": 1,
                    "tooltip": "Active inspection frame shown on the node card and initial modal viewport.",
                }),
                "global_yaw_offset_deg": ("FLOAT", {
                    "default": 0.0, "min": -35.0, "max": 35.0, "step": 0.5,
                    "tooltip": "Global horizontal gaze trim in degrees (+ = subject's right / viewer's left).",
                }),
                "global_pitch_offset_deg": ("FLOAT", {
                    "default": 0.0, "min": -25.0, "max": 25.0, "step": 0.5,
                    "tooltip": "Global vertical gaze trim in degrees (+ = looking upward).",
                }),
                "global_expression_gain": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 2.5, "step": 0.05,
                    "tooltip": "Global periocular expression intensity multiplier applied before keyframe offsets.",
                }),
                "conjugate_override": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Keep left and right eye gaze edits biologically coupled (disable only to fix subtle asymmetry).",
                }),
                "render_preset": (["inherit"] + RENDER_PRESETS, {
                    "default": "inherit",
                    "tooltip": "Driving video visual preset ('inherit' keeps CinemaEyeGazeTracker's preset).",
                }),
                "vae_patch_scale": ("FLOAT", {
                    "default": 1.6, "min": 0.5, "max": 4.0, "step": 0.1,
                    "tooltip": "VAE patch stroke scale for re-rendered h3_eye_driving_video.",
                }),
                "retarget_mode": (RETARGET_MODES, {
                    "default": "delaunay_iris_warp",
                    "tooltip": "Reference eye retargeting mode for edited gaze/blink frames.",
                }),
                "critic_gaze_tol_deg": ("FLOAT", {
                    "default": 6.0, "min": 1.0, "max": 25.0, "step": 0.5,
                    "tooltip": "Maximum allowed 3D angular gaze error (degrees) before flagging a frame in bad_frames_mask.",
                }),
                "critic_blink_tol": ("FLOAT", {
                    "default": 0.30, "min": 0.05, "max": 0.80, "step": 0.05,
                    "tooltip": "Maximum allowed blink closure mismatch (0..1) before flagging a frame in bad_frames_mask.",
                }),
                "overrides_json": ("STRING", {
                    "default": "{}", "multiline": True,
                    "tooltip": "Serialized per-frame gaze/blink/expression keyframes created by the interactive Gaze Editor modal.",
                }),
            },
            "optional": {
                "reference_face": ("IMAGE", {
                    "tooltip": "Optional target identity reference face(s) to re-warp using the edited eye timeline.",
                }),
                "generated_images": ("IMAGE", {
                    "tooltip": "Optional faceswap output video from MiniMax H3 / FLUX Klein / Qwen 2.1 for Closed-Loop Swap Critic auditing.",
                }),
                "wired_outputs": ("STRING", {
                    "default": "",
                    "tooltip": "Internal auto-synced active output slots used to skip rendering unwired heavy video outputs.",
                }),
            },
            "hidden": {
                "unique_id": "UNIQUE_ID",
                "prompt": "PROMPT",
            },
        }

    def edit_and_critic(
        self,
        eye_track_data: Dict[str, Any],
        driving_images: torch.Tensor,
        preview_frame_idx: int,
        global_yaw_offset_deg: float,
        global_pitch_offset_deg: float,
        global_expression_gain: float,
        conjugate_override: bool,
        render_preset: str,
        vae_patch_scale: float,
        retarget_mode: str,
        critic_gaze_tol_deg: float,
        critic_blink_tol: float,
        overrides_json: str,
        reference_face: Optional[torch.Tensor] = None,
        generated_images: Optional[torch.Tensor] = None,
        wired_outputs: str = "",
        unique_id: Any = None,
        prompt: Any = None,
    ):
        active_slots = _resolve_active_output_slots(unique_id, prompt, wired_outputs, 8)
        need_h3 = 0 in active_slots
        need_retarget = 1 in active_slots
        need_eye_mask = 2 in active_slots
        need_peri_mask = 3 in active_slots
        need_bad_mask = 6 in active_slots
        need_critic_ov = 7 in active_slots

        frames_u8 = _tensor_to_u8_batch(driving_images)
        t_len, h, w = int(frames_u8.shape[0]), int(frames_u8.shape[1]), int(frames_u8.shape[2])

        raw_frames: List[Dict[str, Any]] = list(eye_track_data.get("frames") or [])
        if not raw_frames:
            raise ValueError("eye_track_data contains no tracked frames. Wire CinemaEyeGazeTracker output into eye_track_data.")
        defaults = dict(eye_track_data.get("defaults") or {})
        eff_preset = defaults.get("render_preset", "h3_vae_bold") if render_preset == "inherit" else render_preset
        mask_expand = int(defaults.get("mask_expand_px", 6))
        mask_feather = int(defaults.get("mask_feather_px", 8))

        kfs, interp = _parse_overrides_json(overrides_json)

        # Apply global trims + smoothstep-interpolated keyframes
        edited_frames: List[Dict[str, Any]] = []
        for ti in range(min(t_len, len(raw_frames))):
            ov = _resolve_frame_override(
                ti, kfs, interp,
                global_yaw_deg=global_yaw_offset_deg,
                global_pitch_deg=global_pitch_offset_deg,
                global_expr_gain=global_expression_gain,
            )
            ef = apply_eye_override_to_frame(
                raw_frames[ti],
                dyaw_deg=ov["dyaw_deg"],
                dpitch_deg=ov["dpitch_deg"],
                l_dyaw_deg=ov["l_dyaw_deg"],
                r_dyaw_deg=ov["r_dyaw_deg"],
                l_dpitch_deg=ov["l_dpitch_deg"],
                r_dpitch_deg=ov["r_dpitch_deg"],
                blink_mode=ov["blink_mode"],
                squint_add=ov["squint_add"],
                wide_add=ov["wide_add"],
                brow_add=ov["brow_add"],
                expression_gain=ov["expression_gain"],
                conjugate=conjugate_override,
                target_xy=ov.get("target_xy"),
                target_depth=float(ov.get("target_depth", 1.0)),
                image_wh=(w, h),
            )
            edited_frames.append(ef)

        # Reference face handling (explicit input or inherited from Node 1's cache)
        ref_u8_batch: Optional[np.ndarray] = None
        ref_tracks: List[Optional[Dict[str, Any]]] = []
        if reference_face is not None:
            ref_u8_batch = _tensor_to_u8_batch(reference_face)
            for ri in range(ref_u8_batch.shape[0]):
                r_seq = track_video_sequence(frames_u8=ref_u8_batch[ri:ri + 1], engine_mode="mediapipe_hybrid_apache2")
                ref_tracks.append(r_seq["frames"][0] if r_seq["frames"] else None)
        else:
            prev_sess = _get_session_cache(str(eye_track_data.get("session_id", "")))
            if prev_sess is not None and prev_sess.get("ref_u8_batch") is not None:
                ref_u8_batch = prev_sess["ref_u8_batch"]
                ref_tracks = list(prev_sess.get("ref_tracks") or [])

        # Closed-Loop Swap Critic (when generated_images is wired) or Edit-Delta Inspector
        gen_u8_batch: Optional[np.ndarray] = None
        gen_frames: Optional[List[Dict[str, Any]]] = None
        if generated_images is not None:
            gen_u8_batch = _tensor_to_u8_batch(generated_images)
            gen_seq = track_video_sequence(
                frames_u8=gen_u8_batch,
                engine_mode="mediapipe_hybrid_apache2",
                fps=float((eye_track_data.get("summary") or {}).get("fps", 24.0)),
            )
            gen_frames = gen_seq["frames"]
            critic_report = evaluate_closed_loop_critic(
                edited_frames, gen_frames,
                gaze_tol_deg=critic_gaze_tol_deg,
                blink_tol=critic_blink_tol,
                mode_label="closed_loop_swap_critic",
            )
        else:
            critic_report = evaluate_closed_loop_critic(
                edited_frames, raw_frames[:len(edited_frames)],
                gaze_tol_deg=critic_gaze_tol_deg,
                blink_tol=critic_blink_tol,
                mode_label="edit_delta_inspector",
            )

        bad_set = set(int(i) for i in critic_report.get("bad_frames") or [])
        per_frame_critic = {int(e["frame_idx"]): e for e in critic_report.get("per_frame") or []}

        n_ed = len(edited_frames)
        has_ref = (ref_u8_batch is not None and len(ref_tracks) > 0)
        h3_arr = np.empty((n_ed, h, w, 3), dtype=np.float32) if need_h3 else None
        eye_arr = np.empty((n_ed, h, w), dtype=np.float32) if need_eye_mask else None
        peri_arr = np.empty((n_ed, h, w), dtype=np.float32) if need_peri_mask else None
        bad_arr = np.zeros((n_ed, h, w), dtype=np.float32) if need_bad_mask else None
        critic_arr = np.empty((n_ed, h, w, 3), dtype=np.float32) if need_critic_ov else None
        ret_arr = None
        if need_retarget and has_ref:
            rh, rw = int(ref_u8_batch.shape[1]), int(ref_u8_batch.shape[2])
            ret_arr = np.empty((n_ed, rh, rw, 3), dtype=np.float32)

        for ti in range(n_ed):
            ef = edited_frames[ti]
            if h3_arr is not None:
                h3_arr[ti] = render_h3_eye_driving(ef, h, w, preset=eff_preset, vae_patch_scale=vae_patch_scale).astype(np.float32) / 255.0

            need_masks_t = (eye_arr is not None) or (peri_arr is not None) or (bad_arr is not None and ti in bad_set)
            if need_masks_t:
                em, pm = build_eye_and_periocular_masks(ef, h, w, expand_px=mask_expand, feather_px=mask_feather)
                if eye_arr is not None:
                    np.clip(em, 0.0, 1.0, out=eye_arr[ti])
                if peri_arr is not None:
                    np.clip(pm, 0.0, 1.0, out=peri_arr[ti])
                if bad_arr is not None and ti in bad_set:
                    np.clip(pm, 0.0, 1.0, out=bad_arr[ti])

            if ret_arr is not None:
                ri = min(ti, ref_u8_batch.shape[0] - 1)
                ret_arr[ti] = retarget_reference_eyes(ref_u8_batch[ri], ref_tracks[ri], ef, retarget_mode=retarget_mode).astype(np.float32) / 255.0

            if critic_arr is not None:
                comp_f = gen_frames[ti] if (gen_frames is not None and ti < len(gen_frames)) else raw_frames[ti]
                base_vis = gen_u8_batch[ti] if (gen_u8_batch is not None and ti < gen_u8_batch.shape[0]) else frames_u8[ti]
                c_entry = per_frame_critic.get(ti, {"status": "PASS", "gaze_err_deg": 0.0, "blink_err": 0.0})
                critic_arr[ti] = render_critic_overlay(base_vis, ef, comp_f, c_entry, ti).astype(np.float32) / 255.0

        prompt_str = build_eye_expression_prompt(edited_frames)
        critic_json = json.dumps(critic_report, indent=2)

        # Update shared cache keyed by Node 2's unique_id so the interactive JS modal stays live
        nid = _safe_id(unique_id or f"editor_{eye_track_data.get('session_id', '0')}")
        _put_session_cache(nid, {
            "node_id": nid,
            "session_id": str(eye_track_data.get("session_id", nid)),
            "frames_u8": frames_u8,
            "ref_u8_batch": ref_u8_batch,
            "ref_tracks": ref_tracks,
            "gen_u8_batch": gen_u8_batch,
            "raw_frames": raw_frames,
            "edited_frames": edited_frames,
            "gen_frames": gen_frames,
            "critic_report": critic_report,
            "defaults": {
                "render_preset": eff_preset,
                "vae_patch_scale": float(vae_patch_scale),
                "mask_expand_px": mask_expand,
                "mask_feather_px": mask_feather,
                "retarget_mode": retarget_mode,
                "conjugate_eye_lock": bool(conjugate_override),
            },
            "summary": dict(eye_track_data.get("summary") or {}),
            "prompt": prompt_str,
            "updated_at": time.time(),
        })

        stub_img = torch.zeros((1, 1, 1, 3), dtype=torch.float32)
        stub_mask = torch.zeros((1, 1, 1), dtype=torch.float32)
        if need_retarget:
            if ret_arr is not None:
                ret_t = torch.from_numpy(ret_arr)
            else:
                ret_t = driving_images[..., :3].detach().float().cpu()
                if ret_t.ndim == 3:
                    ret_t = ret_t.unsqueeze(0)
                if ret_t.shape[0] > n_ed:
                    ret_t = ret_t[:n_ed]
        else:
            ret_t = stub_img

        return (
            torch.from_numpy(h3_arr) if h3_arr is not None else stub_img,
            ret_t,
            torch.from_numpy(eye_arr) if eye_arr is not None else stub_mask,
            torch.from_numpy(peri_arr) if peri_arr is not None else stub_mask,
            prompt_str,
            critic_json,
            torch.from_numpy(bad_arr) if bad_arr is not None else stub_mask,
            torch.from_numpy(critic_arr) if critic_arr is not None else stub_img,
        )


# ===========================================================================
# ComfyUI PromptServer HTTP Routes (Live Interactive Modal Backend)
# ===========================================================================
def _encode_png(arr_u8: np.ndarray) -> bytes:
    buf = io.BytesIO()
    mode = "L" if arr_u8.ndim == 2 else "RGB"
    Image.fromarray(arr_u8, mode=mode).save(buf, format="PNG", compress_level=1)
    return buf.getvalue()


def _render_cached_layer(sess: Dict[str, Any], frame_idx: int, layer: str) -> np.ndarray:
    frames_u8 = sess["frames_u8"]
    t_len, h, w = int(frames_u8.shape[0]), int(frames_u8.shape[1]), int(frames_u8.shape[2])
    ti = max(0, min(int(frame_idx), t_len - 1))
    ef = (sess.get("edited_frames") or sess.get("raw_frames"))[ti]
    defs = sess.get("defaults") or {}

    if layer == "driving":
        return frames_u8[ti]
    if layer == "h3_driving":
        return render_h3_eye_driving(
            ef, h, w,
            preset=str(defs.get("render_preset", "h3_vae_bold")),
            vae_patch_scale=float(defs.get("vae_patch_scale", 1.6)),
        )
    if layer == "retargeted":
        ref_b = sess.get("ref_u8_batch")
        ref_t = sess.get("ref_tracks") or []
        if ref_b is not None and len(ref_t) > 0:
            ri = min(ti, ref_b.shape[0] - 1)
            return retarget_reference_eyes(ref_b[ri], ref_t[ri], ef, retarget_mode=str(defs.get("retarget_mode", "delaunay_iris_warp")))
        return frames_u8[ti]
    if layer == "eye_mask":
        em, _ = build_eye_and_periocular_masks(ef, h, w, int(defs.get("mask_expand_px", 6)), int(defs.get("mask_feather_px", 8)))
        return np.clip(em * 255.0, 0, 255).astype(np.uint8)
    if layer == "periocular_mask":
        _, pm = build_eye_and_periocular_masks(ef, h, w, int(defs.get("mask_expand_px", 6)), int(defs.get("mask_feather_px", 8)))
        return np.clip(pm * 255.0, 0, 255).astype(np.uint8)
    if layer == "critic":
        gen_b = sess.get("gen_u8_batch")
        gen_f = sess.get("gen_frames")
        raw_f = sess.get("raw_frames")
        comp_f = gen_f[ti] if (gen_f is not None and ti < len(gen_f)) else raw_f[ti]
        base_v = gen_b[ti] if (gen_b is not None and ti < gen_b.shape[0]) else frames_u8[ti]
        cr = sess.get("critic_report") or {}
        pf_list = cr.get("per_frame") or []
        c_entry = pf_list[ti] if ti < len(pf_list) else {"status": "PASS", "gaze_err_deg": 0.0, "blink_err": 0.0}
        return render_critic_overlay(base_v, ef, comp_f, c_entry, ti)
    return render_debug_overlay(frames_u8[ti], ef, ti)


def handle_session_info(node_id: str) -> Tuple[int, Dict[str, Any]]:
    nid = _safe_id(node_id)
    sess = _get_session_cache(nid)
    if sess is None:
        return 404, {"ok": False, "error": "No cached eye-tracking session for this node. Run Queue Prompt once."}

    frames_u8 = sess["frames_u8"]
    cr = sess.get("critic_report")
    timeline = _build_compact_timeline(sess.get("edited_frames") or sess.get("raw_frames") or [], cr)
    return 200, {
        "ok": True,
        "node_id": nid,
        "session_id": sess.get("session_id"),
        "frame_count": int(frames_u8.shape[0]),
        "width": int(frames_u8.shape[2]),
        "height": int(frames_u8.shape[1]),
        "has_ref": sess.get("ref_u8_batch") is not None,
        "has_generated": sess.get("gen_u8_batch") is not None,
        "summary": sess.get("summary") or {},
        "defaults": sess.get("defaults") or {},
        "prompt": sess.get("prompt", ""),
        "critic_summary": {
            "mode": cr.get("mode"),
            "verdict": cr.get("verdict"),
            "mean_gaze_mae_deg": cr.get("mean_gaze_mae_deg"),
            "max_gaze_err_deg": cr.get("max_gaze_err_deg"),
            "fail_count": cr.get("fail_count"),
            "warn_count": cr.get("warn_count"),
            "bad_frames": cr.get("bad_frames", []),
        } if cr else None,
        "timeline": timeline,
    }


def handle_preview_edit(payload: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    t0 = time.perf_counter()
    nid = _safe_id(payload.get("node_id", "0"))
    sess = _get_session_cache(nid)
    if sess is None:
        return 404, {"ok": False, "error": "Session not cached yet. Run Queue Prompt once."}

    frames_u8 = sess["frames_u8"]
    t_len, h, w = int(frames_u8.shape[0]), int(frames_u8.shape[1]), int(frames_u8.shape[2])
    fi = max(0, min(int(payload.get("frame_index", 0) or 0), t_len - 1))
    layer = str(payload.get("layer", "debug") or "debug")

    raw_ov = payload.get("overrides_json", "{}")
    if isinstance(raw_ov, dict):
        raw_ov = json.dumps(raw_ov)
    kfs, interp = _parse_overrides_json(str(raw_ov))

    g_yaw = float(payload.get("global_yaw_offset_deg", 0.0) or 0.0)
    g_pitch = float(payload.get("global_pitch_offset_deg", 0.0) or 0.0)
    g_gain = float(payload.get("global_expression_gain", 1.0) or 1.0)
    conj = bool(payload.get("conjugate_override", True))
    defs = sess.get("defaults") or {}
    preset = str(payload.get("render_preset", "inherit") or "inherit")
    if preset == "inherit":
        preset = str(defs.get("render_preset", "h3_vae_bold"))
    vae_scale = float(payload.get("vae_patch_scale", defs.get("vae_patch_scale", 1.6)) or 1.6)
    rt_mode = str(payload.get("retarget_mode", defs.get("retarget_mode", "delaunay_iris_warp")) or "delaunay_iris_warp")

    ov = _resolve_frame_override(fi, kfs, interp, g_yaw, g_pitch, g_gain)
    ef = apply_eye_override_to_frame(
        sess["raw_frames"][fi],
        dyaw_deg=ov["dyaw_deg"],
        dpitch_deg=ov["dpitch_deg"],
        l_dyaw_deg=ov["l_dyaw_deg"],
        r_dyaw_deg=ov["r_dyaw_deg"],
        l_dpitch_deg=ov["l_dpitch_deg"],
        r_dpitch_deg=ov["r_dpitch_deg"],
        blink_mode=ov["blink_mode"],
        squint_add=ov["squint_add"],
        wide_add=ov["wide_add"],
        brow_add=ov["brow_add"],
        expression_gain=ov["expression_gain"],
        conjugate=conj,
        target_xy=ov.get("target_xy"),
        target_depth=float(ov.get("target_depth", 1.0)),
        image_wh=(w, h),
    )

    if layer == "h3_driving":
        vis = render_h3_eye_driving(ef, h, w, preset=preset, vae_patch_scale=vae_scale)
    elif layer == "retargeted":
        ref_b = sess.get("ref_u8_batch")
        ref_t = sess.get("ref_tracks") or []
        if ref_b is not None and len(ref_t) > 0:
            ri = min(fi, ref_b.shape[0] - 1)
            vis = retarget_reference_eyes(ref_b[ri], ref_t[ri], ef, retarget_mode=rt_mode)
        else:
            vis = frames_u8[fi]
    elif layer == "driving":
        vis = frames_u8[fi]
    elif layer == "critic":
        gen_b = sess.get("gen_u8_batch")
        gen_f = sess.get("gen_frames")
        comp_f = gen_f[fi] if (gen_f is not None and fi < len(gen_f)) else sess["raw_frames"][fi]
        base_v = gen_b[fi] if (gen_b is not None and fi < gen_b.shape[0]) else frames_u8[fi]
        g_err = _angular_diff_deg(ef.get("yaw_world_rad", 0.0), ef.get("pitch_world_rad", 0.0),
                                  comp_f.get("yaw_world_rad", 0.0), comp_f.get("pitch_world_rad", 0.0))
        b_err = abs(float(ef.get("blink_score", 0.0)) - float(comp_f.get("blink_score", 0.0)))
        tol_g = float(payload.get("critic_gaze_tol_deg", 6.0) or 6.0)
        tol_b = float(payload.get("critic_blink_tol", 0.30) or 0.30)
        st = "FAIL" if (g_err > tol_g or b_err > tol_b) else ("WARN" if g_err > tol_g * 0.7 else "PASS")
        vis = render_critic_overlay(base_v, ef, comp_f, {"status": st, "gaze_err_deg": g_err, "blink_err": b_err}, fi)
    elif layer == "eye_mask":
        em, _ = build_eye_and_periocular_masks(ef, h, w, int(defs.get("mask_expand_px", 6)), int(defs.get("mask_feather_px", 8)))
        vis = np.clip(em * 255.0, 0, 255).astype(np.uint8)
    elif layer == "periocular_mask":
        _, pm = build_eye_and_periocular_masks(ef, h, w, int(defs.get("mask_expand_px", 6)), int(defs.get("mask_feather_px", 8)))
        vis = np.clip(pm * 255.0, 0, 255).astype(np.uint8)
    else:
        vis = render_debug_overlay(frames_u8[fi], ef, fi)

    png_b64 = base64.b64encode(_encode_png(vis)).decode("ascii")
    ms = int(round((time.perf_counter() - t0) * 1000.0))
    return 200, {
        "ok": True,
        "frame_index": fi,
        "layer": layer,
        "ms": ms,
        "image_png_b64": png_b64,
        "yaw_world_deg": round(float(ef.get("yaw_world_deg", 0.0)), 2),
        "pitch_world_deg": round(float(ef.get("pitch_world_deg", 0.0)), 2),
        "blink_score": round(float(ef.get("blink_score", 0.0)), 3),
        "is_blink": bool(ef.get("is_blink", False)),
        "target_xy": ef.get("target_xy"),
        "profile_mode": (ef.get("profile_info") or {}).get("profile_mode", "frontal"),
        "gap_filled": bool(ef.get("gap_filled", False)),
        "prompt": build_eye_expression_prompt([ef]),
    }


def _register_routes() -> None:
    if PromptServer is None or getattr(PromptServer, "instance", None) is None or web is None:
        return
    if getattr(PromptServer, "_cinema_eyetrack_routes_registered", False):
        return
    PromptServer._cinema_eyetrack_routes_registered = True
    routes = PromptServer.instance.routes

    @routes.get("/cinema_eyetrack/session_info")
    async def cet_session_info(request):
        nid = request.query.get("node_id", "0")
        status, data = handle_session_info(nid)
        return web.json_response(data, status=status)

    @routes.get("/cinema_eyetrack/frame")
    async def cet_frame(request):
        nid = _safe_id(request.query.get("node_id", "0"))
        fi = int(request.query.get("index", "0") or 0)
        layer = str(request.query.get("layer", "debug") or "debug")
        sess = _get_session_cache(nid)
        if sess is None:
            return web.Response(status=404, text="No cached eye-track session")
        vis = _render_cached_layer(sess, fi, layer)
        return web.Response(
            body=_encode_png(vis),
            content_type="image/png",
            headers={"Cache-Control": "no-store"},
        )

    @routes.post("/cinema_eyetrack/preview_edit")
    async def cet_preview_edit(request):
        import asyncio
        try:
            payload = await request.json()
        except Exception:
            return web.json_response({"ok": False, "error": "Invalid JSON body"}, status=400)
        loop = asyncio.get_running_loop()
        status, data = await loop.run_in_executor(None, handle_preview_edit, payload)
        return web.json_response(data, status=status)

    @routes.post("/cinema_eyetrack/run_critic")
    async def cet_run_critic(request):
        import asyncio
        try:
            payload = await request.json()
        except Exception:
            return web.json_response({"ok": False, "error": "Invalid JSON body"}, status=400)

        def _work():
            nid = _safe_id(payload.get("node_id", "0"))
            sess = _get_session_cache(nid)
            if sess is None:
                return 404, {"ok": False, "error": "No cached eye-track session"}
            raw_ov = payload.get("overrides_json", "{}")
            if isinstance(raw_ov, dict):
                raw_ov = json.dumps(raw_ov)
            kfs, interp = _parse_overrides_json(str(raw_ov))
            g_yaw = float(payload.get("global_yaw_offset_deg", 0.0) or 0.0)
            g_pitch = float(payload.get("global_pitch_offset_deg", 0.0) or 0.0)
            g_gain = float(payload.get("global_expression_gain", 1.0) or 1.0)
            conj = bool(payload.get("conjugate_override", True))
            tol_g = float(payload.get("critic_gaze_tol_deg", 6.0) or 6.0)
            tol_b = float(payload.get("critic_blink_tol", 0.30) or 0.30)

            edited = []
            h_s, w_s = int(sess["frames_u8"].shape[1]), int(sess["frames_u8"].shape[2])
            for ti, rf in enumerate(sess["raw_frames"]):
                ov = _resolve_frame_override(ti, kfs, interp, g_yaw, g_pitch, g_gain)
                edited.append(apply_eye_override_to_frame(
                    rf,
                    dyaw_deg=ov["dyaw_deg"], dpitch_deg=ov["dpitch_deg"],
                    l_dyaw_deg=ov["l_dyaw_deg"], r_dyaw_deg=ov["r_dyaw_deg"],
                    l_dpitch_deg=ov["l_dpitch_deg"], r_dpitch_deg=ov["r_dpitch_deg"],
                    blink_mode=ov["blink_mode"],
                    squint_add=ov["squint_add"], wide_add=ov["wide_add"], brow_add=ov["brow_add"],
                    expression_gain=ov["expression_gain"], conjugate=conj,
                    target_xy=ov.get("target_xy"),
                    target_depth=float(ov.get("target_depth", 1.0)),
                    image_wh=(w_s, h_s),
                ))
            sess["edited_frames"] = edited
            comp = sess.get("gen_frames") or sess["raw_frames"]
            mlabel = "closed_loop_swap_critic" if sess.get("gen_frames") is not None else "edit_delta_inspector"
            cr = evaluate_closed_loop_critic(edited, comp, gaze_tol_deg=tol_g, blink_tol=tol_b, mode_label=mlabel)
            sess["critic_report"] = cr
            return 200, {"ok": True, "critic": cr, "timeline": _build_compact_timeline(edited, cr)}

        loop = asyncio.get_running_loop()
        status, data = await loop.run_in_executor(None, _work)
        return web.json_response(data, status=status)

    @routes.post("/cinema_eyetrack/prepare_refresh")
    async def cet_prepare_refresh(request):
        try:
            payload = await request.json()
        except Exception:
            payload = {}
        nid = _safe_id(payload.get("node_id", "0"))
        _REFRESH_NONCE[nid] = _REFRESH_NONCE.get(nid, 0) + 1
        return web.json_response({"ok": True, "node_id": nid, "nonce": _REFRESH_NONCE[nid]})

    @routes.post("/cinema_eyetrack/clear_cache")
    async def cet_clear_cache(request):
        cleared = _clear_session_cache()
        l2cs_unloaded = unload_l2cs()
        return web.json_response({"ok": True, "cleared_sessions": cleared, "l2cs_unloaded": l2cs_unloaded})


_register_routes()

NODE_CLASS_MAPPINGS = {
    "CinemaEyeGazeTracker": CinemaEyeGazeTracker,
    "CinemaEyeGazeEditorAndCritic": CinemaEyeGazeEditorAndCritic,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "CinemaEyeGazeTracker": "Cinema Eye & Gaze Tracker",
    "CinemaEyeGazeEditorAndCritic": "Cinema Eye Gaze Editor & Swap Critic",
}
