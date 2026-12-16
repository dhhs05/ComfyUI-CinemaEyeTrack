# -*- coding: utf-8 -*-
"""VAE-legible driving video renderer, anatomical masks, reference eye warper,
deterministic prompt generator, and VFX HUD overlays for ComfyUI-CinemaEyeTrack.

All rendering is deterministic pure NumPy + OpenCV (zero extra VRAM overhead).
"""
from __future__ import annotations

import copy
import math
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .engine_mediapipe import (
    FACE_OVAL,
    LEFT_BROW_LOWER,
    LEFT_BROW_UPPER,
    LEFT_EYE_CONTOUR,
    LEFT_IRIS_CENTER,
    LEFT_IRIS_RING,
    LEFT_LID_CREASE,
    LEFT_LOWER_LID,
    LEFT_PERIOCULAR_RING,
    LEFT_UNDER_EYE,
    LEFT_UPPER_LID,
    LIPS_OUTER,
    MAX_EYE_PITCH_RAD,
    MAX_EYE_YAW_RAD,
    NOSE_BRIDGE,
    RIGHT_BROW_LOWER,
    RIGHT_BROW_UPPER,
    RIGHT_EYE_CONTOUR,
    RIGHT_IRIS_CENTER,
    RIGHT_IRIS_RING,
    RIGHT_LID_CREASE,
    RIGHT_LOWER_LID,
    RIGHT_PERIOCULAR_RING,
    RIGHT_UNDER_EYE,
    RIGHT_UPPER_LID,
    screen_vector_from_world_angles,
    world_gaze_from_eye_in_head,
)


def _pts_i32(lm: np.ndarray, indices: Tuple[int, ...]) -> np.ndarray:
    return np.round(lm[list(indices), :2]).astype(np.int32)


def _stroke(base_px: float, h: int, w: int, vae_scale: float) -> int:
    ref = max(h, w) / 768.0
    return max(1, int(round(base_px * max(0.65, ref) * float(vae_scale))))


# ---------------------------------------------------------------------------
# 2D Look-At Target (x, y) Solver (Vestibulo-Ocular Head-Compensated Solver)
# ---------------------------------------------------------------------------
def solve_look_at_target(
    frame: Dict[str, Any],
    target_xy_norm: Tuple[float, float],
    image_wh: Tuple[int, int],
    target_depth: float = 1.0,
) -> Optional[Dict[str, Any]]:
    """Compute exact world-frame and head-local eye-in-head angles so the
    actor's visible eye(s) look directly at normalized point `(tx, ty)`.

    Handles moving/rotating heads automatically by inverting `R_head` into the
    canonical model frame and clamping to physiological eyeball limits.
    """
    if not frame.get("detected") or frame.get("landmarks_px") is None:
        return None
    w, h = int(image_wh[0]), int(image_wh[1])
    if w <= 0 or h <= 0:
        return None

    tx_norm = float(target_xy_norm[0])
    ty_norm = float(target_xy_norm[1])
    tx_px = tx_norm * float(w)
    ty_px = ty_norm * float(h)

    r_e = frame.get("right_eye")
    l_e = frame.get("left_eye")
    pinfo = frame.get("profile_info") or {}
    occ = pinfo.get("occluded_eye")

    if occ == "right" and l_e:
        ox, oy = float(l_e["eye_center_px"][0]), float(l_e["eye_center_px"][1])
        base_ye, base_pe = float(l_e["yaw_eye_rad"]), float(l_e["pitch_eye_rad"])
    elif occ == "left" and r_e:
        ox, oy = float(r_e["eye_center_px"][0]), float(r_e["eye_center_px"][1])
        base_ye, base_pe = float(r_e["yaw_eye_rad"]), float(r_e["pitch_eye_rad"])
    elif r_e and l_e:
        ox = 0.5 * (float(r_e["eye_center_px"][0]) + float(l_e["eye_center_px"][0]))
        oy = 0.5 * (float(r_e["eye_center_px"][1]) + float(l_e["eye_center_px"][1]))
        base_ye = 0.5 * (float(r_e["yaw_eye_rad"]) + float(l_e["yaw_eye_rad"]))
        base_pe = 0.5 * (float(r_e["pitch_eye_rad"]) + float(l_e["pitch_eye_rad"]))
    else:
        return None

    # Virtual target plane depth Z = max(w, h) * target_depth in front of face
    f_z = float(max(w, h)) * float(np.clip(target_depth, 0.20, 4.0))
    v_cam = np.array([tx_px - ox, ty_px - oy, -f_z], dtype=np.float64)
    nrm = float(np.linalg.norm(v_cam))
    if nrm < 1e-6:
        return None
    v_cam /= nrm

    xz = math.hypot(v_cam[0], v_cam[2])
    yaw_world = math.atan2(-v_cam[0], -v_cam[2])
    pitch_world = -math.atan2(v_cam[1], max(xz, 1e-9))

    # Transform camera-frame target ray back into head-local model coordinates
    R_head = frame.get("head_R")
    if R_head is not None:
        R_np = np.asarray(R_head, dtype=np.float64)
        v_model = R_np.T @ v_cam
    else:
        v_model = np.array([v_cam[0], -v_cam[1], -v_cam[2]], dtype=np.float64)

    # Inverse of v_model = (-sin(yaw)*cos(pitch), +sin(pitch), +cos(yaw)*cos(pitch))
    target_ye = math.atan2(-v_model[0], max(float(v_model[2]), 0.12))
    target_pe = math.asin(float(np.clip(v_model[1], -0.92, 0.92)))
    # Clamp strictly inside natural physiological eyeball excursion limits
    target_ye = float(np.clip(target_ye, -math.radians(38.0), math.radians(38.0)))
    target_pe = float(np.clip(target_pe, -math.radians(24.0), math.radians(24.0)))

    dx, dy = screen_vector_from_world_angles(yaw_world, pitch_world)
    return {
        "dyaw_eye_deg": float(math.degrees(target_ye - base_ye)),
        "dpitch_eye_deg": float(math.degrees(target_pe - base_pe)),
        "yaw_world_rad": float(yaw_world),
        "pitch_world_rad": float(pitch_world),
        "gaze_dx": float(dx),
        "gaze_dy": float(dy),
        "target_xy": [tx_norm, ty_norm],
        "target_px": [tx_px, ty_px],
        "target_depth": float(target_depth),
    }


# ---------------------------------------------------------------------------
# Apply Interactive Keyframe / Global Overrides to a Tracked Frame
# ---------------------------------------------------------------------------
def apply_eye_override_to_frame(
    frame: Dict[str, Any],
    dyaw_deg: float = 0.0,
    dpitch_deg: float = 0.0,
    l_dyaw_deg: float = 0.0,
    r_dyaw_deg: float = 0.0,
    l_dpitch_deg: float = 0.0,
    r_dpitch_deg: float = 0.0,
    blink_mode: str = "auto",
    squint_add: float = 0.0,
    wide_add: float = 0.0,
    brow_add: float = 0.0,
    expression_gain: float = 1.0,
    conjugate: bool = True,
    target_xy: Optional[Tuple[float, float]] = None,
    target_depth: float = 1.0,
    image_wh: Optional[Tuple[int, int]] = None,
) -> Dict[str, Any]:
    """Return a modified copy of a tracked frame with geometrically synced
    landmarks, iris centers/rims, eyelid contours, brow contours, gaze angles,
    Look-At Target pin metadata, and periocular expression coefficients."""
    out = copy.deepcopy(frame)
    if not out.get("detected") or out.get("landmarks_px") is None:
        return out

    lm = np.asarray(out["landmarks_px"], dtype=np.float32).copy()
    expr = dict(out.get("expressions") or {})

    # Optional 2D Look-At Target Pin solver (solves head-compensated eye-in-head deltas)
    solved_target = None
    if target_xy is not None and image_wh is not None:
        solved_target = solve_look_at_target(out, target_xy, image_wh, target_depth=target_depth)
        if solved_target is not None:
            out["target_xy"] = solved_target["target_xy"]
            out["target_px"] = solved_target["target_px"]
            out["target_depth"] = solved_target["target_depth"]
            dyaw_deg = float(dyaw_deg + solved_target["dyaw_eye_deg"])
            dpitch_deg = float(dpitch_deg + solved_target["dpitch_eye_deg"])

    # Scale base expressions + additive overrides
    gain = float(np.clip(expression_gain, 0.0, 2.5))
    for k in list(expr.keys()):
        expr[k] = float(np.clip(expr[k] * gain, 0.0, 1.0))

    expr["squint_right"] = float(np.clip(expr.get("squint_right", 0.0) + squint_add, 0.0, 1.0))
    expr["squint_left"] = float(np.clip(expr.get("squint_left", 0.0) + squint_add, 0.0, 1.0))
    expr["wide_right"] = float(np.clip(expr.get("wide_right", 0.0) + wide_add, 0.0, 1.0))
    expr["wide_left"] = float(np.clip(expr.get("wide_left", 0.0) + wide_add, 0.0, 1.0))
    if brow_add >= 0.0:
        expr["brow_inner_up"] = float(np.clip(expr.get("brow_inner_up", 0.0) + brow_add, 0.0, 1.0))
        expr["brow_outer_up_right"] = float(np.clip(expr.get("brow_outer_up_right", 0.0) + brow_add * 0.85, 0.0, 1.0))
        expr["brow_outer_up_left"] = float(np.clip(expr.get("brow_outer_up_left", 0.0) + brow_add * 0.85, 0.0, 1.0))
    else:
        furrow = -brow_add
        expr["brow_down_right"] = float(np.clip(expr.get("brow_down_right", 0.0) + furrow, 0.0, 1.0))
        expr["brow_down_left"] = float(np.clip(expr.get("brow_down_left", 0.0) + furrow, 0.0, 1.0))

    # Effective per-eye delta angles
    r_dyaw = float(dyaw_deg + (0.0 if conjugate else r_dyaw_deg))
    l_dyaw = float(dyaw_deg + (0.0 if conjugate else l_dyaw_deg))
    r_dpitch = float(dpitch_deg + (0.0 if conjugate else r_dpitch_deg))
    l_dpitch = float(dpitch_deg + (0.0 if conjugate else l_dpitch_deg))

    per_eye_specs = [
        ("right", RIGHT_IRIS_CENTER, RIGHT_IRIS_RING, RIGHT_UPPER_LID, RIGHT_LOWER_LID,
         RIGHT_BROW_UPPER, RIGHT_BROW_LOWER, RIGHT_LID_CREASE, 33, 133, r_dyaw, r_dpitch),
        ("left", LEFT_IRIS_CENTER, LEFT_IRIS_RING, LEFT_UPPER_LID, LEFT_LOWER_LID,
         LEFT_BROW_UPPER, LEFT_BROW_LOWER, LEFT_LID_CREASE, 362, 263, l_dyaw, l_dpitch),
    ]

    R_head = out.get("head_R")
    R_head_np = np.asarray(R_head, dtype=np.float64) if R_head is not None else None

    for side, iris_c, iris_ring, up_lid, lo_lid, brow_u, brow_l, crease, idx_a, idx_b, d_yaw, d_pitch in per_eye_specs:
        em = out.get(f"{side}_eye")
        if not isinstance(em, dict):
            continue

        p_a = lm[idx_a, :2].astype(np.float64)
        p_b = lm[idx_b, :2].astype(np.float64)
        p_left, p_right = (p_a, p_b) if p_a[0] <= p_b[0] else (p_b, p_a)
        axis = p_right - p_left
        ew = max(float(np.linalg.norm(axis)), 1e-5)
        ex = axis / ew
        ey = np.asarray([-ex[1], ex[0]], dtype=np.float64)
        eye_center = 0.5 * (p_left + p_right)

        # 1) Shift iris center + 4 iris rim vertices proportionally inside the socket
        # yaw > 0 -> subject's right -> image left (-ex); pitch > 0 -> image up (-ey)
        shift_x = -(math.radians(d_yaw) / MAX_EYE_YAW_RAD) * (0.48 * ew)
        shift_y = -(math.radians(d_pitch) / MAX_EYE_PITCH_RAD) * (0.20 * ew)
        delta_px = ex * shift_x + ey * shift_y

        cur_iris = lm[iris_c, :2].astype(np.float64)
        new_iris = cur_iris + delta_px
        # Clamp strictly within physical sclera socket
        rel = new_iris - eye_center
        rx = float(np.clip(np.dot(rel, ex), -0.34 * ew, 0.34 * ew))
        ry = float(np.clip(np.dot(rel, ey), -0.18 * ew, 0.18 * ew))
        clamped_iris = eye_center + ex * rx + ey * ry
        applied_delta = clamped_iris - cur_iris

        lm[iris_c, :2] = (lm[iris_c, :2] + applied_delta).astype(np.float32)
        for ri in iris_ring:
            lm[ri, :2] = (lm[ri, :2] + applied_delta).astype(np.float32)

        em["iris_px"] = [float(lm[iris_c, 0]), float(lm[iris_c, 1])]
        em["yaw_eye_rad"] = float(em.get("yaw_eye_rad", 0.0) + math.radians(d_yaw))
        em["pitch_eye_rad"] = float(em.get("pitch_eye_rad", 0.0) + math.radians(d_pitch))

        # 2) Blink / Eyelid aperture adjustments (force_open / force_closed / squint / wide)
        lid_factor = 0.0
        if blink_mode == "force_closed":
            em["blink"] = 1.0
            em["is_closed"] = True
            expr[f"blink_{side}"] = 1.0
            lid_factor = -1.0
        elif blink_mode == "force_open":
            em["blink"] = 0.0
            em["is_closed"] = False
            expr[f"blink_{side}"] = 0.0
            lid_factor = 0.45
        else:
            lid_factor = 0.35 * wide_add - 0.45 * squint_add

        if abs(lid_factor) > 1e-4:
            # Interpolate upper and lower inner lid points toward/away from mid-chord
            n_u = len(up_lid)
            for idx_k in range(1, n_u - 1):
                t_w = math.sin(math.pi * idx_k / float(n_u - 1))
                u_idx = up_lid[idx_k]
                l_idx = lo_lid[idx_k] if idx_k < len(lo_lid) - 1 else lo_lid[-2]
                p_u = lm[u_idx, :2].astype(np.float64)
                p_l = lm[l_idx, :2].astype(np.float64)
                mid_ul = 0.5 * (p_u + p_l)
                if blink_mode == "force_closed":
                    # Snap upper lid down to lower-biased natural closure seam
                    seam = p_l * 0.68 + p_u * 0.32
                    lm[u_idx, :2] = seam.astype(np.float32)
                    lm[l_idx, :2] = (p_l * 0.85 + seam * 0.15).astype(np.float32)
                elif blink_mode == "force_open":
                    cur_gap = float(np.linalg.norm(p_l - p_u))
                    target_gap = max(cur_gap, 0.30 * ew * t_w)
                    half = 0.5 * target_gap
                    lm[u_idx, :2] = (mid_ul - ey * half).astype(np.float32)
                    lm[l_idx, :2] = (mid_ul + ey * (half * 0.75)).astype(np.float32)
                else:
                    # Smooth squint / wide aperture deformation
                    shift = ey * (-lid_factor * 0.14 * ew * t_w)
                    lm[u_idx, :2] = (p_u + shift).astype(np.float32)
                    lm[l_idx, :2] = (p_l - shift * 0.65).astype(np.float32)

        # 3) Brow elevation / furrow shift
        if abs(brow_add) > 1e-4:
            brow_shift = -ey * (brow_add * 0.24 * ew)
            for bi in list(brow_u) + list(brow_l):
                lm[bi, :2] = (lm[bi, :2] + brow_shift).astype(np.float32)
            for ci in crease:
                lm[ci, :2] = (lm[ci, :2] + brow_shift * 0.45).astype(np.float32)

    # Preserve Node 1's Kalman smoothing + L2CS-Net fusion by applying exact head-frame
    # delta rotation rather than overwriting world gaze from unsmoothed raw eye angles.
    base_yaw_w = float(out.get("yaw_world_rad", 0.0))
    base_pitch_w = float(out.get("pitch_world_rad", 0.0))
    orig_re = frame.get("right_eye")
    orig_le = frame.get("left_eye")

    eff_dyaw = 0.5 * (r_dyaw + l_dyaw)
    eff_dpitch = 0.5 * (r_dpitch + l_dpitch)

    if solved_target is not None:
        # Lock world gaze ray directly onto pinned target + any additional manual trim
        extra_yaw = float(eff_dyaw - solved_target["dyaw_eye_deg"])
        extra_pitch = float(eff_dpitch - solved_target["dpitch_eye_deg"])
        yaw_w = float(solved_target["yaw_world_rad"] + math.radians(extra_yaw))
        pitch_w = float(solved_target["pitch_world_rad"] + math.radians(extra_pitch))
        dx, dy = screen_vector_from_world_angles(yaw_w, pitch_w)
    elif abs(eff_dyaw) < 1e-5 and abs(eff_dpitch) < 1e-5:
        yaw_w, pitch_w = base_yaw_w, base_pitch_w
        dx, dy = screen_vector_from_world_angles(yaw_w, pitch_w)
    elif R_head_np is not None and orig_re and orig_le and out.get("right_eye") and out.get("left_eye"):
        ye0 = 0.5 * (float(orig_re["yaw_eye_rad"]) + float(orig_le["yaw_eye_rad"]))
        pe0 = 0.5 * (float(orig_re["pitch_eye_rad"]) + float(orig_le["pitch_eye_rad"]))
        ye1 = 0.5 * (float(out["right_eye"]["yaw_eye_rad"]) + float(out["left_eye"]["yaw_eye_rad"]))
        pe1 = 0.5 * (float(out["right_eye"]["pitch_eye_rad"]) + float(out["left_eye"]["pitch_eye_rad"]))
        _, _, yw0, pw0 = world_gaze_from_eye_in_head(ye0, pe0, R_head_np)
        _, _, yw1, pw1 = world_gaze_from_eye_in_head(ye1, pe1, R_head_np)
        yaw_w = base_yaw_w + (yw1 - yw0)
        pitch_w = base_pitch_w + (pw1 - pw0)
        dx, dy = screen_vector_from_world_angles(yaw_w, pitch_w)
    else:
        yaw_w = base_yaw_w + math.radians(eff_dyaw)
        pitch_w = base_pitch_w + math.radians(eff_dpitch)
        dx, dy = screen_vector_from_world_angles(yaw_w, pitch_w)

    out["landmarks_px"] = lm
    out["expressions"] = expr
    out["yaw_world_rad"] = float(yaw_w)
    out["pitch_world_rad"] = float(pitch_w)
    out["yaw_world_deg"] = float(math.degrees(yaw_w))
    out["pitch_world_deg"] = float(math.degrees(pitch_w))
    out["gaze_dx"] = float(dx)
    out["gaze_dy"] = float(dy)
    if blink_mode == "force_closed":
        out["blink_score"] = 1.0
        out["is_blink"] = True
    elif blink_mode == "force_open":
        out["blink_score"] = 0.0
        out["is_blink"] = False
    out["edited"] = True
    return out


# ---------------------------------------------------------------------------
# VAE-Legible Eye Driving Video Renderer (Survives 16x VAE / 32x DiT Patches)
# ---------------------------------------------------------------------------
def render_h3_eye_driving(
    frame: Dict[str, Any],
    h: int,
    w: int,
    preset: str = "h3_vae_bold",
    vae_patch_scale: float = 1.6,
) -> np.ndarray:
    """Render a crisp RGB uint8 driving frame engineered for MiniMax H3 / FLUX / Qwen."""
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    if not frame.get("detected") or frame.get("landmarks_px") is None:
        return canvas

    lm = np.asarray(frame["landmarks_px"], dtype=np.float32)
    expr = frame.get("expressions") or {}
    r_eye = frame.get("right_eye") or {}
    l_eye = frame.get("left_eye") or {}
    pinfo = frame.get("profile_info") or {}
    occ_eye = pinfo.get("occluded_eye")
    brow_occ = bool(pinfo.get("eyebrow_occluded", False))
    draw_r_eye = occ_eye != "right"
    draw_l_eye = occ_eye != "left"
    draw_r_brow = not (brow_occ and occ_eye == "right")
    draw_l_brow = not (brow_occ and occ_eye == "left")
    is_blink = bool(frame.get("is_blink", False))
    s = float(np.clip(vae_patch_scale, 0.5, 4.0))

    thick_thin = _stroke(1.4, h, w, s)
    thick_med = _stroke(2.4, h, w, s)
    thick_bold = _stroke(3.6, h, w, s)

    def _draw_eye_unit(
        eye_dict: Dict[str, Any],
        contour_idx: Tuple[int, ...],
        up_idx: Tuple[int, ...],
        lo_idx: Tuple[int, ...],
        iris_c_idx: int,
        iris_r_idx: Tuple[int, ...],
        sclera_col: Tuple[int, int, int],
        lid_col: Tuple[int, int, int],
        iris_col: Tuple[int, int, int],
        pupil_col: Tuple[int, int, int],
        draw_ray: bool = False,
    ) -> None:
        closed = bool(eye_dict.get("is_closed", is_blink))
        contour = _pts_i32(lm, contour_idx)
        up_pts = _pts_i32(lm, up_idx)
        lo_pts = _pts_i32(lm, lo_idx)

        if closed:
            # Deterministic crisp closed-eyelid crease so VAE sees a clear blink!
            seam = np.round(0.35 * lm[list(up_idx), :2] + 0.65 * lm[list(lo_idx), :2]).astype(np.int32)
            cv2.polylines(canvas, [seam], False, lid_col, max(2, thick_bold), cv2.LINE_AA)
            return

        # 1) Sclera aperture fill (gives VAE high-contrast eye opening shape)
        eye_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(eye_mask, [contour], 255)
        canvas[eye_mask > 0] = sclera_col

        # 2) Iris disc + pupil core clipped strictly inside open sclera aperture
        ix, iy = float(lm[iris_c_idx, 0]), float(lm[iris_c_idx, 1])
        ring_pts = lm[list(iris_r_idx), :2]
        base_r = float(np.mean(np.linalg.norm(ring_pts - np.array([ix, iy]), axis=1)))
        # Scale radius gently so iris spans >= 10-16 px even on medium shots
        iris_r = max(4, int(round(base_r * (0.85 + 0.25 * s))))
        pupil_r = max(2, int(round(iris_r * 0.48)))

        tmp = canvas.copy()
        cv2.circle(tmp, (int(round(ix)), int(round(iy))), iris_r, iris_col, -1, cv2.LINE_AA)
        cv2.circle(tmp, (int(round(ix)), int(round(iy))), pupil_r, pupil_col, -1, cv2.LINE_AA)
        # Subtle catchlight dot offset upper-left of pupil
        cl_x = int(round(ix - pupil_r * 0.45))
        cl_y = int(round(iy - pupil_r * 0.45))
        cv2.circle(tmp, (cl_x, cl_y), max(1, pupil_r // 3), (255, 255, 255), -1, cv2.LINE_AA)
        canvas[eye_mask > 0] = tmp[eye_mask > 0]

        # 3) Crisp upper & lower lid rim contours
        cv2.polylines(canvas, [up_pts], False, lid_col, thick_bold, cv2.LINE_AA)
        cv2.polylines(canvas, [lo_pts], False, tuple(int(c * 0.72) for c in lid_col), thick_med, cv2.LINE_AA)

        if draw_ray:
            p0 = (int(round(ix)), int(round(iy)))
            tpx = frame.get("target_px")
            if tpx is not None:
                vec_x = float(tpx[0]) - ix
                vec_y = float(tpx[1]) - iy
                dist_t = max(1.0, math.hypot(vec_x, vec_y))
                ray_len = min(dist_t, max(28.0, float(eye_dict.get("eye_width_px", 40.0)) * 2.2))
                p1 = (int(round(ix + (vec_x / dist_t) * ray_len)), int(round(iy + (vec_y / dist_t) * ray_len)))
            else:
                dx = float(frame.get("gaze_dx", 0.0))
                dy = float(frame.get("gaze_dy", 0.0))
                yaw_d = float(frame.get("yaw_world_deg", 0.0))
                pitch_d = float(frame.get("pitch_world_deg", 0.0))
                mag = min(1.0, math.hypot(yaw_d, pitch_d) / 35.0)
                ray_len = max(14.0, float(eye_dict.get("eye_width_px", 40.0)) * (0.75 + 1.1 * mag))
                p1 = (int(round(ix + dx * ray_len)), int(round(iy + dy * ray_len)))
            cv2.arrowedLine(canvas, p0, p1, (255, 210, 60), max(2, thick_med), cv2.LINE_AA, tipLength=0.28)

    if preset == "mediapipe_enhanced":
        # Classic MediaPipe FaceMesh color semantics upgraded with full VAE-legible irises!
        cv2.polylines(canvas, [_pts_i32(lm, FACE_OVAL)], True, (75, 195, 75), thick_thin, cv2.LINE_AA)
        cv2.polylines(canvas, [_pts_i32(lm, LIPS_OUTER)], True, (70, 120, 220), thick_thin, cv2.LINE_AA)
        cv2.polylines(canvas, [_pts_i32(lm, NOSE_BRIDGE)], False, (110, 140, 150), thick_thin, cv2.LINE_AA)
        if draw_r_brow:
            cv2.polylines(canvas, [_pts_i32(lm, RIGHT_BROW_UPPER)], False, (240, 90, 90), thick_med, cv2.LINE_AA)
        if draw_l_brow:
            cv2.polylines(canvas, [_pts_i32(lm, LEFT_BROW_UPPER)], False, (90, 235, 180), thick_med, cv2.LINE_AA)
        if draw_r_eye:
            _draw_eye_unit(r_eye, RIGHT_EYE_CONTOUR, RIGHT_UPPER_LID, RIGHT_LOWER_LID,
                           RIGHT_IRIS_CENTER, RIGHT_IRIS_RING,
                           sclera_col=(220, 230, 235), lid_col=(255, 105, 105),
                           iris_col=(55, 220, 255), pupil_col=(18, 24, 30))
        if draw_l_eye:
            _draw_eye_unit(l_eye, LEFT_EYE_CONTOUR, LEFT_UPPER_LID, LEFT_LOWER_LID,
                           LEFT_IRIS_CENTER, LEFT_IRIS_RING,
                           sclera_col=(220, 230, 235), lid_col=(85, 245, 185),
                           iris_col=(55, 220, 255), pupil_col=(18, 24, 30))

    elif preset == "iris_gaze_rays":
        cv2.polylines(canvas, [_pts_i32(lm, FACE_OVAL)], True, (42, 68, 76), max(1, thick_thin), cv2.LINE_AA)
        if draw_r_brow:
            cv2.polylines(canvas, [_pts_i32(lm, RIGHT_BROW_UPPER)], False, (100, 185, 200), thick_med, cv2.LINE_AA)
        if draw_l_brow:
            cv2.polylines(canvas, [_pts_i32(lm, LEFT_BROW_UPPER)], False, (100, 185, 200), thick_med, cv2.LINE_AA)
        if draw_r_eye:
            _draw_eye_unit(r_eye, RIGHT_EYE_CONTOUR, RIGHT_UPPER_LID, RIGHT_LOWER_LID,
                           RIGHT_IRIS_CENTER, RIGHT_IRIS_RING,
                           sclera_col=(205, 225, 230), lid_col=(45, 212, 191),
                           iris_col=(20, 155, 165), pupil_col=(10, 16, 20), draw_ray=True)
        if draw_l_eye:
            _draw_eye_unit(l_eye, LEFT_EYE_CONTOUR, LEFT_UPPER_LID, LEFT_LOWER_LID,
                           LEFT_IRIS_CENTER, LEFT_IRIS_RING,
                           sclera_col=(205, 225, 230), lid_col=(45, 212, 191),
                           iris_col=(20, 155, 165), pupil_col=(10, 16, 20), draw_ray=True)

    elif preset == "crease_plus_eyes":
        # Expression-weighted palpebral crease + brow tension + orbicularis rings
        sq = 0.5 * (float(expr.get("squint_right", 0.0)) + float(expr.get("squint_left", 0.0)))
        br_dn = 0.5 * (float(expr.get("brow_down_right", 0.0)) + float(expr.get("brow_down_left", 0.0)))
        crease_col = (
            int(np.clip(110 + 145 * sq, 0, 255)),
            int(np.clip(210 - 60 * br_dn, 0, 255)),
            int(np.clip(195 - 90 * sq, 0, 255)),
        )
        brow_col = (
            int(np.clip(140 + 115 * br_dn, 0, 255)),
            int(np.clip(225 - 80 * br_dn, 0, 255)),
            int(np.clip(215 - 120 * br_dn, 0, 255)),
        )
        cv2.polylines(canvas, [_pts_i32(lm, FACE_OVAL)], True, (45, 72, 80), thick_thin, cv2.LINE_AA)
        cv2.polylines(canvas, [_pts_i32(lm, NOSE_BRIDGE)], False, (70, 105, 115), thick_thin, cv2.LINE_AA)
        if draw_r_eye:
            cv2.polylines(canvas, [_pts_i32(lm, RIGHT_LID_CREASE)], False, crease_col, thick_med, cv2.LINE_AA)
            cv2.polylines(canvas, [_pts_i32(lm, RIGHT_UNDER_EYE)], False, (85, 145, 160), thick_thin, cv2.LINE_AA)
        if draw_l_eye:
            cv2.polylines(canvas, [_pts_i32(lm, LEFT_LID_CREASE)], False, crease_col, thick_med, cv2.LINE_AA)
            cv2.polylines(canvas, [_pts_i32(lm, LEFT_UNDER_EYE)], False, (85, 145, 160), thick_thin, cv2.LINE_AA)
        if draw_r_brow:
            cv2.polylines(canvas, [_pts_i32(lm, RIGHT_BROW_UPPER)], False, brow_col, thick_bold, cv2.LINE_AA)
            cv2.polylines(canvas, [_pts_i32(lm, RIGHT_BROW_LOWER)], False, brow_col, thick_med, cv2.LINE_AA)
        if draw_l_brow:
            cv2.polylines(canvas, [_pts_i32(lm, LEFT_BROW_UPPER)], False, brow_col, thick_bold, cv2.LINE_AA)
            cv2.polylines(canvas, [_pts_i32(lm, LEFT_BROW_LOWER)], False, brow_col, thick_med, cv2.LINE_AA)
        if draw_r_eye:
            _draw_eye_unit(r_eye, RIGHT_EYE_CONTOUR, RIGHT_UPPER_LID, RIGHT_LOWER_LID,
                           RIGHT_IRIS_CENTER, RIGHT_IRIS_RING,
                           sclera_col=(235, 240, 244), lid_col=(94, 234, 212),
                           iris_col=(36, 175, 220), pupil_col=(14, 18, 22))
        if draw_l_eye:
            _draw_eye_unit(l_eye, LEFT_EYE_CONTOUR, LEFT_UPPER_LID, LEFT_LOWER_LID,
                           LEFT_IRIS_CENTER, LEFT_IRIS_RING,
                           sclera_col=(235, 240, 244), lid_col=(94, 234, 212),
                           iris_col=(36, 175, 220), pupil_col=(14, 18, 22))

    else:
        # Default: `h3_vae_bold` — maximum VAE 16x/32x patch legibility
        cv2.polylines(canvas, [_pts_i32(lm, FACE_OVAL)], True, (52, 86, 96), thick_thin, cv2.LINE_AA)
        cv2.polylines(canvas, [_pts_i32(lm, NOSE_BRIDGE)], False, (84, 126, 138), thick_thin, cv2.LINE_AA)
        cv2.polylines(canvas, [_pts_i32(lm, LIPS_OUTER)], True, (68, 92, 118), thick_thin, cv2.LINE_AA)
        if draw_r_eye:
            cv2.polylines(canvas, [_pts_i32(lm, RIGHT_LID_CREASE)], False, (105, 175, 185), thick_thin, cv2.LINE_AA)
        if draw_l_eye:
            cv2.polylines(canvas, [_pts_i32(lm, LEFT_LID_CREASE)], False, (105, 175, 185), thick_thin, cv2.LINE_AA)
        if draw_r_brow:
            cv2.polylines(canvas, [_pts_i32(lm, RIGHT_BROW_UPPER)], False, (195, 235, 242), thick_bold, cv2.LINE_AA)
        if draw_l_brow:
            cv2.polylines(canvas, [_pts_i32(lm, LEFT_BROW_UPPER)], False, (195, 235, 242), thick_bold, cv2.LINE_AA)
        if draw_r_eye:
            _draw_eye_unit(r_eye, RIGHT_EYE_CONTOUR, RIGHT_UPPER_LID, RIGHT_LOWER_LID,
                           RIGHT_IRIS_CENTER, RIGHT_IRIS_RING,
                           sclera_col=(238, 244, 248), lid_col=(45, 212, 191),
                           iris_col=(24, 165, 225), pupil_col=(12, 16, 20))
        if draw_l_eye:
            _draw_eye_unit(l_eye, LEFT_EYE_CONTOUR, LEFT_UPPER_LID, LEFT_LOWER_LID,
                           LEFT_IRIS_CENTER, LEFT_IRIS_RING,
                           sclera_col=(238, 244, 248), lid_col=(45, 212, 191),
                           iris_col=(24, 165, 225), pupil_col=(12, 16, 20))

    return canvas


# ---------------------------------------------------------------------------
# Anatomical Eye & Periocular Mask Builders
# ---------------------------------------------------------------------------
def build_eye_and_periocular_masks(
    frame: Dict[str, Any],
    h: int,
    w: int,
    expand_px: int = 6,
    feather_px: int = 8,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return `(eye_mask_f32, periocular_mask_f32)` in [0, 1] float32 of shape (H, W)."""
    eye_m = np.zeros((h, w), dtype=np.uint8)
    peri_m = np.zeros((h, w), dtype=np.uint8)
    if not frame.get("detected") or frame.get("landmarks_px") is None:
        return eye_m.astype(np.float32), peri_m.astype(np.float32)

    lm = np.asarray(frame["landmarks_px"], dtype=np.float32)
    occ_eye = (frame.get("profile_info") or {}).get("occluded_eye")

    # Tight eye mask: eye contours + iris rims (respects side-profile occlusion guard!)
    for side, contour, ring in (
        ("right", RIGHT_EYE_CONTOUR, RIGHT_IRIS_RING),
        ("left", LEFT_EYE_CONTOUR, LEFT_IRIS_RING),
    ):
        if occ_eye == side:
            continue
        pts = np.vstack([lm[list(contour), :2], lm[list(ring), :2]]).astype(np.int32)
        hull = cv2.convexHull(pts)
        cv2.fillPoly(eye_m, [hull], 255)

    # Periocular expression band: brows + crow's-feet + tear troughs (skip nose-occluded far eye!)
    for side, ring in (("right", RIGHT_PERIOCULAR_RING), ("left", LEFT_PERIOCULAR_RING)):
        if occ_eye == side:
            continue
        pts = lm[list(ring), :2].astype(np.int32)
        hull = cv2.convexHull(pts)
        cv2.fillPoly(peri_m, [hull], 255)
    # Connect glabella bridge only when both eyes are unoccluded so profiles never bleed onto nose bridge
    if occ_eye is None:
        glabella_pts = lm[[107, 55, 193, 168, 417, 285, 336, 9], :2].astype(np.int32)
        cv2.fillPoly(peri_m, [cv2.convexHull(glabella_pts)], 255)

    exp = max(0, int(expand_px))
    if exp > 0:
        k_eye = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * exp + 1, 2 * exp + 1))
        eye_m = cv2.dilate(eye_m, k_eye, iterations=1)
        exp_p = max(2, int(round(exp * 1.4)))
        k_peri = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * exp_p + 1, 2 * exp_p + 1))
        peri_m = cv2.dilate(peri_m, k_peri, iterations=1)

    eye_f = eye_m.astype(np.float32) / 255.0
    peri_f = peri_m.astype(np.float32) / 255.0

    fea = max(0, int(feather_px))
    if fea > 0:
        sigma_e = max(0.8, fea * 0.45)
        k_e = (int(round(sigma_e * 6.0)) | 1)
        eye_f = cv2.GaussianBlur(eye_f, (k_e, k_e), sigma_e)

        sigma_p = max(1.2, fea * 0.75)
        k_p = (int(round(sigma_p * 6.0)) | 1)
        peri_f = cv2.GaussianBlur(peri_f, (k_p, k_p), sigma_p)

    return np.clip(eye_f, 0.0, 1.0), np.clip(peri_f, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Reference Face Eye & Gaze Retargeter (for FLUX Klein / Qwen 2.1 / H3 Refs)
# ---------------------------------------------------------------------------
def _warp_single_eye_socket(
    img_out: np.ndarray,
    ref_u8: np.ndarray,
    ref_lm: np.ndarray,
    contour_idx: Tuple[int, ...],
    up_idx: Tuple[int, ...],
    lo_idx: Tuple[int, ...],
    iris_c_idx: int,
    iris_r_idx: Tuple[int, ...],
    ref_eye_metrics: Dict[str, Any],
    drv_eye_metrics: Dict[str, Any],
    brow_delta: float,
    squint_delta: float,
    wide_delta: float,
) -> None:
    """Identity-preserving Rigid Anatomical Eyeball-in-Socket Compositor.

    Preserves 100% of outer eye anatomy (eyelids, corners, medial caruncle, lash
    lines, palpebral crease, skin pores) and translates the actor's real circular
    iris + limbal ring + pupil + catchlight as a rigid 3D-foreshortened unit over
    an illumination-matched reconstructed sclera bed, clipped strictly behind the
    real eyelids with natural upper-lid ambient occlusion shadow.
    """
    h, w = ref_u8.shape[:2]
    contour = ref_lm[list(contour_idx), :2].astype(np.float32)
    up_pts_full = ref_lm[list(up_idx), :2].astype(np.float32)
    lo_pts_full = ref_lm[list(lo_idx), :2].astype(np.float32)
    iris_c = ref_lm[iris_c_idx, :2].astype(np.float32)
    iris_ring = ref_lm[list(iris_r_idx), :2].astype(np.float32)

    eye_w = max(8.0, float(ref_eye_metrics.get("eye_width_px", 24.0)))
    pad = max(16, int(round(eye_w * 0.45)))
    x_min = max(0, int(math.floor(float(contour[:, 0].min()))) - pad)
    y_min = max(0, int(math.floor(float(contour[:, 1].min()))) - pad)
    x_max = min(w, int(math.ceil(float(contour[:, 0].max()))) + pad)
    y_max = min(h, int(math.ceil(float(contour[:, 1].max()))) + pad)
    rw, rh = x_max - x_min, y_max - y_min
    if rw < 12 or rh < 10:
        return

    origin = np.array([x_min, y_min], dtype=np.float32)
    patch = ref_u8[y_min:y_max, x_min:x_max].copy()
    local_contour = contour - origin
    local_contour_i32 = np.round(local_contour).astype(np.int32)
    up_local = up_pts_full - origin
    lo_local = lo_pts_full - origin
    local_iris = iris_c - origin
    iris_r = max(3.0, float(np.mean(np.linalg.norm(iris_ring - iris_c[None, :], axis=1))))

    # Eye roll-aligned local coordinate basis (e_x = image right along canthi, e_y = down)
    c_left = local_contour[0]
    c_right = local_contour[8]
    if c_left[0] > c_right[0]:
        c_left, c_right = c_right, c_left
    axis = c_right - c_left
    axis_len = max(float(np.linalg.norm(axis)), 1e-5)
    ex = axis / axis_len
    ey = np.array([-ex[1], ex[0]], dtype=np.float32)

    # 1) Exact sclera aperture matte (keeps outer lash lines & corners 100% locked!)
    sclera_u8 = np.zeros((rh, rw), dtype=np.uint8)
    cv2.fillPoly(sclera_u8, [local_contour_i32], 255)
    # Slightly inset mask for clean sclera color sampling (never touches eyelashes)
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    sclera_inner_u8 = cv2.erode(sclera_u8, k3, iterations=1)
    if not sclera_inner_u8.any():
        sclera_inner_u8 = sclera_u8.copy()
    sclera_soft = cv2.GaussianBlur(sclera_u8.astype(np.float32) / 255.0, (3, 3), 0.75)

    # 2) Compute anatomically bounded rigid eyeball displacement along eye axis
    d_yaw = float(np.clip(
        drv_eye_metrics.get("yaw_eye_rad", 0.0) - ref_eye_metrics.get("yaw_eye_rad", 0.0),
        -math.radians(32.0), math.radians(32.0),
    ))
    d_pitch = float(np.clip(
        drv_eye_metrics.get("pitch_eye_rad", 0.0) - ref_eye_metrics.get("pitch_eye_rad", 0.0),
        -math.radians(20.0), math.radians(20.0),
    ))
    # yaw > 0 => iris shifts image-left (-ex); pitch > 0 => iris shifts image-up (-ey)
    shift_h = float(np.clip(-(d_yaw / MAX_EYE_YAW_RAD) * (0.38 * eye_w), -0.30 * eye_w, 0.30 * eye_w))
    shift_v = float(np.clip(-(d_pitch / MAX_EYE_PITCH_RAD) * (0.18 * eye_w), -0.14 * eye_w, 0.14 * eye_w))
    delta = ex * shift_h + ey * shift_v
    dx_px, dy_px = float(delta[0]), float(delta[1])

    blink_val = float(drv_eye_metrics.get("blink", 0.0))
    is_closed = bool(drv_eye_metrics.get("is_closed", False))
    lid_close = 1.0 if is_closed else float(np.clip(blink_val + 0.30 * squint_delta - 0.25 * wide_delta, -0.25, 1.0))

    # Fast no-op exit when gaze & lid are unchanged (bit-exact identity preservation)
    if math.hypot(dx_px, dy_px) < 0.35 and abs(lid_close) < 0.06:
        return

    # Precompute smooth upper & lower eyelid curves along patch X
    up_sorted_idx = np.argsort(up_local[:, 0])
    up_xs, up_ys = up_local[up_sorted_idx, 0], up_local[up_sorted_idx, 1]
    lo_sorted_idx = np.argsort(lo_local[:, 0])
    lo_xs, lo_ys = lo_local[lo_sorted_idx, 0], lo_local[lo_sorted_idx, 1]
    yy, xx = np.mgrid[0:rh, 0:rw].astype(np.float32)
    top_y_row = np.interp(xx[0], up_xs, up_ys)[None, :]
    bot_y_row = np.interp(xx[0], lo_xs, lo_ys)[None, :]
    eye_h_approx = max(4.0, float(np.mean(lo_local[:, 1]) - np.mean(up_local[:, 1])))
    comp_f = patch.astype(np.float32)

    # 3) Rigid Iris + Pupil + Limbal Ring Transfer over Reconstructed Clean Sclera
    if math.hypot(dx_px, dy_px) >= 0.35 and lid_close < 0.92:
        # 3A. Reconstruct clean spherical-shaded sclera behind the original iris
        dist_orig = np.hypot(xx - local_iris[0], yy - local_iris[1])
        # Slightly wider hole (1.38 * iris_r) removes all dark limbal shadow halo cleanly
        iris_hole = ((dist_orig <= iris_r * 1.38) & (sclera_u8 > 0)).astype(np.uint8) * 255

        # Sample clean sclera strictly from lateral sclera wings clear of top/bottom lash overhang
        lash_margin_top = max(2.5, eye_h_approx * 0.20)
        lash_margin_bot = max(1.5, eye_h_approx * 0.12)
        clean_band = (yy >= (top_y_row + lash_margin_top)) & (yy <= (bot_y_row - lash_margin_bot))
        sclera_only_vis = (sclera_inner_u8 > 0) & (iris_hole == 0) & clean_band
        if np.count_nonzero(sclera_only_vis) < 10:
            sclera_only_vis = (sclera_inner_u8 > 0) & (iris_hole == 0)

        if np.count_nonzero(sclera_only_vis) >= 8:
            sclera_pixels = patch[sclera_only_vis]
            # Anchor on 72nd-percentile bright clean sclera (excludes dark lash / rim shadows)
            sclera_anchor = np.percentile(sclera_pixels, 72, axis=0).astype(np.uint8)
            inpaint_src = np.broadcast_to(sclera_anchor[None, None, :], patch.shape).copy()
            inpaint_src[sclera_only_vis] = patch[sclera_only_vis]
            inpaint_r = max(4, int(round(iris_r * 0.65)))
            clean_sclera = cv2.inpaint(inpaint_src, iris_hole, inpaint_r, cv2.INPAINT_TELEA)
            clean_sclera_sm = cv2.GaussianBlur(clean_sclera, (7, 7), 1.8).astype(np.float32)

            # Apply physiological spherical sclera shading (gentle upper-lid cast shadow + corner curvature)
            t_v_scl = np.clip((yy - top_y_row) / np.maximum(bot_y_row - top_y_row, 2.0), 0.0, 1.0)
            cx_eye = 0.5 * (c_left[0] + c_right[0])
            t_h_scl = np.clip(np.abs(xx - cx_eye) / max(0.5 * axis_len, 1.0), 0.0, 1.0)
            scl_ao_v = 0.80 + 0.20 * np.clip(t_v_scl / 0.32, 0.0, 1.0)
            scl_ao_h = 1.0 - 0.10 * (t_h_scl ** 2)
            clean_sclera_shaded = clean_sclera_sm * (scl_ao_v * scl_ao_h)[..., None]

            hole_f = cv2.GaussianBlur((iris_hole > 0).astype(np.float32), (5, 5), 1.2)[..., None]
            sclera_bed_f = patch.astype(np.float32) * (1.0 - hole_f) + clean_sclera_shaded * hole_f
        else:
            sclera_bed_f = patch.astype(np.float32)

        # 3B. Rigidly translate the actor's REAL circular iris + pupil + catchlight
        new_cx = local_iris[0] + dx_px
        new_cy = local_iris[1] + dy_px
        scale_h = max(0.84, math.cos(d_yaw * 0.65))
        scale_v = max(0.88, math.cos(d_pitch * 0.65))

        rel_x = xx - new_cx
        rel_y = yy - new_cy
        u_out = rel_x * ex[0] + rel_y * ex[1]
        v_out = rel_x * ey[0] + rel_y * ey[1]

        u_src = u_out / scale_h
        v_src = v_out / scale_v
        src_x = local_iris[0] + u_src * ex[0] + v_src * ey[0]
        src_y = local_iris[1] + u_src * ex[1] + v_src * ey[1]

        # Build lash-free source iris validity mask: exclude both hanging upper eyelashes
        # and the pink lower eyelid waterline so neither leaks onto the moved eyeball!
        upper_lash_clear = max(3.5, eye_h_approx * 0.30, iris_r * 0.26)
        lower_lash_clear = max(3.0, eye_h_approx * 0.22, iris_r * 0.20)
        iris_src_clean_u8 = (
            (sclera_inner_u8 > 0)
            & (yy >= (top_y_row + upper_lash_clear))
            & (yy <= (bot_y_row - lower_lash_clear))
        ).astype(np.float32)
        iris_src_clean_u8 = cv2.GaussianBlur(iris_src_clean_u8, (3, 3), 0.7)

        orig_valid_f = cv2.remap(
            iris_src_clean_u8,
            src_x.astype(np.float32),
            src_y.astype(np.float32),
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )
        # Tier-2/3 fallback: 90-deg rotated horizontal iris equator (3 o'clock / 9 o'clock)
        # at the EXACT same radial distance from the pupil center! The horizontal equator of
        # an open eye is never occluded by upper lashes or lower waterline, and preserves the
        # actor's exact radial iris stroma + dark limbal ring with zero doubled catchlights.
        rot1_x = local_iris[0] + v_src * ex[0] - u_src * ey[0]
        rot1_y = local_iris[1] + v_src * ex[1] - u_src * ey[1]
        rot2_x = local_iris[0] - v_src * ex[0] + u_src * ey[0]
        rot2_y = local_iris[1] - v_src * ex[1] + u_src * ey[1]
        v_rot1 = cv2.remap(
            iris_src_clean_u8, rot1_x.astype(np.float32), rot1_y.astype(np.float32),
            interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0,
        )
        v_rot2 = cv2.remap(
            iris_src_clean_u8, rot2_x.astype(np.float32), rot2_y.astype(np.float32),
            interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0,
        )
        use_r1 = v_rot1 >= v_rot2
        eq_x = np.where(use_r1, rot1_x, rot2_x).astype(np.float32)
        eq_y = np.where(use_r1, rot1_y, rot2_y).astype(np.float32)
        eq_valid_f = np.maximum(v_rot1, v_rot2)

        moved_direct = cv2.remap(
            patch, src_x.astype(np.float32), src_y.astype(np.float32),
            interpolation=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE,
        ).astype(np.float32)
        moved_eq = cv2.remap(
            patch, eq_x, eq_y,
            interpolation=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE,
        ).astype(np.float32)
        # Blend equator iris recovery smoothly wherever direct pixel was lid/lash-clipped
        eq_w = np.clip((0.90 - orig_valid_f) / 0.45, 0.0, 1.0) * np.clip(eq_valid_f / 0.40, 0.0, 1.0)
        moved_iris = moved_direct * (1.0 - eq_w[..., None]) + moved_eq * eq_w[..., None]

        # Crisp anti-aliased limbal disc matte
        r_norm = np.hypot(u_src, v_src)
        r_inner = iris_r * 0.90
        r_outer = iris_r * 1.09
        iris_alpha = np.clip((r_outer - r_norm) / max(r_outer - r_inner, 1.0), 0.0, 1.0)
        iris_alpha = iris_alpha * iris_alpha * (3.0 - 2.0 * iris_alpha)

        eyeball_f = sclera_bed_f * (1.0 - iris_alpha[..., None]) + moved_iris * iris_alpha[..., None]

        # 3C. Restore physiological upper-eyelid ambient occlusion cast shadow
        dist_from_top_lid = yy - top_y_row
        ao_band = np.clip(dist_from_top_lid / max(eye_h_approx * 0.30, 2.0), 0.0, 1.0)
        ao_shade = (0.82 + 0.18 * (ao_band * ao_band * (3.0 - 2.0 * ao_band)))[..., None]
        eyeball_f = eyeball_f * (1.0 - iris_alpha[..., None] * (1.0 - ao_shade))

        aperture_f = sclera_soft[..., None]
        comp_f = patch.astype(np.float32) * (1.0 - aperture_f) + eyeball_f * aperture_f

    # Biological lid-gaze coupling: looking downward naturally relaxes & slightly lowers
    # the upper eyelid (~28% soft closure) so downward gaze never looks wide-eyed/unnatural.
    if d_pitch < -math.radians(5.0) and lid_close < 0.65:
        down_lid_add = float(np.clip((-d_pitch - math.radians(5.0)) / math.radians(18.0) * 0.24, 0.0, 0.26))
        lid_close = max(lid_close, down_lid_add)

    # 4) Anatomical Upper-Eyelid Skin Drape for Blink / Squint / Wide Eyes
    if abs(lid_close) > 0.06:
        mid_y = float(0.5 * (np.mean(up_local[:, 1]) + np.mean(lo_local[:, 1])))
        eye_h = eye_h_approx
        if lid_close > 0.0:
            t_lid = np.clip((yy - top_y_row) / np.maximum(bot_y_row - top_y_row, 2.0), 0.0, 1.0)
            # Sample strictly ABOVE the upper eyelash root (0.16..0.34 * eye_w above up_local)
            # so zero black lashes streak vertically across the closed eyelid!
            lash_clear_above = max(5.5, eye_w * 0.17)
            skin_band_h = max(5.0, eye_w * 0.18)
            skin_src_y = np.clip(top_y_row - lash_clear_above - (1.0 - t_lid) * skin_band_h, 0.0, rh - 1.0)
            # Light horizontal bilateral smoothing preserves natural skin warmth/pores while removing stray hairs
            patch_delash = cv2.bilateralFilter(patch, d=5, sigmaColor=22, sigmaSpace=5)
            lid_tex = cv2.remap(
                patch_delash,
                xx.astype(np.float32),
                skin_src_y.astype(np.float32),
                interpolation=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_REPLICATE,
            ).astype(np.float32)

            # Cylindrical corneal dome shading (warm highlight across center, soft fold near top & seam)
            dome_shade = (0.88 + 0.14 * np.sin(math.pi * np.clip(t_lid, 0.0, 1.0)))[..., None]
            lid_tex = np.clip(lid_tex * dome_shade, 0, 255)

            if lid_close > 0.65:
                # Full blink: drape clean eyelid skin + organic curved closed-lash line
                seam_pts = np.round(0.24 * up_local + 0.76 * lo_local).astype(np.int32)
                lash_mask = np.zeros((rh, rw), dtype=np.float32)
                cv2.polylines(lash_mask, [seam_pts], False, 1.0, max(1, int(round(eye_w * 0.045))), cv2.LINE_AA)
                lash_mask = cv2.GaussianBlur(lash_mask, (3, 3), 0.85)[..., None]
                # Subtle lower-lash shadow just under the closed seam
                lid_tex = lid_tex * (1.0 - 0.68 * lash_mask)
                alpha_close = float(np.clip((lid_close - 0.65) / 0.35, 0.0, 0.98))
                lid_blend = (cv2.GaussianBlur(sclera_u8.astype(np.float32) / 255.0, (5, 5), 1.1) * alpha_close)[..., None]
                comp_f = comp_f * (1.0 - lid_blend) + lid_tex * lid_blend
            else:
                # Partial squint / downward-gaze lid relaxation: upper eyelid descends smoothly by `lid_close`
                lid_frontier = top_y_row + (bot_y_row - top_y_row) * float(np.clip(lid_close * 0.85, 0.0, 0.65))
                upper_cover = np.clip((lid_frontier - yy) / max(eye_h * 0.16, 1.5), 0.0, 1.0)
                upper_cover = (upper_cover * upper_cover * (3.0 - 2.0 * upper_cover)) * sclera_soft
                # Subtle descending lash shadow right along the new upper lid rim
                rim_band = np.exp(-0.5 * ((yy - lid_frontier) / max(1.2, eye_h * 0.08)) ** 2) * sclera_soft
                comp_f = comp_f * (1.0 - upper_cover[..., None]) + lid_tex * upper_cover[..., None]
                comp_f = comp_f * (1.0 - 0.32 * rim_band[..., None])
        else:
            # Gentle wide-eye opening (subtle vertical lid lift strictly inside aperture)
            ey_off = (yy - mid_y) / max(eye_h * 0.65, 1.0)
            lift = (lid_close * eye_h * 0.28) * np.tanh(ey_off) * sclera_soft
            comp_f = cv2.remap(
                np.clip(comp_f, 0, 255).astype(np.uint8),
                xx.astype(np.float32),
                (yy - lift).astype(np.float32),
                interpolation=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_REPLICATE,
            ).astype(np.float32)

    img_out[y_min:y_max, x_min:x_max] = np.clip(comp_f, 0, 255).astype(np.uint8)


def retarget_reference_eyes(
    ref_u8: np.ndarray,
    ref_track: Optional[Dict[str, Any]],
    drv_frame: Dict[str, Any],
    retarget_mode: str = "delaunay_iris_warp",
) -> np.ndarray:
    """Warp `ref_u8` eyes so the target identity looks in `drv_frame`'s direction & blink."""
    if retarget_mode == "off" or ref_track is None or not ref_track.get("detected") or not drv_frame.get("detected"):
        return ref_u8.copy()

    out = ref_u8.copy()
    ref_lm = np.asarray(ref_track["landmarks_px"], dtype=np.float32)
    drv_expr = drv_frame.get("expressions") or {}
    ref_expr = ref_track.get("expressions") or {}

    brow_delta = float(
        (drv_expr.get("brow_inner_up", 0.0) - drv_expr.get("brow_down_right", 0.0))
        - (ref_expr.get("brow_inner_up", 0.0) - ref_expr.get("brow_down_right", 0.0))
    )

    ref_occ = (ref_track.get("profile_info") or {}).get("occluded_eye")
    for side, contour, up_lid, lo_lid, iris_c, iris_r in (
        ("right", RIGHT_EYE_CONTOUR, RIGHT_UPPER_LID, RIGHT_LOWER_LID, RIGHT_IRIS_CENTER, RIGHT_IRIS_RING),
        ("left", LEFT_EYE_CONTOUR, LEFT_UPPER_LID, LEFT_LOWER_LID, LEFT_IRIS_CENTER, LEFT_IRIS_RING),
    ):
        if ref_occ == side:
            continue
        r_m = ref_track.get(f"{side}_eye")
        d_m = drv_frame.get(f"{side}_eye")
        if r_m and d_m:
            sq_d = float(drv_expr.get(f"squint_{side}", 0.0) - ref_expr.get(f"squint_{side}", 0.0))
            wd_d = float(drv_expr.get(f"wide_{side}", 0.0) - ref_expr.get(f"wide_{side}", 0.0))
            _warp_single_eye_socket(
                out, ref_u8, ref_lm, contour, up_lid, lo_lid, iris_c, iris_r,
                r_m, d_m, brow_delta, sq_d, wd_d,
            )

    if retarget_mode == "eye_strip_only":
        h, w = out.shape[:2]
        _, peri = build_eye_and_periocular_masks(ref_track, h, w, expand_px=12, feather_px=10)
        bg = np.full_like(out, 128, dtype=np.uint8)
        out = np.clip(out.astype(np.float32) * peri[..., None] + bg.astype(np.float32) * (1.0 - peri[..., None]), 0, 255).astype(np.uint8)

    return out


# ---------------------------------------------------------------------------
# Deterministic Positive-Phrasing Viewer-Perspective Prompt Generator
# ---------------------------------------------------------------------------
def build_eye_expression_prompt(frames: List[Dict[str, Any]]) -> str:
    """Summarize clip-wide eye gaze, blink cadence, and periocular expression
    into clean viewer-perspective positive phrasing for H3 / FLUX / Qwen."""
    valid = [f for f in frames if f.get("detected")]
    if not valid:
        return "natural relaxed gaze with steady eye contact, balanced eyelids, and subtle organic catchlights."

    yaws = np.asarray([float(f.get("yaw_world_deg", 0.0)) for f in valid], dtype=np.float64)
    pitches = np.asarray([float(f.get("pitch_world_deg", 0.0)) for f in valid], dtype=np.float64)
    med_yaw = float(np.median(yaws))
    med_pitch = float(np.median(pitches))

    # Detect dominant profile framing for cleaner side-profile prompt directives
    prof_frames = [f for f in valid if (f.get("profile_info") or {}).get("occluded_eye") is not None]
    is_profile_shot = len(prof_frames) > (len(valid) * 0.5)
    eye_subj = "visible near-side eye in side-profile view" if is_profile_shot else "both eyes"

    # Viewer perspective: yaw > 0 (subject's right) => looking toward viewer's LEFT!
    if abs(med_yaw) < 5.5 and abs(med_pitch) < 5.0:
        gaze_phrase = f"{eye_subj} locked directly into the camera lens with steady focus"
    else:
        parts: List[str] = []
        if abs(med_yaw) >= 5.5:
            mag = "slightly" if abs(med_yaw) < 14.0 else ("clearly" if abs(med_yaw) < 26.0 else "sharply")
            side = "toward the left side of frame" if med_yaw > 0 else "toward the right side of frame"
            parts.append(f"{mag} {side}")
        if abs(med_pitch) >= 5.0:
            mag = "slightly" if abs(med_pitch) < 12.0 else "clearly"
            vert = "upward" if med_pitch > 0 else "downward"
            parts.append(f"{mag} {vert}")
        gaze_phrase = f"{eye_subj} gazing smoothly {' and '.join(parts)} with aligned iris focus"

    # Motion dynamics: saccades / gaze shifts
    yaw_span = float(np.percentile(yaws, 95) - np.percentile(yaws, 5)) if len(yaws) > 2 else 0.0
    saccade_count = sum(1 for f in valid if f.get("is_saccade"))
    if yaw_span >= 14.0 or saccade_count >= 2:
        motion_phrase = "dynamic natural eye-line shifts following off-screen motion"
    else:
        motion_phrase = "calm micro-stabilized ocular focus"

    # Blink cadence
    blink_frames = sum(1 for f in valid if f.get("is_blink"))
    if blink_frames == len(valid):
        blink_phrase = "eyelids gently and completely closed along a clean lash line"
    elif blink_frames > 0:
        blink_phrase = f"crisp natural blink closure across {blink_frames} frame{'s' if blink_frames != 1 else ''}"
    else:
        blink_phrase = "open alert eyelids with clear upper palpebral folds"

    # Periocular expression summary
    sq = float(np.mean([0.5 * (f["expressions"].get("squint_right", 0.0) + f["expressions"].get("squint_left", 0.0)) for f in valid]))
    wd = float(np.mean([0.5 * (f["expressions"].get("wide_right", 0.0) + f["expressions"].get("wide_left", 0.0)) for f in valid]))
    bd = float(np.mean([0.5 * (f["expressions"].get("brow_down_right", 0.0) + f["expressions"].get("brow_down_left", 0.0)) for f in valid]))
    bu = float(np.mean([f["expressions"].get("brow_inner_up", 0.0) for f in valid]))
    cs = float(np.mean([0.5 * (f["expressions"].get("cheek_squint_right", 0.0) + f["expressions"].get("cheek_squint_left", 0.0)) for f in valid]))

    expr_parts: List[str] = []
    if sq > 0.35 and cs > 0.30:
        expr_parts.append("warm Duchenne eye squint with natural crow's-feet crinkles and lifted lower lids")
    elif sq > 0.32:
        expr_parts.append("focused narrowed eyelids with subtle lower-lid tension")
    elif wd > 0.35:
        expr_parts.append("wide attentive eyes with elevated upper eyelids")
    else:
        expr_parts.append("relaxed natural eyelid contour")

    if bd > 0.35:
        expr_parts.append("knitted furrowed eyebrows expressing intense concentration")
    elif bu > 0.35:
        expr_parts.append("gently raised inner eyebrows conveying expressive concern or curiosity")
    else:
        expr_parts.append("balanced relaxed eyebrows")

    return (
        f"Eyes and periocular performance: {gaze_phrase}, {motion_phrase}, {blink_phrase}, "
        f"{', '.join(expr_parts)}, crisp realistic corneal specular catchlights."
    )


# ---------------------------------------------------------------------------
# Studio VFX Debug Overlay & Closed-Loop Critic Overlay
# ---------------------------------------------------------------------------
def _draw_hud_pill(img: np.ndarray, text: str, x: int, y: int, bg_rgb: Tuple[int, int, int], fg_rgb: Tuple[int, int, int]) -> int:
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.42, min(0.75, img.shape[1] / 1400.0))
    thick = max(1, int(round(scale * 2.2)))
    (tw, th), base = cv2.getTextSize(text, font, scale, thick)
    pad_x, pad_y = 8, 5
    x2 = min(img.shape[1] - 2, x + tw + pad_x * 2)
    y2 = min(img.shape[0] - 2, y + th + pad_y * 2)
    overlay = img.copy()
    cv2.rectangle(overlay, (x, y), (x2, y2), bg_rgb, -1)
    cv2.addWeighted(overlay, 0.78, img, 0.22, 0.0, img)
    cv2.rectangle(img, (x, y), (x2, y2), fg_rgb, 1, cv2.LINE_AA)
    cv2.putText(img, text, (x + pad_x, y + pad_y + th), font, scale, fg_rgb, thick, cv2.LINE_AA)
    return x2 + 6


def _draw_dashed_line(img: np.ndarray, p0: Tuple[int, int], p1: Tuple[int, int], color: Tuple[int, int, int], thickness: int = 1, dash: int = 8) -> None:
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    dist = math.hypot(dx, dy)
    if dist < 2.0:
        return
    steps = max(1, int(dist // (dash * 2)))
    for k in range(steps + 1):
        t0 = min(1.0, (k * 2 * dash) / dist)
        t1 = min(1.0, ((k * 2 + 1) * dash) / dist)
        a = (int(round(p0[0] + dx * t0)), int(round(p0[1] + dy * t0)))
        b = (int(round(p0[0] + dx * t1)), int(round(p0[1] + dy * t1)))
        cv2.line(img, a, b, color, thickness, cv2.LINE_AA)


def _draw_target_reticle(img: np.ndarray, target_px: List[float], eye_origins: List[Tuple[int, int]], s: int) -> None:
    h, w = img.shape[:2]
    tx, ty = int(round(float(target_px[0]))), int(round(float(target_px[1])))
    cx = max(12, min(w - 12, tx))
    cy = max(12, min(h - 12, ty))
    col = (253, 224, 71)
    for eo in eye_origins:
        _draw_dashed_line(img, eo, (cx, cy), (250, 204, 21), max(1, s), dash=max(6, s * 6))
    r = max(10, s * 10)
    cv2.circle(img, (cx, cy), r, col, max(2, s), cv2.LINE_AA)
    cv2.circle(img, (cx, cy), max(2, s * 2), (255, 255, 255), -1, cv2.LINE_AA)
    cv2.line(img, (cx - r - 5, cy), (cx - 4, cy), col, max(1, s), cv2.LINE_AA)
    cv2.line(img, (cx + 4, cy), (cx + r + 5, cy), col, max(1, s), cv2.LINE_AA)
    cv2.line(img, (cx, cy - r - 5), (cx, cy - 4), col, max(1, s), cv2.LINE_AA)
    cv2.line(img, (cx, cy + 4), (cx, cy + r + 5), col, max(1, s), cv2.LINE_AA)
    lbl = "TARGET" if (0 <= tx <= w and 0 <= ty <= h) else "OFF-FRAME TARGET"
    cv2.putText(img, lbl, (min(w - 90, cx + r + 6), max(18, cy - 4)),
                cv2.FONT_HERSHEY_SIMPLEX, max(0.38, s * 0.38), col, max(1, s), cv2.LINE_AA)


def render_debug_overlay(
    rgb_u8: np.ndarray,
    frame: Dict[str, Any],
    frame_idx: int,
) -> np.ndarray:
    """Composite crisp AusBoss-teal VFX tracking telemetry overlay over `rgb_u8`."""
    vis = rgb_u8.copy()
    h, w = vis.shape[:2]
    if not frame.get("detected") or frame.get("landmarks_px") is None:
        _draw_hud_pill(vis, f"F{frame_idx:03d} | NO FACE DETECTED", 10, 10, (48, 18, 22), (252, 165, 165))
        return vis

    lm = np.asarray(frame["landmarks_px"], dtype=np.float32)
    s = max(1, int(round(max(h, w) / 640.0)))
    pinfo = frame.get("profile_info") or {}
    occ_eye = pinfo.get("occluded_eye")
    brow_occ = bool(pinfo.get("eyebrow_occluded", False))

    # Subtle periocular boundary & brows
    if not (brow_occ and occ_eye == "right"):
        cv2.polylines(vis, [_pts_i32(lm, RIGHT_BROW_UPPER)], False, (94, 234, 212), s, cv2.LINE_AA)
    if not (brow_occ and occ_eye == "left"):
        cv2.polylines(vis, [_pts_i32(lm, LEFT_BROW_UPPER)], False, (94, 234, 212), s, cv2.LINE_AA)

    eye_origins: List[Tuple[int, int]] = []
    for side, contour, iris_c, iris_ring in (
        ("right", RIGHT_EYE_CONTOUR, RIGHT_IRIS_CENTER, RIGHT_IRIS_RING),
        ("left", LEFT_EYE_CONTOUR, LEFT_IRIS_CENTER, LEFT_IRIS_RING),
    ):
        if occ_eye == side:
            # Subtle muted dashed contour on occluded far eye so artist sees guard is active
            cv2.polylines(vis, [_pts_i32(lm, contour)], True, (90, 105, 115), 1, cv2.LINE_AA)
            continue
        em = frame.get(f"{side}_eye") or {}
        closed = bool(em.get("is_closed", False))
        col_eye = (250, 160, 60) if closed else (45, 212, 191)
        cv2.polylines(vis, [_pts_i32(lm, contour)], True, col_eye, s, cv2.LINE_AA)
        if not closed:
            ix, iy = float(lm[iris_c, 0]), float(lm[iris_c, 1])
            ir = max(3, int(round(float(em.get("iris_radius_px", 6.0)))))
            p0 = (int(round(ix)), int(round(iy)))
            eye_origins.append(p0)
            cv2.circle(vis, p0, ir, (56, 189, 248), max(1, s), cv2.LINE_AA)
            cv2.circle(vis, p0, max(2, s), (255, 255, 255), -1, cv2.LINE_AA)
            dx = float(frame.get("gaze_dx", 0.0))
            dy = float(frame.get("gaze_dy", 0.0))
            yaw_d = float(frame.get("yaw_world_deg", 0.0))
            pitch_d = float(frame.get("pitch_world_deg", 0.0))
            mag = min(1.0, math.hypot(yaw_d, pitch_d) / 35.0)
            rlen = max(18.0, float(em.get("eye_width_px", 40.0)) * (0.75 + 1.15 * mag))
            p1 = (int(round(ix + dx * rlen)), int(round(iy + dy * rlen)))
            cv2.arrowedLine(vis, p0, p1, (253, 224, 71), max(2, s), cv2.LINE_AA, tipLength=0.25)

    # Draw gold 2D Look-At Target Reticle & dashed sightlines when pinned
    if frame.get("target_px") is not None and eye_origins:
        _draw_target_reticle(vis, frame["target_px"], eye_origins, s)

    # Top HUD Telemetry Bar
    yaw_d = float(frame.get("yaw_world_deg", 0.0))
    pitch_d = float(frame.get("pitch_world_deg", 0.0))
    if occ_eye == "right":
        ear = float((frame.get("left_eye") or {}).get("ear", 0.0))
    elif occ_eye == "left":
        ear = float((frame.get("right_eye") or {}).get("ear", 0.0))
    else:
        ear = 0.5 * (float((frame.get("right_eye") or {}).get("ear", 0.0)) + float((frame.get("left_eye") or {}).get("ear", 0.0)))
    x_cur = _draw_hud_pill(
        vis,
        f"F{frame_idx:03d} | YAW {yaw_d:+.1f} deg | PITCH {pitch_d:+.1f} deg | EAR {ear:.2f}",
        10, 10, (12, 26, 30), (94, 234, 212),
    )
    if frame.get("is_blink"):
        x_cur = _draw_hud_pill(vis, "BLINK", x_cur, 10, (66, 34, 12), (253, 186, 116))
    elif frame.get("is_saccade"):
        x_cur = _draw_hud_pill(vis, "SACCADE", x_cur, 10, (24, 46, 68), (125, 211, 252))
    if frame.get("l2cs_blended"):
        x_cur = _draw_hud_pill(vis, "L2CS", x_cur, 10, (32, 26, 62), (196, 181, 253))
    if occ_eye is not None:
        tag = "PROFILE (L-NEAR)" if occ_eye == "right" else "PROFILE (R-NEAR)"
        x_cur = _draw_hud_pill(vis, tag, x_cur, 10, (18, 44, 52), (103, 232, 249))
    if frame.get("gap_filled"):
        x_cur = _draw_hud_pill(vis, "GAP-FILL", x_cur, 10, (66, 42, 12), (253, 224, 71))
    if frame.get("target_px") is not None:
        _draw_hud_pill(vis, "TARGET PIN", 10, 42, (58, 44, 10), (253, 224, 71))

    return vis


def render_critic_overlay(
    base_rgb_u8: np.ndarray,
    target_frame: Dict[str, Any],
    gen_frame: Optional[Dict[str, Any]],
    critic_entry: Dict[str, Any],
    frame_idx: int,
) -> np.ndarray:
    """Render side-by-side vector verification HUD: Cyan = target/edited gaze,
    Coral/Amber = generated faceswap gaze (or original unedited gaze)."""
    vis = base_rgb_u8.copy()
    h, w = vis.shape[:2]
    s = max(1, int(round(max(h, w) / 640.0)))

    status = str(critic_entry.get("status", "PASS"))
    err_deg = float(critic_entry.get("gaze_err_deg", 0.0))
    blink_err = float(critic_entry.get("blink_err", 0.0))

    # Colored frame border indicator on FAIL/WARN
    if status == "FAIL":
        cv2.rectangle(vis, (2, 2), (w - 3, h - 3), (248, 113, 113), max(3, s * 2))
    elif status == "WARN":
        cv2.rectangle(vis, (2, 2), (w - 3, h - 3), (251, 191, 36), max(2, s))

    # Draw target driving gaze (Cyan) and generated/reference gaze (Coral)
    for label_frame, col_arrow, col_ring in (
        (target_frame, (45, 212, 191), (94, 234, 212)),
        (gen_frame, (251, 113, 133), (253, 164, 175)),
    ):
        if not label_frame or not label_frame.get("detected") or label_frame.get("landmarks_px") is None:
            continue
        lm = np.asarray(label_frame["landmarks_px"], dtype=np.float32)
        dx = float(label_frame.get("gaze_dx", 0.0))
        dy = float(label_frame.get("gaze_dy", 0.0))
        yaw_d = float(label_frame.get("yaw_world_deg", 0.0))
        pitch_d = float(label_frame.get("pitch_world_deg", 0.0))
        mag = min(1.0, math.hypot(yaw_d, pitch_d) / 35.0)
        occ_f = (label_frame.get("profile_info") or {}).get("occluded_eye")
        for side, iris_c in (("right", RIGHT_IRIS_CENTER), ("left", LEFT_IRIS_CENTER)):
            if occ_f == side:
                continue
            em = label_frame.get(f"{side}_eye") or {}
            if em.get("is_closed"):
                continue
            ix, iy = float(lm[iris_c, 0]), float(lm[iris_c, 1])
            ir = max(3, int(round(float(em.get("iris_radius_px", 6.0)))))
            rlen = max(20.0, float(em.get("eye_width_px", 40.0)) * (0.85 + 1.15 * mag))
            cv2.circle(vis, (int(round(ix)), int(round(iy))), ir, col_ring, max(1, s), cv2.LINE_AA)
            cv2.arrowedLine(
                vis,
                (int(round(ix)), int(round(iy))),
                (int(round(ix + dx * rlen)), int(round(iy + dy * rlen))),
                col_arrow,
                max(2, s),
                cv2.LINE_AA,
                tipLength=0.25,
            )

    if target_frame and target_frame.get("target_px") is not None and target_frame.get("landmarks_px") is not None:
        t_lm = np.asarray(target_frame["landmarks_px"], dtype=np.float32)
        t_occ = (target_frame.get("profile_info") or {}).get("occluded_eye")
        t_origins = [
            (int(round(float(t_lm[ic, 0]))), int(round(float(t_lm[ic, 1]))))
            for sd, ic in (("right", RIGHT_IRIS_CENTER), ("left", LEFT_IRIS_CENTER))
            if t_occ != sd
        ]
        if t_origins:
            _draw_target_reticle(vis, target_frame["target_px"], t_origins, s)

    bg_map = {"PASS": (14, 48, 42), "WARN": (66, 46, 12), "FAIL": (68, 18, 26)}
    fg_map = {"PASS": (94, 234, 212), "WARN": (253, 224, 71), "FAIL": (252, 165, 165)}
    x_cur = _draw_hud_pill(
        vis,
        f"CRITIC F{frame_idx:03d} [{status}] | dGaze {err_deg:.1f} deg | dBlink {blink_err:.2f}",
        10, 10,
        bg_map.get(status, (14, 48, 42)),
        fg_map.get(status, (94, 234, 212)),
    )
    if gen_frame is not None:
        _draw_hud_pill(vis, "CYAN: Target  |  CORAL: Swap", x_cur, 10, (12, 20, 24), (210, 230, 236))
    else:
        _draw_hud_pill(vis, "CYAN: Edited  |  CORAL: Orig", x_cur, 10, (12, 20, 24), (210, 230, 236))

    return vis
