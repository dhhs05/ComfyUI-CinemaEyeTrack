# -*- coding: utf-8 -*-
"""Commercial-safe MediaPipe FaceLandmarker + 3D Head-Pose + Hybrid Gaze Engine.

License: Apache-2.0 (code and Google MediaPipe `face_landmarker.task` weights).

Pipeline per frame:
1. Optional face-mask ROI crop (or full-frame) passed to Google MediaPipe
   FaceLandmarker Tasks API (with graceful ai-edge-litert TFLite fallback if
   the MediaPipe Tasks runtime is unavailable on a given host).
2. Extracts all 478 3D landmarks (including 10 iris landmarks 468-477),
   52 ARKit blendshapes, and 4x4 facial transformation matrix.
3. Solves stable 6-DoF head pose via EPNP initialization + ITERATIVE refinement
   on the 6 canonical MediaPipe landmarks [1, 152, 33, 263, 57, 287] (avoiding
   the spurious pitch basin of uninitialized SOLVEPNP_ITERATIVE).
4. Computes Hybrid Eye-in-Head Gaze:
   - Horizontal yaw: deterministic iris center offset inside fixed eye canthi
     (33/133 right eye, 362/263 left eye) - immune to appearance bias.
   - Vertical pitch: MediaPipe ARKit eyeLookUp / eyeLookDown blendshapes
     (because eyelids travel with vertical gaze, causing raw lid-relative
     vertical measurement to systematically under-read). Falls back to lid
     measurement if blendshapes are absent.
5. Extracts anatomical metrics: Eye Aspect Ratio (EAR), blended blink closure,
   iris radius / pupil dilation proxy, periocular expression vector (squint,
   wide, browDown, browInnerUp, browOuterUp, cheekSquint), and eye confidence.
6. Supports W7-G2 single-frame straight-at-camera calibration, biological
   conjugate eye locking, 4-state constant-velocity AngleKalman2D smoothing,
   and angular-velocity saccade classification (>300 deg/s).

Sign conventions (consistent across the entire pack):
- yaw   > 0 : subject looking to THEIR RIGHT  (viewer's LEFT;  screen dx < 0)
- pitch > 0 : subject looking UP              (viewer's UP;    screen dy < 0)
- roll  > 0 : head tilted clockwise in image
"""
from __future__ import annotations

import atexit
import logging
import math
import os
import threading
import zipfile
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger("CinemaEyeTrack.MediaPipe")

# ---------------------------------------------------------------------------
# Canonical MediaPipe 478-landmark anatomical index tables
# Note: In MediaPipe FaceMesh convention, "right" = subject's RIGHT eye
# (appears on viewer's LEFT in a non-mirrored camera image), and "left" =
# subject's LEFT eye (appears on viewer's RIGHT).
# ---------------------------------------------------------------------------
MP_PNP_INDICES: Tuple[int, ...] = (1, 152, 33, 263, 57, 287)
_CANONICAL_MODEL_3D = np.asarray(
    [
        (0.0, 0.0, 0.0),         # 1   nose tip
        (0.0, -63.6, -12.5),     # 152 chin
        (-43.3, 32.7, -26.0),    # 33  subject right eye outer corner
        (43.3, 32.7, -26.0),     # 263 subject left eye outer corner
        (-28.9, -28.9, -24.1),   # 57  subject right mouth corner
        (28.9, -28.9, -24.1),    # 287 subject left mouth corner
    ],
    dtype=np.float64,
)

# Full 16-point ordered eye aperture contours (clockwise in image coords)
RIGHT_EYE_CONTOUR: Tuple[int, ...] = (
    33, 246, 161, 160, 159, 158, 157, 173,
    133, 155, 154, 153, 145, 144, 163, 7,
)
LEFT_EYE_CONTOUR: Tuple[int, ...] = (
    362, 398, 384, 385, 386, 387, 388, 466,
    263, 249, 390, 373, 374, 380, 381, 382,
)

# Upper and lower eyelid crease / orbit rings for VAE-legible drawing & periocular masks
RIGHT_UPPER_LID: Tuple[int, ...] = (33, 246, 161, 160, 159, 158, 157, 173, 133)
RIGHT_LOWER_LID: Tuple[int, ...] = (33, 7, 163, 144, 145, 153, 154, 155, 133)
LEFT_UPPER_LID: Tuple[int, ...] = (362, 398, 384, 385, 386, 387, 388, 466, 263)
LEFT_LOWER_LID: Tuple[int, ...] = (362, 382, 381, 380, 374, 373, 390, 249, 263)

# Superior palpebral crease (eyelid fold) & lower tear-trough orbit arcs
RIGHT_LID_CREASE: Tuple[int, ...] = (225, 224, 223, 222, 221, 189)
LEFT_LID_CREASE: Tuple[int, ...] = (413, 441, 442, 443, 444, 445)
RIGHT_UNDER_EYE: Tuple[int, ...] = (130, 25, 110, 24, 23, 22, 26, 112, 243)
LEFT_UNDER_EYE: Tuple[int, ...] = (463, 341, 256, 252, 253, 254, 339, 255, 359)

# Eyebrows (upper + lower borders for periocular expression mask & driving video)
RIGHT_BROW_UPPER: Tuple[int, ...] = (70, 63, 105, 66, 107)
RIGHT_BROW_LOWER: Tuple[int, ...] = (46, 53, 52, 65, 55)
LEFT_BROW_UPPER: Tuple[int, ...] = (336, 296, 334, 293, 300)
LEFT_BROW_LOWER: Tuple[int, ...] = (285, 295, 282, 283, 276)

# Combined periocular outer boundary (brows + crow's feet + infraorbital rim)
RIGHT_PERIOCULAR_RING: Tuple[int, ...] = (
    70, 63, 105, 66, 107, 55, 193, 245, 128, 114, 47, 100,
    101, 119, 118, 117, 111, 35, 124, 156,
)
LEFT_PERIOCULAR_RING: Tuple[int, ...] = (
    336, 296, 334, 293, 300, 383, 353, 265, 340, 346, 347, 348,
    330, 329, 277, 343, 357, 465, 417, 285,
)

# Face oval (for face crop / framing / enhanced MediaPipe drawing)
FACE_OVAL: Tuple[int, ...] = (
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
)

# Lips & nose bridge for optional contextual reference in enhanced presets
LIPS_OUTER: Tuple[int, ...] = (
    61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291,
    375, 321, 405, 314, 17, 84, 181, 91, 146,
)
NOSE_BRIDGE: Tuple[int, ...] = (168, 6, 197, 195, 5, 4, 1)

# Iris landmarks (center + 4 cardinal rim points)
RIGHT_IRIS_CENTER = 468
RIGHT_IRIS_RING: Tuple[int, ...] = (469, 470, 471, 472)
LEFT_IRIS_CENTER = 473
LEFT_IRIS_RING: Tuple[int, ...] = (474, 475, 476, 477)

# Eye key anchors for EAR & geometric iris-in-socket yaw
_EYE_KEYS = {
    "right": {
        "iris": 468,
        "iris_ring": RIGHT_IRIS_RING,
        "outer": 33,
        "inner": 133,
        "top_a": 160,
        "top_b": 158,
        "top_c": 159,
        "bot_a": 144,
        "bot_b": 153,
        "bot_c": 145,
        "contour": RIGHT_EYE_CONTOUR,
    },
    "left": {
        "iris": 473,
        "iris_ring": LEFT_IRIS_RING,
        "inner": 362,
        "outer": 263,
        "top_a": 385,
        "top_b": 387,
        "top_c": 386,
        "bot_a": 380,
        "bot_b": 373,
        "bot_c": 374,
        "contour": LEFT_EYE_CONTOUR,
    },
}

MAX_EYE_YAW_RAD = math.radians(40.0)
MAX_EYE_PITCH_RAD = math.radians(26.0)
BS_PITCH_GAIN_RAD = math.radians(28.0)
BS_YAW_GAIN_RAD = math.radians(38.0)

# TFLite blendshape table (for ai-edge-litert fallback if mp.tasks is absent)
_TFLITE_BS_INDICES = np.array([
    0, 1, 4, 5, 6, 7, 8, 10, 13, 14, 17, 21, 33, 37, 39,
    40, 46, 52, 53, 54, 55, 58, 61, 63, 65, 66, 67, 70, 78, 80,
    81, 82, 84, 87, 88, 91, 93, 95, 103, 105, 107, 109, 127, 132, 133,
    136, 144, 145, 146, 148, 149, 150, 152, 153, 154, 155, 157, 158, 159, 160,
    161, 162, 163, 168, 172, 173, 176, 178, 181, 185, 191, 195, 197, 234, 246,
    249, 251, 263, 267, 269, 270, 276, 282, 283, 284, 285, 288, 291, 293, 295,
    296, 297, 300, 308, 310, 311, 312, 314, 317, 318, 321, 323, 324, 332, 334,
    336, 338, 356, 361, 362, 365, 373, 374, 375, 377, 378, 379, 380, 381, 382,
    384, 385, 386, 387, 388, 389, 390, 397, 398, 400, 402, 405, 409, 415, 454,
    466, 468, 469, 470, 471, 472, 473, 474, 475, 476, 477,
], dtype=np.int64)

_TFLITE_BS_NAMES = (
    "_neutral",
    "browDownLeft", "browDownRight", "browInnerUp",
    "browOuterUpLeft", "browOuterUpRight",
    "cheekPuff", "cheekSquintLeft", "cheekSquintRight",
    "eyeBlinkLeft", "eyeBlinkRight",
    "eyeLookDownLeft", "eyeLookDownRight",
    "eyeLookInLeft", "eyeLookInRight",
    "eyeLookOutLeft", "eyeLookOutRight",
    "eyeLookUpLeft", "eyeLookUpRight",
    "eyeSquintLeft", "eyeSquintRight",
    "eyeWideLeft", "eyeWideRight",
    "jawForward", "jawLeft", "jawOpen", "jawRight",
    "mouthClose", "mouthDimpleLeft", "mouthDimpleRight",
    "mouthFrownLeft", "mouthFrownRight",
    "mouthFunnel", "mouthLeft",
    "mouthLowerDownLeft", "mouthLowerDownRight",
    "mouthPressLeft", "mouthPressRight",
    "mouthPucker", "mouthRight",
    "mouthRollLower", "mouthRollUpper",
    "mouthShrugLower", "mouthShrugUpper",
    "mouthSmileLeft", "mouthSmileRight",
    "mouthStretchLeft", "mouthStretchRight",
    "mouthUpperUpLeft", "mouthUpperUpRight",
    "noseSneerLeft", "noseSneerRight",
)


# ---------------------------------------------------------------------------
# Model Path Resolution
# ---------------------------------------------------------------------------
def resolve_mediapipe_task_path() -> Optional[str]:
    """Locate `face_landmarker.task` in ComfyUI models dir or common local paths."""
    candidates: List[str] = []
    env_override = os.environ.get("CINEMA_EYETRACK_MP_TASK", "").strip()
    if env_override:
        candidates.append(env_override)
    try:
        import folder_paths  # type: ignore
        if hasattr(folder_paths, "models_dir"):
            candidates.append(os.path.join(folder_paths.models_dir, "mediapipe", "face_landmarker.task"))
    except Exception:
        pass
    models_root = os.environ.get("COMFYUI_MODELS_DIR", "").strip()
    if models_root:
        candidates.append(os.path.join(models_root, "mediapipe", "face_landmarker.task"))
    pkg_dir = os.path.dirname(os.path.abspath(__file__))
    candidates.extend([
        os.path.join(pkg_dir, "models", "mediapipe", "face_landmarker.task"),
        os.path.abspath(os.path.join(pkg_dir, "..", "..", "models", "mediapipe", "face_landmarker.task")),
    ])
    for path in candidates:
        if path and os.path.isfile(path) and os.path.getsize(path) > 100_000:
            return path
    return None


# ---------------------------------------------------------------------------
# Cached MediaPipe FaceLandmarker Singleton (Tasks API + optional TFLite fallback)
# ---------------------------------------------------------------------------
_MP_LOCK = threading.Lock()
_MP_LANDMARKER: Any = None
_MP_BACKEND: str = "uninitialized"
_TFLITE_LM: Any = None
_TFLITE_BS: Any = None
_TFLITE_IO: Dict[str, Any] = {}


def _cleanup_landmarker() -> None:
    global _MP_LANDMARKER
    lm = _MP_LANDMARKER
    _MP_LANDMARKER = None
    if lm is not None:
        try:
            lm.close()
        except Exception:
            pass


atexit.register(_cleanup_landmarker)


def _init_backend() -> str:
    global _MP_LANDMARKER, _MP_BACKEND, _TFLITE_LM, _TFLITE_BS, _TFLITE_IO
    if _MP_BACKEND in ("tasks_api", "litert_tflite"):
        return _MP_BACKEND

    task_path = resolve_mediapipe_task_path()
    if task_path is None:
        _MP_BACKEND = "missing_model"
        return _MP_BACKEND

    # Primary: Official MediaPipe Tasks API (Apache-2.0)
    try:
        from mediapipe.tasks import python as mp_python  # type: ignore
        from mediapipe.tasks.python import vision as mp_vision  # type: ignore

        opts = mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=task_path),
            running_mode=mp_vision.RunningMode.IMAGE,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
            num_faces=1,
            min_face_detection_confidence=0.35,
            min_face_presence_confidence=0.35,
            min_tracking_confidence=0.35,
        )
        _MP_LANDMARKER = mp_vision.FaceLandmarker.create_from_options(opts)
        _MP_BACKEND = "tasks_api"
        logger.info("[CinemaEyeTrack] MediaPipe FaceLandmarker Tasks API ready (%s)", task_path)
        return _MP_BACKEND
    except Exception as exc:
        logger.warning("[CinemaEyeTrack] MediaPipe Tasks API unavailable (%s); trying ai-edge-litert fallback.", exc)

    # Secondary fallback: Direct TFLite execution from the .task ZIP bundle
    try:
        from ai_edge_litert.interpreter import Interpreter as _Interp  # type: ignore

        with zipfile.ZipFile(task_path) as zf:
            lm_bytes = zf.read("face_landmarks_detector.tflite")
            bs_bytes = zf.read("face_blendshapes.tflite")
        _TFLITE_LM = _Interp(model_content=lm_bytes)
        _TFLITE_LM.allocate_tensors()
        _TFLITE_BS = _Interp(model_content=bs_bytes)
        _TFLITE_BS.allocate_tensors()

        lm_in = _TFLITE_LM.get_input_details()[0]
        lm_idx = None
        pres_idx = None
        for d in _TFLITE_LM.get_output_details():
            n = int(np.prod(d["shape"]))
            if n == 1434:
                lm_idx = d["index"]
            elif n == 1 and pres_idx is None:
                pres_idx = d["index"]
        bs_in = _TFLITE_BS.get_input_details()[0]
        bs_out = _TFLITE_BS.get_output_details()[0]
        _TFLITE_IO = {
            "lm_in": lm_in["index"],
            "lm_out": lm_idx,
            "pres_out": pres_idx,
            "bs_in": bs_in["index"],
            "bs_out": bs_out["index"],
        }
        _MP_BACKEND = "litert_tflite"
        logger.info("[CinemaEyeTrack] ai-edge-litert TFLite fallback ready (%s)", task_path)
        return _MP_BACKEND
    except Exception as exc2:
        logger.error("[CinemaEyeTrack] Both MediaPipe Tasks API and LiteRT fallback failed: %s", exc2)
        _MP_BACKEND = "unavailable"
        return _MP_BACKEND


def get_mediapipe_backend_status() -> Dict[str, Any]:
    with _MP_LOCK:
        backend = _init_backend()
    return {
        "backend": backend,
        "task_path": resolve_mediapipe_task_path(),
        "license": "Apache-2.0 (Commercial-Safe)",
    }


def _compute_roi_from_mask(
    mask_2d: Optional[np.ndarray],
    h: int,
    w: int,
    pad_frac: float = 0.28,
) -> Optional[Tuple[int, int, int, int]]:
    if mask_2d is None:
        return None
    if mask_2d.shape[0] != h or mask_2d.shape[1] != w:
        mask_2d = cv2.resize(mask_2d.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
    ys, xs = np.where(mask_2d > 0.35)
    if len(xs) < 16:
        return None
    x1, x2 = int(xs.min()), int(xs.max())
    y1, y2 = int(ys.min()), int(ys.max())
    bw = max(16, x2 - x1 + 1)
    bh = max(16, y2 - y1 + 1)
    px = int(round(bw * pad_frac))
    py = int(round(bh * pad_frac))
    rx1 = max(0, x1 - px)
    ry1 = max(0, y1 - py)
    rx2 = min(w, x2 + px)
    ry2 = min(h, y2 + py)
    if rx2 - rx1 < 32 or ry2 - ry1 < 32:
        return None
    return (rx1, ry1, rx2, ry2)


def detect_face_landmarks(
    rgb_u8: np.ndarray,
    face_mask: Optional[np.ndarray] = None,
) -> Optional[Dict[str, Any]]:
    """Run MediaPipe FaceLandmarker on a single HxWx3 RGB uint8 frame.

    Returns dict with:
    - `landmarks_px`: (478, 3) float32 in FULL-FRAME pixel coordinates (x, y, z_px)
    - `blendshapes`: dict[str, float] of 52 ARKit blendshapes
    - `transform_4x4`: (4, 4) float32 matrix or None
    - `face_bbox`: (x1, y1, x2, y2) full-frame int pixel bbox
    - `backend`: "tasks_api" | "litert_tflite"
    """
    if rgb_u8 is None or rgb_u8.ndim != 3 or rgb_u8.shape[2] != 3:
        return None
    h, w = int(rgb_u8.shape[0]), int(rgb_u8.shape[1])
    if h < 16 or w < 16:
        return None

    with _MP_LOCK:
        backend = _init_backend()
        if backend not in ("tasks_api", "litert_tflite"):
            return None

        roi = _compute_roi_from_mask(face_mask, h, w)
        if roi is not None:
            rx1, ry1, rx2, ry2 = roi
            crop = np.ascontiguousarray(rgb_u8[ry1:ry2, rx1:rx2])
        else:
            rx1, ry1, rx2, ry2 = 0, 0, w, h
            crop = np.ascontiguousarray(rgb_u8)

        ch, cw = int(crop.shape[0]), int(crop.shape[1])

        if backend == "tasks_api":
            import mediapipe as mp  # type: ignore

            def _run_tasks(img_arr: np.ndarray):
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_arr)
                return _MP_LANDMARKER.detect(mp_img)

            res = _run_tasks(crop)
            # If mask-cropped detection missed, retry once on full frame
            if (not res.face_landmarks) and roi is not None:
                rx1, ry1, rx2, ry2 = 0, 0, w, h
                crop = np.ascontiguousarray(rgb_u8)
                ch, cw = h, w
                res = _run_tasks(crop)

            if not res.face_landmarks:
                return None

            lm_list = res.face_landmarks[0]
            n_lm = len(lm_list)
            if n_lm < 478:
                return None

            pts_px = np.empty((478, 3), dtype=np.float32)
            for i in range(478):
                pt = lm_list[i]
                pts_px[i, 0] = rx1 + float(pt.x) * cw
                pts_px[i, 1] = ry1 + float(pt.y) * ch
                pts_px[i, 2] = float(pt.z) * cw

            bs_dict: Dict[str, float] = {}
            if res.face_blendshapes:
                for cat in res.face_blendshapes[0]:
                    bs_dict[str(cat.category_name)] = float(cat.score)

            mat = None
            if res.facial_transformation_matrixes:
                mat = np.asarray(res.facial_transformation_matrixes[0], dtype=np.float32)

        else:
            # LiteRT direct TFLite execution path
            crop_256 = cv2.resize(crop, (256, 256), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
            _TFLITE_LM.set_tensor(_TFLITE_IO["lm_in"], crop_256[None, ...])
            _TFLITE_LM.invoke()
            lm_flat = _TFLITE_LM.get_tensor(_TFLITE_IO["lm_out"]).reshape(-1)
            if lm_flat.size != 1434:
                return None
            if _TFLITE_IO["pres_out"] is not None:
                pres = float(_TFLITE_LM.get_tensor(_TFLITE_IO["pres_out"]).reshape(-1)[0])
                if (1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, pres))))) < 0.5:
                    return None
            lm_256 = lm_flat.reshape(478, 3).astype(np.float32)
            pts_px = np.empty((478, 3), dtype=np.float32)
            pts_px[:, 0] = rx1 + (lm_256[:, 0] / 256.0) * cw
            pts_px[:, 1] = ry1 + (lm_256[:, 1] / 256.0) * ch
            pts_px[:, 2] = (lm_256[:, 2] / 256.0) * cw

            bs_in = lm_256[_TFLITE_BS_INDICES, :2][None, ...].astype(np.float32)
            _TFLITE_BS.set_tensor(_TFLITE_IO["bs_in"], bs_in)
            _TFLITE_BS.invoke()
            bs_scores = _TFLITE_BS.get_tensor(_TFLITE_IO["bs_out"]).reshape(-1)
            bs_dict = {name: float(bs_scores[i]) for i, name in enumerate(_TFLITE_BS_NAMES)}
            mat = None

    x1 = int(max(0, math.floor(float(pts_px[:, 0].min()))))
    y1 = int(max(0, math.floor(float(pts_px[:, 1].min()))))
    x2 = int(min(w, math.ceil(float(pts_px[:, 0].max()))))
    y2 = int(min(h, math.ceil(float(pts_px[:, 1].max()))))
    return {
        "landmarks_px": pts_px,
        "blendshapes": bs_dict,
        "transform_4x4": mat,
        "face_bbox": (x1, y1, x2, y2),
        "backend": backend,
    }


# ---------------------------------------------------------------------------
# Stable 6-DoF Head Pose (EPNP init + ITERATIVE refine)
# ---------------------------------------------------------------------------
def _pinhole_intrinsics(w: int, h: int) -> np.ndarray:
    f = float(max(w, h))
    return np.asarray(
        [[f, 0.0, w * 0.5], [0.0, f, h * 0.5], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def estimate_head_pose_pnp(
    landmarks_px: np.ndarray,
    image_wh: Tuple[int, int],
) -> Optional[Dict[str, Any]]:
    """Return R_head (3x3), t_head (3,1), and head Euler angles (yaw/pitch/roll deg)."""
    w, h = int(image_wh[0]), int(image_wh[1])
    if landmarks_px is None or len(landmarks_px) <= max(MP_PNP_INDICES) or w <= 0 or h <= 0:
        return None

    pts_2d = np.asarray([landmarks_px[i, :2] for i in MP_PNP_INDICES], dtype=np.float64)
    K = _pinhole_intrinsics(w, h)
    dist = np.zeros((4, 1), dtype=np.float64)
    try:
        ok, rvec, tvec = cv2.solvePnP(
            _CANONICAL_MODEL_3D, pts_2d, K, dist, flags=cv2.SOLVEPNP_EPNP
        )
        if not ok:
            return None
        ok, rvec, tvec = cv2.solvePnP(
            _CANONICAL_MODEL_3D, pts_2d, K, dist, rvec, tvec, True, flags=cv2.SOLVEPNP_ITERATIVE
        )
        if not ok:
            return None
        R, _ = cv2.Rodrigues(rvec)
    except Exception:
        return None

    # Compute intuitive head yaw/pitch/roll in degrees:
    # Forward model vector is (0, 0, +1); in camera frame forward facing = (0, 0, -1).
    v_fwd = R @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
    v_right = R @ np.array([-1.0, 0.0, 0.0], dtype=np.float64)  # subject's right = -X_model
    xz = math.hypot(v_fwd[0], v_fwd[2])
    head_yaw_deg = math.degrees(math.atan2(-v_fwd[0], -v_fwd[2]))
    head_pitch_deg = math.degrees(-math.atan2(v_fwd[1], max(xz, 1e-9)))
    head_roll_deg = math.degrees(math.atan2(-v_right[1], max(abs(v_right[0]), 1e-6)))
    return {
        "R": R.astype(np.float64),
        "t": tvec.astype(np.float64),
        "rvec": rvec.astype(np.float64),
        "head_yaw_deg": float(head_yaw_deg),
        "head_pitch_deg": float(head_pitch_deg),
        "head_roll_deg": float(head_roll_deg),
    }


def world_gaze_from_eye_in_head(
    yaw_eye_rad: float,
    pitch_eye_rad: float,
    R_head: Optional[np.ndarray],
) -> Tuple[float, float, float, float]:
    """Compose eye-in-head rotation with R_head -> (dx_screen, dy_screen, yaw_world, pitch_world)."""
    cy = math.cos(yaw_eye_rad)
    sy = math.sin(yaw_eye_rad)
    cp = math.cos(pitch_eye_rad)
    sp = math.sin(pitch_eye_rad)
    v_model = np.asarray([-sy * cp, sp, cy * cp], dtype=np.float64)

    if R_head is None:
        v_cam = np.asarray([v_model[0], -v_model[1], -v_model[2]], dtype=np.float64)
    else:
        v_cam = R_head @ v_model

    nrm_xy = math.hypot(v_cam[0], v_cam[1])
    if nrm_xy < 1e-6:
        dx, dy = 0.0, 0.0
    else:
        dx = float(v_cam[0] / nrm_xy)
        dy = float(v_cam[1] / nrm_xy)

    xz = math.hypot(v_cam[0], v_cam[2])
    yaw_world = math.atan2(-v_cam[0], -v_cam[2])
    pitch_world = -math.atan2(v_cam[1], xz) if xz > 1e-9 else 0.0
    return dx, dy, float(yaw_world), float(pitch_world)


def screen_vector_from_world_angles(yaw_rad: float, pitch_rad: float) -> Tuple[float, float]:
    """Convert camera/world (yaw, pitch) radians directly into screen (dx, dy) projection."""
    cp = math.cos(pitch_rad)
    vx = -math.sin(yaw_rad) * cp
    vy = -math.sin(pitch_rad)
    return float(vx), float(vy)


# ---------------------------------------------------------------------------
# 4-State Constant-Velocity Kalman Smoother (Yaw, Pitch, YawRate, PitchRate)
# ---------------------------------------------------------------------------
class AngleKalman2D:
    """Saccade-preserving constant-velocity Kalman filter for 2D gaze angles."""

    def __init__(
        self,
        dt: float = 1.0 / 24.0,
        process_std: float = 0.85,
        meas_std: float = 0.05,
    ) -> None:
        self.dt = max(1e-4, float(dt))
        self.x = np.zeros((4, 1), dtype=np.float64)
        self.P = np.eye(4, dtype=np.float64)
        q = float(process_std) ** 2
        dt2 = self.dt ** 2
        dt3 = (self.dt ** 3) * 0.5
        dt4 = (self.dt ** 4) * 0.25
        self.Q = np.asarray(
            [
                [dt4, 0.0, dt3, 0.0],
                [0.0, dt4, 0.0, dt3],
                [dt3, 0.0, dt2, 0.0],
                [0.0, dt3, 0.0, dt2],
            ],
            dtype=np.float64,
        ) * q
        r = float(meas_std) ** 2
        self.R = np.asarray([[r, 0.0], [0.0, r]], dtype=np.float64)
        self._init = False

    def step(self, yaw_meas: float, pitch_meas: float, meas_scale: float = 1.0) -> Tuple[float, float]:
        if not self._init:
            self.x[0, 0] = float(yaw_meas)
            self.x[1, 0] = float(pitch_meas)
            self._init = True
            return float(yaw_meas), float(pitch_meas)

        dt = self.dt
        F = np.asarray(
            [
                [1.0, 0.0, dt, 0.0],
                [0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + self.Q

        H = np.asarray([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
        z = np.asarray([[float(yaw_meas)], [float(pitch_meas)]], dtype=np.float64)
        y = z - H @ self.x
        S = H @ self.P @ H.T + self.R * max(0.25, float(meas_scale))
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(4, dtype=np.float64) - K @ H) @ self.P
        return float(self.x[0, 0]), float(self.x[1, 0])


# ---------------------------------------------------------------------------
# Per-Eye Hybrid Metric Extraction (Iris Geometry + Blendshape Pitch + EAR)
# ---------------------------------------------------------------------------
def extract_eye_metrics(
    landmarks_px: np.ndarray,
    blendshapes: Dict[str, float],
    eye: str,
    blink_ear_threshold: float = 0.19,
) -> Dict[str, Any]:
    """Measure deterministic iris kinematics, EAR, blink, and hybrid eye-in-head gaze."""
    k = _EYE_KEYS[eye]
    iris = landmarks_px[k["iris"], :2].astype(np.float64)
    iris_ring = landmarks_px[list(k["iris_ring"]), :2].astype(np.float64)
    outer = landmarks_px[k["outer"], :2].astype(np.float64)
    inner = landmarks_px[k["inner"], :2].astype(np.float64)
    top_a = landmarks_px[k["top_a"], :2].astype(np.float64)
    top_b = landmarks_px[k["top_b"], :2].astype(np.float64)
    top_c = landmarks_px[k["top_c"], :2].astype(np.float64)
    bot_a = landmarks_px[k["bot_a"], :2].astype(np.float64)
    bot_b = landmarks_px[k["bot_b"], :2].astype(np.float64)
    bot_c = landmarks_px[k["bot_c"], :2].astype(np.float64)

    # Eye axis basis (canthus-to-canthus vector handles head roll cleanly!)
    # Ensure e_x always points toward image RIGHT (+X) so rh > 0 means iris toward image right.
    p_left_img, p_right_img = (outer, inner) if outer[0] <= inner[0] else (inner, outer)
    axis_vec = p_right_img - p_left_img
    eye_width = float(np.linalg.norm(axis_vec))
    eye_width_safe = max(eye_width, 1e-5)
    ex = axis_vec / eye_width_safe
    ey = np.asarray([-ex[1], ex[0]], dtype=np.float64)  # points downward in image coords (+Y)

    eye_center = 0.5 * (p_left_img + p_right_img)
    lid_mid = 0.5 * (top_c + bot_c)

    # Eye Aspect Ratio (Soukupova & Cech formula using 3 vertical pairs)
    v1 = float(np.linalg.norm(top_a - bot_a))
    v2 = float(np.linalg.norm(top_b - bot_b))
    v3 = float(np.linalg.norm(top_c - bot_c))
    ear = (v1 + v2 + v3) / (3.0 * eye_width_safe)

    # Iris radius (mean distance from iris center to the 4 cardinal iris rim points)
    iris_r = float(np.mean(np.linalg.norm(iris_ring - iris[None, :], axis=1)))
    iris_r = max(1.0, iris_r)
    iris_to_width = iris_r / eye_width_safe

    # Blendshape signals for this eye
    side_cap = "Right" if eye == "right" else "Left"
    bs_blink = float(blendshapes.get(f"eyeBlink{side_cap}", 0.0))
    bs_up = float(blendshapes.get(f"eyeLookUp{side_cap}", 0.0))
    bs_down = float(blendshapes.get(f"eyeLookDown{side_cap}", 0.0))
    bs_in = float(blendshapes.get(f"eyeLookIn{side_cap}", 0.0))
    bs_out = float(blendshapes.get(f"eyeLookOut{side_cap}", 0.0))
    bs_squint = float(blendshapes.get(f"eyeSquint{side_cap}", 0.0))
    bs_wide = float(blendshapes.get(f"eyeWide{side_cap}", 0.0))

    # Combined blink metric: blend EAR closure and ARKit eyeBlink
    ear_open_ref = max(blink_ear_threshold * 1.75, 0.30)
    ear_blink = float(np.clip((ear_open_ref - ear) / max(ear_open_ref - blink_ear_threshold * 0.55, 1e-4), 0.0, 1.0))
    blink = float(np.clip(0.55 * bs_blink + 0.45 * ear_blink, 0.0, 1.0))
    is_closed = bool(ear < blink_ear_threshold or bs_blink > 0.62)

    # Roll-compensated normalized iris displacement inside socket
    hw = 0.5 * eye_width_safe
    hv = max(0.5 * v3, 0.14 * hw, 1e-5)
    rel_iris = iris - eye_center
    rh = float(np.clip(np.dot(rel_iris, ex) / hw, -1.0, 1.0))
    rel_lid = iris - lid_mid
    rv = float(np.clip(np.dot(rel_lid, ey) / hv, -1.0, 1.0))

    # Horizontal yaw: deterministic measured iris offset
    # rh > 0 means iris moved toward image RIGHT = subject's LEFT = yaw < 0
    yaw_geom = -rh * MAX_EYE_YAW_RAD
    # Blendshape horizontal sign:
    # Right eye looking right (yaw > 0) = eyeLookOutRight; left eye looking right = eyeLookInLeft
    if eye == "right":
        bs_yaw = (bs_out - bs_in) * BS_YAW_GAIN_RAD
    else:
        bs_yaw = (bs_in - bs_out) * BS_YAW_GAIN_RAD

    # Vertical pitch: prefer ARKit blendshapes when available (lids follow vertical gaze!)
    pitch_geom = -rv * MAX_EYE_PITCH_RAD
    has_bs = (f"eyeLookUp{side_cap}" in blendshapes) or (f"eyeLookDown{side_cap}" in blendshapes)
    if has_bs:
        pitch_bs = (bs_up - bs_down) * BS_PITCH_GAIN_RAD
        # Small blend of geometric signal preserves high-frequency sub-pixel saccades
        pitch_rad = 0.80 * pitch_bs + 0.20 * pitch_geom
        yaw_rad = 0.82 * yaw_geom + 0.18 * bs_yaw
    else:
        pitch_rad = pitch_geom
        yaw_rad = yaw_geom

    # Confidence degrades gracefully during blink or tiny eye span (<14px)
    size_conf = float(np.clip((eye_width - 8.0) / 28.0, 0.15, 1.0))
    open_conf = float(np.clip(1.0 - blink * 0.9, 0.05, 1.0))
    confidence = float(size_conf * open_conf)

    return {
        "eye": eye,
        "iris_px": [float(iris[0]), float(iris[1])],
        "iris_radius_px": float(iris_r),
        "iris_to_width": float(iris_to_width),
        "eye_center_px": [float(eye_center[0]), float(eye_center[1])],
        "eye_width_px": float(eye_width),
        "ear": float(ear),
        "blink": float(blink),
        "is_closed": is_closed,
        "rh": float(rh),
        "rv": float(rv),
        "yaw_eye_rad": float(yaw_rad),
        "pitch_eye_rad": float(pitch_rad),
        "squint": float(bs_squint),
        "wide": float(bs_wide),
        "confidence": float(confidence),
    }


def extract_periocular_expressions(blendshapes: Dict[str, float]) -> Dict[str, float]:
    """Return normalized 0..1 periocular expression drivers from MediaPipe ARKit blendshapes."""
    def _g(name: str) -> float:
        return float(np.clip(blendshapes.get(name, 0.0), 0.0, 1.0))

    return {
        "blink_right": _g("eyeBlinkRight"),
        "blink_left": _g("eyeBlinkLeft"),
        "squint_right": _g("eyeSquintRight"),
        "squint_left": _g("eyeSquintLeft"),
        "wide_right": _g("eyeWideRight"),
        "wide_left": _g("eyeWideLeft"),
        "brow_down_right": _g("browDownRight"),
        "brow_down_left": _g("browDownLeft"),
        "brow_inner_up": _g("browInnerUp"),
        "brow_outer_up_right": _g("browOuterUpRight"),
        "brow_outer_up_left": _g("browOuterUpLeft"),
        "cheek_squint_right": _g("cheekSquintRight"),
        "cheek_squint_left": _g("cheekSquintLeft"),
        "nose_sneer": 0.5 * (_g("noseSneerRight") + _g("noseSneerLeft")),
        "mouth_smile": 0.5 * (_g("mouthSmileRight") + _g("mouthSmileLeft")),
    }


def detect_profile_occlusion(
    landmarks_px: np.ndarray,
    head_yaw_deg: float,
    right_eye: Optional[Dict[str, Any]],
    left_eye: Optional[Dict[str, Any]],
    yaw_threshold_deg: float = 36.0,
) -> Dict[str, Any]:
    """Classify frontal vs. side-profile pose and detect nose-occluded far eye.

    Sign convention:
    - head_yaw_deg > 0: subject turned to THEIR RIGHT (facing viewer's LEFT)
      -> subject's LEFT eye (image right) is NEAR; subject's RIGHT eye is FAR.
    - head_yaw_deg < 0: subject turned to THEIR LEFT (facing viewer's RIGHT)
      -> subject's RIGHT eye (image left) is NEAR; subject's LEFT eye is FAR.

    Cross-validates solvePnP head yaw against perspective eye-width foreshortening
    and MediaPipe 3D z-depth so near/far eye assignment stays reliable on 3/4 and
    steep 70-85 deg side profiles.
    """
    if right_eye is None or left_eye is None or landmarks_px is None or len(landmarks_px) < 478:
        return {
            "profile_mode": "frontal",
            "occluded_eye": None,
            "near_eye": None,
            "occlusion_strength": 0.0,
            "eyebrow_occluded": False,
        }

    r_ew = max(1.0, float(right_eye.get("eye_width_px", 1.0)))
    l_ew = max(1.0, float(left_eye.get("eye_width_px", 1.0)))
    abs_yaw = abs(float(head_yaw_deg))

    # MediaPipe 3D z: smaller (more negative) z = closer to camera
    r_z = float(landmarks_px[33, 2])
    l_z = float(landmarks_px[263, 2])
    nose_x = float(landmarks_px[6, 0])  # nasal bridge between eyes
    r_cx = float(right_eye["eye_center_px"][0])
    l_cx = float(left_eye["eye_center_px"][0])
    inter_eye = max(10.0, abs(l_cx - r_cx))

    # Eye-width foreshortening ratio
    if head_yaw_deg >= 0.0:
        cand_near, cand_far = "left", "right"
        far_ratio = r_ew / max(l_ew, 1.0)
        z_agrees = (r_z >= l_z - 0.05 * inter_eye)
        far_dist_nose = abs(r_cx - nose_x) / max(l_ew, 1.0)
    else:
        cand_near, cand_far = "right", "left"
        far_ratio = l_ew / max(r_ew, 1.0)
        z_agrees = (l_z >= r_z - 0.05 * inter_eye)
        far_dist_nose = abs(l_cx - nose_x) / max(r_ew, 1.0)

    # Trigger occlusion when head yaw exceeds threshold OR strong foreshortening + 3D turn agrees
    yaw_trigger = abs_yaw >= float(yaw_threshold_deg)
    ratio_trigger = (abs_yaw >= 26.0) and (far_ratio < 0.60) and z_agrees
    nose_trigger = (abs_yaw >= 30.0) and (far_dist_nose < 0.55) and z_agrees

    if yaw_trigger or ratio_trigger or nose_trigger:
        strength = float(np.clip(max(
            (abs_yaw - 30.0) / 22.0,
            (0.68 - far_ratio) / 0.35,
        ), 0.35, 1.0))
        return {
            "profile_mode": f"{cand_near}_near",
            "occluded_eye": cand_far,
            "near_eye": cand_near,
            "occlusion_strength": round(strength, 3),
            "eyebrow_occluded": bool(abs_yaw >= 50.0 or far_ratio < 0.45),
        }

    return {
        "profile_mode": "frontal",
        "occluded_eye": None,
        "near_eye": None,
        "occlusion_strength": 0.0,
        "eyebrow_occluded": False,
    }
