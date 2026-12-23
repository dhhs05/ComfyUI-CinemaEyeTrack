# -*- coding: utf-8 -*-
"""Self-contained MIT L2CS-Net Gaze360 neural fallback engine.

Reference: Abdelrahman et al., "L2CS-Net: Fine-Grained Gaze Estimation in
Unconstrained Environments" (2022), MIT License.

Loads `L2CSNet_gaze360.pkl` directly from ComfyUI's `models/gaze/` folder
with zero extra pip dependencies (uses PyTorch + torchvision already present
in ComfyUI). Decodes `head_a` -> yaw and `head_b` -> pitch directly (fixing
the upstream variable-naming swap).

Sign convention (matches engine_mediapipe):
- yaw_rad   > 0 : subject looking to THEIR RIGHT (viewer's LEFT)
- pitch_rad > 0 : subject looking UP
"""
from __future__ import annotations

import logging
import math
import os
import threading
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision

logger = logging.getLogger("CinemaEyeTrack.L2CS")

NUM_BINS = 90
_MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
_STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)


class L2CSResNet(nn.Module):
    """Exact ResNet50 L2CS-Net architecture matching `L2CSNet_gaze360.pkl`."""

    def __init__(self, block, layers: List[int], num_bins: int = NUM_BINS) -> None:
        super().__init__()
        self.inplanes = 64
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc_yaw_gaze = nn.Linear(512 * block.expansion, num_bins)
        self.fc_pitch_gaze = nn.Linear(512 * block.expansion, num_bins)
        # Vestigial upstream head preserved for strict=True checkpoint compatibility
        self.fc_finetune = nn.Linear(512 * block.expansion + 3, 3)

    def _make_layer(self, block, planes: int, blocks: int, stride: int = 1) -> nn.Sequential:
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * block.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion),
            )
        layers = [block(self.inplanes, planes, stride, downsample)]
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x).flatten(1)
        return self.fc_yaw_gaze(x), self.fc_pitch_gaze(x)


def resolve_l2cs_weights_path() -> Optional[str]:
    candidates: List[str] = []
    env_override = os.environ.get("CINEMA_EYETRACK_L2CS_WEIGHTS", "").strip()
    if env_override:
        candidates.append(env_override)
    try:
        import folder_paths  # type: ignore
        if hasattr(folder_paths, "models_dir"):
            candidates.append(os.path.join(folder_paths.models_dir, "gaze", "L2CSNet_gaze360.pkl"))
    except Exception:
        pass
    models_root = os.environ.get("COMFYUI_MODELS_DIR", "").strip()
    if models_root:
        candidates.append(os.path.join(models_root, "gaze", "L2CSNet_gaze360.pkl"))
    pkg_dir = os.path.dirname(os.path.abspath(__file__))
    candidates.extend([
        os.path.join(pkg_dir, "models", "gaze", "L2CSNet_gaze360.pkl"),
        os.path.abspath(os.path.join(pkg_dir, "..", "..", "models", "gaze", "L2CSNet_gaze360.pkl")),
    ])
    for path in candidates:
        if path and os.path.isfile(path) and os.path.getsize(path) > 1_000_000:
            return path
    return None


_L2CS_LOCK = threading.Lock()
_L2CS_MODEL: Optional[L2CSResNet] = None
_L2CS_DEVICE: Optional[torch.device] = None
_L2CS_IDX: Optional[torch.Tensor] = None
_L2CS_ON_GPU: bool = False
_L2CS_STATUS: str = "uninitialized"


def _ensure_model(move_to_gpu: bool = True) -> bool:
    global _L2CS_MODEL, _L2CS_DEVICE, _L2CS_IDX, _L2CS_ON_GPU, _L2CS_STATUS
    if _L2CS_MODEL is not None:
        if move_to_gpu and not _L2CS_ON_GPU and torch.cuda.is_available():
            try:
                dev = torch.device("cuda")
                _L2CS_MODEL.to(dev)
                _L2CS_DEVICE = dev
                _L2CS_IDX = torch.arange(NUM_BINS, dtype=torch.float32, device=dev)
                _L2CS_ON_GPU = True
                _L2CS_STATUS = "ready:cuda"
            except Exception as exc:
                logger.warning("[CinemaEyeTrack] L2CS move to CUDA failed (%s), staying on CPU", exc)
        return True
    if _L2CS_STATUS == "failed":
        return False

    wpath = resolve_l2cs_weights_path()
    if wpath is None:
        _L2CS_STATUS = "missing_weights"
        return False

    try:
        device = torch.device("cuda" if (move_to_gpu and torch.cuda.is_available()) else "cpu")
        model = L2CSResNet(torchvision.models.resnet.Bottleneck, [3, 4, 6, 3], NUM_BINS)
        state = torch.load(wpath, map_location="cpu", weights_only=False)
        if isinstance(state, nn.Module):
            state = state.state_dict()
        elif isinstance(state, dict) and "model_state" in state:
            state = state["model_state"]
        elif isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        model.load_state_dict(state, strict=True)
        model.to(device).eval()

        _L2CS_MODEL = model
        _L2CS_DEVICE = device
        _L2CS_IDX = torch.arange(NUM_BINS, dtype=torch.float32, device=device)
        _L2CS_ON_GPU = (device.type == "cuda")
        _L2CS_STATUS = f"ready:{device.type}"
        logger.info("[CinemaEyeTrack] L2CS-Net Gaze360 loaded on %s (%s)", device, wpath)
        return True
    except Exception as exc:
        logger.warning("[CinemaEyeTrack] Failed to initialize L2CS-Net: %s", exc)
        _L2CS_STATUS = "failed"
        return False


def offload_l2cs_to_cpu() -> bool:
    """Move L2CS-Net weights back to CPU RAM after tracking so 0 MB CUDA VRAM stays pinned idle."""
    global _L2CS_DEVICE, _L2CS_IDX, _L2CS_ON_GPU, _L2CS_STATUS
    with _L2CS_LOCK:
        if _L2CS_MODEL is None or not _L2CS_ON_GPU:
            return False
        try:
            cpu_dev = torch.device("cpu")
            _L2CS_MODEL.to(cpu_dev)
            _L2CS_DEVICE = cpu_dev
            _L2CS_IDX = torch.arange(NUM_BINS, dtype=torch.float32, device=cpu_dev)
            _L2CS_ON_GPU = False
            _L2CS_STATUS = "ready:cpu_offloaded"
        except Exception as exc:
            logger.warning("[CinemaEyeTrack] L2CS CPU offload warning: %s", exc)
            return False
    try:
        import sys
        mm = sys.modules.get("comfy.model_management")
        if mm is not None and hasattr(mm, "soft_empty_cache"):
            mm.soft_empty_cache()
    except Exception:
        pass
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
    return True


def unload_l2cs() -> bool:
    """Fully release L2CS-Net from both VRAM and CPU RAM."""
    global _L2CS_MODEL, _L2CS_DEVICE, _L2CS_IDX, _L2CS_ON_GPU, _L2CS_STATUS
    with _L2CS_LOCK:
        if _L2CS_MODEL is None:
            return False
        _L2CS_MODEL = None
        _L2CS_DEVICE = None
        _L2CS_IDX = None
        _L2CS_ON_GPU = False
        _L2CS_STATUS = "uninitialized"
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
    return True


def get_l2cs_status() -> Dict[str, Any]:
    wpath = resolve_l2cs_weights_path()
    return {
        "available": wpath is not None,
        "status": _L2CS_STATUS if _L2CS_MODEL is not None else ("weights_ready" if wpath else "missing_weights"),
        "weights_path": wpath,
        "license": "MIT (Commercial-Safe)",
    }


def predict_l2cs_gaze(
    rgb_u8: np.ndarray,
    face_bbox: Tuple[int, int, int, int],
) -> Optional[Dict[str, float]]:
    """Predict world/camera-frame (yaw_rad, pitch_rad, confidence) on a detected face crop."""
    with _L2CS_LOCK:
        if not _ensure_model() or _L2CS_MODEL is None or _L2CS_DEVICE is None or _L2CS_IDX is None:
            return None

        h, w = int(rgb_u8.shape[0]), int(rgb_u8.shape[1])
        x1, y1, x2, y2 = [int(v) for v in face_bbox]
        bw = max(16, x2 - x1)
        bh = max(16, y2 - y1)
        # Pad 15% around MediaPipe face tight box to match Gaze360 training framing
        pad_x = int(round(bw * 0.15))
        pad_y = int(round(bh * 0.15))
        cx1 = max(0, x1 - pad_x)
        cy1 = max(0, y1 - pad_y)
        cx2 = min(w, x2 + pad_x)
        cy2 = min(h, y2 + pad_y)
        if cx2 - cx1 < 24 or cy2 - cy1 < 24:
            return None

        crop = cv2.resize(rgb_u8[cy1:cy2, cx1:cx2], (448, 448), interpolation=cv2.INTER_LINEAR)
        arr = (crop.astype(np.float32) / 255.0 - _MEAN) / _STD
        ten = torch.from_numpy(arr.transpose(2, 0, 1))[None, ...].to(_L2CS_DEVICE)

        with torch.inference_mode():
            yaw_logits, pitch_logits = _L2CS_MODEL(ten)
            yaw_p = torch.softmax(yaw_logits, dim=1)
            pitch_p = torch.softmax(pitch_logits, dim=1)

            yaw_deg = float((torch.sum(yaw_p * _L2CS_IDX, dim=1) * 4.0 - 180.0).item())
            pitch_deg = float((torch.sum(pitch_p * _L2CS_IDX, dim=1) * 4.0 - 180.0).item())

            # Entropy-derived confidence (sharper distribution => higher confidence)
            max_ent = math.log(NUM_BINS)
            y_ent = float(-(yaw_p * torch.log(yaw_p.clamp_min(1e-8))).sum(dim=1).item())
            p_ent = float(-(pitch_p * torch.log(pitch_p.clamp_min(1e-8))).sum(dim=1).item())
            conf = float(np.clip(1.0 - 0.5 * (y_ent + p_ent) / max_ent, 0.05, 1.0))

    return {
        "yaw_world_rad": math.radians(yaw_deg),
        "pitch_world_rad": math.radians(pitch_deg),
        "yaw_world_deg": yaw_deg,
        "pitch_world_deg": pitch_deg,
        "confidence": conf,
    }
