"""Labels, action normalization, and shared image preprocessing."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from .source import RolloutSource

IMAGE_SIZE = 224
IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)
ACTION_EPSILON = 1e-6


def progress_label(result: int, frame: int, length: int) -> float:
    return 0.0 if result == 1 else float(np.clip(frame / max(length - 1, 1), 0, 1))


def class_lambdas(results: np.ndarray) -> dict[str, float]:
    success = int(np.count_nonzero(results == 1))
    failure = int(np.count_nonzero(results == 0))
    if success == 0 or failure == 0:
        raise ValueError(f"Training split must contain both classes: success={success}, fail={failure}")
    n = success + failure
    return {
        "lambda_success": n / success,
        "lambda_fail": n / failure,
        "success_frames": success,
        "failure_frames": failure,
    }


def _stats(path: Path) -> dict:
    return json.loads(path.read_text())["norm_stats"]


def _normalize_actions(x: np.ndarray, stat: dict) -> np.ndarray:
    q01 = np.asarray(stat["q01"], np.float32)[: x.shape[-1]]
    q99 = np.asarray(stat["q99"], np.float32)[: x.shape[-1]]
    if q01.shape[-1] != x.shape[-1]:
        raise ValueError(f"Norm dimension {q01.shape[-1]} != input {x.shape[-1]}")
    scale = q99 - q01
    return np.where(
        scale < ACTION_EPSILON,
        0.0,
        (x - q01) / (scale + ACTION_EPSILON) * 2 - 1,
    ).astype(np.float32)


def _joint_actions(state: np.ndarray, future: np.ndarray) -> np.ndarray:
    direction = np.asarray([1, -1, -1, 1, 1, 1, 1, 1, -1, -1, 1, 1, 1, 1], np.float32)
    relative = np.asarray([1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 0], np.float32)
    grippers = [6, 13]
    gripper_open, gripper_closed, gripper_offset = 1.4910, -0.6213, 0.5476
    current = state.copy() * direction
    actions = future.copy() * direction
    # Convert gripper positions before forming relative joint actions.
    actions[:, grippers] = actions[:, grippers] * (gripper_open - gripper_closed) + gripper_closed - gripper_offset
    actions -= current[None] * relative[None]
    return actions


def _resize_pad(rgb: np.ndarray, size: int) -> np.ndarray:
    h, w = rgb.shape[:2]
    ratio = max(w / size, h / size)
    nh, nw = int(h / ratio), int(w / ratio)
    tensor = torch.from_numpy(rgb.copy()).permute(2, 0, 1).float()[None]
    resized = F.interpolate(tensor, size=(nh, nw), mode="bilinear", align_corners=False, antialias=True)[0]
    resized = resized.round().clamp(0, 255).to(torch.uint8).permute(1, 2, 0).numpy()

    out = np.zeros((size, size, 3), dtype=np.uint8)
    y, x = (size - nh) // 2, (size - nw) // 2
    out[y : y + nh, x : x + nw] = resized
    return out


def _augment(rgb: np.ndarray, wrist: bool) -> np.ndarray:
    """Apply image augmentation to the training split."""
    if not wrist:
        h, w = rgb.shape[:2]
        ch, cw = round(h * 0.95), round(w * 0.95)
        y = np.random.randint(0, h - ch + 1)
        x = np.random.randint(0, w - cw + 1)
        rgb = cv2.resize(rgb[y : y + ch, x : x + cw], (w, h))
        matrix = cv2.getRotationMatrix2D((w / 2, h / 2), np.random.uniform(-5.0, 5.0), 1)
        rgb = cv2.warpAffine(rgb, matrix, (w, h), borderMode=cv2.BORDER_REFLECT)
    if np.random.random() < 0.5:
        image = rgb.astype(np.float32) / 255.0
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        brightness = np.random.uniform(-0.3, 0.3)
        value = hsv[..., 2]
        value = value * (1 + brightness) if brightness < 0 else value * (1 - brightness) + brightness
        contrast = np.random.uniform(-0.4, 0.4)
        slope = np.tan((contrast + 1) * np.pi / 4)
        pivot = slope / (2 * (1 + slope))
        hsv[..., 2] = np.where(
            value < pivot,
            value / slope,
            np.where(value > 1 - pivot, value / slope + 1 - 1 / slope, slope * (value - 0.5) + 0.5),
        )
        hsv[..., 0] = (hsv[..., 0] + np.random.uniform(-36.0, 36.0)) % 360
        hsv[..., 1] = np.clip(hsv[..., 1] * (1.0 + np.random.uniform(-0.0, 0.0)), 0, 1)
        rgb = np.clip(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB) * 255.0, 0, 255).astype(np.uint8)
    return rgb


class ActionPreprocessor:
    """Single action transform shared by rollout training and online serving."""

    def __init__(self, data: RolloutSource):
        self.data = data
        self.stats = _stats(data.normalization_file)["actions"]
        if len(self.stats["q01"]) < data.action_dim:
            raise ValueError("Action norm stats are shorter than the native action dimension")

    def transform(self, raw_actions: np.ndarray, current_state: np.ndarray | None = None) -> np.ndarray:
        actions = np.asarray(raw_actions, np.float32)
        if actions.ndim != 2 or actions.shape != (self.data.horizon, self.data.action_dim):
            raise ValueError(f"Expected [{self.data.horizon},{self.data.action_dim}] actions; got {actions.shape}")
        if self.data.action_format == "joint_positions":
            if current_state is None:
                raise ValueError("Joint-position actions require the current state")
            state = np.asarray(current_state, np.float32)
            if state.shape != (self.data.action_dim,):
                raise ValueError(f"Expected current state [{self.data.action_dim}], got {state.shape}")
            actions = _joint_actions(state, actions)
        return _normalize_actions(actions, self.stats)


class ImagePreprocessor:
    """The exact same image path is used for training, evaluation and server."""

    def __init__(self, augmentation: bool = False):
        self.augmentation = augmentation

    def transform(self, rgb: np.ndarray, camera: str) -> np.ndarray:
        image = np.asarray(rgb)
        if image.ndim != 3 or image.shape[-1] != 3:
            raise ValueError(f"RGB image must be [H,W,3], got {image.shape}")
        if image.dtype != np.uint8:
            raise ValueError(f"RGB image dtype must be uint8, got {image.dtype}")
        image = _resize_pad(image, IMAGE_SIZE)
        if self.augmentation:
            image = _augment(image, wrist="wrist" in camera)
        image = image.astype(np.float32) / 255.0
        mean = np.asarray(IMAGE_MEAN, np.float32)
        std = np.asarray(IMAGE_STD, np.float32)
        return np.moveaxis((image - mean) / std, -1, 0).astype(np.float32)

    def cameras(self, images: dict[str, np.ndarray], names: tuple[str, ...]) -> np.ndarray:
        missing = set(names) - set(images)
        if missing:
            raise KeyError(f"Missing cameras: {sorted(missing)}")
        return np.stack([self.transform(images[name], name) for name in names])
