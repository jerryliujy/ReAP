"""Inference bundle shared by evaluation and server."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from ..data import ActionPreprocessor, ImagePreprocessor
from ..models import Detector, Predictor
from ..models.artifacts import load_checkpoint
from ..run import Run


@dataclass(frozen=True)
class RiskScores:
    detector: float
    predictor: float


class ModelBundle:
    def __init__(self, run: Run, detector_path: Path, predictor_path: Path, device: str = "cuda"):
        self.data = run.data
        self.device = torch.device(device)
        self.images = ImagePreprocessor(augmentation=False)
        self.actions = ActionPreprocessor(run.data)
        self.detector = Detector(run.detector_parameters.model, run.backbone_dir)
        load_checkpoint(self.detector, detector_path)
        self.predictor = Predictor(self.detector, run.model, run.data)
        load_checkpoint(self.predictor, predictor_path)
        self.detector.to(self.device).eval()
        self.predictor.to(self.device).eval()

    @torch.inference_mode()
    def score_tensors(self, images: torch.Tensor, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        detector_logits, current, latents = self.detector(images)
        predictor_logits = self.predictor.score_from_encoded(current, latents, actions)
        return detector_logits.sigmoid(), predictor_logits.sigmoid()

    def score(
        self, raw_images: dict[str, np.ndarray], raw_actions: np.ndarray, current_state: np.ndarray | None = None
    ) -> RiskScores:
        image = self.images.cameras(raw_images, self.data.cameras)
        action = self.actions.transform(raw_actions, current_state)
        image_tensor = torch.from_numpy(image[None]).to(self.device)
        action_tensor = torch.from_numpy(action[None]).to(self.device)
        detector, predictor = self.score_tensors(image_tensor, action_tensor)
        return RiskScores(float(detector.item()), float(predictor.item()))
