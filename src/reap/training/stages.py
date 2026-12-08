"""Stage-specific model construction and losses.

The trainer owns scheduling, optimization, and persistence. A stage owns only
what differs between detector and predictor training.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch
from torch import nn

from ..models import Detector, Predictor, balanced_bce
from ..models.artifacts import load_checkpoint
from .checkpoints import TrainOptions


@dataclass(frozen=True)
class BuiltStage:
    model: nn.Module
    lambdas: dict[str, float]


class TrainingStage(ABC):
    @abstractmethod
    def build(self, options: TrainOptions, audit: dict) -> BuiltStage:
        """Create a model and resolve its training-only class weights."""

    @abstractmethod
    def loss(
        self, model: nn.Module, batch: dict, device: torch.device, lambdas: dict[str, float]
    ) -> tuple[torch.Tensor, float, float]:
        """Return total loss, detached feature MSE, and detached BCE."""


class DetectorStage(TrainingStage):
    def build(self, options: TrainOptions, audit: dict) -> BuiltStage:
        run = options.run
        model = Detector(run.model, run.backbone_dir)
        return BuiltStage(model, audit["class_lambdas"]["detector"])

    def loss(
        self, model: Detector, batch: dict, device: torch.device, lambdas: dict[str, float]
    ) -> tuple[torch.Tensor, float, float]:
        image = batch["image"].to(device, non_blocking=True)
        label = batch["label"].to(device, non_blocking=True)
        result = batch["result"].to(device, non_blocking=True)
        logits, _, _ = model(image)
        bce = balanced_bce(logits, label, result, lambdas)
        return bce, 0.0, float(bce.detach())


class PredictorStage(TrainingStage):
    def __init__(self, training: dict):
        self.training = training

    def build(self, options: TrainOptions, audit: dict) -> BuiltStage:
        run = options.run
        detector = Detector(run.detector_parameters.model, run.backbone_dir)
        path = options.detector_checkpoint or run.detector_checkpoint
        payload = load_checkpoint(detector, path)
        predictor = Predictor(detector, run.model, run.data)
        return BuiltStage(predictor, payload["lambdas"])

    def loss(
        self, model: Predictor, batch: dict, device: torch.device, lambdas: dict[str, float]
    ) -> tuple[torch.Tensor, float, float]:
        image = batch["image"].to(device, non_blocking=True)
        actions = batch["actions"].to(device, non_blocking=True)
        future_image = batch["future_image"].to(device, non_blocking=True)
        future_label = batch["future_label"].to(device, non_blocking=True)
        result = batch["result"].to(device, non_blocking=True)
        logits, mse = model(image, actions, future_image)
        bce = balanced_bce(logits, future_label, result, lambdas)
        total = float(self.training["loss"]["feature_weight"]) * mse + float(self.training["loss"]["risk_weight"]) * bce
        return total, float(mse.detach()), float(bce.detach())


def stage_for(name: str, training: dict) -> TrainingStage:
    if name == "detector":
        return DetectorStage()
    if name == "predictor":
        return PredictorStage(training)
    raise ValueError(f"Unknown training stage: {name}")
