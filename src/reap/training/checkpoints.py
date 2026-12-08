"""Training options and resumable checkpoints."""

from __future__ import annotations

import os
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from ..models import load_trainable_state, trainable_state
from ..run import Run


@dataclass(frozen=True)
class TrainOptions:
    run: Run
    seed: int
    steps: int
    batch_size: int
    accum: int
    workers: int
    save_every: int
    device: str
    augmentation: bool
    detector_checkpoint: Path | None
    resume: Path | None

    @property
    def stage(self) -> str:
        return self.run.stage

    @property
    def root(self) -> Path:
        return self.run.run_dir(self.seed)

    @property
    def stage_dir(self) -> Path:
        return self.root / self.stage


class Checkpoints:
    def __init__(self, options: TrainOptions):
        self.options = options

    def save(self, path: Path, model, optimizer, step: int, lambdas: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "dataset": self.options.run.data.name,
            "stage": self.options.stage,
            "seed": self.options.seed,
            "model": trainable_state(model),
            "optimizer": optimizer.state_dict(),
            "step": step,
            "lambdas": lambdas,
            "augmentation": self.options.augmentation,
            "torch_rng": torch.get_rng_state(),
            "numpy_rng": np.random.get_state(),
            "python_rng": random.getstate(),
        }
        if self.options.stage == "predictor":
            payload["detector"] = {
                "parameters": asdict(self.options.run.detector_parameters),
                "checkpoint": str(self.options.detector_checkpoint or self.options.run.detector_checkpoint),
            }
        if torch.cuda.is_available():
            payload["cuda_rng"] = torch.cuda.get_rng_state_all()
        tmp = path.with_suffix(".tmp")
        torch.save(payload, tmp)
        os.replace(tmp, path)

    def load(self, path: Path, model, optimizer=None) -> dict:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        return self.restore(payload, model, optimizer)

    def restore(self, payload: dict, model, optimizer=None) -> dict:
        load_trainable_state(model, payload["model"])
        if optimizer is not None:
            optimizer.load_state_dict(payload["optimizer"])
            torch.set_rng_state(payload["torch_rng"])
            np.random.set_state(payload["numpy_rng"])
            random.setstate(payload["python_rng"])
            if torch.cuda.is_available() and "cuda_rng" in payload:
                torch.cuda.set_rng_state_all(payload["cuda_rng"])
        return payload
