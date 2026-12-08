"""Serialization of trainable parameters while keeping DINO external."""

from __future__ import annotations

from torch import nn

from .detector import Detector


def trainable_state(module: nn.Module) -> dict:
    """Detector saves its learned head; predictor saves only its own trainable subtree."""
    skip = "encoder.dino." if isinstance(module, Detector) else "detector."
    return {k: v.detach().cpu() for k, v in module.state_dict().items() if not k.startswith(skip)}


def load_trainable_state(module: nn.Module, state: dict) -> None:
    missing, unexpected = module.load_state_dict(state, strict=False)
    skip = "encoder.dino." if isinstance(module, Detector) else "detector."
    if unexpected or any(not k.startswith(skip) for k in missing):
        raise ValueError(f"Checkpoint mismatch: missing={missing[:10]}, unexpected={unexpected[:10]}")
