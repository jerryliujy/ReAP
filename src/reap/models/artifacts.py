"""Load learned model parameters from a checkpoint."""

from pathlib import Path

import torch

from .state import load_trainable_state


def load_checkpoint(model, path: Path) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    load_trainable_state(model, payload["model"])
    return payload
