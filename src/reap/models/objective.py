"""Class-balanced risk classification objective."""

from __future__ import annotations

import torch
from torch.nn import functional as F


def balanced_bce(logits: torch.Tensor, labels: torch.Tensor, results: torch.Tensor, lambdas: dict) -> torch.Tensor:
    weights = torch.where(results == 1, lambdas["lambda_success"], lambdas["lambda_fail"])
    return (weights * F.binary_cross_entropy_with_logits(logits, labels, reduction="none")).mean()
