"""Initialization of learned linear and embedding parameters."""

import math

from torch import nn


def initialize_parameters(module: nn.Module) -> None:
    if isinstance(module, nn.Linear) and module.weight.requires_grad:
        std = 1.0 / math.sqrt(module.in_features) / 0.8796256610342398
        nn.init.trunc_normal_(module.weight, std=std, a=-2 * std, b=2 * std)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding) and module.weight.requires_grad:
        nn.init.normal_(module.weight, std=1.0 / math.sqrt(module.embedding_dim))
