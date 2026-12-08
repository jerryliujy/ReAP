"""Reusable residual cross-attention block."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class CrossAttention(nn.Module):
    def __init__(self, width: int, config: dict):
        super().__init__()
        self.heads = int(config["heads"])
        if width % self.heads:
            raise ValueError("Attention width must be divisible by the head count")
        self.q = nn.Linear(width, width)
        self.k = nn.Linear(width, width)
        self.v = nn.Linear(width, width)
        self.out = nn.Linear(width, width)
        self.norm_q = nn.LayerNorm(width, eps=float(config["layer_norm_epsilon"]))
        self.norm_kv = nn.LayerNorm(width, eps=float(config["layer_norm_epsilon"]))
        self.norm_ff = nn.LayerNorm(width, eps=float(config["layer_norm_epsilon"]))
        self.ff = nn.Sequential(
            nn.Linear(width, int(config["ff_multiplier"]) * width),
            nn.GELU(approximate=str(config["gelu_approximation"])),
            nn.Linear(int(config["ff_multiplier"]) * width, width),
        )

    def forward(self, query: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        b, nq, d = query.shape
        nk = memory.shape[1]
        q = self.q(self.norm_q(query)).reshape(b, nq, self.heads, -1).transpose(1, 2)
        kv = self.norm_kv(memory)
        k = self.k(kv).reshape(b, nk, self.heads, -1).transpose(1, 2)
        v = self.v(kv).reshape(b, nk, self.heads, -1).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v)
        y = y.transpose(1, 2).reshape(b, nq, d)
        x = query + self.out(y)
        return x + self.ff(self.norm_ff(x))
