"""Action-conditioned prediction in detector-state space."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from ..data.source import RolloutSource
from .attention import CrossAttention
from .detector import Detector
from .initialization import initialize_parameters


class Predictor(nn.Module):
    def __init__(self, detector: Detector, model_config: dict, data: RolloutSource):
        super().__init__()
        self.detector = detector
        self.detector.requires_grad_(False)
        self.detector.eval()
        self.horizon = data.horizon
        width = detector.proj.out_features
        hidden = int(model_config["transition"]["hidden_dim"])
        self.action = nn.Linear(data.action_dim, width)
        self.position = nn.Embedding(data.horizon, width)
        self.cross = nn.ModuleList(
            [
                CrossAttention(width, model_config["attention"])
                for _ in range(int(model_config["action_encoder"]["layers"]))
            ]
        )
        self.transition = nn.Sequential(
            nn.Linear(width * 3, hidden),
            nn.GELU(approximate=str(model_config["attention"]["gelu_approximation"])),
            nn.Linear(hidden, width),
        )
        self.apply(initialize_parameters)

    def train(self, mode: bool = True):
        super().train(mode)
        self.detector.eval()
        return self

    def predict_state(self, current: torch.Tensor, latents: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Predict the next detector state from observation latents and actions."""
        if actions.ndim != 3 or actions.shape[1:] != (self.horizon, self.action.in_features):
            raise ValueError(
                f"Expected actions [B,{self.horizon},{self.action.in_features}], got {tuple(actions.shape)}"
            )
        memory = self.detector.proj(latents)
        query = self.action(actions) + self.position(torch.arange(self.horizon, device=actions.device))[None]
        attended = query
        for layer in self.cross:
            attended = layer(attended, memory)
        fused = torch.cat([current, query.mean(dim=1), attended.mean(dim=1)], dim=-1)
        return current + self.transition(fused)

    def score_from_encoded(self, current: torch.Tensor, latents: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        current = self.detector.predictor_state(latents)
        return self.detector.head(self.predict_state(current, latents, actions)).squeeze(-1)

    def score(self, image: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            _, current, latents = self.detector(image)
        return self.score_from_encoded(current, latents, actions)

    def forward(
        self, image: torch.Tensor, actions: torch.Tensor, future_image: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            _, current, latents = self.detector(image)
            _, _, future_latents = self.detector(future_image)
            current = self.detector.predictor_state(latents)
            future = self.detector.predictor_state(future_latents)
        predicted = self.predict_state(current, latents, actions)
        return self.detector.head(predicted).squeeze(-1), F.mse_loss(predicted, future)
