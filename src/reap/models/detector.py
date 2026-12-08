"""Frozen DINO features, learned observation latents, and risk detector."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from ..data.preprocessing import IMAGE_MEAN, IMAGE_STD
from .attention import CrossAttention
from .initialization import initialize_parameters


class ObservationEncoder(nn.Module):
    def __init__(self, model_config: dict, backbone_dir: Path):
        super().__init__()
        from transformers import Dinov2Model

        self.model_config = model_config
        self.dino = Dinov2Model.from_pretrained(str(backbone_dir), local_files_only=True)
        self.dino.requires_grad_(False)
        self.dino.eval()
        width = self.dino.config.hidden_size
        if width != int(model_config["backbone"]["width"]):
            raise ValueError(f"Expected DINO width={model_config['backbone']['width']}; got {width}")
        self.input = nn.Linear(width, width)
        self.camera = nn.Embedding(int(model_config["encoder"]["camera_slots"]), width)
        self.latents = nn.Parameter(
            torch.randn(1, int(model_config["encoder"]["latent_tokens"]), width)
            * float(model_config["encoder"]["latent_init_std"])
        )
        self.cross = nn.ModuleList(
            [CrossAttention(width, model_config["attention"]) for _ in range(int(model_config["encoder"]["layers"]))]
        )
        self.safety_cls = nn.Parameter(torch.randn(1, 1, width) * float(model_config["encoder"]["latent_init_std"]))
        self.readout = CrossAttention(width, model_config["attention"])

    def train(self, mode: bool = True):
        super().train(mode)
        self.dino.eval()
        return self

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        b, cameras, channels, height, width = images.shape
        if cameras < self.camera.num_embeddings:
            mean = images.new_tensor(IMAGE_MEAN)
            std = images.new_tensor(IMAGE_STD)
            padding = (-mean / std)[None, None, :, None, None].expand(
                b, self.camera.num_embeddings - cameras, channels, height, width
            )
            images = torch.cat([images, padding], dim=1)
            cameras = self.camera.num_embeddings
        with (
            torch.no_grad(),
            torch.autocast(
                device_type=images.device.type,
                dtype=torch.bfloat16,
                enabled=images.device.type == "cuda" and self.model_config["backbone"]["precision"] == "bf16",
            ),
        ):
            patches = self.dino(pixel_values=images.reshape(b * cameras, channels, height, width)).last_hidden_state[
                :, 1:
            ]
        patches = patches.float().reshape(b, cameras, -1, self.dino.config.hidden_size)
        tokens = self.input(patches)
        camera_ids = torch.arange(cameras, device=images.device)
        tokens = tokens + self.camera(camera_ids)[None, :, None, :]
        tokens = tokens.reshape(b, -1, self.dino.config.hidden_size)
        z = self.latents.expand(b, -1, -1)
        for layer in self.cross:
            z = layer(z, tokens)
        return z


class Detector(nn.Module):
    def __init__(self, model_config: dict, backbone_dir: Path):
        super().__init__()
        self.encoder = ObservationEncoder(model_config, backbone_dir)
        state_dim = int(model_config["representation"]["dimension"])
        head_hidden = int(model_config["head"]["hidden_dim"])
        self.proj = nn.Linear(int(model_config["backbone"]["width"]), state_dim)
        self.head = nn.Sequential(
            nn.Linear(state_dim, head_hidden),
            nn.GELU(approximate=str(model_config["attention"]["gelu_approximation"])),
            nn.Linear(head_hidden, 1),
        )
        self.apply(initialize_parameters)

    def state(self, latents: torch.Tensor) -> torch.Tensor:
        return self.proj(latents.mean(dim=1))

    def predictor_state(self, latents: torch.Tensor) -> torch.Tensor:
        query = self.encoder.safety_cls.expand(latents.shape[0], -1, -1)
        return self.proj(self.encoder.readout(query, latents)[:, 0])

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        latents = self.encoder(image)
        state = self.state(latents)
        logits = self.head(state).squeeze(-1)
        return logits, state, latents
