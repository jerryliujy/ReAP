"""Dataset paths and observation/action layout."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RolloutSource:
    name: str
    dataset_dir: Path
    normalization_file: Path
    split_files: dict[str, Path]
    cameras: tuple[str, ...]
    action_dim: int
    horizon: int
    action_format: str = "policy_actions"
