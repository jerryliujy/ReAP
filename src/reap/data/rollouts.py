"""LeRobot-v3 rollout dataset and split audit."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset

from .preprocessing import ActionPreprocessor, ImagePreprocessor, class_lambdas, progress_label
from .source import RolloutSource
from .video import VideoReader

if TYPE_CHECKING:
    from ..run import Run


class Rollouts(Dataset):
    def __init__(
        self,
        data: RolloutSource,
        split: str,
        stage: str,
        augmentation: bool = False,
        include_future_image: bool = True,
    ):
        self.data, self.split, self.stage = data, split, stage
        self.include_future_image = include_future_image
        self.images = ImagePreprocessor(augmentation and split == "train")
        self.actions = ActionPreprocessor(data)
        index_path = data.split_files[split]
        self.info = json.loads((data.dataset_dir / "meta/info.json").read_text())
        self.video = VideoReader(data, self.info)
        episode_ids = json.loads(index_path.read_text())
        ids = set(episode_ids)
        if len(ids) != len(episode_ids):
            raise ValueError(f"Duplicate episode indices in {split}: {index_path}")
        self.episodes = {}
        self._shard_offsets = {}
        for path in sorted((data.dataset_dir / "meta/episodes").rglob("*.parquet")):
            cols = ["episode_index", "length", "dataset_from_index", "data/chunk_index", "data/file_index"]
            for camera in data.cameras:
                key = f"videos/observation.images.{camera}"
                cols += [f"{key}/chunk_index", f"{key}/file_index", f"{key}/from_timestamp"]
            table = pq.read_table(path, columns=cols)
            for row in table.to_pylist():
                key = (row["data/chunk_index"], row["data/file_index"])
                self._shard_offsets[key] = min(
                    int(row["dataset_from_index"]), self._shard_offsets.get(key, int(row["dataset_from_index"]))
                )
                if row["episode_index"] in ids:
                    self.episodes[int(row["episode_index"])] = row
        if set(self.episodes) != ids:
            raise ValueError(f"Split has missing episodes: {sorted(ids - set(self.episodes))[:10]}")
        self._shards: dict[tuple[int, int], dict] = {}
        self.samples = [(ep, t) for ep, row in self.episodes.items() for t in range(int(row["length"]))]
        if not self.samples:
            raise ValueError("No usable samples")

    def __len__(self):
        return len(self.samples)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["video"] = VideoReader(self.data, self.info)
        state["_shards"] = {}
        return state

    def _base(self, row: dict) -> int:
        key = (row["data/chunk_index"], row["data/file_index"])
        return int(row["dataset_from_index"]) - self._shard_offsets[key]

    def _shard(self, row: dict) -> dict:
        key = (row["data/chunk_index"], row["data/file_index"])
        if key not in self._shards:
            path = self.data.dataset_dir / self.info["data_path"].format(chunk_index=key[0], file_index=key[1])
            columns = ["observation.state", "action", "result"]
            table = pq.read_table(path, columns=columns)
            self._shards[key] = {name: table[name].to_pylist() for name in columns}
        return self._shards[key]

    def _frame(self, row: dict, t: int, camera: str) -> np.ndarray:
        return self.images.transform(self.video.read(row, t, camera), camera)

    def __getitem__(self, idx: int) -> dict:
        ep, t = self.samples[idx]
        row = self.episodes[ep]
        shard = self._shard(row)
        base = self._base(row)
        length = int(row["length"])
        result = int(shard["result"][base + t])
        sample = {
            "image": np.stack([self._frame(row, t, c) for c in self.data.cameras]),
            "label": np.float32(progress_label(result, t, length)),
            "result": np.int64(result),
            "episode": np.int64(ep),
            "frame": np.int64(t),
            "episode_length": np.int64(length),
        }
        if self.stage == "predictor":
            h = self.data.horizon
            if self.include_future_image:
                sample["future_image"] = np.stack(
                    [self._frame(row, min(t + h, length - 1), c) for c in self.data.cameras]
                )
            sample["future_label"] = np.float32(progress_label(result, min(t + h, length - 1), length))
            if self.data.action_format == "joint_positions":
                state = np.asarray(shard["observation.state"][base + t], np.float32)
                future = np.asarray(
                    [shard["observation.state"][base + min(t + offset, length - 1)] for offset in range(1, h + 1)],
                    np.float32,
                )
                actions = future
            else:
                actions = np.asarray(
                    [shard["action"][base + min(t + offset, length - 1)] for offset in range(h)],
                    np.float32,
                )
            sample["actions"] = self.actions.transform(
                actions, state if self.data.action_format == "joint_positions" else None
            )
        return sample

    def training_lambdas(self, sample_count: int, seed: int = 0) -> dict[str, float]:
        if self.split != "train":
            raise ValueError("Class weights must use train split only")
        results = []
        for row in self.episodes.values():
            shard = self._shard(row)
            base = self._base(row)
            n = int(row["length"])
            results.extend(shard["result"][base : base + n])
        generator = torch.Generator().manual_seed(seed)
        torch.empty((), dtype=torch.int64).random_(generator=generator)
        indices = torch.randperm(len(results), generator=generator).numpy()
        indices = indices[:sample_count]
        return class_lambdas(np.asarray(results)[indices])


class DataModule:
    """Construct datasets and class weights for one training configuration."""

    def __init__(self, run: Run):
        self.run = run
        self._ids = {}
        for split in ("train", "calibration"):
            path = run.data.split_files[split]
            episode_ids = json.loads(path.read_text())
            ids = set(episode_ids)
            if len(ids) != len(episode_ids):
                raise ValueError(f"Duplicate episode indices in {split}: {path}")
            self._ids[split] = ids
        overlap = self._ids["train"] & self._ids["calibration"]
        if overlap:
            raise ValueError(f"Episode leakage between train/calibration: {sorted(overlap)[:10]}")

    def dataset(self, split: str, stage: str, *, augmentation: bool = False, future_image: bool = True) -> Rollouts:
        return Rollouts(self.run.data, split, stage, augmentation, future_image)

    def class_lambdas(self, stage: str, seed: int = 0) -> dict[str, float]:
        configured = self.run.class_weights
        if configured is not None:
            return {key: float(value) for key, value in configured.items()}
        sample_count = int(self.run.class_weight_samples)
        return self.dataset("train", stage).training_lambdas(sample_count, seed)

    def audit(self, seed: int = 0) -> dict:
        return {
            "dataset": self.run.data.name,
            "horizon": self.run.data.horizon,
            "episodes": {split: len(ids) for split, ids in self._ids.items()},
            "class_lambdas": {stage: self.class_lambdas(stage, seed) for stage in ("detector", "predictor")},
        }
