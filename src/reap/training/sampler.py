"""Deterministic shuffle-without-replacement batches, resumable by step."""

from __future__ import annotations

from collections.abc import Iterator

import torch
from torch.utils.data import Sampler


class StepBatchSampler(Sampler[list[int]]):
    def __init__(
        self,
        dataset_size: int,
        batch_size: int,
        seed: int,
        start_microstep: int,
        end_microstep: int,
        accumulation_steps: int = 1,
    ):
        if dataset_size < batch_size * accumulation_steps or batch_size < 1:
            raise ValueError("dataset_size must cover one effective batch")
        if start_microstep < 0 or end_microstep < start_microstep:
            raise ValueError("Invalid microstep range")
        self.dataset_size = dataset_size
        self.batch_size = batch_size
        self.seed = seed
        self.start = start_microstep
        self.end = end_microstep
        self.batches_per_epoch = dataset_size // (batch_size * accumulation_steps) * accumulation_steps

    def __len__(self) -> int:
        return self.end - self.start

    def __iter__(self) -> Iterator[list[int]]:
        generator = torch.Generator().manual_seed(self.seed)
        torch.empty((), dtype=torch.int64).random_(generator=generator)
        microstep = 0
        while microstep < self.end:
            permutation = list(torch.utils.data.RandomSampler(range(self.dataset_size), generator=generator))
            for batch in range(self.batches_per_epoch):
                if microstep >= self.end:
                    return
                if microstep >= self.start:
                    lo = batch * self.batch_size
                    yield permutation[lo : lo + self.batch_size]
                microstep += 1
