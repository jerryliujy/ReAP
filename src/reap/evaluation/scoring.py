"""Export detector and predictor scores for calibration and evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..data import Rollouts
from ..models import Detector, Predictor
from ..models.artifacts import load_checkpoint
from ..run import load_run


@torch.no_grad()
def score(loader, detector, predictor, device):
    columns = {
        k: [] for k in ("episode", "frame", "episode_length", "result", "label", "detector_score", "predictor_score")
    }
    for batch in loader:
        image = batch["image"].to(device)
        d_logit, current, latents = detector(image)
        n = len(d_logit)
        columns["episode"].append(batch["episode"].numpy().copy())
        columns["frame"].append(batch["frame"].numpy().copy())
        columns["episode_length"].append(batch["episode_length"].numpy().copy())
        columns["result"].append(batch["result"].numpy().copy())
        columns["label"].append(batch["label"].numpy().copy())
        columns["detector_score"].append(d_logit.sigmoid().cpu().numpy().copy())
        if predictor is None:
            columns["predictor_score"].append(np.full(n, np.nan, np.float32))
        else:
            p_logit = predictor.score_from_encoded(current, latents, batch["actions"].to(device))
            columns["predictor_score"].append(p_logit.sigmoid().cpu().numpy().copy())
    return {key: np.concatenate(value) for key, value in columns.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--detector-config", type=Path)
    parser.add_argument("--detector-checkpoint", type=Path)
    parser.add_argument("--predictor-checkpoint", type=Path)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--tag", default="best", help="Output directory name for one checkpoint pair")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    run = load_run(args.config, args.detector_config)
    root = run.run_dir(args.seed)
    detector_path = args.detector_checkpoint or (
        run.detector_checkpoint if run.stage == "predictor" else root / "detector/best.pt"
    )
    device = torch.device(args.device)
    detector = Detector(run.detector_parameters.model, run.backbone_dir)
    load_checkpoint(detector, detector_path)
    detector.to(device).eval()
    predictor = None
    if run.stage == "predictor":
        predictor_path = args.predictor_checkpoint or root / "predictor/best.pt"
        predictor = Predictor(detector, run.model, run.data)
        load_checkpoint(predictor, predictor_path)
        predictor.to(device).eval()
    output_dir = root / "evaluation" / args.tag
    output_dir.mkdir(parents=True, exist_ok=True)
    batch_size = args.batch_size if args.batch_size is not None else int(run.evaluation["inference"]["batch_size"])
    workers = args.workers if args.workers is not None else int(run.evaluation["inference"]["workers"])
    for split in ("validation", "calibration", "test"):
        source_split = run.selection_split if split == "validation" else split
        dataset = Rollouts(run.data, source_split, run.stage, include_future_image=False)
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=workers,
            pin_memory=device.type == "cuda",
        )
        arrays = score(loader, detector, predictor, device)
        path = output_dir / f"{run.stage}_{split}_scores.npz"
        np.savez_compressed(path, **arrays)
        print(f"{split}: {len(dataset.episodes)} episodes, {len(dataset)} frames -> {path}", flush=True)


if __name__ == "__main__":
    main()
