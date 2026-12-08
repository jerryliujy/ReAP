"""Detector and predictor training orchestration."""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..config import StageParameters
from ..data import DataModule
from ..run import load_run, save_run
from .checkpoints import Checkpoints, TrainOptions
from .sampler import StepBatchSampler
from .stages import stage_for
from .validation import ValidationEvaluator


class StageTrainer:
    def __init__(self, options: TrainOptions):
        self.options = options

    @staticmethod
    def _seed(seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    @staticmethod
    def _lr(step: int, training: dict) -> float:
        warmup = int(training["schedule"]["warmup_steps"])
        peak = float(training["optimizer"]["learning_rate"])
        floor = float(training["schedule"]["minimum_learning_rate"])
        decay = int(training["schedule"]["decay_steps"])
        if step < warmup:
            return peak * (step + 1) / (warmup + 1)
        phase = min(1.0, (step - warmup) / (decay - warmup))
        return floor + 0.5 * (peak - floor) * (1 + math.cos(math.pi * phase))

    @staticmethod
    def _autocast(device: torch.device, training: dict):
        precision = str(training["loop"]["precision"])
        return torch.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda" and precision == "bf16"
        )

    @staticmethod
    def _validation_loss(stage, model, loader, device, lambdas, training) -> float:
        model.eval()
        total = count = 0
        with torch.inference_mode():
            for batch in loader:
                with StageTrainer._autocast(device, training):
                    loss, _, _ = stage.loss(model, batch, device, lambdas)
                batch_size = len(batch["label"])
                total += float(loss) * batch_size
                count += batch_size
        if count == 0:
            raise ValueError("Validation split is empty")
        return total / count

    def run(self, *, check_data: bool = False, smoke_step: bool = False) -> None:
        options = self.options
        run = options.run
        resume_payload = None
        if options.resume:
            resume_payload = torch.load(options.resume, map_location="cpu", weights_only=False)
            options = replace(options, augmentation=resume_payload["augmentation"])
            if options.stage == "predictor":
                saved_detector = resume_payload["detector"]
                detector_path = Path(saved_detector["checkpoint"])
                detector_parameters = StageParameters(**saved_detector["parameters"])
                run = replace(
                    run,
                    detector_parameters=detector_parameters,
                    detector_checkpoint=detector_path,
                    backbone_dir=Path(detector_parameters.runtime["backbone_dir"]),
                )
                options = replace(options, run=run, detector_checkpoint=detector_path)
        if options.detector_checkpoint is not None:
            run = replace(run, detector_checkpoint=options.detector_checkpoint.resolve())
        options = replace(options, run=run)
        self.options = options
        self.data = DataModule(run)
        training = run.training
        self._seed(options.seed)
        audit = self.data.audit(options.seed)
        print(json.dumps(audit, indent=2), flush=True)
        train = self.data.dataset("train", options.stage, augmentation=options.augmentation)
        validation = None
        if not check_data and not smoke_step:
            selection_split = run.selection_split
            if selection_split not in {"validation", "test"}:
                raise ValueError("selection_split must be validation or test")
            validation = self.data.dataset(selection_split, options.stage, augmentation=False)
            print(f"Checkpoint selection source: {selection_split}", flush=True)
            for split in (
                ("train", "calibration", "test") if selection_split == "validation" else ("train", "calibration")
            ):
                ids = set(json.loads(run.data.split_files[split].read_text()))
                if ids & set(validation.episodes):
                    raise ValueError(f"Validation episodes overlap with {split}.")
        if check_data:
            for idx in (0, len(train) // 2, len(train) - 1):
                item = train[idx]
                print(
                    f"sample={idx} episode={item['episode']} frame={item['frame']} "
                    f"image={item['image'].shape} "
                    f"actions={item.get('actions', np.empty(0)).shape}",
                    flush=True,
                )
            return

        checkpoints = Checkpoints(options)
        if options.resume is None and (options.stage_dir / "final.pt").exists():
            raise FileExistsError(f"{options.stage_dir / 'final.pt'} exists; use --resume or a new seed")
        stage = stage_for(options.stage, training)
        built = stage.build(options, audit)
        model, lambdas = built.model, built.lambdas
        device = torch.device(options.device)
        model.to(device)
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            params,
            lr=float(training["optimizer"]["learning_rate"]),
            weight_decay=float(training["optimizer"]["weight_decay"]),
            betas=tuple(float(value) for value in training["optimizer"]["betas"]),
            eps=float(training["optimizer"]["epsilon"]),
        )
        start = 0
        if options.resume:
            payload = checkpoints.restore(resume_payload, model, optimizer)
            if payload["lambdas"] != lambdas:
                raise ValueError("Class lambdas changed since checkpoint")
            start = int(payload["step"])
        if start >= options.steps:
            raise ValueError(f"Checkpoint step {start} >= target steps {options.steps}")

        if smoke_step:
            sample = train[0]
            batch = {k: torch.as_tensor(v)[None] for k, v in sample.items()}
            model.train()
            with self._autocast(device, training):
                loss, mse, bce = stage.loss(model, batch, device, lambdas)
            loss.backward()
            print(f"smoke forward/backward passed: mse={mse:.6f}, bce={bce:.6f}", flush=True)
            return

        options.stage_dir.mkdir(parents=True, exist_ok=True)
        save_run(run, options.stage_dir / "training_config.yaml")
        (options.stage_dir / "class_lambdas.json").write_text(json.dumps(lambdas, indent=2))
        sampler = StepBatchSampler(
            len(train),
            options.batch_size,
            options.seed,
            start_microstep=start * options.accum,
            end_microstep=options.steps * options.accum,
            accumulation_steps=options.accum,
        )
        loader = DataLoader(train, batch_sampler=sampler, num_workers=options.workers, pin_memory=device.type == "cuda")
        iterator = iter(loader)
        validation_loader = DataLoader(
            validation,
            batch_size=options.batch_size,
            shuffle=False,
            num_workers=options.workers,
            pin_memory=device.type == "cuda",
        )
        calibration_loader = DataLoader(
            self.data.dataset("calibration", options.stage, future_image=False),
            batch_size=options.batch_size,
            num_workers=options.workers,
            shuffle=False,
        )
        evaluator = ValidationEvaluator(
            calibration_loader, validation_loader, options.stage, run.data.horizon, run.evaluation
        )
        history_path = options.stage_dir / "validation_history.json"
        history = json.loads(history_path.read_text()) if options.resume and history_path.is_file() else []
        history = [row for row in history if row["step"] <= start]
        best_btwa = max((row["bTWA"] for row in history if "bTWA" in row), default=-float("inf"))
        if start and not any(row["step"] == start for row in history):
            metrics = evaluator.evaluate(model, device)
            history.append({"step": start, "selection_source": selection_split, **metrics})
            history_path.write_text(json.dumps(history, indent=2) + "\n")
            print(f"Recovered evaluation step={start} bTWA={metrics['bTWA']:.6f}", flush=True)
            if metrics["bTWA"] > best_btwa:
                best_btwa = metrics["bTWA"]
                checkpoints.save(options.stage_dir / "best.pt", model, optimizer, start, lambdas)
        for step in range(start, options.steps):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            lr = self._lr(step, training)
            for group in optimizer.param_groups:
                group["lr"] = lr
            losses = []
            for _ in range(options.accum):
                batch = next(iterator)
                with self._autocast(device, training):
                    loss, mse, bce = stage.loss(model, batch, device, lambdas)
                (loss / options.accum).backward()
                losses.append((float(loss.detach()), mse, bce))
            torch.nn.utils.clip_grad_norm_(params, float(training["optimizer"]["gradient_clip_norm"]))
            optimizer.step()
            completed = step + 1
            if completed == 1 or completed % int(training["logging"]["every"]) == 0:
                mean = np.mean(losses, axis=0)
                print(
                    f"{run.data.name}/{options.stage}/seed{options.seed} "
                    f"step={completed}/{options.steps} lr={lr:.3g} "
                    f"loss={mean[0]:.6f} mse={mean[1]:.6f} bce={mean[2]:.6f}",
                    flush=True,
                )
            if completed % options.save_every == 0 or completed == options.steps:
                checkpoints.save(options.stage_dir / f"step{completed:08d}.pt", model, optimizer, completed, lambdas)
                validation_loss = self._validation_loss(stage, model, validation_loader, device, lambdas, training)
                metrics = evaluator.evaluate(model, device)
                history.append(
                    {"step": completed, "loss": validation_loss, "selection_source": selection_split, **metrics}
                )
                history_path.write_text(json.dumps(history, indent=2) + "\n")
                print(f"validation step={completed} loss={validation_loss:.6f} bTWA={metrics['bTWA']:.6f}", flush=True)
                if metrics["bTWA"] > best_btwa:
                    best_btwa = metrics["bTWA"]
                    checkpoints.save(options.stage_dir / "best.pt", model, optimizer, completed, lambdas)
        checkpoints.save(options.stage_dir / "final.pt", model, optimizer, options.steps, lambdas)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--accum", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--save-every", type=int)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--augmentation", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--check-data", action="store_true")
    parser.add_argument("--smoke-step", action="store_true")
    parser.add_argument("--detector-config", type=Path)
    parser.add_argument("--detector-checkpoint", type=Path)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    run = load_run(args.config, args.detector_config)
    if args.detector_checkpoint is not None:
        run = replace(run, detector_checkpoint=args.detector_checkpoint.resolve())
    training = run.training
    loop = training["loop"]
    overrides = {
        "steps": args.steps,
        "batch_size": args.batch_size,
        "accumulation_steps": args.accum,
        "workers": args.workers,
    }
    loop.update({key: value for key, value in overrides.items() if value is not None})
    if args.save_every is not None:
        training["checkpoints"]["save_every"] = args.save_every
    options = TrainOptions(
        run=run,
        seed=args.seed,
        steps=loop["steps"],
        batch_size=loop["batch_size"],
        accum=loop["accumulation_steps"],
        workers=loop["workers"],
        save_every=training["checkpoints"]["save_every"],
        device=args.device,
        augmentation=run.augmentation if args.augmentation is None else args.augmentation,
        detector_checkpoint=args.detector_checkpoint,
        resume=args.resume,
    )
    StageTrainer(options).run(check_data=args.check_data, smoke_step=args.smoke_step)


if __name__ == "__main__":
    main()
