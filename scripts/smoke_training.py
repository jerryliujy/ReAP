"""Exercise both training stages and checkpoint restoration on real samples."""

import argparse
import tempfile
from dataclasses import replace
from pathlib import Path

import torch
from torch.utils.data import default_collate

from reap.data import DataModule
from reap.run import load_run
from reap.training.checkpoints import Checkpoints, TrainOptions
from reap.training.stages import stage_for
from reap.training.trainer import StageTrainer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True, help="Predictor configuration")
    parser.add_argument("--detector-config", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--updates", type=int, default=10)
    args = parser.parse_args()
    predictor_run = load_run(args.config, args.detector_config)
    detector_run = replace(predictor_run, parameters=predictor_run.detector_parameters)
    device = torch.device(args.device)
    with tempfile.TemporaryDirectory(prefix=".smoke-", dir=Path(__file__).resolve().parents[1]) as tmp:
        detector_path = Path(tmp) / "detector.pt"
        for name in ("detector", "predictor"):
            run = detector_run if name == "detector" else predictor_run
            training = run.training
            optimizer_config = training["optimizer"]
            data = DataModule(run)
            audit = data.audit()
            options = TrainOptions(
                run, 0, 2, 1, 1, 0, 1, args.device, False, detector_path if name == "predictor" else None, None
            )
            checkpoints = Checkpoints(options)
            stage = stage_for(name, training)
            built = stage.build(options, audit)
            model = built.model.to(device)
            parameters = [p for p in model.parameters() if p.requires_grad]
            optimizer = torch.optim.AdamW(
                parameters,
                lr=StageTrainer._lr(0, training),
                betas=tuple(optimizer_config["betas"]),
                eps=float(optimizer_config["epsilon"]),
                weight_decay=float(optimizer_config["weight_decay"]),
            )
            dataset = data.dataset("train", name)
            batch = default_collate([dataset[0], dataset[-1]])
            model.train()
            linear = next(m for m in model.modules() if isinstance(m, torch.nn.Linear) and m.weight.requires_grad)
            initial_weight = linear.weight.detach().clone()
            with StageTrainer._autocast(device, training):
                loss, mse, bce = stage.loss(model, batch, device, built.lambdas)
            torch.testing.assert_close(linear.weight, initial_weight, rtol=0, atol=0)
            del initial_weight
            assert torch.isfinite(loss), loss
            initial_loss = float(loss.detach())
            loss.backward()
            assert any(p.grad is not None for p in parameters)
            optimizer.step()
            for _ in range(max(0, args.updates - 2)):
                optimizer.zero_grad(set_to_none=True)
                with StageTrainer._autocast(device, training):
                    loss, _, _ = stage.loss(model, batch, device, built.lambdas)
                assert torch.isfinite(loss)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(parameters, float(optimizer_config["gradient_clip_norm"]))
                optimizer.step()
            with torch.no_grad(), StageTrainer._autocast(device, training):
                fitted_loss, _, _ = stage.loss(model, batch, device, built.lambdas)
            print(f"{name}: fixed-batch loss {initial_loss:.6f} -> {float(fitted_loss):.6f}", flush=True)
            if name == "predictor":
                assert all(parameter.grad is None for parameter in model.detector.parameters())
            path = detector_path if name == "detector" else Path(tmp) / "predictor.pt"
            checkpoints.save(path, model, optimizer, 1, built.lambdas)
            expected = parameters[0].detach().clone()
            with torch.no_grad():
                parameters[0].zero_()
            restored = checkpoints.load(path, model, optimizer)
            torch.testing.assert_close(parameters[0], expected)
            assert restored["step"] == 1
            batch = default_collate([dataset[-1]])
            optimizer.zero_grad(set_to_none=True)
            with StageTrainer._autocast(device, training):
                resumed_loss, _, _ = stage.loss(model, batch, device, built.lambdas)
            resumed_loss.backward()
            optimizer.step()
            validation = default_collate([data.dataset("calibration", name)[0]])
            val_loss = StageTrainer._validation_loss(stage, model, [validation], device, built.lambdas, training)
            assert torch.isfinite(torch.tensor(val_loss))
            if name == "predictor":
                with torch.no_grad():
                    images = batch["image"].to(device)
                    actions = batch["actions"].to(device)
                    future_images = batch["future_image"].to(device)
                    logits, _ = model(images, actions, future_images)
                    torch.testing.assert_close(logits, model.score(images, actions))
                assert model.action.weight.grad is not None
                assert torch.isfinite(model.action.weight.grad).all()
            print(
                f"{name}: forward/backward, optimizer, save/load, resumed update passed; mse={mse:.6f} bce={bce:.6f}",
                flush=True,
            )
            del model, built, optimizer, parameters


if __name__ == "__main__":
    main()
