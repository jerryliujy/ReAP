"""Fit every main threshold protocol; keep raw ranking and alarm metrics separate."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

from ..run import Run, load_run
from .thresholds import (
    EpisodeEvaluator,
    ScoreTable,
    ThresholdCalibrator,
    load_protocols,
)


class EvaluationReport:
    def __init__(
        self,
        run: Run,
        seed: int,
        output_root: Path | None = None,
        tag: str = "best",
        alphas: tuple[float, ...] | None = None,
        grid_size: int | None = None,
        n_stages: int | None = None,
        selection_protocol: str | None = None,
    ):
        self.context = run
        self.protocols = load_protocols(run.evaluation)
        alphas = tuple(float(value) for value in run.evaluation["calibration"]["alphas"]) if alphas is None else alphas
        if not re.fullmatch(r"[A-Za-z0-9_-]+", tag):
            raise ValueError("tag must be alphanumeric, underscore, or hyphen")
        if not alphas or any(not 0 < alpha < 1 for alpha in alphas):
            raise ValueError("alphas must lie in (0, 1)")
        if len({f"{alpha:.2f}" for alpha in alphas}) != len(alphas):
            raise ValueError("alphas must have distinct two-decimal band names")
        if selection_protocol is not None and selection_protocol not in self.protocols:
            raise ValueError(f"Unknown predeclared protocol: {selection_protocol}")
        self.alphas = alphas
        self.grid_size = int(run.evaluation["calibration"]["grid_size"]) if grid_size is None else grid_size
        self.n_stages = int(run.evaluation["calibration"]["stages"]) if n_stages is None else n_stages
        self.selection_protocol = selection_protocol
        self.seed = seed
        self.root = output_root or run.run_dir(seed) / "evaluation" / tag

    def _load(self, stage: str, split: str, head: str) -> ScoreTable:
        path = self.root / f"{stage}_{split}_scores.npz"
        return ScoreTable.from_npz(path, head)

    def run(self) -> list[dict]:
        detector_validation = self._load("detector", "validation", "detector")
        predictor_validation = self._load("predictor", "validation", "predictor")
        detector_calibration = self._load("detector", "calibration", "detector")
        detector_test = self._load("detector", "test", "detector")
        predictor_calibration = self._load("predictor", "calibration", "predictor")
        predictor_test = self._load("predictor", "test", "predictor")
        if set(detector_calibration.episodes) != set(predictor_calibration.episodes):
            raise ValueError("Detector/predictor calibration episodes differ")
        if set(detector_validation.episodes) != set(predictor_validation.episodes):
            raise ValueError("Detector/predictor validation episodes differ")
        validation_classes = {ep.result for ep in detector_validation.episodes.values()}
        has_mixed_validation = validation_classes == {0, 1}
        if not has_mixed_validation and self.selection_protocol is None:
            raise ValueError("Validation bTWA needs both outcomes; supply a predeclared selection_protocol")
        fitter = ThresholdCalibrator(
            detector_calibration,
            self.context.data.horizon,
            self.context.evaluation,
            grid_size=self.grid_size,
            n_stages=self.n_stages,
        )
        rows = []
        validation_rows = []
        for protocol in self.protocols:
            for alpha in self.alphas:
                d_band = fitter.fit(detector_calibration, "detector", self.protocols[protocol], alpha)
                p_band = fitter.fit(predictor_calibration, "predictor", self.protocols[protocol], alpha)
                band_dir = self.root / "bands" / protocol / f"alpha{alpha:.2f}"
                d_band.save(band_dir / "detector.json")
                p_band.save(band_dir / "predictor.json")
                if has_mixed_validation:
                    validation = EpisodeEvaluator(detector_validation, predictor_validation).evaluate(d_band, p_band)
                    validation_rows.append({"protocol": protocol, "alpha": alpha, "bTWA": validation["bTWA"]})
                for fusion, evaluator, d, p in (
                    ("detector", EpisodeEvaluator(detector_test), d_band, None),
                    ("predictor", EpisodeEvaluator(predictor_test), p_band, None),
                    ("OR", EpisodeEvaluator(detector_test, predictor_test), d_band, p_band),
                ):
                    row = evaluator.evaluate(d, p)
                    rows.append(
                        {
                            "dataset": self.context.data.name,
                            "seed": self.seed,
                            "protocol": protocol,
                            "alpha": alpha,
                            "fusion": fusion,
                            "score_horizon": fitter.score_horizon,
                            "physical_horizon": self.context.data.horizon,
                            **row,
                        }
                    )
        validation_mean = (
            {
                protocol: float(np.mean([row["bTWA"] for row in validation_rows if row["protocol"] == protocol]))
                for protocol in self.protocols
            }
            if has_mixed_validation
            else {}
        )
        selected = self.selection_protocol or max(self.protocols, key=lambda protocol: validation_mean[protocol])
        (self.root / "selected_protocol.json").write_text(
            json.dumps(
                {
                    "protocol": selected,
                    "selection_source": (
                        "predeclared" if self.selection_protocol else f"{self.context.selection_split}_bTWA"
                    ),
                    "alpha_mean_or_bTWA": validation_mean.get(selected),
                    "all_protocols": validation_mean,
                },
                indent=2,
            )
            + "\n"
        )
        (self.root / "band_config.json").write_text(
            json.dumps(
                {
                    "alphas": self.alphas,
                    "grid_size": self.grid_size,
                    "n_stages": self.n_stages,
                },
                indent=2,
            )
            + "\n"
        )
        path = self.root / "metrics.json"
        path.write_text(json.dumps(rows, indent=2) + "\n")
        with (self.root / "metrics.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        descriptive = []
        for protocol in self.protocols:
            vals = [r["bTWA"] for r in rows if r["protocol"] == protocol and r["fusion"] == "OR"]
            descriptive.append((float(np.mean(vals)), protocol))
        best = max(descriptive)
        (self.root / "descriptive_test_best.json").write_text(
            json.dumps(
                {
                    "warning": "Test-set protocol selection is descriptive/oracle, not unbiased model selection.",
                    "protocol": best[1],
                    "alpha_mean_or_bTWA": best[0],
                },
                indent=2,
            )
        )
        return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tag", default="best")
    parser.add_argument("--alphas", help="Comma-separated alarm levels; defaults to the evaluation config")
    parser.add_argument("--band-grid-size", type=int)
    parser.add_argument("--band-n-stages", type=int)
    parser.add_argument("--protocol", help="Predeclare a protocol when validation lacks failures")
    args = parser.parse_args()
    run = load_run(args.config)
    alphas = None if args.alphas is None else tuple(float(value.strip()) for value in args.alphas.split(","))
    report = EvaluationReport(
        run,
        args.seed,
        tag=args.tag,
        alphas=alphas,
        grid_size=args.band_grid_size,
        n_stages=args.band_n_stages,
        selection_protocol=args.protocol,
    )
    rows = report.run()
    print(f"Saved {len(rows)} rows to {report.root / 'metrics.csv'}")


if __name__ == "__main__":
    main()
