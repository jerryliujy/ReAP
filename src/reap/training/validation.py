"""Checkpoint selection using independently calibrated validation bTWA."""

import numpy as np

from ..evaluation.scoring import score
from ..evaluation.thresholds import EpisodeEvaluator, EpisodeScores, ScoreTable, ThresholdCalibrator, load_protocols


def score_table(arrays, head):
    episodes = {}
    for episode in np.unique(arrays["episode"]):
        mask = arrays["episode"] == episode
        episodes[int(episode)] = EpisodeScores(
            int(episode),
            arrays["frame"][mask],
            arrays[f"{head}_score"][mask],
            int(arrays["result"][mask][0]),
            int(arrays["episode_length"][mask][0]),
        )
    return ScoreTable(episodes)


def select_validation_btwa(calibration, validation, head, horizon, evaluation):
    if {episode.result for episode in validation.episodes.values()} != {0, 1}:
        raise ValueError("Validation bTWA requires both success and failure episodes.")
    if set(calibration.episodes) & set(validation.episodes):
        raise ValueError("Calibration and validation episodes overlap.")
    fitter = ThresholdCalibrator(calibration, horizon, evaluation)
    evaluator = EpisodeEvaluator(validation)
    protocols = load_protocols(evaluation)
    by_protocol = {}
    for protocol in protocols:
        values = []
        for alpha in evaluation["calibration"]["alphas"]:
            band = fitter.fit(calibration, head, protocols[protocol], alpha)
            values.append(evaluator.evaluate(band)["bTWA"])
        by_protocol[protocol] = float(np.mean(values))
    protocol = max(by_protocol, key=by_protocol.get)
    return {"bTWA": by_protocol[protocol], "protocol": protocol, "protocols": by_protocol}


class ValidationEvaluator:
    def __init__(self, calibration_loader, validation_loader, stage, horizon, evaluation):
        self.calibration_loader = calibration_loader
        self.validation_loader = validation_loader
        self.stage, self.horizon = stage, horizon
        self.evaluation = evaluation

    def evaluate(self, model, device):
        model.eval()
        detector = model if self.stage == "detector" else model.detector
        predictor = None if self.stage == "detector" else model
        calibration = score_table(score(self.calibration_loader, detector, predictor, device), self.stage)
        validation = score_table(score(self.validation_loader, detector, predictor, device), self.stage)
        return select_validation_btwa(calibration, validation, self.stage, self.horizon, self.evaluation)
