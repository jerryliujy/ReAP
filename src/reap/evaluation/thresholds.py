"""Success-only threshold calibration and episode-level OR evaluation."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class ThresholdProtocol:
    """Score alignment and calibration rule for one threshold band."""

    name: str
    alignment: str
    calibration: str


def load_protocols(evaluation_config: dict) -> dict[str, ThresholdProtocol]:
    return {
        name: ThresholdProtocol(name=name, **options)
        for name, options in evaluation_config["calibration"]["protocols"].items()
    }


def _quantile(values: np.ndarray, q: float, axis=None) -> np.ndarray:
    return np.quantile(values, q, axis=axis, method="higher")


@dataclass(frozen=True)
class EpisodeScores:
    episode: int
    frames: np.ndarray
    scores: np.ndarray
    result: int
    length: int

    def __post_init__(self):
        if len(self.frames) != len(self.scores) or len(self.scores) == 0:
            raise ValueError("Episode frame/score lengths must match and be nonempty")
        if self.result not in (0, 1):
            raise ValueError("result must be 0=failure or 1=success")

    @property
    def failure(self) -> bool:
        return self.result == 0


class ScoreTable:
    """One split with one head; frame ids and original episode length preserved."""

    def __init__(self, episodes: dict[int, EpisodeScores]):
        self.episodes = episodes

    @classmethod
    def from_npz(cls, path: Path, head: str) -> "ScoreTable":
        if head not in ("detector", "predictor"):
            raise ValueError(head)
        with np.load(path) as a:
            ids = a["episode"]
            frames = a["frame"]
            results = a["result"]
            lengths = a["episode_length"]
            scores = a[f"{head}_score"]
            episodes = {}
            for ep in sorted(set(ids.tolist())):
                mask = ids == ep
                order = np.argsort(frames[mask])
                s = scores[mask][order]
                f = frames[mask][order]
                keep = np.isfinite(s)
                if not np.any(keep):
                    continue
                one_result = np.unique(results[mask])
                one_length = np.unique(lengths[mask])
                if len(one_result) != 1 or len(one_length) != 1:
                    raise ValueError(f"Episode {ep} has inconsistent result/length")
                episodes[int(ep)] = EpisodeScores(
                    int(ep),
                    f[keep].astype(np.int64),
                    s[keep].astype(np.float64),
                    int(one_result[0]),
                    int(one_length[0]),
                )
        return cls(episodes)

    def success(self) -> list[EpisodeScores]:
        success = [ep for ep in self.episodes.values() if not ep.failure]
        if len(success) != len(self.episodes):
            raise ValueError("Calibration split is not success-only")
        if len(success) < 2:
            raise ValueError("At least two calibration successes required")
        return success


@dataclass(frozen=True)
class Band:
    protocol: ThresholdProtocol
    head: str
    alpha: float
    score_horizon: int
    physical_horizon: int
    reference_length: float
    values: tuple[float, ...]

    def __post_init__(self):
        if self.head not in ("detector", "predictor"):
            raise ValueError("Invalid threshold head")
        if not (0 < self.alpha < 1) or not self.values:
            raise ValueError("Invalid alpha or empty band")

    def threshold(self, frame: int, length: int | None = None) -> float:
        if self.protocol.alignment == "progress":
            progress = frame / max(1, length - 1)
            return float(np.interp(progress, np.linspace(0, 1, len(self.values)), self.values))
        # Time and stage bands hold their last threshold beyond the fitted support.
        return self.values[min(frame, len(self.values) - 1)]

    def first_alarm(self, episode: EpisodeScores) -> int | None:
        for index, score in enumerate(episode.scores):
            if score >= self.threshold(index, len(episode.scores)):
                return index
        return None

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path: Path) -> "Band":
        payload = json.loads(path.read_text())
        payload["protocol"] = ThresholdProtocol(**payload["protocol"])
        payload["values"] = tuple(payload["values"])
        return cls(**payload)


class ThresholdCalibrator:
    """Fit configured threshold bands from successful calibration episodes."""

    def __init__(
        self,
        detector_calib: ScoreTable,
        physical_horizon: int,
        evaluation_config: dict,
        grid_size: int | None = None,
        n_stages: int | None = None,
    ):
        self.calibration = evaluation_config["calibration"]
        lengths = np.asarray([len(ep.scores) for ep in detector_calib.success()])
        self.score_horizon = self._horizon(lengths)
        self.reference_length = float(lengths.mean())
        self.physical_horizon = physical_horizon
        self.grid_size = int(self.calibration["grid_size"]) if grid_size is None else grid_size
        self.n_stages = int(self.calibration["stages"]) if n_stages is None else n_stages

    def _horizon(self, lengths) -> int:
        return max(1, int(np.floor(np.quantile(lengths, self.calibration["horizon_quantile"]))))

    def _matrix(self, episodes: list[EpisodeScores], protocol: ThresholdProtocol) -> np.ndarray:
        if protocol.alignment == "time":
            horizon = self._horizon([len(ep.scores) for ep in episodes])
            return np.stack(
                [np.pad(ep.scores[:horizon], (0, max(0, horizon - len(ep.scores))), mode="edge") for ep in episodes]
            )
        if protocol.alignment == "progress":
            grid = np.linspace(0, 1, self.grid_size)
            return np.stack([np.interp(grid, np.linspace(0, 1, len(ep.scores)), ep.scores) for ep in episodes])
        return np.asarray(
            [
                [
                    np.max(
                        ep.scores[
                            stage
                            * len(ep.scores)
                            // self.n_stages : max(
                                (stage + 1) * len(ep.scores) // self.n_stages,
                                stage * len(ep.scores) // self.n_stages + 1,
                            )
                        ]
                    )
                    for stage in range(self.n_stages)
                ]
                for ep in episodes
            ]
        )

    def fit(self, table: ScoreTable, head: str, protocol: ThresholdProtocol, alpha: float) -> Band:
        matrix = self._matrix(table.success(), protocol)
        if protocol.calibration == "envelope":
            mean = matrix.mean(axis=0)
            scale = np.maximum(matrix.std(axis=0, ddof=1), float(self.calibration["scale_floor"]))
            # Calibrate the largest standardized deviation along each rollout.
            residual = np.max((matrix - mean) / scale, axis=1)
            curve = mean + _quantile(residual, 1 - alpha) * scale
        else:
            curve = _quantile(matrix, 1 - alpha, axis=0)
        return Band(
            protocol,
            head,
            alpha,
            self.score_horizon,
            self.physical_horizon,
            self.reference_length,
            tuple(float(value) for value in curve),
        )


def _roc_auc(y: np.ndarray, score: np.ndarray) -> float:
    pos, neg = score[y == 1], score[y == 0]
    if not len(pos) or not len(neg):
        return float("nan")
    return float(((pos[:, None] > neg).sum() + 0.5 * (pos[:, None] == neg).sum()) / (len(pos) * len(neg)))


def _average_precision(y: np.ndarray, score: np.ndarray) -> float:
    if not np.any(y == 1):
        return float("nan")
    order = np.argsort(-score, kind="stable")
    sorted_scores = score[order]
    positives = np.cumsum(y[order] == 1)
    ends = np.r_[np.flatnonzero(np.diff(sorted_scores)), len(score) - 1]
    precision = positives[ends] / (ends + 1)
    increments = np.diff(np.r_[0, positives[ends]])
    return float(np.sum(precision * increments) / positives[-1])


class EpisodeEvaluator:
    """Reports raw ranking metrics and calibrated first-alarm metrics."""

    def __init__(self, detector: ScoreTable, predictor: ScoreTable | None = None):
        self.detector, self.predictor = detector, predictor
        if predictor is not None and set(detector.episodes) != set(predictor.episodes):
            raise ValueError("Detector/predictor test episode sets differ")

    def evaluate(self, detector_band: Band, predictor_band: Band | None = None) -> dict:
        labels, alarms, times = [], [], []
        raw_t, raw_final = [], []
        for ep_id, det in self.detector.episodes.items():
            pred = self.predictor.episodes[ep_id] if self.predictor else None
            d_first = detector_band.first_alarm(det)
            p_first = predictor_band.first_alarm(pred) if pred and predictor_band else None
            hits = [x for x in (d_first, p_first) if x is not None]
            d_time = d_first / len(det.scores) if d_first is not None else 1.0
            p_time = p_first / len(pred.scores) if p_first is not None else 1.0
            labels.append(int(det.failure))
            alarms.append(bool(hits))
            times.append(min(d_time, p_time))
            h = detector_band.score_horizon
            d_prefix = det.scores[det.frames < h]
            d_t = float(max(d_prefix if len(d_prefix) else det.scores[:1]))
            d_final = float(det.scores[-1])
            if pred is not None:
                p_prefix = pred.scores[pred.frames < h]
                d_t = max(d_t, float(max(p_prefix if len(p_prefix) else pred.scores[:1])))
                d_final = max(d_final, float(pred.scores[-1]))
            raw_t.append(d_t)
            raw_final.append(d_final)
        y = np.asarray(labels)
        a = np.asarray(alarms)
        t = np.asarray(times)
        pos, neg = y == 1, y == 0
        tpr = float(np.mean(a[pos])) if pos.any() else float("nan")
        tnr = float(np.mean(~a[neg])) if neg.any() else float("nan")
        tdet = float(np.mean(t[pos])) if pos.any() else float("nan")
        time_credit = float(np.mean(np.where(a[pos], 1 - t[pos], 0))) if pos.any() else float("nan")
        return {
            "episodes": len(y),
            "ROC-AUC(T)": _roc_auc(y, np.asarray(raw_t)),
            "PRC-AUC(T)": _average_precision(y, np.asarray(raw_t)),
            "ROC-AUC(final)": _roc_auc(y, np.asarray(raw_final)),
            "PRC-AUC(final)": _average_precision(y, np.asarray(raw_final)),
            "bACC": (tpr + tnr) / 2,
            "TPR": tpr,
            "TNR": tnr,
            "Tdet": tdet,
            "bTWA": (time_credit + tnr) / 2,
        }
