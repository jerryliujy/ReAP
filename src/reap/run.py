"""Build a training or inference run from a single stage configuration."""

from dataclasses import dataclass, replace
from pathlib import Path

import yaml

from .config import StageParameters, load_parameters, save_parameters
from .data.source import RolloutSource


@dataclass(frozen=True)
class Run:
    parameters: StageParameters
    data: RolloutSource
    output_dir: Path
    backbone_dir: Path
    detector_parameters: StageParameters
    detector_checkpoint: Path | None
    evaluation: dict
    selection_split: str = "validation"
    augmentation: bool = False
    class_weights: dict[str, float] | None = None
    class_weight_samples: int = 50000

    @property
    def stage(self) -> str:
        return self.parameters.stage

    @property
    def model(self) -> dict:
        return self.parameters.model

    @property
    def training(self) -> dict:
        return self.parameters.training

    def run_dir(self, seed: int) -> Path:
        return self.output_dir / "runs" / self.data.name / f"seed{seed}"


def load_run(config_path: str | Path, detector_config: Path | None = None) -> Run:
    parameters = load_parameters(config_path)
    runtime = parameters.runtime
    source = parameters.data
    paths = source["paths"]
    data = RolloutSource(
        name=source["name"],
        dataset_dir=Path(paths["dataset"]),
        normalization_file=Path(paths["normalization"]),
        split_files={name: Path(value) for name, value in paths["splits"].items()},
        cameras=tuple(source["observation"]["cameras"]),
        action_dim=int(source["action"]["dimension"]),
        horizon=int(source["action"]["horizon"]),
        action_format=source["action"]["format"],
    )
    detector_parameters = parameters
    detector_checkpoint = None
    if parameters.stage == "predictor":
        detector_parameters = load_parameters(detector_config or runtime["detector"]["config"])
        detector_checkpoint = Path(runtime["detector"]["checkpoint"])
    return Run(
        parameters=parameters,
        data=data,
        output_dir=Path(runtime["output_dir"]),
        backbone_dir=Path(detector_parameters.runtime["backbone_dir"]),
        detector_parameters=detector_parameters,
        detector_checkpoint=detector_checkpoint,
        evaluation=yaml.safe_load(Path(runtime["evaluation_config"]).read_text()),
        selection_split=runtime["selection_split"],
        class_weights=parameters.training["loss"]["class_weights"],
        class_weight_samples=int(parameters.training["loss"]["class_weight_samples"]),
    )


def save_run(run: Run, path: Path) -> None:
    runtime = dict(run.parameters.runtime)
    if run.stage == "predictor":
        detector_config = path.with_name("detector_config.yaml")
        save_parameters(run.detector_parameters, detector_config)
        runtime["detector"] = {
            "config": str(detector_config.resolve()),
            "checkpoint": str(run.detector_checkpoint.resolve()),
        }
    save_parameters(replace(run.parameters, runtime=runtime), path)
