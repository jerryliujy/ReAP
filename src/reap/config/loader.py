"""Load stage parameters and resolve paths relative to their YAML file."""

from pathlib import Path

import yaml

from .schema import StageParameters


def load_parameters(path: str | Path) -> StageParameters:
    path = Path(path).expanduser().resolve()
    values = yaml.safe_load(path.read_text())

    def resolve(value: str) -> str:
        return str((path.parent / Path(value).expanduser()).resolve())

    data_paths = values["data"]["paths"]
    for key in ("dataset", "normalization"):
        data_paths[key] = resolve(data_paths[key])
    data_paths["splits"] = {name: resolve(value) for name, value in data_paths["splits"].items()}
    runtime = values["runtime"]
    for key in ("output_dir", "evaluation_config"):
        runtime[key] = resolve(runtime[key])
    if values["stage"] == "detector":
        runtime["backbone_dir"] = resolve(runtime["backbone_dir"])
    else:
        runtime["detector"] = {name: resolve(value) for name, value in runtime["detector"].items()}
    return StageParameters(**values)


def save_parameters(parameters: StageParameters, path: Path) -> None:
    parameters.save(path)
