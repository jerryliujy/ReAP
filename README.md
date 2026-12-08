# ReAP

**ReAP: From Visual Failure Recognition to Action-Conditioned Risk Prediction for Runtime Failure Monitoring**

Jingyuan Liu<sup>1,2</sup>, Yunpeng Qing<sup>1,3</sup>, Changxu Wei<sup>1,4</sup>, Zhi Hou<sup>1</sup>

<sup>1</sup> ACE Robotics &nbsp; <sup>2</sup> Fudan University &nbsp; <sup>3</sup> Zhejiang University &nbsp; <sup>4</sup> PolyU

## Installation

Use Python 3.11 and run these commands from the repository root. The training stack uses
PyTorch 2.7.0, Transformers 4.57.3, and NumPy 1.26.4.

For an NVIDIA GPU with the CUDA 12.8 PyTorch build:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e .
python -m pip check
```

For CPU-only use, replace the PyTorch installation line with:

```bash
python -m pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cpu
```

Other supported CUDA builds are listed in the [PyTorch installation instructions](https://pytorch.org/get-started/previous-versions/#v270).
Check the installed environment and command entry points:

```bash
python -c "import torch; from transformers import Dinov2Model; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
python -m reap.train --help
python -m reap.server --help
```

The package includes the dependencies for training, evaluation, and serving.
Dataset collection scripts under `examples/` use their corresponding policy and simulator environments.

## Configuration

The detector and predictor have separate configurations:
`configs/detector/pi0_libero.yaml` and `configs/predictor/pi0_libero.yaml`.
Evaluation options are in `configs/evaluation.yaml`.

Replace the `/path/to/...` placeholders in each stage configuration:

- `data.paths.dataset`: the prepared LeRobot dataset directory.
- `data.paths.normalization`: its action-normalization JSON.
- `data.paths.splits`: the four episode-index JSON files below.
- `runtime.backbone_dir` in the detector YAML: the local DINOv2-L checkpoint directory.
- `runtime.output_dir`: the directory for checkpoints and results.

Paths may be absolute or relative to the YAML file containing them.
Set `runtime.evaluation_config` to the evaluation YAML.
Keep `runtime.selection_split: validation` to select checkpoints on validation data.

Each split JSON contains integer episode indices, for example `[0, 3, 7]`.
The four splits must be disjoint:

| Split | Purpose |
| --- | --- |
| `train` | Train with successful and failed episodes. |
| `calibration` | Fit thresholds with successful episodes only. |
| `validation` | Select checkpoints with successful and failed episodes. |
| `test` | Evaluate the selected models. |

Set cameras under `data.observation` and action dimensions, horizon, and format under `data.action`.
Model and optimizer parameters are configured separately in each stage YAML.
Leave `training.loss.class_weights: null` to estimate class weights from training data;
`training.loss.class_weight_samples` controls the sample count.

## Training

Train the detector:

```bash
CUDA_VISIBLE_DEVICES=0 python -m reap.train \
  --config configs/detector/pi0_libero.yaml --seed 0
```

In the predictor YAML, set `runtime.detector.config` to the detector's saved
`training_config.yaml` and `runtime.detector.checkpoint` to its `best.pt`, then train:

```bash
CUDA_VISIBLE_DEVICES=0 python -m reap.train \
  --config configs/predictor/pi0_libero.yaml --seed 0
```

Outputs are saved under `<output_dir>/runs/pi0_libero/seed<seed>/`.
Each stage saves weights and a `training_config.yaml` with resolved absolute paths.
The predictor also saves `detector_config.yaml`, referenced by its saved configuration.

Resume a stage using its saved configuration and checkpoint:

```bash
CUDA_VISIBLE_DEVICES=0 python -m reap.train \
  --config /path/to/predictor/training_config.yaml --seed 0 \
  --resume /path/to/predictor/step00002000.pt
```

## Inference

Run offline inference with the saved configurations, then generate the report:

```bash
CUDA_VISIBLE_DEVICES=0 python -m reap.evaluate \
  --config /path/to/detector/training_config.yaml --seed 0 --tag best

CUDA_VISIBLE_DEVICES=0 python -m reap.evaluate \
  --config /path/to/predictor/training_config.yaml --seed 0 --tag best

python -m reap.report \
  --config /path/to/predictor/training_config.yaml --seed 0 --tag best
```

Scores and reports are saved under `<output_dir>/runs/pi0_libero/seed<seed>/evaluation/<tag>/`.

## Deployment

Run the offline inference and report commands above to generate calibrated threshold bands.
On the serving machine, provide the predictor configuration and weights, its detector configuration
and weights, the DINOv2-L checkpoint, action normalization JSON, evaluation YAML, and a threshold-band pair.
Update the saved configurations to point to these local files.

Start the WebSocket server with the **predictor** configuration:

```bash
CUDA_VISIBLE_DEVICES=0 python -m reap.server \
  --config /path/to/predictor/training_config.yaml \
  --predictor-checkpoint /path/to/predictor/best.pt \
  --bands-dir /path/to/evaluation/best/bands/time-envelope/alpha0.10 \
  --host 0.0.0.0 --port 7772
```

The band directory must contain `detector.json` and `predictor.json`.
The example uses `time-envelope`, which does not require the episode's final length.
A `progress-*` band requires the full `episode_length` (number of scored observations) in each request; use a `time-*` or
`stage-*` band when that length is unknown.

Connect from a Python client:

```python
from reap.serving.client import MonitorClient

with MonitorClient("ws://127.0.0.1:7772") as monitor:
    monitor.reset()
    result = monitor.score(
        images={"main": main_rgb, "wrist": wrist_rgb},
        actions=action_chunk,
        timestep=0,
        episode_id=0,
    )
    print(result)
```

The response includes detector/predictor scores and thresholds, per-head alarm flags,
`or_hit`, and `first_or_alarm_at`. To send an existing NPZ file containing
`main`, `wrist`, and `actions`:

```bash
python scripts/query_server.py \
  --url ws://127.0.0.1:7772 --input /path/to/request.npz --timestep 0
```

Replace `127.0.0.1` with the server address when connecting from another machine.

## Citation

If you use ReAP in your research, please cite our [paper](https://arxiv.org/abs/2610.16309):

```bibtex
@article{liu2026reap,
  title   = {{ReAP}: From Visual Failure Recognition to Action-Conditioned Risk Prediction for Runtime Failure Monitoring},
  author  = {Liu, Jingyuan and Qing, Yunpeng and Wei, Changxu and Hou, Zhi},
  journal = {arXiv preprint arXiv:2610.16309},
  year    = {2026},
  doi     = {10.48550/arXiv.2610.16309},
  url     = {https://arxiv.org/abs/2610.16309}
}
```

## Acknowledgements

We thank the authors of [SAFE](https://github.com/vla-safe/SAFE) for making their
failure-detection research and code publicly available. We also thank the teams behind
[openpi](https://github.com/Physical-Intelligence/openpi),
[LeRobot](https://github.com/huggingface/lerobot),
[DINOv2](https://github.com/facebookresearch/dinov2),
[OpenVLA](https://github.com/openvla/openvla),
[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO), and
[RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin)
for their open-source software, models, datasets, and benchmarks.

[MIT License](LICENSE). Third-party components retain their original licenses.
