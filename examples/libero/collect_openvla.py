"""Collect OpenVLA LIBERO rollouts as LeRobot v3 episodes.

Requires LIBERO, LeRobot, OpenVLA/Prismatic, and a caller-supplied checkpoint.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import math
import os
import pathlib
import queue
import shutil
import sys
import threading
import time


def _load_collection_tools():
    # Configure JIT and caches before dependencies can import Torch or Transformers.
    os.environ.setdefault("PYTORCH_JIT", "0")
    cache = str(pathlib.Path(__file__).resolve().parents[2] / ".cache/huggingface")
    os.environ.setdefault("HF_HOME", cache)
    os.environ.setdefault("HF_HUB_CACHE", str(pathlib.Path(cache) / "hub"))
    os.environ.setdefault("TRANSFORMERS_CACHE", str(pathlib.Path(cache) / "hub"))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    import imageio
    import numpy as np
    import tqdm
    import tyro

    return imageio, np, tqdm, tyro


imageio, np, tqdm, tyro = _load_collection_tools()

# Optional dependency search paths are supplied by the collection environment.
if pose_opengl_path := os.environ.get("POSE_OPENGL_PATH"):
    import OpenGL

    if pose_opengl_path not in OpenGL.__path__:
        OpenGL.__path__.insert(0, pose_opengl_path)

# Keep optional packages after the active environment on the import path.
if extra_site_packages := os.environ.get("OPENVLA_EXTRA_SITE_PACKAGES"):
    sys.path.append(extra_site_packages)

try:
    # TF must be imported before anything that may import torch (including
    # LIBERO/robosuite transitive dependencies) to avoid a CUDA context segfault.
    import tensorflow as tf

    tf.config.set_visible_devices([], "GPU")
    import torch
    from PIL import Image
    from transformers import AutoConfig, AutoImageProcessor, AutoModelForVision2Seq, AutoProcessor
except ImportError as e:
    raise ImportError("tensorflow / torch / transformers / PIL required for OpenVLA inference.") from e

# ---------------------------------------------------------------------------
# OpenVLA imports: must run from the openvla repo root, or have it on PYTHONPATH.
# ---------------------------------------------------------------------------
try:
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
except ImportError as e:
    raise ImportError("libero not found. Install it or run from the openvla repo root where it is available.") from e

try:
    # These are part of the openvla repo; add its root to sys.path if needed.
    from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
    from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction
    from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor, PrismaticProcessor
except ImportError as e:
    raise ImportError("prismatic not found. Run this script from (or add to PYTHONPATH) the openvla repo root.") from e

try:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
except ImportError as e:
    raise ImportError("lerobot not found. Install LeRobot in the collection environment.") from e

try:
    from examples.libero.rollout_perturbation import (
        ActionPerturbationConfig,
        ActionPerturber,
        adapt_perturbation_config,
        validate_quota_args,
    )
except ImportError:  # Support running via an absolute script path from the OpenVLA repo.
    from rollout_perturbation import (
        ActionPerturbationConfig,
        ActionPerturber,
        adapt_perturbation_config,
        validate_quota_args,
    )


LIBERO_ENV_RESOLUTION = 256

OPENVLA_V01_SYSTEM_PROMPT = (
    "A chat between a curious user and an artificial intelligence assistant. "
    "The assistant gives helpful, detailed, and polite answers to the user's questions."
)


# ---------------------------------------------------------------------------
# Args
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class Args:
    # ---- Model ----
    pretrained_checkpoint: str = ""
    load_in_8bit: bool = False
    load_in_4bit: bool = False
    center_crop: bool = True  # set True when model was trained with image augmentations

    # ---- LIBERO env ----
    task_suite_name: str = "libero_10"
    num_steps_wait: int = 25  # wait steps for objects to stabilise; NOT saved
    num_trials_per_task: int = 50
    task_id_filter: tuple[int, ...] | None = None  # None = all tasks

    # ---- Output dataset ----
    output_dir: str = str(pathlib.Path(__file__).resolve().parents[2] / "rollouts/openvla_libero")
    repo_id: str = "openvla_libero_rollouts"
    robot_type: str = "panda"
    fps: int = 10
    overwrite: bool = False
    save_only: str = "all"  # all | success | failure
    save_video_preview: bool = True

    # ---- Optional exact outcome quotas (disabled when both are None) ----
    # Quota mode first accepts clean successes, then accepts perturbed failures.
    target_successes_per_task: int | None = None
    target_failures_per_task: int | None = None
    max_attempts_per_phase: int = 500

    # Mild xyz/rpy noise used only during quota mode's failure phase.
    perturb_translation_std: float = 0.02
    perturb_rotation_std: float = 0.04
    perturb_probability: float = 0.8
    perturb_correlation: float = 0.8
    perturb_max_std: float = 2.5
    perturb_start_step: int = 0  # inclusive minimum random onset after stabilisation
    perturb_start_step_max: int | None = 50  # inclusive maximum; set equal to min for a fixed onset
    perturb_adaptive_max_scale: float = 2.5
    perturb_adaptive_max_probability: float = 1.0
    perturb_temporal_max_scale: float = 1.0
    perturb_temporal_max_probability: float | None = None
    perturb_temporal_ramp_steps: int | None = None

    seed: int = 7


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _quat2axisangle(quat: np.ndarray) -> np.ndarray:
    """Quaternion (xyzw) -> axis-angle (3,)."""
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def _max_steps_for(task_suite_name: str) -> int:
    return {
        "libero_spatial": 220,
        "libero_object": 280,
        "libero_goal": 300,
        "libero_10": 535,
        "libero_90": 400,
    }[task_suite_name]


def _build_features() -> dict:
    return {
        "observation.images.main": {
            "dtype": "video",
            "shape": (LIBERO_ENV_RESOLUTION, LIBERO_ENV_RESOLUTION, 3),
            "names": ["height", "width", "channel"],
        },
        "observation.images.wrist": {
            "dtype": "video",
            "shape": (LIBERO_ENV_RESOLUTION, LIBERO_ENV_RESOLUTION, 3),
            "names": ["height", "width", "channel"],
        },
        "observation.state": {
            "dtype": "float32",
            "shape": (8,),
            "names": {"motors": ["x", "y", "z", "ax", "ay", "az", "gripper_l", "gripper_r"]},
        },
        "action": {
            "dtype": "float32",
            "shape": (7,),
            "names": {"motors": ["x", "y", "z", "roll", "pitch", "yaw", "gripper"]},
        },
        "result": {
            "dtype": "int64",
            "shape": (1,),
            "names": None,
        },
    }


def _make_dataset(args: Args) -> LeRobotDataset:
    out = pathlib.Path(args.output_dir)
    if out.exists():
        if args.overwrite:
            shutil.rmtree(out)
        else:
            raise FileExistsError(
                f"{out} already exists. Pass --overwrite to recreate it, or pick a different --output-dir."
            )
    return LeRobotDataset.create(
        repo_id=args.repo_id,
        fps=args.fps,
        features=_build_features(),
        root=str(out),
        robot_type=args.robot_type,
        use_videos=True,
        image_writer_threads=4,
        image_writer_processes=0,
    )


def _should_save(success: bool, save_only: str) -> bool:
    if save_only == "all":
        return True
    if save_only == "success":
        return success
    if save_only == "failure":
        return not success
    raise ValueError(f"Unknown --save-only={save_only!r}")


# ---------------------------------------------------------------------------
# OpenVLA model loading & inference
# ---------------------------------------------------------------------------


def _get_device() -> torch.device:
    return torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")


def _load_openvla(pretrained_checkpoint: str, load_in_8bit: bool, load_in_4bit: bool):
    """Load OpenVLA model and processor."""
    device = _get_device()
    AutoConfig.register("openvla", OpenVLAConfig)
    AutoImageProcessor.register(OpenVLAConfig, PrismaticImageProcessor)
    AutoProcessor.register(OpenVLAConfig, PrismaticProcessor)
    AutoModelForVision2Seq.register(OpenVLAConfig, OpenVLAForActionPrediction)

    vla = AutoModelForVision2Seq.from_pretrained(
        pretrained_checkpoint,
        attn_implementation="flash_attention_2",
        torch_dtype=torch.bfloat16,
        load_in_8bit=load_in_8bit,
        load_in_4bit=load_in_4bit,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    if not load_in_8bit and not load_in_4bit:
        vla = vla.to(device)

    dataset_statistics_path = os.path.join(pretrained_checkpoint, "dataset_statistics.json")
    if os.path.isfile(dataset_statistics_path):
        with open(dataset_statistics_path) as f:
            vla.norm_stats = json.load(f)
    else:
        logging.warning(
            "No dataset_statistics.json found at %s. Action un-normalization may fail.",
            pretrained_checkpoint,
        )

    # Try AutoProcessor (works online); fall back to direct PrismaticProcessor instantiation
    # from the local snapshot when offline (HF tries to download processing_prismatic.py
    # via auto_map otherwise).
    try:
        processor = AutoProcessor.from_pretrained(pretrained_checkpoint, trust_remote_code=True)
    except OSError as e:
        logging.warning("AutoProcessor download failed (%s) — building PrismaticProcessor locally.", e)
        image_processor = PrismaticImageProcessor.from_pretrained(pretrained_checkpoint)
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(pretrained_checkpoint, trust_remote_code=False)
        processor = PrismaticProcessor(image_processor=image_processor, tokenizer=tokenizer)
    return vla, processor


def _crop_and_resize_tf(image_uint8: np.ndarray, crop_scale: float = 0.9) -> np.ndarray:
    """Center-crop then resize back to original size (matches OpenVLA training preprocessing)."""
    img_tf = tf.convert_to_tensor(image_uint8)
    img_f = tf.image.convert_image_dtype(img_tf, tf.float32)
    img_f = tf.expand_dims(img_f, 0)  # (1, H, W, C)

    s = tf.sqrt(tf.cast(crop_scale, tf.float32))
    offset = (1.0 - s) / 2.0
    bbox = tf.reshape([offset, offset, offset + s, offset + s], (1, 4))
    h, w = image_uint8.shape[0], image_uint8.shape[1]
    img_f = tf.image.crop_and_resize(img_f, bbox, [0], (h, w))
    img_f = tf.clip_by_value(img_f[0], 0.0, 1.0)
    out = tf.image.convert_image_dtype(img_f, tf.uint8, saturate=True)
    return out.numpy()


def _resize_for_openvla(img_uint8: np.ndarray) -> np.ndarray:
    """Encode as JPEG → decode → resize to 224×224 (matches RLDS dataloader)."""
    img_tf = tf.image.encode_jpeg(img_uint8)
    img_tf = tf.io.decode_image(img_tf, expand_animations=False, dtype=tf.uint8)
    img_tf = tf.image.resize(img_tf, (224, 224), method="lanczos3", antialias=True)
    img_tf = tf.cast(tf.clip_by_value(tf.round(img_tf), 0, 255), tf.uint8)
    return img_tf.numpy()


@torch.inference_mode()
def _get_action(
    vla,
    processor,
    pretrained_checkpoint: str,
    img_uint8: np.ndarray,  # (H, W, 3) uint8 — already 256×256 native
    task_label: str,
    unnorm_key: str,
    center_crop: bool,
) -> np.ndarray:
    """Run one OpenVLA forward pass; returns action array shape (7,)."""
    # Resize from 256 to 224 (or crop+resize) to match training distribution.
    img_224 = _resize_for_openvla(img_uint8)
    if center_crop:
        img_224 = _crop_and_resize_tf(img_uint8, crop_scale=0.9)
        img_224 = _resize_for_openvla(img_224)

    pil_image = Image.fromarray(img_224).convert("RGB")

    if "openvla-v01" in pretrained_checkpoint:
        prompt = (
            f"{OPENVLA_V01_SYSTEM_PROMPT} USER: What action should the robot take to "
            f"{task_label.lower()}? ASSISTANT:"
        )
    else:
        prompt = f"In: What action should the robot take to {task_label.lower()}?\nOut:"

    inputs = processor(prompt, pil_image).to(_get_device(), dtype=torch.bfloat16)
    action = vla.predict_action(**inputs, unnorm_key=unnorm_key, do_sample=False)
    return action  # numpy (7,) after predict_action


def _normalize_gripper(action: np.ndarray, binarize: bool = True) -> np.ndarray:
    """Map gripper from [0,1] -> [-1,+1]."""
    action = action.copy()
    action[..., -1] = 2.0 * action[..., -1] - 1.0
    if binarize:
        action[..., -1] = np.sign(action[..., -1])
    return action


def _invert_gripper(action: np.ndarray) -> np.ndarray:
    """Flip gripper sign (OpenVLA convention vs env convention)."""
    action = action.copy()
    action[..., -1] *= -1.0
    return action


# ---------------------------------------------------------------------------
# Async dataset writer (identical pattern to collect_rollouts.py)
# ---------------------------------------------------------------------------

_STOP = object()


class _AsyncDatasetWriter:
    def __init__(self, dataset: LeRobotDataset, save_only: str) -> None:
        self._dataset = dataset
        self._save_only = save_only
        self._queue: queue.Queue = queue.Queue()
        self._saved_episodes = 0
        self._errors: list[Exception] = []
        self._thread = threading.Thread(target=self._run, daemon=True, name="dataset-writer")
        self._thread.start()

    def submit(self, frames: list[dict], task: str, success: bool) -> None:
        self._queue.put((frames, task, success))

    def flush(self) -> int:
        self._queue.put(_STOP)
        self._thread.join()
        if self._errors:
            raise RuntimeError(f"Dataset writer encountered {len(self._errors)} error(s): {self._errors}")
        return self._saved_episodes

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            if item is _STOP:
                break
            frames, task, success = item
            try:
                if not _should_save(success, self._save_only) or not frames:
                    continue
                result_value = np.array([1 if success else 0], dtype=np.int64)
                for fr in frames:
                    self._dataset.add_frame({**fr, "result": result_value, "task": task})
                self._dataset.save_episode()
                self._saved_episodes += 1
            except Exception as e:
                logging.error("Dataset writer error: %s", e, exc_info=True)
                self._errors.append(e)


# ---------------------------------------------------------------------------
# Main collection loop
# ---------------------------------------------------------------------------


def _run_episode(
    env,
    initial_state,
    *,
    vla,
    processor,
    pretrained_checkpoint: str,
    unnorm_key: str,
    task_description: str,
    center_crop: bool,
    max_steps: int,
    num_steps_wait: int,
    action_perturber: ActionPerturber | None = None,
) -> tuple[list[dict], list[np.ndarray], bool]:
    """Run a single episode.

    Returns:
        frames:         list of dicts with observation/action keys (after wait period)
        replay_images:  list of 224×224 images for preview video
        success:        True if env returned done=True
    """
    env.reset()
    obs = env.set_init_state(initial_state)

    frames: list[dict] = []
    replay_images: list[np.ndarray] = []
    done = False
    t = 0

    while t < max_steps + num_steps_wait:
        try:
            # Stabilisation phase — take dummy actions, don't record.
            if t < num_steps_wait:
                obs, _r, done, _info = env.step([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])
                t += 1
                if done:
                    # Very rare: task already succeeded during wait phase — discard.
                    return frames, replay_images, False
                continue

            # Extract images (native 256×256).
            main_img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
            wrist_img = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])

            # Build state vector (8-dim: eef_pos[3] + axis_angle[3] + gripper[2]).
            state = np.concatenate(
                [
                    obs["robot0_eef_pos"],
                    _quat2axisangle(obs["robot0_eef_quat"]),
                    obs["robot0_gripper_qpos"],
                ]
            ).astype(np.float32)

            # Get action from OpenVLA (uses only main image, not wrist).
            action_raw = _get_action(
                vla,
                processor,
                pretrained_checkpoint,
                main_img,
                task_description,
                unnorm_key,
                center_crop,
            )
            # Post-process gripper: [0,1]->[-1,+1] binarize, then flip sign for env.
            action = _normalize_gripper(action_raw, binarize=True)
            action = _invert_gripper(action)
            action = action.astype(np.float32)
            if action_perturber is not None:
                action = action_perturber(action, step=t - num_steps_wait)

            # Save the frame (native resolution images for dataset; policy-res for preview).
            frames.append(
                {
                    "observation.images.main": main_img,
                    "observation.images.wrist": wrist_img,
                    "observation.state": state,
                    "action": action,
                }
            )
            replay_images.append(_resize_for_openvla(main_img))

            obs, _r, done, _info = env.step(action.tolist())
            t += 1
            if done:
                break

        except Exception as e:
            logging.error("Exception during rollout at t=%d: %s", t, e, exc_info=True)
            break

    return frames, replay_images, bool(done)


def collect(args: Args) -> None:
    if not (pathlib.Path(args.pretrained_checkpoint) / "config.json").is_file():
        raise FileNotFoundError("Pass --pretrained-checkpoint with a local OpenVLA checkpoint")
    np.random.seed(args.seed)
    quota_mode = validate_quota_args(
        args.target_successes_per_task,
        args.target_failures_per_task,
        args.max_attempts_per_phase,
    )
    perturbation_config = ActionPerturbationConfig(
        translation_std=args.perturb_translation_std,
        rotation_std=args.perturb_rotation_std,
        probability=args.perturb_probability,
        correlation=args.perturb_correlation,
        max_std=args.perturb_max_std,
        start_step=args.perturb_start_step,
        start_step_max=args.perturb_start_step_max,
        temporal_max_scale=args.perturb_temporal_max_scale,
        temporal_max_probability=args.perturb_temporal_max_probability,
        temporal_ramp_steps=args.perturb_temporal_ramp_steps,
    )
    perturbation_config.validate()
    if quota_mode:
        adapt_perturbation_config(
            perturbation_config,
            attempt=1,
            max_attempts=args.max_attempts_per_phase,
            max_scale=args.perturb_adaptive_max_scale,
            max_probability=args.perturb_adaptive_max_probability,
        )
    if quota_mode and args.save_only != "all":
        raise ValueError("Exact outcome quotas require --save-only all.")
    logging.info("Task suite: %s", args.task_suite_name)
    if quota_mode:
        logging.info(
            "Exact quota mode: clean successes=%d, perturbed failures=%d per task "
            "(--num-trials-per-task is ignored)",
            args.target_successes_per_task,
            args.target_failures_per_task,
        )
    logging.info("Loading OpenVLA from %s ...", args.pretrained_checkpoint)

    vla, processor = _load_openvla(args.pretrained_checkpoint, args.load_in_8bit, args.load_in_4bit)

    # Resolve un-normalization key (must match a key in norm_stats).
    unnorm_key = args.task_suite_name
    if hasattr(vla, "norm_stats"):
        if unnorm_key not in vla.norm_stats and f"{unnorm_key}_no_noops" in vla.norm_stats:
            unnorm_key = f"{unnorm_key}_no_noops"
        assert unnorm_key in vla.norm_stats, (
            f"Action un-norm key {unnorm_key!r} not found in vla.norm_stats. "
            f"Available: {list(vla.norm_stats.keys())}"
        )
    logging.info("Using unnorm_key=%s", unnorm_key)

    task_suite = benchmark.get_benchmark_dict()[args.task_suite_name]()
    num_tasks = task_suite.n_tasks
    max_steps = _max_steps_for(args.task_suite_name)

    dataset = _make_dataset(args)
    writer = _AsyncDatasetWriter(dataset, args.save_only)

    preview_dir = pathlib.Path(args.output_dir) / "preview_videos"
    if args.save_video_preview:
        preview_dir.mkdir(parents=True, exist_ok=True)

    rollout_summary: list[dict] = []
    total_episodes = 0
    total_successes = 0
    total_rollouts = 0
    total_rejected = 0

    task_ids = list(range(num_tasks)) if args.task_id_filter is None else list(args.task_id_filter)

    for task_id in tqdm.tqdm(task_ids, desc="tasks"):
        task = task_suite.get_task(task_id)
        initial_states = task_suite.get_task_init_states(task_id)
        task_description = task.language

        task_bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
        env = OffScreenRenderEnv(
            bddl_file_name=str(task_bddl),
            camera_heights=LIBERO_ENV_RESOLUTION,
            camera_widths=LIBERO_ENV_RESOLUTION,
        )
        env.seed(args.seed)

        task_episodes = 0
        task_successes = 0
        task_rollouts = 0
        task_rejected = 0

        # Use a pool of initial states, cycling through them if needed.
        trial_idx = 0
        saved_this_task = 0

        phases = (
            [
                ("clean-success", True, args.target_successes_per_task, False),
                ("perturbed-failure", False, args.target_failures_per_task, True),
            ]
            if quota_mode
            else [("rollout", None, args.num_trials_per_task, False)]
        )
        for phase_name, desired_success, phase_target, perturbed in phases:
            accepted_in_phase = 0
            attempts_in_phase = 0
            if phase_target == 0:
                continue
            max_phase_attempts = args.max_attempts_per_phase if quota_mode else math.inf
            with tqdm.tqdm(total=phase_target, desc=f"task {task_id} {phase_name}", leave=False) as pbar:
                while accepted_in_phase < phase_target and attempts_in_phase < max_phase_attempts:
                    init_state = initial_states[trial_idx % len(initial_states)]
                    trial_idx += 1
                    attempts_in_phase += 1

                    action_perturber = None
                    if perturbed:
                        perturb_seed = args.seed + task_id * 1_000_003 + attempts_in_phase * 97
                        episode_config, _perturb_scale = adapt_perturbation_config(
                            perturbation_config,
                            attempt=attempts_in_phase,
                            max_attempts=max_phase_attempts,
                            max_scale=args.perturb_adaptive_max_scale,
                            max_probability=args.perturb_adaptive_max_probability,
                        )
                        action_perturber = ActionPerturber(episode_config, perturb_seed)

                    frames, replay_images, success = _run_episode(
                        env,
                        init_state,
                        vla=vla,
                        processor=processor,
                        pretrained_checkpoint=args.pretrained_checkpoint,
                        unnorm_key=unnorm_key,
                        task_description=task_description,
                        center_crop=args.center_crop,
                        max_steps=max_steps,
                        num_steps_wait=args.num_steps_wait,
                        action_perturber=action_perturber,
                    )
                    task_rollouts += 1

                    if (quota_mode and not frames) or (desired_success is not None and success != desired_success):
                        task_rejected += 1
                        continue

                    accepted_in_phase += 1
                    task_episodes += 1
                    total_episodes += 1
                    if success:
                        task_successes += 1
                        total_successes += 1
                    saved_this_task += 1
                    pbar.update(1)

                    rollout_summary.append(
                        {
                            "task_id": task_id,
                            "task": str(task_description),
                            "trial_in_task": saved_this_task,
                            "success": success,
                            "num_frames": len(frames),
                            "collection_phase": "perturbed_failure" if perturbed else "clean",
                            "perturbed": perturbed,
                            "perturb_start_step": (
                                action_perturber.start_step if action_perturber is not None else None
                            ),
                            "perturb_first_applied_step": (
                                action_perturber.applied_steps[0]
                                if action_perturber is not None and action_perturber.applied_steps
                                else None
                            ),
                            "perturb_steps": (
                                list(action_perturber.applied_steps) if action_perturber is not None else []
                            ),
                            "perturb_translation_std": (
                                action_perturber.config.translation_std if action_perturber is not None else None
                            ),
                            "perturb_rotation_std": (
                                action_perturber.config.rotation_std if action_perturber is not None else None
                            ),
                            "perturb_probability": (
                                action_perturber.config.probability if action_perturber is not None else None
                            ),
                        }
                    )

                    if args.save_video_preview and replay_images:
                        suffix = "success" if success else "failure"
                        slug = task_description.replace(" ", "_").replace("/", "_")[:50]
                        imageio.mimwrite(
                            preview_dir / f"task{task_id:02d}_ep{saved_this_task:03d}_{slug}_{suffix}.mp4",
                            [np.asarray(x) for x in replay_images],
                            fps=args.fps,
                        )

                    writer.submit(frames, str(task_description), success)

            if accepted_in_phase != phase_target:
                env.close()
                writer.flush()
                raise RuntimeError(
                    f"Task {task_id} {phase_name} phase accepted {accepted_in_phase} / "
                    f"{phase_target} requested outcomes after {attempts_in_phase} attempts. "
                    "Increase --max-attempts-per-phase or tune the mild perturbation settings."
                )

        env.close()
        total_rollouts += task_rollouts
        total_rejected += task_rejected
        logging.info(
            "task %d (%s): accepted success %d / %d; rollouts=%d rejected=%d",
            task_id,
            task_description,
            task_successes,
            task_episodes,
            task_rollouts,
            task_rejected,
        )

    saved_episodes = writer.flush()

    logging.info(
        "Done. accepted=%d successes=%d rollouts=%d rejected=%d saved=%d -> %s",
        total_episodes,
        total_successes,
        total_rollouts,
        total_rejected,
        saved_episodes,
        args.output_dir,
    )

    summary_path = pathlib.Path(args.output_dir) / "rollout_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "task_suite_name": args.task_suite_name,
                "num_trials_per_task": args.num_trials_per_task,
                "accepted_target_per_task": (
                    args.target_successes_per_task + args.target_failures_per_task
                    if quota_mode
                    else args.num_trials_per_task
                ),
                "save_only": args.save_only,
                "quota_mode": quota_mode,
                "target_successes_per_task": args.target_successes_per_task,
                "target_failures_per_task": args.target_failures_per_task,
                "perturbation": dataclasses.asdict(perturbation_config),
                "perturb_adaptive_max_scale": args.perturb_adaptive_max_scale,
                "perturb_adaptive_max_probability": args.perturb_adaptive_max_probability,
                "total_attempted": total_episodes,
                "total_rollouts": total_rollouts,
                "total_rejected": total_rejected,
                "total_successes": total_successes,
                "total_saved": saved_episodes,
                "success_rate": total_successes / max(total_episodes, 1),
                "model": {
                    "pretrained_checkpoint": args.pretrained_checkpoint,
                    "center_crop": args.center_crop,
                    "unnorm_key": unnorm_key,
                },
                "timestamp": time.time(),
                "episodes": rollout_summary,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    collect(tyro.cli(Args))
