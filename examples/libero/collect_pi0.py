"""Collect Pi0 LIBERO rollouts as LeRobot v3 episodes.

Requires LIBERO, LeRobot, and an OpenPI-compatible policy WebSocket server.
The server and its weights are supplied separately.
"""

from __future__ import annotations

# from _ensure_python311 import ensure_python311
# ensure_python311(__file__)
import collections
import concurrent.futures as _cf
import dataclasses
import itertools
import json
import logging
import math
import pathlib
import queue
import shutil
import threading
import time

import imageio
import numpy as np
import tqdm
import tyro
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from openpi_client import image_tools
from openpi_client import websocket_client_policy as _websocket_client_policy

try:
    from examples.libero.rollout_perturbation import (
        ActionPerturbationConfig,
        ActionPerturber,
        adapt_perturbation_config,
        validate_quota_args,
    )
except ImportError:  # Support executing this file from outside the repository root.
    from rollout_perturbation import (
        ActionPerturbationConfig,
        ActionPerturber,
        adapt_perturbation_config,
        validate_quota_args,
    )

LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]
LIBERO_ENV_RESOLUTION = 256  # native LIBERO render size, matches reference dataset


@dataclasses.dataclass
class Args:
    # ---- Model server ----
    host: str = "127.0.0.1"
    port: int = 2111
    resize_size: int = 224  # what the policy expects
    replan_steps: int = 5
    safety_metadata: bool = False

    # ---- LIBERO env ----
    task_suite_name: str = "libero_10"  # libero_spatial / libero_object / libero_goal / libero_10 / libero_90
    num_steps_wait: int = 25
    num_trials_per_task: int = 10
    task_id_filter: tuple[int, ...] | None = None  # subset of task ids; None = all

    # ---- Throughput ----
    num_workers: int = 8  # parallel envs per task

    # ---- Output dataset ----
    output_dir: str = str(pathlib.Path(__file__).resolve().parents[2] / "rollouts/pi0_libero")
    repo_id: str = "pi0fast_libero_rollouts"
    robot_type: str = "panda"
    fps: int = 10
    overwrite: bool = False
    save_only: str = "all"  # all | success | failure
    save_dataset: bool = True  # disable to evaluate rollouts without writing frames/videos
    save_video_preview: bool = True  # also write per-episode mp4 preview next to dataset
    save_rollout_visualization: bool = False  # save annotated rollout video without dataset frames
    resume_from_partial: bool = False  # continue completed-task checkpoint in output_dir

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
    # Optional within-episode ramp: later control steps receive stronger and
    # slightly more frequent perturbations. None keeps the legacy behavior.
    perturb_temporal_max_scale: float = 1.0
    perturb_temporal_max_probability: float | None = None
    perturb_temporal_ramp_steps: int | None = None

    seed: int = 7


def _quat2axisangle(quat: np.ndarray) -> np.ndarray:
    """Quaternion (xyzw) -> axis-angle (3,). Copied from robosuite."""
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def _write_rollout_visualization(
    replay_images: list[np.ndarray],
    safety_events: list[dict],
    out_path: pathlib.Path,
    *,
    fps: int,
    success: bool,
    replan_steps: int,
) -> pathlib.Path | None:
    """Write an annotated video; this is independent of LeRobot saving."""
    if not replay_images:
        return None
    try:
        import imageio.v2 as imageio
        from PIL import Image, ImageDraw, ImageFont
    except Exception as exc:
        logging.warning("Cannot render rollout visualization: %s", exc)
        return None
    events = {max(0, int(e.get("timestep", 0))): e for e in safety_events if bool(e.get("triggered", False))}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default()
    try:
        with imageio.get_writer(out_path, fps=max(1, int(fps)), macro_block_size=1) as writer:
            active = None
            active_until = -1
            for frame_index, frame in enumerate(replay_images):
                image = Image.fromarray(np.asarray(frame).astype(np.uint8)).convert("RGB")
                draw = ImageDraw.Draw(image)
                event = events.get(frame_index)
                if event is not None:
                    active, active_until = event, frame_index + max(1, int(replan_steps)) - 1
                    changed = int(event.get("selected_index", 0)) != 0
                    event_color = (255, 45, 45) if changed else (255, 190, 0)
                    for width in range(5):
                        draw.rectangle(
                            (width, width, image.width - 1 - width, image.height - 1 - width), outline=event_color
                        )
                elif frame_index <= active_until:
                    draw.rectangle((0, 0, image.width - 1, image.height - 1), outline=(255, 190, 0), width=3)
                if active is not None and frame_index <= active_until:
                    changed = int(active.get("selected_index", 0)) != 0
                    label = "INTERVENTION" if changed else "RISK TRIGGER (original kept)"
                    text = (
                        f"{label} t={int(active.get('timestep', frame_index))} "
                        f"risk {float(active.get('original_score', 0.0)):.3f}->"
                        f"{float(active.get('selected_score', 0.0)):.3f} "
                        f"candidate={int(active.get('selected_index', 0))}"
                    )
                    fill = (120, 0, 0) if changed else (110, 75, 0)
                    draw.rectangle((0, 0, min(image.width, 520), 22), fill=fill)
                    draw.text((6, 5), text, fill=(255, 255, 255), font=font)
                footer = f"step={frame_index}  {'SUCCESS' if success else 'FAILURE'}"
                draw.rectangle((0, image.height - 20, image.width, image.height), fill=(0, 0, 0))
                draw.text((6, image.height - 17), footer, fill=(255, 255, 255), font=font)
                writer.append_data(np.asarray(image))
        return out_path
    except Exception as exc:
        logging.warning("Failed to write rollout visualization %s: %s", out_path, exc)
        return None


def _build_features() -> dict:
    """LeRobot v3 schema with per-frame result."""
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


def _get_libero_env(task, resolution: int, seed: int):
    task_description = task.language
    task_bddl_file = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env = OffScreenRenderEnv(
        bddl_file_name=task_bddl_file,
        camera_heights=resolution,
        camera_widths=resolution,
    )
    env.seed(seed)
    return env, task_description


def _max_steps_for(task_suite_name: str) -> int:
    return {
        "libero_spatial": 220,
        "libero_object": 280,
        "libero_goal": 300,
        "libero_10": 535,
        "libero_90": 400,
    }[task_suite_name]


def _make_dataset(args: Args) -> LeRobotDataset:
    out = pathlib.Path(args.output_dir)
    if out.exists():
        if args.overwrite:
            shutil.rmtree(out)
        else:
            raise FileExistsError(
                f"{out} already exists. Pass --overwrite to recreate it, or pick a different --output_dir."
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
    raise ValueError(f"Unknown --save_only={save_only!r}")


# Sentinel to signal the writer thread to stop.
_STOP = object()


class _AsyncDatasetWriter:
    """Runs add_frame / save_episode on a dedicated background thread.

    The rollout loop calls `submit(frames, task, success)` and immediately
    continues to the next episode. The writer thread owns the dataset object
    and processes episodes in order from a queue.

    Call `flush()` after the rollout loop finishes to wait for all pending
    writes to complete before reading `saved_episodes`.
    """

    def __init__(self, dataset: LeRobotDataset, save_only: str) -> None:
        self._dataset = dataset
        self._save_only = save_only
        self._queue: queue.Queue = queue.Queue(maxsize=2)
        self._saved_episodes = 0
        self._errors: list[Exception] = []
        self._thread = threading.Thread(target=self._run, daemon=True, name="dataset-writer")
        self._thread.start()

    def submit(
        self,
        frames: list[dict],
        task: str,
        success: bool,
    ) -> None:
        """Non-blocking. Enqueues the episode for writing."""
        self._queue.put((frames, task, success))

    def flush(self) -> int:
        """Block until all queued episodes are written. Returns saved_episodes count."""
        self._queue.put(_STOP)
        self._thread.join()
        if self._errors:
            raise RuntimeError(f"Dataset writer encountered {len(self._errors)} error(s): {self._errors}")
        self._dataset.finalize()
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


def _run_episode(
    env,
    initial_state,
    *,
    client,
    task_description: str,
    resize_size: int,
    replan_steps: int,
    max_steps: int,
    num_steps_wait: int,
    task_index: int,
    action_perturber: ActionPerturber | None = None,
    record_data: bool = True,
    save_visualization: bool = False,
) -> tuple[list[dict], list[np.ndarray], bool, bool, "_websocket_client_policy.WebsocketClientPolicy"]:
    """Roll out a single episode.

    Returns:
        frames:         per-frame dicts (after wait phase) suitable for LeRobotDataset.add_frame
        replay_images:  preview images for the mp4
        success:        env returned done=True
        max_steps_hit:  True if episode hit max_steps without env.done
        client:         possibly recreated websocket client
    """
    env.reset()
    obs = env.set_init_state(initial_state)

    action_plan: collections.deque = collections.deque()
    frames: list[dict] = []
    replay_images: list[np.ndarray] = []
    done = False
    t = 0
    safety_events: list[dict] = []

    while t < max_steps + num_steps_wait:
        try:
            if t < num_steps_wait:
                obs, _r, done, _info = env.step(LIBERO_DUMMY_ACTION)
                t += 1
                if done:
                    return frames, replay_images, False, False, client
                continue

            main_img_native = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
            wrist_img_native = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])

            main_img_policy = image_tools.convert_to_uint8(
                image_tools.resize_with_pad(main_img_native, resize_size, resize_size)
            )
            wrist_img_policy = image_tools.convert_to_uint8(
                image_tools.resize_with_pad(wrist_img_native, resize_size, resize_size)
            )

            state = np.concatenate(
                (
                    obs["robot0_eef_pos"],
                    _quat2axisangle(obs["robot0_eef_quat"]),
                    obs["robot0_gripper_qpos"],
                )
            ).astype(np.float32)

            if not action_plan:
                element = {
                    "observation/image": main_img_policy,
                    "observation/wrist_image": wrist_img_policy,
                    "observation/state": state,
                    "prompt": str(task_description),
                }
                if getattr(client, "_rollout_safety_metadata", False):
                    element["safety_task_index"] = int(task_index)
                    element["safety_timestep"] = int(t - num_steps_wait)
                try:
                    policy_response = client.infer(element)
                except Exception as e:
                    logging.warning("Policy infer failed (%s). Reconnecting and retrying once.", e)
                    reconnect_host = getattr(client, "_rollout_host", "127.0.0.1")
                    reconnect_port = getattr(client, "_rollout_port", 8000)
                    client = _websocket_client_policy.WebsocketClientPolicy(reconnect_host, reconnect_port)
                    client._rollout_host = reconnect_host
                    client._rollout_port = reconnect_port
                    policy_response = client.infer(element)
                action_chunk = policy_response["actions"]
                selection = policy_response.get("safety_selection")
                if isinstance(selection, dict):
                    safety_events.append(dict(selection))
                if len(action_chunk) < replan_steps:
                    raise RuntimeError(f"Policy returned chunk len={len(action_chunk)}, want >= {replan_steps}")
                action_plan.extend(action_chunk[:replan_steps])

            action = np.asarray(action_plan.popleft(), dtype=np.float32)
            if action_perturber is not None:
                action = action_perturber(action, step=t - num_steps_wait)

            frame_record = {
                "observation.images.main": main_img_native,
                "observation.images.wrist": wrist_img_native,
                "observation.state": state,
                "action": action,
            }
            frames.append(frame_record if record_data else {})
            if record_data or save_visualization:
                replay_images.append(main_img_policy)

            obs, _reward, done, _info = env.step(action.tolist())
            t += 1
            if done:
                break

        except Exception as e:
            logging.error("Exception during rollout at t=%d: %s", t, e, exc_info=True)
            break

    max_steps_hit = (not done) and (t >= max_steps + num_steps_wait)
    # Keep the public tuple stable; attach replan-level metadata to the client
    # so the worker can summarize it without adding unsupported dataset fields.
    client._rollout_safety_events = safety_events
    return frames, replay_images, bool(done), max_steps_hit, client


def collect(args: Args) -> None:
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
    logging.info("Task suite: %s | num_workers=%d", args.task_suite_name, args.num_workers)
    if quota_mode:
        logging.info(
            "Exact quota mode: clean successes=%d, perturbed failures=%d per task "
            "(--num-trials-per-task is ignored)",
            args.target_successes_per_task,
            args.target_failures_per_task,
        )

    task_suite = benchmark.get_benchmark_dict()[args.task_suite_name]()
    num_tasks = task_suite.n_tasks
    max_steps = _max_steps_for(args.task_suite_name)

    # Per-worker websocket clients — sharing across threads inside the openpi
    def _make_client():
        client = _websocket_client_policy.WebsocketClientPolicy(args.host, args.port)
        client._rollout_host = args.host
        client._rollout_port = args.port
        client._rollout_safety_metadata = bool(args.safety_metadata)
        return client

    writer = None
    if args.save_dataset:
        dataset = _make_dataset(args)
        writer = _AsyncDatasetWriter(dataset, args.save_only)
    else:
        logging.info("Evaluation-only mode: no LeRobot frames or videos will be written")

    preview_dir = pathlib.Path(args.output_dir) / "preview_videos"
    if args.save_video_preview:
        preview_dir.mkdir(parents=True, exist_ok=True)

    rollout_summary: list[dict] = []
    total_episodes, total_successes = 0, 0
    total_rollouts, total_rejected = 0, 0
    summary_lock = threading.Lock()

    task_ids = list(range(num_tasks)) if args.task_id_filter is None else list(args.task_id_filter)
    completed_task_ids: list[int] = []

    if args.resume_from_partial:
        partial_path = pathlib.Path(args.output_dir) / "rollout_summary_partial.json"
        if partial_path.is_file():
            partial = json.loads(partial_path.read_text())
            if partial.get("task_suite_name") != args.task_suite_name:
                raise ValueError(
                    "Partial summary task suite does not match current run: "
                    f"{partial.get('task_suite_name')!r} != {args.task_suite_name!r}"
                )
            if int(partial.get("num_trials_per_task", -1)) != args.num_trials_per_task:
                raise ValueError(
                    "Partial summary trials-per-task does not match current run: "
                    f"{partial.get('num_trials_per_task')!r} != {args.num_trials_per_task!r}"
                )
            completed_task_ids = [int(task_id) for task_id in partial.get("completed_task_ids", [])]
            completed_set = set(completed_task_ids)
            task_ids = [task_id for task_id in task_ids if task_id not in completed_set]
            rollout_summary = list(partial.get("episodes", []))
            total_episodes = int(partial.get("total_attempted", 0))
            total_successes = int(partial.get("total_successes", 0))
            total_rollouts = int(partial.get("total_rollouts", 0))
            total_rejected = int(partial.get("total_rejected", 0))
            logging.info(
                "Resuming from %s: completed tasks=%s, remaining tasks=%s",
                partial_path,
                completed_task_ids,
                task_ids,
            )
        else:
            logging.info("Resume requested but no partial summary exists at %s; starting fresh", partial_path)

    def _summary_payload(*, is_partial: bool) -> dict:
        return {
            "task_suite_name": args.task_suite_name,
            "num_trials_per_task": args.num_trials_per_task,
            "accepted_target_per_task": (
                args.target_successes_per_task + args.target_failures_per_task
                if quota_mode
                else args.num_trials_per_task
            ),
            "num_workers": args.num_workers,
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
            "total_saved": 0,
            "success_rate": total_successes / max(total_episodes, 1),
            "policy": {"host": args.host, "port": args.port},
            "timestamp": time.time(),
            "is_partial": is_partial,
            "completed_task_ids": completed_task_ids,
            "episodes": rollout_summary,
        }

    def _write_summary(path: pathlib.Path, *, is_partial: bool) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(_summary_payload(is_partial=is_partial), indent=2))

    for task_id in tqdm.tqdm(task_ids, desc="tasks"):
        task = task_suite.get_task(task_id)
        initial_states = task_suite.get_task_init_states(task_id)
        task_description = task.language
        task_bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file

        # One env + one client per worker; trial_iter feeds initial states.
        trial_counter = itertools.count()
        trial_lock = threading.Lock()
        saved_target = (
            args.target_successes_per_task + args.target_failures_per_task if quota_mode else args.num_trials_per_task
        )
        progress = {"saved": 0, "success": 0, "rollouts": 0, "rejected": 0}
        progress_lock = threading.Lock()

        def _next_trial_idx(trial_lock=trial_lock, trial_counter=trial_counter) -> int:
            with trial_lock:
                return next(trial_counter)

        def _worker(
            worker_id: int,
            *,
            desired_success: bool | None,
            phase_target: int,
            phase: dict[str, int],
            perturbed: bool,
            task_bddl=task_bddl,
            progress_lock=progress_lock,
            initial_states=initial_states,
            task_id=task_id,
            task_description=task_description,
            progress=progress,
            next_trial_idx=_next_trial_idx,
        ):
            env = OffScreenRenderEnv(
                bddl_file_name=str(task_bddl),
                camera_heights=LIBERO_ENV_RESOLUTION,
                camera_widths=LIBERO_ENV_RESOLUTION,
            )
            env.seed(args.seed + worker_id)
            client = _make_client()
            try:
                while True:
                    with progress_lock:
                        if phase["accepted"] >= phase_target:
                            return
                        if phase["started"] >= phase["max_attempts"]:
                            return
                        # Reserving at most the remaining number of slots avoids
                        # overshooting an exact quota with concurrent workers.
                        if phase["accepted"] + phase["in_flight"] >= phase_target:
                            should_wait = True
                        else:
                            should_wait = False
                            phase["started"] += 1
                            phase["in_flight"] += 1
                            phase_attempt = phase["started"]
                    if should_wait:
                        time.sleep(0.05)
                        continue
                    trial_idx = next_trial_idx()
                    init_state = initial_states[trial_idx % len(initial_states)]

                    action_perturber = None
                    if perturbed:
                        perturb_seed = args.seed + task_id * 1_000_003 + phase_attempt * 97
                        episode_config, _perturb_scale = adapt_perturbation_config(
                            perturbation_config,
                            attempt=phase_attempt,
                            max_attempts=phase["max_attempts"],
                            max_scale=args.perturb_adaptive_max_scale,
                            max_probability=args.perturb_adaptive_max_probability,
                        )
                        action_perturber = ActionPerturber(episode_config, perturb_seed)

                    frames, replay_images, success, max_steps_hit, client = _run_episode(
                        env,
                        init_state,
                        client=client,
                        task_description=task_description,
                        resize_size=args.resize_size,
                        replan_steps=args.replan_steps,
                        max_steps=max_steps,
                        num_steps_wait=args.num_steps_wait,
                        task_index=task_id,
                        action_perturber=action_perturber,
                        record_data=args.save_dataset,
                        save_visualization=args.save_rollout_visualization,
                    )
                    safety_events = list(getattr(client, "_rollout_safety_events", []))

                    if max_steps_hit:
                        logging.debug(
                            "task %d worker %d trial %d: max_steps hit (counted as failure)",
                            task_id,
                            worker_id,
                            trial_idx,
                        )
                        # Fall through — count as a failure episode, don't retry.

                    with progress_lock:
                        phase["in_flight"] -= 1
                        progress["rollouts"] += 1
                        wanted_outcome = (not quota_mode or bool(frames)) and (
                            desired_success is None or success == desired_success
                        )
                        if phase["accepted"] >= phase_target or not wanted_outcome:
                            progress["rejected"] += 1
                            accept = False
                        else:
                            accept = True
                            phase["accepted"] += 1
                            progress["saved"] += 1
                            if success:
                                progress["success"] += 1
                            ep_in_task = progress["saved"]

                    if not accept:
                        continue

                    suffix = "success" if success else "failure"

                    with summary_lock:
                        rollout_summary.append(
                            {
                                "task_id": task_id,
                                "task": str(task_description),
                                "episode_idx_in_task": ep_in_task,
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
                                "safety_replans": len(safety_events),
                                "safety_trigger_count": sum(
                                    bool(event.get("triggered", False)) for event in safety_events
                                ),
                                "safety_selected_nonoriginal_count": sum(
                                    int(event.get("selected_index", 0)) != 0 for event in safety_events
                                ),
                                "safety_score_improvement_mean": (
                                    float(np.mean([event.get("score_improvement", 0.0) for event in safety_events]))
                                    if safety_events
                                    else None
                                ),
                                "safety_events": safety_events,
                            }
                        )

                    if args.save_dataset and args.save_video_preview and replay_images:
                        slug = task_description.replace(" ", "_").replace("/", "_")[:50]
                        imageio.mimwrite(
                            preview_dir / f"task{task_id:02d}_ep{ep_in_task:03d}_{slug}_{suffix}.mp4",
                            [np.asarray(x) for x in replay_images],
                            fps=args.fps,
                        )

                    if args.save_rollout_visualization and replay_images:
                        viz_dir = pathlib.Path(args.output_dir) / "rollout_visualizations"
                        viz_path = viz_dir / f"task{task_id:02d}_ep{ep_in_task:03d}_{suffix}.mp4"
                        written_viz = _write_rollout_visualization(
                            replay_images,
                            safety_events,
                            viz_path,
                            fps=args.fps,
                            success=success,
                            replan_steps=args.replan_steps,
                        )
                        logging.info(
                            "Rollout visualization: task=%d episode=%d path=%s", task_id, ep_in_task, written_viz
                        )

                    if writer is not None:
                        writer.submit(frames, str(task_description), success)
            finally:
                env.close()

        phases = (
            [
                ("clean-success", True, args.target_successes_per_task, False),
                ("perturbed-failure", False, args.target_failures_per_task, True),
            ]
            if quota_mode
            else [("rollout", None, saved_target, False)]
        )
        for phase_name, desired_success, phase_target, perturbed in phases:
            if phase_target == 0:
                continue
            phase = {
                "accepted": 0,
                "started": 0,
                "in_flight": 0,
                "max_attempts": args.max_attempts_per_phase if quota_mode else math.inf,
            }
            with tqdm.tqdm(total=phase_target, desc=f"task {task_id} {phase_name}", leave=False) as pbar:
                with _cf.ThreadPoolExecutor(max_workers=args.num_workers) as pool:
                    futures = [
                        pool.submit(
                            _worker,
                            i,
                            desired_success=desired_success,
                            phase_target=phase_target,
                            phase=phase,
                            perturbed=perturbed,
                        )
                        for i in range(args.num_workers)
                    ]
                    last_accepted = 0
                    while True:
                        with progress_lock:
                            cur = phase["accepted"]
                        if cur > last_accepted:
                            pbar.update(cur - last_accepted)
                            last_accepted = cur
                        if all(f.done() for f in futures):
                            break
                        time.sleep(0.5)
                    for f in futures:
                        f.result()
            if phase["accepted"] != phase_target:
                if writer is not None:
                    writer.flush()
                raise RuntimeError(
                    f"Task {task_id} {phase_name} phase accepted {phase['accepted']} / "
                    f"{phase_target} requested outcomes after {phase['started']} attempts. "
                    "Increase --max-attempts-per-phase or tune the mild perturbation settings."
                )

        with progress_lock:
            total_episodes += progress["saved"]
            total_successes += progress["success"]
            total_rollouts += progress["rollouts"]
            total_rejected += progress["rejected"]
            logging.info(
                "task %d (%s): accepted success %d / %d; rollouts=%d rejected=%d",
                task_id,
                task_description,
                progress["success"],
                progress["saved"],
                progress["rollouts"],
                progress["rejected"],
            )
        completed_task_ids.append(task_id)
        _write_summary(
            pathlib.Path(args.output_dir) / "rollout_summary_partial.json",
            is_partial=True,
        )

    # Wait for all queued episodes to finish writing.
    saved_episodes = writer.flush() if writer is not None else 0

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
    # Keep the final saved-frame count distinct from the per-task partial
    # checkpoints, which are written before the asynchronous writer flushes.
    final_payload = _summary_payload(is_partial=False)
    final_payload["total_saved"] = saved_episodes
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(final_payload, indent=2))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    collect(tyro.cli(Args))
