#!/usr/bin/env python3
"""Collect clean pi0.5 RoboTwin rollouts as a LeRobot v3 dataset.

This file deliberately lives outside RoboTwin.  Set ROBOTWIN_ROOT/PYTHONPATH (the
companion shell script does this) and it reuses RoboTwin's environment and pi05
policy without copying either dependency.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import random
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import yaml

# The host pose environment has an optional flash-attn binary built against a
# different torch ABI. OpenPI uses eager attention, so do not probe it.
sys.modules["flash_attn"] = None

try:
    # LeRobot v0.4+ (used by this openpi checkout).
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
except ImportError:
    # RoboTwin's pi05 checkout vendors the older module layout.
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--robotwin-root", type=Path, required=True)
    p.add_argument("--task", action="append", required=True, help="Task name; repeat for multiple tasks")
    p.add_argument("--task-config", default="aloha-agilex_clean_50")
    p.add_argument("--train-config-name", default="pi05_aloha_full_base")
    p.add_argument("--model-name", required=True)
    p.add_argument("--checkpoint-id", type=int, default=40000)
    p.add_argument("--pi0-step", type=int, default=50)
    p.add_argument("--instruction-type", default="unseen")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--repo-id", default="pi05_robotwin_rollouts")
    p.add_argument("--robot-type", default="aloha")
    p.add_argument("--fps", type=int, default=10)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--num-rollouts-per-task", type=int, default=20)
    p.add_argument("--seed", type=int, default=0, help="RoboTwin seed shard, matching eval_policy.py")
    p.add_argument("--skip-expert-check", action="store_true")
    return p.parse_args()


def jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    return value


def prepare_imports(root: Path):
    os.chdir(root)
    for entry in (root, root / "policy", root / "description" / "utils"):
        sys.path.insert(0, str(entry))
    from envs import CONFIGS_PATH
    from envs.utils.create_actor import UnStableError
    from generate_episode_instructions import generate_episode_descriptions

    return Path(CONFIGS_PATH), UnStableError, generate_episode_descriptions


def load_env_args(root: Path, configs_path: Path, task: str, task_config: str, output_dir: Path) -> dict:
    with (root / "task_config" / f"{task_config}.yml").open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    with (configs_path / "_embodiment_config.yml").open(encoding="utf-8") as f:
        embodiments = yaml.safe_load(f)
    with (configs_path / "_camera_config.yml").open(encoding="utf-8") as f:
        cameras = yaml.safe_load(f)

    cfg.update(task_name=task, task_config=task_config, policy_name="pi05", ckpt_setting="collector")
    cfg.update(eval_mode=True, collect_data=False, eval_video_log=False, render_freq=0)
    cfg["save_path"] = str(output_dir)
    cam = cameras[cfg["camera"]["head_camera_type"]]
    cfg["head_camera_h"], cfg["head_camera_w"] = cam["h"], cam["w"]
    embodiment = cfg["embodiment"]
    if len(embodiment) == 1:
        cfg["left_robot_file"] = cfg["right_robot_file"] = embodiments[embodiment[0]]["file_path"]
        cfg["dual_arm_embodied"] = True
    elif len(embodiment) == 3:
        cfg["left_robot_file"] = embodiments[embodiment[0]]["file_path"]
        cfg["right_robot_file"] = embodiments[embodiment[1]]["file_path"]
        cfg["embodiment_dis"], cfg["dual_arm_embodied"] = embodiment[2], False
    else:
        raise ValueError(f"Invalid embodiment: {embodiment}")
    for side in ("left", "right"):
        with (Path(cfg[f"{side}_robot_file"]) / "config.yml").open(encoding="utf-8") as f:
            cfg[f"{side}_embodiment_config"] = yaml.safe_load(f)
    return cfg


def make_env(task: str):
    module = importlib.import_module(f"envs.{task}")
    return getattr(module, task)()


def valid_seed(env, cfg: dict, seed: int, episode_id: int, unstable_error: type) -> tuple[bool, dict | None]:
    try:
        env.setup_demo(now_ep_num=episode_id, seed=seed, is_test=True, **cfg)
        info = env.play_once()
        valid = bool(env.plan_success and env.check_success())
        env.close_env()
        return valid, info
    except unstable_error:
        env.close_env()
        return False, None
    except Exception:
        traceback.print_exc()
        env.close_env()
        return False, None


def encode_obs(obs: dict) -> tuple[list[np.ndarray], np.ndarray]:
    images = [obs["observation"][name]["rgb"] for name in ("head_camera", "right_camera", "left_camera")]
    return images, np.asarray(obs["joint_action"]["vector"], dtype=np.float32)


def build_features(height: int, width: int, action_dim: int) -> dict:
    image = {"dtype": "video", "shape": (height, width, 3), "names": ["height", "width", "channel"]}
    joint_names = [
        "left_waist",
        "left_shoulder",
        "left_elbow",
        "left_forearm_roll",
        "left_wrist_angle",
        "left_wrist_rotate",
        "left_gripper",
        "right_waist",
        "right_shoulder",
        "right_elbow",
        "right_forearm_roll",
        "right_wrist_angle",
        "right_wrist_rotate",
        "right_gripper",
    ]
    names = joint_names if action_dim == len(joint_names) else [f"joint_{i}" for i in range(action_dim)]
    return {
        "observation.images.cam_high": dict(image),
        "observation.images.cam_left_wrist": dict(image),
        "observation.images.cam_right_wrist": dict(image),
        "observation.state": {"dtype": "float32", "shape": (action_dim,), "names": {"motors": names}},
        "action": {"dtype": "float32", "shape": (action_dim,), "names": {"motors": names}},
        "result": {"dtype": "int64", "shape": (1,), "names": None},
    }


def make_dataset(cli: argparse.Namespace, cfg: dict, action_dim: int) -> LeRobotDataset:
    output = cli.output_dir.resolve()
    if output.exists() and cli.overwrite:
        import shutil

        shutil.rmtree(output)
    elif output.exists():
        raise FileExistsError(f"{output} already exists; pass --overwrite or choose another --output-dir")
    return LeRobotDataset.create(
        repo_id=cli.repo_id,
        fps=cli.fps,
        features=build_features(cfg["head_camera_h"], cfg["head_camera_w"], action_dim),
        root=str(output),
        robot_type=cli.robot_type,
        use_videos=True,
        image_writer_threads=4,
        image_writer_processes=0,
    )


def save_lerobot_episode(dataset: LeRobotDataset, frames: list[dict], instruction: str, success: bool) -> None:
    result = np.array([int(success)], dtype=np.int64)
    for frame in frames:
        dataset.add_frame({**frame, "result": result, "task": instruction})
    dataset.save_episode()


def rollout(env, model, deploy, instruction: str) -> tuple[bool, list[dict]]:
    env.set_instruction(instruction=instruction)
    deploy.reset_model(model)
    frames: list[dict] = []
    while env.take_action_cnt < env.step_lim and not env.eval_success:
        obs = env.get_obs()
        images, state = encode_obs(obs)
        if model.observation_window is None:
            model.set_language(instruction)
        model.update_observation_window(images, state)
        actions = np.asarray(model.get_action()[: model.pi0_step], dtype=np.float32)
        for policy_action in actions:
            if env.take_action_cnt >= env.step_lim or env.eval_success:
                break
            executed = policy_action.copy()
            frames.append(
                {
                    "observation.images.cam_high": np.ascontiguousarray(images[0], dtype=np.uint8),
                    "observation.images.cam_right_wrist": np.ascontiguousarray(images[1], dtype=np.uint8),
                    "observation.images.cam_left_wrist": np.ascontiguousarray(images[2], dtype=np.uint8),
                    "observation.state": state.copy(),
                    "action": executed.copy(),
                }
            )
            env.take_action(executed)
            if not env.eval_success:
                obs = env.get_obs()
                images, state = encode_obs(obs)
                model.update_observation_window(images, state)
    return bool(env.eval_success), frames


def main() -> None:
    cli = parse_args()
    if cli.num_rollouts_per_task < 1:
        raise ValueError("--num-rollouts-per-task must be positive")
    root, output = cli.robotwin_root.resolve(), cli.output_dir.resolve()
    configs_path, unstable_error, descriptions = prepare_imports(root)
    deploy = importlib.import_module("pi05.deploy_policy")
    model_args = vars(cli) | {"left_arm_dim": 6, "right_arm_dim": 6}
    model = deploy.get_model(model_args)
    rng = np.random.default_rng(cli.seed)
    random.seed(cli.seed)

    first_cfg = load_env_args(root, configs_path, cli.task[0], cli.task_config, output)
    action_dim = len(first_cfg["left_embodiment_config"]["arm_joints_name"][0]) + 1
    action_dim += len(first_cfg["right_embodiment_config"]["arm_joints_name"][1]) + 1
    dataset = make_dataset(cli, first_cfg, action_dim)
    rollout_summary: list[dict] = []
    total_counts = {"success": 0, "failure": 0}

    for task in cli.task:
        cfg = load_env_args(root, configs_path, task, cli.task_config, output)
        env, seed, episode_id = make_env(task), 100000 * (1 + cli.seed), 0
        counts = {"success": 0, "failure": 0}
        while episode_id < cli.num_rollouts_per_task:
            info = None
            if not cli.skip_expert_check:
                ok, info = valid_seed(env, cfg, seed, episode_id, unstable_error)
                if not ok:
                    seed += 1
                    continue
            env.setup_demo(now_ep_num=episode_id, seed=seed, is_test=True, **cfg)
            if info is None:
                info = {"info": {}}
            generated = descriptions(task, [info.get("info", {})], 1)
            choices = generated[0].get(cli.instruction_type) or next(iter(generated[0].values()))
            instruction = str(rng.choice(choices))
            started = time.time()
            success, frames = rollout(env, model, deploy, instruction)
            outcome = "success" if success else "failure"
            metadata = {
                "task": task,
                "task_config": cli.task_config,
                "outcome": outcome,
                "success": success,
                "seed": seed,
                "episode_id": episode_id,
                "instruction": instruction,
                "steps": len(frames),
                "elapsed_seconds": time.time() - started,
                "train_config_name": cli.train_config_name,
                "model_name": cli.model_name,
                "checkpoint_id": cli.checkpoint_id,
            }
            save_lerobot_episode(dataset, frames, instruction, success)
            counts[outcome] += 1
            total_counts[outcome] += 1
            metadata["dataset_episode_index"] = total_counts["success"] + total_counts["failure"] - 1
            rollout_summary.append(metadata)
            print(
                f"[collect] {task}: saved rollout {episode_id + 1}/{cli.num_rollouts_per_task} ({outcome}, seed={seed}, steps={metadata['steps']})",
                flush=True,
            )
            env.close_env(clear_cache=((episode_id + 1) % cfg["clear_cache_freq"] == 0))
            episode_id += 1
            seed += 1
    (output / "rollout_summary.json").write_text(
        json.dumps(
            {
                "tasks": cli.task,
                "num_rollouts_per_task": cli.num_rollouts_per_task,
                "counts": total_counts,
                "episodes": jsonable(rollout_summary),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
