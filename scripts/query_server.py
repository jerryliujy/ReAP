"""Send one saved observation and action chunk to a running monitor."""

import argparse
import json
from pathlib import Path

import numpy as np

from reap.serving.client import MonitorClient


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True, help="Monitor WebSocket URL")
    parser.add_argument("--input", type=Path, required=True, help="NPZ with camera images, actions, and optional state")
    parser.add_argument("--timestep", type=int, required=True)
    parser.add_argument("--episode-id")
    parser.add_argument("--episode-length", type=int)
    args = parser.parse_args()
    with np.load(args.input) as sample:
        images = {key: sample[key] for key in sample.files if key not in ("actions", "state")}
        actions = sample["actions"]
        state = sample["state"] if "state" in sample else None
    with MonitorClient(args.url) as client:
        result = client.score(
            images,
            actions,
            state=state,
            timestep=args.timestep,
            episode_id=args.episode_id,
            episode_length=args.episode_length,
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
