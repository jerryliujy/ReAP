"""Synchronous client for the calibrated monitor service."""

from __future__ import annotations

import msgpack_numpy
import numpy as np
from websockets.sync.client import connect


class MonitorClient:
    """Send RGB observations and raw action chunks over one episode connection."""

    def __init__(self, url: str):
        self.connection = connect(url)

    def __enter__(self) -> "MonitorClient":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        self.connection.close()

    def _request(self, request: dict) -> dict:
        self.connection.send(msgpack_numpy.packb(request, use_bin_type=True))
        response = msgpack_numpy.unpackb(self.connection.recv(), raw=False)
        if not response["ok"]:
            raise ValueError(response["error"])
        return response

    def reset(self) -> dict:
        """Clear the alarm history before a new episode."""
        return self._request({"reset": True})

    def score(
        self,
        images: dict[str, np.ndarray],
        actions: np.ndarray,
        *,
        timestep: int,
        episode_id: str | int | None = None,
        episode_length: int | None = None,
        state: np.ndarray | None = None,
    ) -> dict:
        """Score one observation; timestep is its zero-based monitor index.

        Progress thresholds need the full number of scored observations. Leave
        episode_length unset for live monitoring with time or stage thresholds.
        """
        return self._request(
            {
                "images": images,
                "actions": actions,
                "state": state,
                "timestep": timestep,
                "episode_id": episode_id,
                "episode_length": episode_length,
            }
        )
