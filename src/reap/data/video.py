"""LeRobot video decoding with one handle cache per worker."""

from __future__ import annotations

from pathlib import Path

import av
import numpy as np

from .source import RolloutSource


class VideoReader:
    """Per-worker PyAV handles; seeks by LeRobot episode timestamps."""

    def __init__(self, data: RolloutSource, info: dict):
        self.data, self.info = data, info
        self.handles: dict[Path, av.container.InputContainer] = {}

    def read(self, row: dict, t: int, camera: str) -> np.ndarray:
        key = f"videos/observation.images.{camera}"
        path = self.data.dataset_dir / self.info["video_path"].format(
            video_key=f"observation.images.{camera}",
            chunk_index=row[f"{key}/chunk_index"],
            file_index=row[f"{key}/file_index"],
        )
        if path not in self.handles:
            self.handles[path] = av.open(str(path))
        container = self.handles[path]
        stream = container.streams.video[0]
        timestamp = float(row[f"{key}/from_timestamp"]) + t / self.info["fps"]
        container.seek(max(0, int((timestamp - 0.05) / float(stream.time_base))), stream=stream, backward=True)
        previous = None
        for frame in container.decode(stream):
            frame_time = float(frame.pts * stream.time_base)
            if frame_time >= timestamp:
                if previous is not None and timestamp - float(previous.pts * stream.time_base) < frame_time - timestamp:
                    frame = previous
                return frame.to_ndarray(format="rgb24")
            previous = frame
        if previous is not None and abs(float(previous.pts * stream.time_base) - timestamp) < 1 / self.info["fps"]:
            return previous.to_ndarray(format="rgb24")
        raise OSError(f"Cannot decode {path} at {timestamp:.3f}s")

    def close(self) -> None:
        for handle in self.handles.values():
            handle.close()
        self.handles.clear()
