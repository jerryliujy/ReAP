"""WebSocket inference with calibrated detector and predictor alarms."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from threading import Lock

import cv2
import msgpack
import msgpack_numpy
import numpy as np
import torch
import websockets

from ..evaluation.thresholds import Band
from ..run import load_run
from .runtime import ModelBundle


def _rgb(value) -> np.ndarray:
    if isinstance(value, bytes):
        bgr = cv2.imdecode(np.frombuffer(value, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("Image bytes must contain a valid JPEG/PNG")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    image = np.asarray(value, dtype=np.uint8)
    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError(f"Expected RGB [H,W,3], got {image.shape}")
    return image


class MonitorSession:
    """One client episode, with an explicit reset on backwards time/episode id."""

    def __init__(self):
        self.episode_id = None
        self.last_timestep = -1
        self.detector_alarm_at = None
        self.predictor_alarm_at = None

    def update(self, *, episode_id, timestep: int, detector_hit: bool, predictor_hit: bool) -> None:
        if timestep < 0:
            raise ValueError("timestep must be nonnegative")
        if episode_id != self.episode_id or timestep < self.last_timestep:
            self.episode_id = episode_id
            self.detector_alarm_at = None
            self.predictor_alarm_at = None
        self.last_timestep = timestep
        if detector_hit and self.detector_alarm_at is None:
            self.detector_alarm_at = timestep
        if predictor_hit and self.predictor_alarm_at is None:
            self.predictor_alarm_at = timestep

    def reset(self) -> None:
        self.__init__()


class MonitorService:
    """Pure request handler, shared by the network server and tests."""

    def __init__(self, bundle: ModelBundle, detector_band: Band, predictor_band: Band):
        self.bundle = bundle
        self.detector_band = detector_band
        self.predictor_band = predictor_band
        self._model_lock = Lock()

    def process(self, request: dict, session: MonitorSession) -> dict:
        if request.get("reset"):
            session.reset()
            return {"ok": True, "reset": True}
        timestep = int(request["timestep"])
        if timestep < 0:
            raise ValueError("timestep must be nonnegative")
        requested_length = request.get("episode_length")
        length = None if requested_length is None else int(requested_length)
        if length is not None and length < 1:
            raise ValueError("episode_length must be positive")
        if length is None and any(
            band.protocol.alignment == "progress" for band in (self.detector_band, self.predictor_band)
        ):
            raise ValueError(
                "Progress thresholds require the full episode_length. "
                "For live episodes with an unknown end, use a time or stage protocol."
            )
        raw_images = {name: _rgb(request["images"][name]) for name in self.bundle.data.cameras}
        actions = np.asarray(request["actions"], np.float32)
        state = request.get("state")
        state = None if state is None else np.asarray(state, np.float32)
        with self._model_lock:
            scores = self.bundle.score(raw_images, actions, state)
        d_threshold = self.detector_band.threshold(timestep, length)
        p_threshold = self.predictor_band.threshold(timestep, length)
        d_hit = scores.detector >= d_threshold
        p_hit = scores.predictor >= p_threshold
        session.update(episode_id=request.get("episode_id"), timestep=timestep, detector_hit=d_hit, predictor_hit=p_hit)
        first = [x for x in (session.detector_alarm_at, session.predictor_alarm_at) if x is not None]
        return {
            "ok": True,
            "timestep": timestep,
            "episode_length": length,
            "detector_score": scores.detector,
            "predictor_score": scores.predictor,
            "detector_threshold": d_threshold,
            "predictor_threshold": p_threshold,
            "detector_hit": bool(d_hit),
            "predictor_hit": bool(p_hit),
            "or_hit": bool(d_hit or p_hit),
            "first_or_alarm_at": min(first) if first else None,
            "protocol": self.detector_band.protocol.name,
            "alpha": self.detector_band.alpha,
        }


class WebsocketMonitorServer:
    def __init__(self, service: MonitorService, host: str, port: int, max_message_bytes: int):
        self.service, self.host, self.port = service, host, port
        self.max_message_bytes = max_message_bytes

    async def handler(self, websocket, *unused):
        session = MonitorSession()
        async for message in websocket:
            binary = isinstance(message, bytes)
            try:
                request = msgpack_numpy.unpackb(message, raw=False) if binary else json.loads(message)
                response = await asyncio.to_thread(self.service.process, request, session)
            except (KeyError, ValueError, TypeError) as exc:
                response = {"ok": False, "error": str(exc)}
            payload = msgpack.packb(response, use_bin_type=True) if binary else json.dumps(response)
            await websocket.send(payload)

    async def serve(self) -> None:
        async with websockets.serve(self.handler, self.host, self.port, max_size=self.max_message_bytes):
            print(f"ReAP monitor listening on ws://{self.host}:{self.port}", flush=True)
            await asyncio.Future()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tag", default="best")
    parser.add_argument("--protocol", help="Override the protocol selected on validation")
    parser.add_argument("--alpha", type=float)
    parser.add_argument("--host")
    parser.add_argument("--port", type=int)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--detector-config", type=Path)
    parser.add_argument("--detector-checkpoint", type=Path)
    parser.add_argument("--predictor-checkpoint", type=Path)
    parser.add_argument("--bands-dir", type=Path)
    args = parser.parse_args()
    run = load_run(args.config, args.detector_config)
    server = run.evaluation["server"]
    root = run.run_dir(args.seed)
    alpha = args.alpha if args.alpha is not None else float(server["alpha"])
    host = args.host or str(server["host"])
    port = args.port if args.port is not None else int(server["port"])
    band_dir = args.bands_dir
    if band_dir is None:
        protocol = (
            args.protocol
            or json.loads((root / "evaluation" / args.tag / "selected_protocol.json").read_text())["protocol"]
        )
        band_dir = root / "evaluation" / args.tag / "bands" / protocol / f"alpha{alpha:.2f}"
    detector_path = args.detector_checkpoint or run.detector_checkpoint or root / "detector/best.pt"
    predictor_path = args.predictor_checkpoint or root / "predictor/best.pt"
    detector_band = Band.load(band_dir / "detector.json")
    predictor_band = Band.load(band_dir / "predictor.json")
    print(
        f"Thresholds: detector={detector_band.protocol.name} alpha={detector_band.alpha:g}; "
        f"predictor={predictor_band.protocol.name} alpha={predictor_band.alpha:g}",
        flush=True,
    )
    bundle = ModelBundle(run, detector_path, predictor_path, args.device)
    service = MonitorService(bundle, detector_band, predictor_band)
    asyncio.run(WebsocketMonitorServer(service, host, port, int(server["max_message_bytes"])).serve())


if __name__ == "__main__":
    main()
