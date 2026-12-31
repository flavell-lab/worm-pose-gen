"""A network that finds the nose and the pharynx of a frame.

The body-field network's U-Net with two outputs instead of five, fine-tuned at
half resolution on raw (not flat-fielded) frames.  The fit stage uses its nose
as the head of a frame (``head_xy``); propagation uses its pharynx to choose
between candidate poses, because when the tail lies on the head both ends of a
wrong trace can sit on the nose but only the right one passes the pharynx
near its front (``propagation.landmark_miss``).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
import torch

from .body_net import FINAL_CHANNELS
from .body_proposal import INPUT_MEAN, INPUT_STD
from .segmenter import make_unet

KIND = "worm_pose_gen.landmark_net"
LANDMARKS = ("pharynx", "nose")
# A landmark whose heatmap peaks lower is not reported.
LANDMARK_THRESHOLD = 0.5
# Pixels of the half-size frame around a peak whose centroid is the landmark.
PEAK_RADIUS = 6.0
BATCH = 32


def halved(frames: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Frames at half size, each pixel the rounded mean of four."""

    n, height, width = frames.shape
    if height % 2 or width % 2:
        raise ValueError(f"the landmark network needs frames of even size, not {height} x {width}")
    return np.rint(frames.reshape(n, height // 2, 2, width // 2, 2).mean((2, 4))).astype(np.uint8)


def save_landmark_net(path: str | Path, network: torch.nn.Module, *, encoder: str, lags: Sequence[int], shift: Any) -> None:
    """A checkpoint :func:`load_landmark_net` reads; ``shift`` (``[2, 2]`` px, per landmark) is added to every prediction."""

    torch.save(
        {
            "kind": KIND, "encoder": encoder, "lags": [int(v) for v in lags],
            "shift": np.asarray(shift, dtype=np.float64).tolist(), "state_dict": network.state_dict(),
        },
        path,
    )


class LandmarkNet:
    def __init__(self, network: torch.nn.Module, lags: Sequence[int], shift: NDArray[np.float64], device: torch.device) -> None:
        self.network = network.to(device).eval().requires_grad_(False)
        self.lags, self.shift, self.device = tuple(lags), shift, device

    @torch.no_grad()
    def _predict(self, stack: NDArray[np.uint8]) -> NDArray[np.float64]:
        """``[N, 2, 3]`` x, y, score from ``[N, 2 * lags + 1, h, w]`` half-size frames ordered by offset."""

        x = torch.as_tensor(stack).to(self.device).float()
        middle = len(self.lags)
        inputs = [(x[:, middle] / 255 - INPUT_MEAN) / INPUT_STD]
        inputs += [(x[:, middle + k] - x[:, middle - k]) / (255 * INPUT_STD) for k in range(1, middle + 1)]
        with torch.autocast(self.device.type, enabled=self.device.type == "cuda"):
            logits = self.network(torch.stack(inputs, 1))
        heat = torch.sigmoid(logits.float())
        height, width = heat.shape[2:]
        yy, xx = torch.meshgrid(
            torch.arange(float(height), device=self.device), torch.arange(float(width), device=self.device), indexing="ij"
        )
        peak = heat.flatten(2).max(2)
        px, py = (peak.indices % width)[..., None, None], (peak.indices // width)[..., None, None]
        weight = heat * ((xx - px) ** 2 + (yy - py) ** 2 <= PEAK_RADIUS**2)
        weight = weight * (weight > peak.values[..., None, None] / 2)
        total = weight.sum((2, 3)) + 1e-9
        # The centre of half-size pixel i is at 2 i + 0.5 of the full frame.
        xy = torch.stack([(weight * xx).sum((2, 3)) / total, (weight * yy).sum((2, 3)) / total], -1) * 2 + 0.5
        return torch.cat([xy, peak.values[..., None]], -1).double().cpu().numpy()

    def predict(self, read: Callable[[list[int]], NDArray[np.uint8]], frame_indices: Sequence[int], total: int) -> NDArray[np.float64]:
        """``[N, 2, 3]``: x, y and score of the pharynx and nose of each frame of a ``total``-frame recording.

        ``read`` returns raw frames.  A frame without all its neighbours (the
        ends of the recording) is not predicted: NaN position, score 0.
        """

        frames = np.asarray(frame_indices, dtype=np.int64)
        out = np.full((len(frames), len(LANDMARKS), 3), np.nan)
        out[..., 2] = 0.0
        offsets = [-lag for lag in reversed(self.lags)] + [0] + list(self.lags)
        reach = max(self.lags)
        usable = np.nonzero((frames >= reach) & (frames < total - reach))[0]
        cache: dict[int, NDArray[np.uint8]] = {}
        for start in range(0, len(usable), BATCH):
            rows = usable[start : start + BATCH]
            needed = sorted({int(frames[r]) + o for r in rows for o in offsets})
            cache = {f: image for f, image in cache.items() if f >= needed[0]}
            missing = [f for f in needed if f not in cache]
            if missing:
                cache.update(zip(missing, halved(np.asarray(read(missing))), strict=True))
            out[rows] = self._predict(np.stack([[cache[int(frames[r]) + o] for o in offsets] for r in rows]))
        out[..., :2] += self.shift
        return out


def load_landmark_net(path: str | Path, device: torch.device | str) -> LandmarkNet:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or checkpoint.get("kind") != KIND:
        raise ValueError(f"{path} is not a landmark network checkpoint")
    network = make_unet(
        checkpoint["encoder"], pretrained=False, in_channels=1 + len(checkpoint["lags"]), out_channels=len(LANDMARKS),
        final_channels=FINAL_CHANNELS,
    )
    network.load_state_dict(checkpoint["state_dict"])
    return LandmarkNet(network, checkpoint["lags"], np.asarray(checkpoint["shift"], dtype=np.float64), torch.device(device))


def landmark_arrays(points: NDArray[np.float64]) -> dict[str, NDArray[np.float64]]:
    """``pharynx_xy`` and ``nose_xy`` (``[N, 2]``, NaN where the network is not confident) of :meth:`LandmarkNet.predict`'s result."""

    xy = np.where(points[..., 2:] >= LANDMARK_THRESHOLD, points[..., :2], np.nan)
    return {f"{name}_xy": xy[:, k] for k, name in enumerate(LANDMARKS)}
