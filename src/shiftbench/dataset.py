"""Demonstration dataset held in memory (a task is <1 GB of uint8 frames; frames stay in host
memory so that the GPU can be shared, states and actions live on the training device),
so batches are sampled with tensor indexing and no DataLoader workers are needed."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import Tensor


class ChunkDataset:
    def __init__(
        self,
        path: Path,
        cameras: tuple[str, ...],
        horizon: int,
        device: str,
        episodes: int | None = None,
    ):
        raw = np.load(path)
        ends = raw["episode_ends"][:episodes]
        n = int(ends[-1])
        self.n_episodes = len(ends)
        # (N, n_cam, 3, H, W) uint8
        self.images = torch.stack(
            [torch.from_numpy(raw[c][:n]).permute(0, 3, 1, 2) for c in cameras], dim=1
        )  # kept in host memory
        self.state = torch.from_numpy(raw["state"][:n]).to(device)
        self.action = torch.from_numpy(raw["action"][:n]).to(device)
        starts = np.concatenate([[0], ends[:-1]])
        last = np.repeat(
            ends - 1, ends - starts
        )  # index of the final frame of each frame's episode
        self.last = torch.from_numpy(last).to(device)
        self.offsets = torch.arange(horizon, device=device)
        self.device = device

    def __len__(self) -> int:
        return len(self.state)

    def stats(self) -> dict[str, Tensor]:
        return {
            "state_min": self.state.amin(0), "state_max": self.state.amax(0),
            "action_min": self.action.amin(0), "action_max": self.action.amax(0),
        }  # fmt: skip

    def sample(self, batch_size: int, generator: torch.Generator) -> tuple[Tensor, Tensor, Tensor]:
        """Returns uint8 images (B, n_cam, 3, H, W), state (B, S) and an action chunk (B, horizon, A).
        Chunks running past the end of an episode repeat its final action (hold the last pose)."""
        idx = torch.randint(len(self), (batch_size,), generator=generator, device=self.device)
        chunk = torch.minimum(idx[:, None] + self.offsets[None], self.last[idx][:, None])
        return self.images[idx.cpu()].to(self.device), self.state[idx], self.action[chunk]


def random_crop(images: Tensor, crop: int, generator: torch.Generator) -> Tensor:
    """Independent random crop for every image in a (B, n_cam, C, H, W) batch."""
    b, n, c, h, w = images.shape
    flat = images.flatten(0, 1)
    y0 = torch.randint(h - crop + 1, (b * n,), generator=generator, device=images.device)
    x0 = torch.randint(w - crop + 1, (b * n,), generator=generator, device=images.device)
    ar = torch.arange(crop, device=images.device)
    rows = (y0[:, None] + ar)[:, None, :, None]
    cols = (x0[:, None] + ar)[:, None, None, :]
    out = flat[torch.arange(b * n, device=images.device)[:, None, None, None],
               torch.arange(c, device=images.device)[None, :, None, None], rows, cols]  # fmt: skip
    return out.view(b, n, c, crop, crop)


def photometric_augment(images: Tensor, generator: torch.Generator) -> Tensor:
    """Brightness, contrast and per-channel gain jitter on float images in [0, 1] (B, n_cam, C, H, W).
    Off by default; enabled with `--augment` for the robustness ablation."""
    b, n = images.shape[:2]

    def rand(lo: float, hi: float, channels: int = 1) -> Tensor:
        u = torch.rand((b, n, channels, 1, 1), generator=generator, device=images.device)
        return lo + (hi - lo) * u

    mean = images.mean(dim=(2, 3, 4), keepdim=True)
    out = (images - mean) * rand(0.6, 1.4) + mean
    out = out * rand(0.5, 1.5) * rand(0.85, 1.15, channels=3)
    return out.clamp(0, 1)
