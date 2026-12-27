"""Past and future branches at a lower frame rate (``ModelConfig.arm_rate``).

The branches that read the past and the future cannot see the frames around an output (the blind spot), so what they
tell about it changes slowly from frame to frame. With ``arm_rate`` k they run on the means of blocks of k frames, a
k-th of the frames, and their outputs are interpolated linearly between the blocks' centres. Everything that sees the
current frame (window statistics, half-planes, pooled surround), the fusion and the outputs stay at the full rate: at a
sharp motion step the baseline has to change from one frame to the next (docs/plan.md).

**Blind spot.** Output frame t reads the branches at the two blocks whose centres enclose it, and each of them is blind
to its own block and ``hidden_blocks`` blocks on both sides (``tests/test_lowrate.py`` checks it with gradients).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def n_blocks(T: int, k: int) -> int:
    """Blocks of k frames that cover T frames (the last one may be shorter)."""
    return -(-T // k)


def hidden_blocks(gap: int, k: int) -> int:
    """Blocks to hide on each side so that no output frame's branches read a frame within ``gap`` frames of it. The
    nearest frame that output t depends on is ``k * blocks - k // 2 + 1`` frames away or more."""
    return -(-(gap + k // 2) // k)


def _place(t: np.ndarray, k: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    """For frames t: the block whose centre lies at or before each, and the weight of the next block. Frames before
    the first centre and after the last take that block's value."""
    pos = np.clip((t - (k - 1) / 2) / k, 0, n - 1)
    j = np.minimum(np.floor(pos).astype(np.int64), max(n - 2, 0))
    return j, (pos - j).astype(np.float32)


def blocks_for(t0: int, t1: int, k: int, n: int) -> tuple[int, int]:
    """The blocks (of n) that frames t0..t1-1 are interpolated from: first, last + 1."""
    j, _ = _place(np.array([t0, t1 - 1]), k, n)
    return int(j[0]), min(int(j[1]) + 2, n)


def interpolate(a: torch.Tensor, first: int, t0: int, t1: int, k: int, n: int, dim: int = 1) -> torch.Tensor:
    """Blocks ``first``.. of n along ``dim`` -> frames t0..t1-1."""
    j, f = _place(np.arange(t0, t1), k, n)
    shape = [1] * a.dim()
    shape[dim] = t1 - t0
    j0 = torch.from_numpy(j - first).to(a.device)
    f = torch.from_numpy(f).to(a.device, a.dtype).view(shape)
    lo = a.index_select(dim, j0)
    return lo + f * (a.index_select(dim, (j0 + 1).clamp(max=a.shape[dim] - 1)) - lo)


def block_inputs(x: torch.Tensor, k: int) -> torch.Tensor:
    """``model.make_inputs``' channels (B, C, T, H, W) on blocks of k frames: the movie's mean over the block's valid
    frames, valid where any is; the maps, constant in time, as they are."""
    B, C, T, H, W = x.shape
    n = n_blocks(T, k)
    mv = F.pad(x[:, :2], (0, 0, 0, 0, 0, n * k - T)).view(B, 2, n, k, H, W)
    count = mv[:, 1].sum(2)
    mean = (mv[:, 0] * mv[:, 1]).sum(2) / count.clamp_min(1)
    return torch.cat([torch.stack([mean, (count > 0).to(x.dtype)], 1), x[:, 2:, ::k]], 1)
