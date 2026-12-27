"""The network at a lower frame rate (``ModelConfig.rate``).

The movie changes at 80 Hz, the baseline far more slowly: sampled at 20 Hz and interpolated, it changed nothing
measurable on GFP ground truth (docs/plan.md, "What the decimation test says"). With ``rate`` k the network therefore
runs on the means of blocks of k frames, and its baseline and noise variance are interpolated linearly between the
blocks' centres. Every layer then has 1/k of the frames. ``gap``, ``window_reach`` and all temporal dilations count
blocks; everything outside the network (windows, targets, losses, files) stays at the full rate, and the noise variance
is that of one full-rate frame.

**Blind spot.** Output frame t reads the outputs of the two blocks whose centres enclose it, and each of them is blind to
its own block and ``gap`` blocks on both sides. The nearest frame that t can see is then ``k * gap - k // 2 + 1`` frames
away or more (:func:`hidden_frames`; ``tests/test_lowrate.py`` checks it with gradients).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def n_blocks(T: int, k: int) -> int:
    """Blocks of k frames that cover T frames (the last one may be shorter)."""
    return -(-T // k)


def hidden_frames(gap: int, k: int) -> int:
    """Frames hidden on each side of every output frame, at the full rate."""
    if k <= 1:
        return gap
    return min(_nearest(t, gap, k) for t in range(4 * k * (gap + 2), 4 * k * (gap + 2) + k)) - 1


def _nearest(t: int, gap: int, k: int) -> int:
    """Distance from frame t to the nearest frame that its output depends on."""
    j, f = _place(np.array([t]), k, 10 ** 9)
    used = [int(j[0])] + ([int(j[0]) + 1] if f[0] > 0 else [])
    return min(min(t - ((b - gap - 1) * k + k - 1), (b + gap + 1) * k - t) for b in used)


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


def block_means(a: torch.Tensor, k: int) -> torch.Tensor:
    """Means of blocks of k frames of (B, T, C), zeros after the last frame."""
    B, T, C = a.shape
    n = n_blocks(T, k)
    return F.pad(a, (0, 0, 0, n * k - T)).view(B, n, k, C).mean(2)


def block_movie(movie: np.ndarray, k: int) -> np.ndarray:
    """A movie (frame, row, col), NaN without data, on blocks of k frames: the means over the frames with data, with an
    empty block before the first and after the last."""
    T, R, C = movie.shape
    n = n_blocks(T, k)
    out = np.full((n + 2, R, C), np.nan, np.float32)
    for i in range(n):
        part = movie[i * k:(i + 1) * k]
        ok = np.isfinite(part)
        count = ok.sum(0)
        with np.errstate(invalid="ignore"):
            out[i + 1] = np.where(ok, part, 0).sum(0, dtype=np.float32) / np.where(count > 0, count, np.nan)
    return out


def interpolate_np(a: np.ndarray, t0: int, t1: int, k: int) -> np.ndarray:
    """Blocks (n, N) -> frames t0..t1-1 (frames, N)."""
    out = np.empty((t1 - t0, a.shape[1]), a.dtype)
    j, f = _place(np.arange(t0, t1), k, a.shape[0])
    for i in range(0, t1 - t0, 256):
        lo, hi = a[j[i:i + 256]], a[np.minimum(j[i:i + 256] + 1, a.shape[0] - 1)]
        out[i:i + 256] = lo + f[i:i + 256, None] * (hi - lo)
    return out
