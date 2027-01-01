"""Streaming inference: the same baselines as ``predict.predict_trial`` with
far less work (slap2-F0-network#33).

``predict_trial`` runs the whole network on each tile's window: the training
tile (48 x 48 output pixels) plus the model's reach on every side (23 px and
263 frames). Neighbouring tiles' windows overlap, so most input voxels are
processed two to four times, and each causal branch also runs over the 263
frames of the window that it never uses (the past branch over the future
halo, the future branch over the past one). This engine computes each
quantity once:

* **Rectangles.** The tiles are the reference's (``predict.tile_origins``);
  the union of their windows is split into rectangles (connected parts,
  each its bounding box, split by row bands when it would hold too many
  pixels). Corners stay at the windows' parity and sizes even, so the
  half-resolution paths pair the same rows and columns as in every tile.
  Convolutions are translation-equivariant and every output pixel lies at
  least the reach inside its rectangle, so the branches give the tile's
  values there.
* **Time in chunks with state.** The causal branches run once over the
  trial in chunks, the past forwards from frame -t_reach and the future
  backwards from T - 1 + t_reach, each block keeping the last 2 x dilation
  frames of its temporal convolution's input (zeros at the start, as the
  window's padding). This is the same computation as one window over the
  whole trial, without a temporal halo and in bounded memory. The future
  branch runs first; its output at the output pixels is kept (GPU, or host
  memory when it does not fit).
* **Same-frame parts per chunk.** The half-plane branches (symmetric in
  time, reach 31 frames) run per chunk with that halo. The pooled (and
  motion) features depend on the window's geometry beyond the reach (half-
  widths 32 and the whole window), so they are computed per tile on the
  tile's own window, as in the reference. Window statistics and edge
  features are per pixel in time and computed at the output pixels only.
* **Fusion at the output pixels only**, as a flat list of pixels (the
  fusion layers are pointwise), in blocks of pixels.
* **Only the pixels that carry data** (``sparse=True``; ``sparse`` module):
  for checkpoints whose inputs are zero at pixels that are not valid, the
  branches run on lists of the pixels that change in time and that an output
  needs, instead of on the rectangles.

Numerics: the same operations in the same precision (the model cast to
float16 and float16 autocast, as ``predict.prepare``), but other shapes, so
cuDNN may choose other algorithms and float sums run in another order: the
outputs agree with the reference to float16 rounding, not bit for bit.
``tests/test_stream.py`` checks the equality in float32 on the CPU.
"""

from __future__ import annotations

import copy
import importlib.util
import os
import sys
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from . import lowrate
from .fieldfit import BIN, CELL, SYNC, ValidMovie, trial_fit
from .fieldfit import factor as fit_factor
from .sharedchange import trial_field
from .model import (SHARED_START, SOFTPLUS_ONE, STATS_REACH, SlabBlindSpotNet, _pooled_ctx, _residual, blind_window_stats,
                    edge_features, fit_inputs, make_inputs, make_stats_from_maps, motion_features, normalised_channels,
                    pooled_features, pooled_frames, quiet_pool_weights, soft_cap)
from .predict import _is_oom, host_memory_gb, tile_origins


def _box_sums_at(a: torch.Tensor, half: int, r: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """``model._box_sums`` at rows r and columns c only: (N, len(r), len(c)),
    the same arithmetic for each element."""
    N, H, W = a.shape
    ii = F.pad(a.cumsum(1).cumsum(2), (1, 0, 1, 0))  # integral image
    r0, r1 = (r - half).clamp(0, H), (r + half + 1).clamp(0, H)
    c0, c1 = (c - half).clamp(0, W), (c + half + 1).clamp(0, W)
    return ii[:, r1][:, :, c1] - ii[:, r0][:, :, c1] - ii[:, r1][:, :, c0] + ii[:, r0][:, :, c0]


def pooled_features_at(x: torch.Tensor, t0: int, t1: int, radius: int, scales: list[int], r: torch.Tensor,
                       c: torch.Tensor, weights: torch.Tensor | None = None) -> torch.Tensor:
    """``model.pooled_features`` evaluated at rows r and columns c of the window
    only (B, K * 2 * len(scales), t1 - t0, len(r), len(c)): the box sums are
    taken from the same integral images, so the values equal those of the
    full map at these pixels."""
    B0, _, T, H, W = x.shape
    a, b = max(0, t0 - 3), min(T, t1 + 4)
    m, v, mi = x[:, 0, a:b].float(), x[:, 1, a:b].float(), x[:, 2, a:b].float()
    num, den = v * (m - mi), v * mi.clamp_min(0)
    K = 1
    if weights is not None:
        K = weights.shape[1]
        w = weights.float()[:, :, None]  # (B0, K, 1, H, W)
        num, den = num[:, None] * w, den[:, None] * w
    B = B0 * K
    num, den = num.reshape(-1, H, W), den.reshape(-1, H, W)
    bn, bd = _box_sums_at(num, radius, r, c), _box_sums_at(den, radius, r, c)
    nr, nc = len(r), len(c)
    out = []
    for s in scales:
        half = s if s > 0 else max(H, W)
        sn = (_box_sums_at(num, half, r, c) - bn).view(B, b - a, nr, nc)
        sd = (_box_sums_at(den, half, r, c) - bd).view(B, b - a, nr, nc)
        r1 = torch.where(sd > 1e-6, sn / sd.clamp_min(1e-6), torch.zeros_like(sn))
        cn = F.pad(sn.cumsum(1), (0, 0, 0, 0, 1, 0))
        cd = F.pad(sd.cumsum(1), (0, 0, 0, 0, 1, 0))
        t = torch.arange(t0, t1, device=x.device)
        lo, hi = (t - 3).clamp(a, b) - a, (t + 5).clamp(a, b) - a
        n8, d8 = cn[:, hi] - cn[:, lo], cd[:, hi] - cd[:, lo]
        r8 = torch.where(d8 > 1e-6, n8 / d8.clamp_min(1e-6), torch.zeros_like(n8))
        out += [r1[:, t0 - a: t1 - a].clamp(-1, 1), r8.clamp(-1, 1)]
    return torch.stack(out, 1).reshape(B0, K * len(out), t1 - t0, nr, nc)


def _causal_reach(cfg) -> int:
    """Spatial reach of ``CausalBranch`` alone (without half-planes or stats_halo)."""
    if cfg.spatial_kernel == 1:
        return 0
    k = cfg.spatial_kernel // 2
    s = cfg.spatial_dilations
    reach = 0
    for i in range(len(cfg.temporal_dilations)):
        reach += k * s[min(i, len(s) - 1)] * (1 if i < cfg.full_res_blocks else cfg.spatial_factor)
    return reach + cfg.spatial_factor - 1


def _at_frames(store: torch.Tensor, t0: int, t1: int, k: int, dev) -> torch.Tensor:
    """A branch's outputs on blocks of k frames (blocks, C, N; an empty block first and last) at the trial's frames
    t0..t1-1: (C, frames, N)."""
    n = store.shape[0]
    b0, b1 = lowrate.blocks_for(t0 + k, t1 + k, k, n)
    part = store[b0:b1].to(dev, non_blocking=True)
    return lowrate.interpolate(part, b0, t0 + k, t1 + k, k, n, dim=0).permute(1, 0, 2)


def check_supported(cfg, wcfg) -> None:
    """Raise ValueError for checkpoints whose tiles the engine cannot reproduce:
    - the variance-factor input relative to the window's median (v6 and older);
    - spatial downsampling by more than 2: rectangles keep the windows' parity,
      not their phase modulo a larger factor; odd tile sizes (odd rectangles);
    - window statistics or pooled features reaching beyond the window's
      temporal halo (the streams would see frames the tiles do not);
    - half-plane branches reaching further in time than the window (their
      inputs would then be clipped at the window's edge, as the streams do not);
    - ``stats_width`` when ``wcfg.s_reach < cfg.spatial_reach``;
    - ``pool_to_arms`` when ``arm_scales`` includes whole-window ``0`` or reaches
      past ``wcfg.s_reach`` (so rectangle pooling would cross tile borders)."""
    if cfg.varfac_norm != "trial":
        raise ValueError("the stream engine needs a checkpoint with varfac_norm 'trial' (after v6)")
    if cfg.spatial_factor > 2:
        raise ValueError(f"the stream engine supports spatial downsampling by 1 or 2, not {cfg.spatial_factor}")
    if wcfg.out_px % 2:
        raise ValueError(f"the stream engine needs an even tile size, not out_px {wcfg.out_px}")
    if cfg.gap + cfg.window_reach > wcfg.t_reach or wcfg.t_reach < 4:  # window stats and pooled frames
        raise ValueError(f"the stream engine needs the window statistics (gap + window_reach = "
                         f"{cfg.gap + cfg.window_reach}) and the pooled features (4 frames) within t_reach "
                         f"({wcfg.t_reach})")
    if cfg.box and cfg.hp_temporal_reach > wcfg.t_reach:
        raise ValueError(f"the stream engine needs the half-planes' temporal reach ({cfg.hp_temporal_reach}) within "
                         f"the window's ({wcfg.t_reach})")
    if getattr(cfg, "stats_width", 0) and wcfg.s_reach < cfg.spatial_reach:
        raise ValueError(f"the stream engine needs s_reach ({wcfg.s_reach}) >= spatial_reach ({cfg.spatial_reach}) "
                         "for the statistics encoder")
    if getattr(cfg, "pool_to_arms", False):
        if any(s <= 0 for s in cfg.arm_scales):
            raise ValueError("the stream engine does not support whole-window arm_scales (<= 0) with pool_to_arms")
        arm_need = _causal_reach(cfg) + max(cfg.arm_scales, default=0) + (STATS_REACH if cfg.pool_weights else 0)
        if arm_need > wcfg.s_reach:
            raise ValueError(f"the stream engine needs pool_to_arms reach ({arm_need}) within s_reach ({wcfg.s_reach})")


class _HostStoreBudgetExceeded(RuntimeError):
    """Raised when cumulative host-spilled stores for a rectangle exceed safe RAM."""


@dataclass
class Rect:
    """A rectangle of the trial grid (rows r0:r1, cols c0:c1, may extend past
    the grid) and the tiles (output origins) whose windows it contains."""
    r0: int
    r1: int
    c0: int
    c1: int
    tiles: list

    @property
    def area(self) -> int:
        """Pixels in the rectangle."""
        return (self.r1 - self.r0) * (self.c1 - self.c0)


def _bbox(tiles, op: int, sR: int) -> tuple[int, int, int, int]:
    """The rectangle holding the windows of these tiles."""
    rs = [r for r, _ in tiles]
    cs = [c for _, c in tiles]
    return min(rs) - sR, max(rs) + op + sR, min(cs) - sR, max(cs) + op + sR


def _split_tiles_axis(tiles: list[tuple[int, int]], op: int, sR: int) -> tuple[list, list]:
    """Split ``tiles`` (> 1) in half along the wider bounding-box axis."""
    r0, r1, c0, c1 = _bbox(tiles, op, sR)
    ordered = sorted(tiles, key=(lambda t: (t[1], t[0])) if (c1 - c0) >= (r1 - r0) else (lambda t: (t[0], t[1])))
    mid = len(ordered) // 2
    return ordered[:mid], ordered[mid:]


def plan_rects(want: np.ndarray, op: int, sR: int, max_px: int = 0) -> list[Rect]:
    """Rectangles covering the windows of ``tile_origins(want, op)``: the
    connected parts of the windows' union (8-connected), each its bounding
    box; a part whose box holds more than ``max_px`` pixels (0: no limit) is
    split into row bands and, where one band still exceeds ``max_px``, along
    column tile boundaries. Every tile is in exactly one."""
    bands = tile_origins(want, op)
    tiles = [(r0, c0) for r0, cs in bands for c0 in cs]
    if not tiles:
        return []
    # union-find over tiles whose windows touch or overlap
    parent = list(range(len(tiles)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    w = op + 2 * sR
    for i, (ra, ca) in enumerate(tiles):
        for j in range(i):
            rb, cb = tiles[j]
            if abs(ra - rb) <= w and abs(ca - cb) <= w:
                parent[find(i)] = find(j)
    groups: dict[int, list] = {}
    for i, t in enumerate(tiles):
        groups.setdefault(find(i), []).append(t)
    out = []
    for g in groups.values():
        g.sort()
        row_parts = [g]
        if max_px > 0:
            row_parts, cur = [], []
            for r0 in sorted({r for r, _ in g}):
                band = [t for t in g if t[0] == r0]
                trial = cur + band
                a, b, c, d = _bbox(trial, op, sR)
                if cur and (b - a) * (d - c) > max_px:
                    row_parts.append(cur)
                    cur = band
                else:
                    cur = trial
            row_parts.append(cur)
        parts = []
        for rp in row_parts:
            a, b, c, d = _bbox(rp, op, sR)
            if max_px <= 0 or (b - a) * (d - c) <= max_px or len(rp) <= 1:
                parts.append(rp)
                continue
            by_col = sorted(rp, key=lambda t: (t[1], t[0]))
            col_cur: list = []
            for t in by_col:
                trial = col_cur + [t]
                ca, cb, cc, cd = _bbox(trial, op, sR)
                if col_cur and (cb - ca) * (cd - cc) > max_px:
                    parts.append(col_cur)
                    col_cur = [t]
                else:
                    col_cur = trial
            if col_cur:
                parts.append(col_cur)
        for p in parts:
            p_sorted = sorted(p)
            out.append(Rect(*_bbox(p_sorted, op, sR), tiles=p_sorted))
    out.sort(key=lambda r: (r.r0, r.c0))
    return out


class _CausalState:
    """A causal branch run forwards over chunks: each temporal convolution
    keeps the last 2 x dilation frames of its input (``CausalBlock``)."""

    def __init__(self, branch, ctx: torch.Tensor | None = None):
        self.b = branch
        self.full = [None] * len(branch.full)
        self.low = [None] * len(branch.low)
        self.ctx = ctx
        self.ctx_low = (None if ctx is None or branch.down is None
                        else _pooled_ctx(ctx, branch.cfg.spatial_factor))

    @staticmethod
    def _block(blk, x, cache):
        h = F.gelu(blk.spatial(x))
        d2 = blk.t_pad  # 2 x dilation
        if cache is None:
            cache = h.new_zeros(h.shape[:2] + (d2,) + h.shape[3:])
        hh = torch.cat([cache, h], 2)
        del h
        new = hh[:, :, hh.shape[2] - d2:].clone()
        t = F.conv3d(hh, blk.temporal.weight, blk.temporal.bias, dilation=blk.temporal.dilation)
        del hh
        out = _residual(x, blk.alpha, F.gelu(t))
        for m in blk.mlp or ():
            out = m(out)
        return out, new

    def step(self, x: torch.Tensor) -> torch.Tensor:
        """The branch before its shift on the next chunk (B, C, L, H, W)."""
        b = self.b
        h = b.inp(x)
        for i, blk in enumerate(b.full):
            h, self.full[i] = self._block(blk, h, self.full[i])
            if b.mod is not None and self.ctx is not None:
                h = b.mod(i, h, self.ctx)
        if b.down is not None:
            L, H, W = h.shape[2:]
            f = b.cfg.spatial_factor
            if H % f or W % f:
                raise ValueError("rectangle sizes must be multiples of the spatial factor")
            low = b.down(h)
            for i, blk in enumerate(b.low):
                low, self.low[i] = self._block(blk, low, self.low[i])
                if b.mod is not None and self.ctx_low is not None:
                    low = b.mod(len(b.full) + i, low, self.ctx_low)
            up = F.interpolate(low, size=(L, H, W), mode="nearest")
            h = h + up
        return h


# ------------------------------------------------- channels-last fast path
# The same layers on frames stored (T, H, W, C), channels last: the per-frame
# convolutions run as 2-D convolutions on (T, C, H, W) views with channels-last
# strides, the temporal ones as 2-D convolutions over (1, C, T, H * W) views,
# the 1 x 1 x 1 layers as matrix products over the channels, and the
# half-resolution paths are added at the output pixels only (no upsampled
# copy). cuDNN then needs no layout conversions.


def _conv_sp(x, conv, padding=0, stride=1):
    """A (1, k, k) or (1, kh, kw) Conv3d applied per frame to x (T, H, W, C)."""
    w = conv.weight[:, :, 0]
    y = F.conv2d(x.permute(0, 3, 1, 2), w, conv.bias, stride=stride, padding=padding,
                 dilation=conv.dilation[1:])
    return y.permute(0, 2, 3, 1)


def _conv_t(x, conv, padding=0):
    """A (3, 1, 1) Conv3d in time on x (T, H, W, C): 2-D over (1, C, T, H * W)."""
    T, H, W, C = x.shape
    v = x.reshape(1, T, H * W, C).permute(0, 3, 1, 2)
    y = F.conv2d(v, conv.weight[:, :, :, :, 0], conv.bias, padding=(padding, 0), dilation=(conv.dilation[0], 1))
    return y.permute(0, 2, 3, 1).reshape(y.shape[2], H, W, -1)


# Rows (all but the channel axis) one F.linear takes at most. With a bias, torch 2.4 sends a linear of more
# rows to cuBLASLt, which refuses it on an A10G (CUBLAS_STATUS_NOT_SUPPORTED at 9-12 M rows, 2026-12-07;
# the L40S took 27 M); later torch keeps cuBLASLt below 65535 * 32 rows, the bound used here.
LIN_MAX_ROWS = 65535 * 32 - 1


def _lin(x, conv):
    """A 1 x 1 x 1 Conv3d on the last (channel) axis (in blocks of at most
    ``LIN_MAX_ROWS`` rows: the same values, row by row)."""
    w = conv.weight.flatten(1)
    n = x.numel() // max(x.shape[-1], 1)
    if n <= LIN_MAX_ROWS:
        return F.linear(x, w, conv.bias)
    flat = x.reshape(n, x.shape[-1])
    first = F.linear(flat[:LIN_MAX_ROWS], w, conv.bias)
    out = first.new_empty((n, first.shape[-1]))
    out[:LIN_MAX_ROWS] = first
    del first
    for i in range(LIN_MAX_ROWS, n, LIN_MAX_ROWS):
        out[i:i + LIN_MAX_ROWS] = F.linear(flat[i:i + LIN_MAX_ROWS], w, conv.bias)
    return out.reshape(*x.shape[:-1], out.shape[-1])


# Fused elementwise steps (``--fused_ops``, on with ``--fast``; :func:`set_fused`). The engine's GPU time goes mostly
# to elementwise passes over the frames (GELU, residual scaling and adding, modulation; 2026-12-20, s8_ft
# on the 4060 Ti: matrix products and convolutions ~21% of the CUDA time). Fused: GELU in place on a
# fresh tensor, x + alpha * h in one pass (alpha read once per parameter), and the modulation
# h * (1 + gamma) + beta as one addcmul with its factors cast once. The same values to float16 rounding
# (each fused step rounds once instead of after every operation).
FUSED = False


def set_fused(on: bool) -> None:
    """Turn the fused elementwise steps on or off (module-wide)."""
    global FUSED
    FUSED = bool(on)


# Compiled elementwise steps (``--compile_ops``, on with ``--fast`` where :func:`can_compile`; implies the
# fused steps):
# GELU joined to the residual add (x + alpha * GELU(t): one kernel) and to the concatenation after the
# block's spatial layer (cat([cache, GELU(h)]): one kernel), by torch.compile with dynamic shapes. A step
# whose compilation fails runs as the fused step from then on.
COMPILE = False
_COMPILED: dict = {}


def can_compile(device: torch.device) -> bool:
    """Whether torch.compile's kernels can be built for the device: CUDA, on Linux, with Triton installed."""
    return device.type == "cuda" and sys.platform == "linux" and importlib.util.find_spec("triton") is not None


def set_compiled(on: bool) -> None:
    """Turn the compiled elementwise steps on or off (module-wide); on also turns the fused ones on."""
    global COMPILE
    COMPILE = bool(on)
    if COMPILE:
        set_fused(True)
        import torch._dynamo

        # dynamic shapes keep the variants few; the default limit (8) would send the rest to eager
        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)


def _gelu_residual_eager(x: torch.Tensor, t: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    """x + alpha * GELU(t), in place on x."""
    return x.add_(F.gelu(t) * alpha)


def _gelu_cat_eager(cache: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    """cat([cache, GELU(h)]) along the frames."""
    return torch.cat([cache, F.gelu(h)], 0)


def _run_compiled(name: str, eager, *args):
    """Run a step through its compiled form (made once), or eagerly when it did not compile."""
    fn = _COMPILED.get(name)
    if fn is None:
        try:
            import os

            backend = os.environ.get("SLAP2_F0_COMPILE_BACKEND", "inductor")  # aot_eager: tests without Triton
            fn = torch.compile(eager, dynamic=True, backend=backend)
        except Exception as e:  # noqa: BLE001
            print(f"--compile_ops: {name} runs eagerly ({type(e).__name__}: {e})", flush=True)
            fn = eager
        _COMPILED[name] = fn
    if fn is eager:
        return eager(*args)
    try:
        return fn(*args)
    except Exception as e:  # noqa: BLE001  (compilation happens at the first call)
        if _is_oom(e):
            # not a compilation failure (also a driver's or a wrapped "out of memory", as the engine
            # tells them): its own retry with smaller chunks handles it, with the compiled form
            raise
        print(f"--compile_ops: {name} runs eagerly ({type(e).__name__}: {str(e)[:300]})", flush=True)
        _COMPILED[name] = eager
        return eager(*args)


def _compiles(name: str, eager) -> bool:
    """Whether a step runs through its compiled form: compiled steps are on and this one did not fail."""
    return COMPILE and not torch.is_grad_enabled() and _COMPILED.get(name) is not eager


def _gelu_residual(x: torch.Tensor, alpha: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """x + alpha * GELU(t) (``_residual(x, alpha, GELU(t))``): one kernel when compiled."""
    if _compiles("gelu_residual", _gelu_residual_eager) and x.dtype == t.dtype == alpha.dtype and x.is_cuda:
        return _run_compiled("gelu_residual", _gelu_residual_eager, x, t, alpha)
    return _residual_cl(x, alpha, _gelu_fresh(t))


def _gelu_cat(cache: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    """cat([cache, GELU(h)], 0): one kernel when compiled."""
    if _compiles("gelu_cat", _gelu_cat_eager) and cache.dtype == h.dtype and h.is_cuda:
        return _run_compiled("gelu_cat", _gelu_cat_eager, cache, h)
    return torch.cat([cache, _gelu_fresh(h)], 0)


def _gelu_fresh(h: torch.Tensor) -> torch.Tensor:
    """GELU of a tensor that nothing else holds (in place when fused)."""
    if FUSED and not torch.is_grad_enabled():
        return torch.ops.aten.gelu_(h)
    return F.gelu(h)


def _alpha_value(alpha: torch.Tensor) -> float:
    """A one-element residual weight as a Python float, read from the device once."""
    v = getattr(alpha, "_stream_value", None)
    if v is None:
        v = float(alpha.detach().float().reshape(-1)[0])
        alpha._stream_value = v
    return v


def _residual_cl(x: torch.Tensor, alpha: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    """x + alpha * h (``model._residual``); one in-place pass over x when fused.

    As ``model._residual``, in place only when x, h and alpha share their dtype: with autocast
    (float32 alpha, half-precision activations) the reference promotes the stream to float32.
    """
    if (FUSED and not torch.is_grad_enabled() and x.dtype == h.dtype == alpha.dtype
            and alpha.numel() == 1):
        return x.add_(h, alpha=_alpha_value(alpha))
    return _residual(x, alpha, h)


def _pointwise_cl(blocks, x):
    """PointwiseBlocks on (..., C)."""
    for m in blocks or ():
        x = _residual_cl(x, m.alpha, _lin(_gelu_fresh(_lin(x, m.w1)), m.w2))
    return x


class _ModPair(tuple):
    """``(gamma, beta)``, with ``(1 + gamma, beta)`` in the frames' dtype kept for the fused step."""


def _mod_pair_cl(mod, idx: int, ctx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Channels-last ``(gamma, beta)`` of shape ``(1, H, W, C)`` from ``mod.layers[idx](ctx)``."""
    return _ModPair(mod.layers[idx](ctx).permute(0, 2, 3, 1).chunk(2, -1))


def _apply_mod_cl(h: torch.Tensor, gb: tuple[torch.Tensor, torch.Tensor] | None) -> torch.Tensor:
    """Apply channels-last modulation ``h * (1 + gamma) + beta`` when ``gb`` is present."""
    if gb is None or h.shape[0] == 0:
        return h
    g, b = gb
    if FUSED and not torch.is_grad_enabled():
        if not isinstance(gb, _ModPair):  # a pair made for one call: nothing to keep, no copies
            return torch.addcmul(b.to(h.dtype), h, 1 + g.to(h.dtype))
        cached = getattr(gb, "_fused", None)
        if cached is None or cached[0] != h.dtype:
            cached = (h.dtype, (1 + g.to(h.dtype)).contiguous(), b.to(h.dtype).contiguous())
            gb._fused = cached
        return torch.addcmul(cached[2], h, cached[1])
    return h * (1 + g.to(h.dtype)) + b.to(h.dtype)


def _causal_block_from(blk, x, conv, cache):
    """A CausalBlock on channels-last frames: x its input, conv its spatial convolution (called here, so that
    no caller holds its output). Returns the block's output and the convolved frames that the next chunk needs."""
    h, d2 = conv(x), blk.t_pad
    if cache is None:
        cache = h.new_zeros((d2,) + h.shape[1:])
    hh = _gelu_cat(cache, h)
    del h
    new = hh[hh.shape[0] - d2:].clone()
    t = _conv_t(hh, blk.temporal)
    del hh
    return _pointwise_cl(blk.mlp, _gelu_residual(x, blk.alpha, t)), new


class _CausalStateCL(_CausalState):
    """``_CausalState`` on channels-last frames (T, H, W, C); ``step`` returns
    the full-resolution part and the half-resolution part, which the caller
    adds at its pixels (the reference upsamples by nearest neighbour)."""

    def __init__(self, branch, ctx: torch.Tensor | None = None):
        super().__init__(branch, ctx)
        self.mod_full = ([_mod_pair_cl(branch.mod, i, ctx) for i in range(len(branch.full))]
                         if branch.mod is not None and ctx is not None else None)
        self.mod_low = ([_mod_pair_cl(branch.mod, len(branch.full) + i, self.ctx_low) for i in range(len(branch.low))]
                        if branch.mod is not None and self.ctx_low is not None else None)

    @staticmethod
    def _block(blk, x, cache):
        if blk.spatial.kernel_size[1] > 1:
            pad = (blk.spatial.padding[1], blk.spatial.padding[2])
            return _causal_block_from(blk, x, lambda q: _conv_sp(q, blk.spatial, padding=pad), cache)
        return _causal_block_from(blk, x, lambda q: _lin(q, blk.spatial), cache)

    def step(self, x):
        """x (L, H, W, n_inputs) -> (full (L, H, W, C), low (L, H/f, W/f, C) or None)."""
        b = self.b
        h = _lin(x, b.inp)
        for i, blk in enumerate(b.full):
            h, self.full[i] = self._block(blk, h, self.full[i])
            if self.mod_full is not None:
                h = _apply_mod_cl(h, self.mod_full[i])
        low = None
        if b.down is not None:
            f = b.cfg.spatial_factor
            if h.shape[1] % f or h.shape[2] % f:
                raise ValueError("rectangle sizes must be multiples of the spatial factor")
            low = _conv_sp(h, b.down, stride=f)
            for i, blk in enumerate(b.low):
                low, self.low[i] = self._block(blk, low, self.low[i])
                if self.mod_low is not None:
                    low = _apply_mod_cl(low, self.mod_low[i])
        return h, low


class _SymBlockCL:
    """A HalfPlaneBlock streamed in time on channels-last frames: its temporal
    convolution is symmetric (frames f - d, f, f + d), so the output for a
    frame comes d frames after its input; ``step`` returns the outputs that
    became computable, oldest first, for consecutive frames from the stream's
    start. Before the start the convolution sees zeros (the window's padding);
    only outputs whose reach lies inside the stream are used."""

    def __init__(self, blk):
        self.blk, self.d = blk, blk.t_dil
        self.hbuf = self.xbuf = None  # h frames [p - d, q), x frames [p, q): p = next output frame

    def step(self, x):
        """x (L, H, W, C) -> outputs (n, H, W, C) for the next n frames (n may be 0)."""
        blk = self.blk
        if x.shape[0] == 0:
            return x
        pad, H = (blk.s_dil, blk.s_dil), x.shape[1]
        return _sym_block_from(self, x, lambda q: _conv_sp(q, blk.spatial, padding=pad)[:, :H])  # rows r - d and r


def _sym_block_from(state, x, conv):
    """``_SymBlockCL.step``: x the block's input, conv its spatial convolution (called here, so that no caller
    holds its output)."""
    blk, d = state.blk, state.d
    h = conv(x)
    if state.hbuf is None:
        state.hbuf, state.xbuf = h.new_zeros((d,) + h.shape[1:]), x[:0]
    hh = _gelu_cat(state.hbuf, h)
    del h
    xx = torch.cat([state.xbuf, x], 0)
    n = hh.shape[0] - 2 * d
    if n <= 0:
        state.hbuf, state.xbuf = hh, xx
        return x[:0]
    t = _conv_t(hh, blk.temporal)  # valid: frames p .. p + n - 1
    state.hbuf, state.xbuf = hh[n:].clone(), xx[n:].clone()
    del hh
    return _pointwise_cl(blk.mlp, _gelu_residual(xx[:n], blk.alpha, t))


class _HalfPlaneStreamCL:
    """A HalfPlaneBranch streamed in time (``_SymBlockCL`` blocks), read at the
    output pixels: rows ``i`` (in the branch's rotated frame, before its row
    shift) and columns ``j``. ``step`` returns the branch's output at those
    pixels, (n, N, C), for the next n frames from the stream's start (delay:
    the sum of the temporal dilations)."""

    def __init__(self, br, i, j, ctx: torch.Tensor | None = None):
        self.br = br
        self.full = [_SymBlockCL(b) for b in br.full]
        self.low = [_SymBlockCL(b) for b in br.low]
        self.i, self.j = i, j
        self.fb = self.lb = None  # gathered full and low outputs not yet combined
        self.mod_in = _mod_pair_cl(br.mod_in, 0, ctx) if br.mod_in is not None and ctx is not None else None
        self.mod_full = ([_mod_pair_cl(br.mod, k, ctx) for k in range(len(br.full))]
                         if br.mod is not None and ctx is not None else None)
        ctx_low = None if ctx is None or br.down is None else _pooled_ctx(ctx, 2)
        self.mod_low = ([_mod_pair_cl(br.mod, len(br.full) + k, ctx_low) for k in range(len(br.low))]
                        if br.mod is not None and ctx_low is not None else None)

    def step(self, x):
        """x (L, H, W, n_inputs) rotated frames -> (n, N, C)."""
        br = self.br
        h = _apply_mod_cl(_lin(x, br.inp), self.mod_in)
        for k, b in enumerate(self.full):
            h = b.step(h)
            if self.mod_full is not None:
                h = _apply_mod_cl(h, self.mod_full[k])
        g = h[:, self.i, self.j]
        if br.down is None:
            return g
        low = _conv_sp(h, br.down, stride=2) if h.shape[0] else h[:, ::2, ::2]
        del h
        for k, b in enumerate(self.low):
            low = b.step(low)
            if self.mod_low is not None:
                low = _apply_mod_cl(low, self.mod_low[k])
        gl = low[:, (self.i - 1) // 2, self.j // 2]  # row r <- low row (r - 1) // 2
        self.fb = g if self.fb is None else torch.cat([self.fb, g], 0)
        self.lb = gl if self.lb is None else torch.cat([self.lb, gl], 0)
        n = min(self.fb.shape[0], self.lb.shape[0])
        out = self.fb[:n] + self.lb[:n]
        self.fb, self.lb = self.fb[n:], self.lb[n:]
        return out


def _half_plane_cl(br, x, ctx: torch.Tensor | None = None):
    """HalfPlaneBranch on channels-last frames x (T, H, W, n_inputs) (H, W even),
    before its final shift: (full (T, H, W, C), low (T, H/2, W/2, C) or None);
    the output at row i is full[i - s] + low[(i - s - 1) // 2] (s = box_radius
    + 1, rows i - s >= 1), as the reference's padding and shifts give."""
    h = _lin(x, br.inp)
    if br.mod_in is not None and ctx is not None:
        h = _apply_mod_cl(h, _mod_pair_cl(br.mod_in, 0, ctx))

    def block(blk, x):
        d = blk.s_dil
        H = x.shape[1]
        hs = _conv_sp(x, blk.spatial, padding=(d, d))[:, :H]  # rows r - d and r
        t = _conv_t(_gelu_fresh(hs), blk.temporal, padding=blk.t_dil)
        out = _gelu_residual(x, blk.alpha, t)
        return _pointwise_cl(blk.mlp, out)

    for i, blk in enumerate(br.full):
        h = block(blk, h)
        if br.mod is not None and ctx is not None:
            h = _apply_mod_cl(h, _mod_pair_cl(br.mod, i, ctx))
    low = None
    if br.down is not None:
        low = _conv_sp(h, br.down, stride=2)
        ctx_low = None if ctx is None else _pooled_ctx(ctx, 2)
        for i, blk in enumerate(br.low):
            low = block(blk, low)
            if br.mod is not None and ctx_low is not None:
                low = _apply_mod_cl(low, _mod_pair_cl(br.mod, len(br.full) + i, ctx_low))
    return h, low


def fit_threads(share: int = 1) -> int:
    """Threads for the fit of the field's changes (``fieldfit``) where ``share`` processes use this machine's cores."""
    return max(1, min(8, (os.cpu_count() or 1) // max(share, 1)))


class FitParts:
    """``fieldfit.Change.pixels`` on the device, for the pixels ``rows``, ``cols``."""

    def __init__(self, change, rows: np.ndarray, cols: np.ndarray, device: torch.device):
        fit, self.change, self.device = change.fit, change, device
        tile = fit.tile[rows, cols]
        to = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(device)  # noqa: E731
        self.known, self.tile = to((tile >= 0).astype(np.float32)), to(np.maximum(tile, 0).astype(np.int64))
        self.rel = to(fit.rel[1:SYNC][:, rows, cols].T)[:, :, None]
        self.cell = to((rows // CELL).astype(np.int64) * fit.grid[1] + cols // CELL)
        self.near = change.near.reshape(len(change.near), -1)
        self._of = None, None

    def _frames(self, a: int, b: int) -> tuple:
        """The tiles' courses, and the two bins about each frame of the brightness around the cells, with their shares."""
        if self._of[0] != (a, b):
            to = lambda q: torch.from_numpy(np.ascontiguousarray(q)).to(self.device)  # noqa: E731
            nb, first = len(self.near), self.change.first
            at = np.clip((np.arange(a + first, b + first) - (BIN - 1) / 2) / BIN, 0, nb - 1)  # as fieldfit._between_bins
            i = np.minimum(at.astype(int), max(nb - 2, 0))
            near = self.near[i[0]:min(i[-1] + 2, nb)]
            self._of = (a, b), (to(self.change.course[:, a:b, :SYNC]), to(near), to(i - i[0]),
                                to(np.minimum(i + 1, nb - 1) - i[0]), to((at - i).astype(np.float32))[:, None])
        return self._of[1]

    def __call__(self, k0: int, k1: int, a: int, b: int) -> torch.Tensor:
        """``motion`` and ``slow`` of the pixels ``k0`` to ``k1 - 1`` at frames ``a`` to ``b - 1``: (2, frames, pixels)."""
        if not len(self.change.course):
            return torch.zeros((2, b - a, k1 - k0), device=self.device)
        course, near, i, j, f = self._frames(a, b)
        c, near = course[self.tile[k0:k1]], near[:, self.cell[k0:k1]]  # (pixels, frames, images); (bins, pixels)
        motion = torch.bmm(c[:, :, 1:], self.rel[k0:k1])[:, :, 0].T
        slow = c[:, :, 0].T + (near[i] * (1 - f) + near[j] * f)
        return torch.stack([motion, slow]) * self.known[k0:k1]


class StreamPredictor:
    """``predict.predict_trial``'s baselines by streaming (module docstring)."""

    def __init__(self, model: SlabBlindSpotNet, wcfg, device: torch.device, amp_dtype=None,
                 chunk: int = 256, max_px: int = 0, pixel_block: int = 8192, keep_future_on_gpu: bool | None = None,
                 layout: str = "ncdhw", mem_fraction: float = 0.6, bytes_per_voxel: int = 0, sparse: bool = False):
        if layout not in ("ncdhw", "cl"):
            raise ValueError(f"layout must be ncdhw or cl, not {layout!r}")
        self.cl = layout == "cl"
        # the branches at the pixels that carry data only (``sparse``): the same baselines, less work
        self.sparse = bool(sparse)
        if self.sparse:
            from . import sparse as _sparse
            if not self.cl:
                raise ValueError("sparse needs layout 'cl'")
            if not _sparse.supported(model.cfg):
                raise ValueError("sparse needs a checkpoint whose branches read nothing at pixels that are not "
                                 "valid: mask_branch_inputs without pool_to_arms")
        # GPU memory planning: a rectangle of A pixels in chunks of L frames needs about
        # bytes_per_voxel * A * L; rectangles are split and chunks shortened to stay within
        # mem_fraction of the free memory (and halved on running out)
        self.mem_fraction = float(mem_fraction)
        self.bytes_per_voxel = int(bytes_per_voxel) or (1000 if self.cl else 1600)
        self.m, self.cfg = model, model.cfg
        self.w = wcfg
        self.device, self.amp = device, amp_dtype
        self.chunk = int(chunk)
        self.max_px = int(max_px)
        self.pixel_block = int(pixel_block)
        self.keep_future_on_gpu = keep_future_on_gpu
        self.timings: dict = {}

    def _autocast(self):
        return torch.autocast(device_type=self.device.type, dtype=self.amp, enabled=self.amp is not None)

    # ------------------------------------------------------------- inputs
    def _maps(self, tr, st, pad: int, reg_maps: dict | None = None):
        """Whole-trial maps padded by `pad` on every side, as predict_trial."""
        R, C = tr.n_rows, tr.n_cols
        mean_p = np.full((R + 2 * pad, C + 2 * pad), np.nan, np.float32)
        mean_p[pad:pad + R, pad:pad + C] = np.where(tr.valid, tr.mean_image, np.nan)
        vf_p = np.zeros_like(mean_p)
        vf_p[pad:pad + R, pad:pad + C] = np.nan_to_num(tr.varfac)
        var_p = np.full_like(mean_p, np.nan)
        var_p[pad:pad + R, pad:pad + C] = st["var_movie"]
        var_p = np.where(np.isfinite(mean_p), var_p, np.nan).astype(np.float32)
        maps_p = None
        if self.cfg.stats_width:
            if reg_maps is None:
                raise ValueError("this model reads the trial's maps (stats_width): pass maps (regmaps.export_maps)")
            need = self.cfg.needed_maps()
            missing = [k for k in need if k not in reg_maps]
            if missing:
                raise ValueError(f"missing trial maps for StatsEncoder: {', '.join(missing)}")
            maps_p = {}
            for k in need:
                maps_p[k] = np.full_like(mean_p, np.nan)
                maps_p[k][pad:pad + R, pad:pad + C] = np.where(tr.valid, reg_maps[k], np.nan)
        return mean_p, vf_p, var_p, maps_p

    def _rect_stats_ctx(self, mean_p, maps_p, rc, pad, scale, gain):
        """Rectangle ``(r_stats, r_ctx, r_wq, r_wk_all)`` for ``StatsEncoder`` and arm pooling."""
        if maps_p is None:
            return None, None, None, None
        dev = self.device
        rsl = (slice(rc[0] + pad, rc[1] + pad), slice(rc[2] + pad, rc[3] + pad))
        tt = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(dev)[None]  # noqa: E731
        mean_r = tt(mean_p[rsl])
        rm = {k: tt(v[rsl]) for k, v in maps_p.items()}
        r_stats = make_stats_from_maps(mean_r, scale, gain, rm, self.cfg)
        with self._autocast():
            r_ctx = self.m.stats(r_stats.to(self.m.stats.inp.weight.dtype))
            r_wk = (F.softplus(self.m.pool_w(r_ctx).float() + SOFTPLUS_ONE)
                    if self.m.pool_w is not None else None)
        r_wq = quiet_pool_weights(r_stats) if self.cfg.quiet_pool_weight else None
        r_wk_all = r_wq if r_wk is None else (r_wk if r_wq is None else torch.cat([r_wk, r_wq], 1))
        return r_stats, r_ctx, r_wq, r_wk_all

    def _tile_pool_weights(self, r_stats, r_wq, wr: int, wc: int, ns: int):
        """Tile-window ``(wk, wq)`` matching ``predict_trial``'s per-tile border padding."""
        wk = None
        if self.m.pool_w is not None and r_stats is not None:
            ts = r_stats[:, :, wr:wr + ns, wc:wc + ns]
            with self._autocast():
                t_ctx = self.m.stats(ts.to(self.m.stats.inp.weight.dtype))
                wk = F.softplus(self.m.pool_w(t_ctx).float() + SOFTPLUS_ONE)
        wq = None if r_wq is None else r_wq[:, :, wr:wr + ns, wc:wc + ns]
        return wk, wq

    def _branch_in(self, x: torch.Tensor, gs: torch.Tensor, r_wk_all=None, arms: bool = True) -> torch.Tensor:
        """Branch input tensor with optional validity mask, normalised channels, and arm pooling."""
        cfg = self.cfg
        xb = x * x[:, 1:2] if cfg.mask_branch_inputs else x
        if cfg.norm_channels:
            xb = torch.cat([xb, normalised_channels(x, gs).to(x.dtype)], 1)
        if arms and cfg.pool_to_arms:
            xb = torch.cat([xb, pooled_frames(x, cfg.box_radius, cfg.arm_scales, r_wk_all).to(x.dtype)], 1)
        return xb

    def _movie_rect(self, movie, f0, f1, r0, r1, c0, c1):
        """movie[f0:f1, r0:r1, c0:c1] with NaN outside the trial (frames and
        grid); the movie is NaN at pixels that are not valid and on discarded
        frames already (``predict``), as predict_trial reads its bands."""
        T, R, C = movie.shape
        out = np.full((f1 - f0, r1 - r0, c1 - c0), np.nan, np.float32)
        a, b = max(f0, 0), min(f1, T)
        ra, rb, ca, cb = max(r0, 0), min(r1, R), max(c0, 0), min(c1, C)
        if a < b and ra < rb and ca < cb:  # the movie is masked (predict)
            out[a - f0:b - f0, ra - r0:rb - r0, ca - c0:cb - c0] = movie[a:b, ra:rb, ca:cb]
        return out

    def _vf_rect(self, fvf, f0, f1, r0, r1, c0, c1):
        """fvf[f0:f1, r0:r1, c0:c1] with 0.0 outside the trial."""
        T, R, C = fvf.shape
        out = np.zeros((f1 - f0, r1 - r0, c1 - c0), np.float32)
        a, b = max(f0, 0), min(f1, T)
        ra, rb, ca, cb = max(r0, 0), min(r1, R), max(c0, 0), min(c1, C)
        if a < b and ra < rb and ca < cb:
            out[a - f0:b - f0, ra - r0:rb - r0, ca - c0:cb - c0] = fvf[a:b, ra:rb, ca:cb]
        return out

    def _x(self, movie_np, maps, rect_rc, pad, scale, gain, f0=None, f1=None):
        """make_inputs of a movie block (L, H, W) over rows/cols rect_rc."""
        r0, r1, c0, c1 = rect_rc
        mean_p, vf_p, var_p, _ = maps
        dev = self.device
        sl = (slice(r0 + pad, r1 + pad), slice(c0 + pad, c1 + pad))
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(dev)[None]  # noqa: E731
        vf_t = (t(self._vf_rect(self._fvf, f0, f1, r0, r1, c0, c1))
                if self._fvf is not None and f0 is not None and f1 is not None else t(vf_p[sl]))
        return make_inputs(t(movie_np), t(mean_p[sl]), vf_t, scale, t(var_p[sl]), gain,
                           varfac_norm=self.cfg.varfac_norm,
                           frame_varfac=bool(getattr(self.cfg, "frame_varfac", False)))

    # ----------------------------------------------------------- predict
    @torch.no_grad()
    def predict(self, tr, st, rows: np.ndarray, cols: np.ndarray, movie: np.ndarray | None = None,
                masked: bool = False, maps: dict | None = None, change=None):
        """Baseline and noise variance at the valid pixels (rows, cols): (frame,
        N) float32 in counts and counts^2, as ``predict.predict_trial``.
        ``movie`` (frame, row, col) in counts with NaN where not valid or
        discarded; default read from ``tr``. ``masked``: the movie is NaN already
        at every pixel that is not valid and on every discarded frame (as
        ``registered.load_registered`` makes it), so it is used as it is;
        otherwise a masked copy is made. ``maps``: registration maps for models
        with ``stats_width > 0``. Models that fit the field's changes first
        (``field_fit``) also take the movie as a ``fieldfit.ValidMovie``, and its
        fit as ``change`` if that is made already (``fieldfit.trial_fit``)."""
        cfg, w = self.cfg, self.w
        dev = self.device
        check_supported(cfg, w)
        if cfg.arm_rate > 1 and not self.sparse:
            raise ValueError("the stream engine runs the branches on blocks of frames (ModelConfig.arm_rate) only with "
                             "sparse=True (--sparse)")
        if cfg.shared_change and not self.sparse:
            raise ValueError("the stream engine takes the changes that the field shares (ModelConfig.shared_change) only "
                             "with sparse=True (--sparse)")
        if cfg.field_fit and not self.sparse:
            raise ValueError("the stream engine takes the fit of the field's changes (ModelConfig.field_fit) only with "
                             "sparse=True (--sparse)")
        if cfg.stats_width and maps is None:
            raise ValueError("this model reads the trial's maps (stats_width): pass maps (regmaps.export_maps)")
        self._valid = np.asarray(tr.valid, bool)
        self._discard = np.asarray(tr.discard, bool)
        if movie is None and cfg.field_fit:
            movie, masked = tr._f["movie"][tr.channel], False
        if cfg.field_fit:  # the valid pixels are all that is read of the movie from here on
            threads = fit_threads()
            if not isinstance(movie, ValidMovie):
                movie = ValidMovie(movie, self._valid, None if masked else self._discard, threads)
            elif not masked:
                movie = movie.without(self._discard)
        elif movie is None:
            movie, masked = tr._f["movie"][tr.channel], False  # an HDF5 dataset or an array
        if cfg.field_fit:
            pass
        elif not masked:  # NaN where predict_trial reads NaN: pixels not valid, discarded frames
            movie = np.array(movie, np.float32)
            movie[:, ~self._valid] = np.nan
            movie[self._discard] = np.nan
        elif movie.dtype != np.float32:
            movie = movie.astype(np.float32)
        T, R, C = movie.shape
        self._shared = None
        if cfg.shared_change:  # the changes that the field shares: the fit's sums of every frame
            sf = trial_field(tr, maps, cfg.shared_images)
            self._shared = (sf, *sf.sums(movie))
        self.change = None  # the fit made before the network (kept for the caller: its courses are results too)
        if cfg.field_fit:
            t0 = time.time()
            self.change = trial_fit(tr, maps, movie, threads=threads) if change is None else change
            fit_s = time.time() - t0
            movie = self._divided(movie)
        sub_np = getattr(tr, "subpixel", None)
        if sub_np is None:
            sub_np = np.zeros((T, 2), np.float32)
        self._sub_t = torch.from_numpy(np.ascontiguousarray(sub_np.T, dtype=np.float32)).to(dev)  # (2, T)
        self._fvf = None
        if getattr(cfg, "frame_varfac", False) and getattr(tr, "has_frame_varfac", False):
            if getattr(tr, "frame_varfac_ready", False):
                self._fvf = tr._f["varfac"]
            else:
                fvf = np.array(tr._f["varfac"][:], np.float32) / np.float32(tr.varfac_ref)
                fvf = np.nan_to_num(fvf, nan=0.0, posinf=0.0, neginf=0.0)
                fvf[:, ~self._valid] = 0.0
                fvf[self._discard] = 0.0
                self._fvf = fvf
        sR, op = w.s_reach, w.out_px
        index = np.full((R, C), -1, np.int64)
        index[rows, cols] = np.arange(len(rows))
        cuda = dev.type == "cuda"
        L = max(1, self.chunk)
        max_px = self.max_px
        if max_px <= 0 and cuda:  # rectangles that fit a chunk of L frames in a share of the free memory
            max_px = int(self.mem_fraction * torch.cuda.mem_get_info()[0] / (self.bytes_per_voxel * L))
            if torch.cuda.get_device_properties(dev).total_memory <= 17 * 2**30:
                max_px = min(max_px, 24_576)
        if self.sparse and self.max_px <= 0:  # empty area costs next to nothing, seams do: as few parts as fit
            max_px = 0
        rects = plan_rects(index >= 0, op, sR, max_px)
        if self.sparse and cuda:
            rects = self._split_by_valid(rects)
        pad = sR + op + 2  # maps padded so every rectangle is a plain slice
        padded_maps = self._maps(tr, st, pad, reg_maps=maps)
        s = float(tr.scale)
        scale = torch.full((1,), s, device=dev)
        gain = torch.full((1,), float(st["gain"]), device=dev)
        mu_out = np.full((T, len(rows)), np.nan, np.float32)
        var_out = np.full((T, len(rows)), np.nan, np.float32)
        tim = {} if not cfg.field_fit else {"fit": fit_s, "divide": time.time() - t0 - fit_s}
        tim |= {"future": 0.0, "past": 0.0, "same_frame": 0.0, "fusion": 0.0, "inputs": 0.0, "n_rects": len(rects),
               "rect_px": [r.area for r in rects], "max_px": max_px, "chunks": [], "oom_retries": 0, "host_splits": 0}
        try:
            queue = list(rects)
            while queue:
                rect = queue.pop(0)
                # output pixels of this rectangle: the valid pixels of its tiles' regions, in index order
                sel = []
                for r0, c0 in rect.tiles:
                    sub = index[r0:r0 + op, c0:c0 + op]
                    sel.append(sub[sub >= 0])
                px = np.sort(np.concatenate(sel)) if sel else np.zeros(0, np.int64)
                if not len(px):
                    continue
                Lr = L
                if cuda:  # a rectangle larger than planned (one row band): shorter chunks
                    torch.cuda.empty_cache()
                    free = torch.cuda.mem_get_info()[0] - T * len(px) * cfg.width * 2  # the future branch's store
                    Lr = max(16, min(L, int(self.mem_fraction * free / (self.bytes_per_voxel * rect.area))))
                self._shrink = 1.0
                split_rect = False
                while True:
                    ram_tot, ram_avail = host_memory_gb()
                    self._rect_ram_tot = ram_tot
                    self._rect_host_budget = None if ram_avail is None else int(0.65 * ram_avail * 2**30)
                    self._rect_host_used = 0
                    try:
                        (self._rect_cl if self.cl else self._rect)(
                            movie, padded_maps, pad, rect, index, rows, cols, px, Lr, scale, gain, mu_out, var_out, tim)
                        tim["chunks"].append(Lr)
                        break
                    except _HostStoreBudgetExceeded as e:
                        if len(rect.tiles) <= 1:
                            raise MemoryError(str(e)) from e
                        left, right = _split_tiles_axis(rect.tiles, op, sR)
                        queue[0:0] = [Rect(*_bbox(left, op, sR), tiles=left), Rect(*_bbox(right, op, sR), tiles=right)]
                        tim["host_splits"] += 1
                        tim["n_rects"] += 1
                        split_rect = True
                        break
                    except (torch.OutOfMemoryError, RuntimeError) as e:
                        if not _is_oom(e):
                            raise
                        if Lr <= 16 and self._shrink <= 1 / 64:
                            if len(rect.tiles) <= 1:
                                raise
                            left, right = _split_tiles_axis(rect.tiles, op, sR)
                            queue[0:0] = [Rect(*_bbox(left, op, sR), tiles=left),
                                          Rect(*_bbox(right, op, sR), tiles=right)]
                            tim["oom_retries"] += 1
                            tim["host_splits"] += 1
                            tim["n_rects"] += 1
                            split_rect = True
                            break
                    # retry outside the except block, so the failed pass's tensors are freed
                    tim["oom_retries"] += 1
                    Lr = max(16, Lr // 2)
                    self._shrink /= 2  # the passes that do not follow the chunk shrink too
                    torch.cuda.empty_cache()
                if split_rect and cuda:
                    torch.cuda.empty_cache()
            self.timings = tim
            return mu_out, var_out
        finally:
            self._fvf = self._sub_t = self._shared = None
            self._rect_ram_tot = self._rect_host_budget = None
            self._rect_host_used = 0

    def _divided(self, movie: ValidMovie) -> ValidMovie:
        """The movie divided by the fit, with values of its own: the caller's stay as they are."""
        out, parts = copy.copy(movie), FitParts(self.change, movie.rows, movie.cols, self.device)
        out.values = np.empty_like(movie.values)
        for a in range(0, movie.shape[0], 256):
            v = torch.from_numpy(movie.values[a:a + 256]).to(self.device, copy=True)
            for k in range(0, v.shape[1], self.pixel_block):
                part = v[:, k:k + self.pixel_block]
                part /= fit_factor(*parts(k, k + part.shape[1], a, a + v.shape[0]))
            out.values[a:a + 256] = v.cpu().numpy()
        return out

    def _split_by_valid(self, rects: list[Rect]) -> list[Rect]:
        """Halve rectangles until each one's states between chunks, and the maps worked out for all of its area,
        fit a quarter of the free GPU memory each."""
        from .sparse import AREA_BYTES, STATE_BYTES
        op, sR = self.w.out_px, self.w.s_reach
        torch.cuda.empty_cache()  # what an earlier trial-path left cached is free
        room = 0.25 * torch.cuda.mem_get_info()[0]
        R, C = self._valid.shape
        queue, out = list(rects), []
        while queue:
            r = queue.pop(0)
            n = int(self._valid[max(r.r0, 0):min(r.r1, R), max(r.c0, 0):min(r.c1, C)].sum())
            if (n * STATE_BYTES <= room and r.area * AREA_BYTES <= room) or len(r.tiles) <= 1:
                out.append(r)
            else:
                queue[0:0] = [Rect(*_bbox(t, op, sR), tiles=t) for t in _split_tiles_axis(r.tiles, op, sR)]
        return out

    def _store(self, shape, dtype, budget: float):
        """An empty store on the GPU if it takes less than `budget` of the free
        memory, else in host memory (cumulatively budgeted; pinned only when RAM is ample)."""
        dev = self.device
        n = int(np.prod(shape)) * torch.empty((), dtype=dtype).element_size()
        on_gpu = dev.type == "cuda" and n < budget * torch.cuda.mem_get_info()[0]
        if on_gpu:
            return torch.empty(shape, dtype=dtype, device=dev)
        if getattr(self, "_rect_host_budget", None) is not None or getattr(self, "_rect_ram_tot", None) is not None:
            ram_tot = getattr(self, "_rect_ram_tot", None)
            budget_bytes = getattr(self, "_rect_host_budget", None)
            used = getattr(self, "_rect_host_used", 0) + n
        else:
            ram_tot, ram_avail = host_memory_gb()
            budget_bytes = None if ram_avail is None else int(0.65 * ram_avail * 2**30)
            used = n
        if budget_bytes is not None and used > budget_bytes:
            raise _HostStoreBudgetExceeded(
                f"cumulative stream host stores ({used / 2**30:.2f} GiB) exceed safe available host RAM "
                f"({budget_bytes / 2**30:.2f} GiB)"
            )
        if getattr(self, "_rect_host_budget", None) is not None:
            self._rect_host_used = used
        pin = (dev.type == "cuda"
               and (ram_tot is None or ram_tot > 24.0)
               and (budget_bytes is None or used < int(0.38 * budget_bytes)))
        target = "cpu" if dev.type == "cuda" else dev
        return torch.empty(shape, dtype=dtype, device=target, pin_memory=pin)

    def _rect_cl(self, movie, maps, pad, rect, index, rows, cols, px, L, scale, gain, mu_out, var_out, tim):
        """One rectangle on channels-last frames, in passes that each choose
        their own chunks: (0) window statistics (and edge features) at the
        output pixels over the whole trial; (1) pooled (and motion) features
        per tile on the tile's own window, in chunks of up to 512 frames;
        (2) the future branch backwards; (3) the past branch and the four
        half-plane branches forwards over the same input chunks, both carried
        in state (no halo), and the fusion as their outputs become available."""
        cfg, w = self.cfg, self.w
        dev = self.device
        T = movie.shape[0]
        tR, sR, op = w.t_reach, w.s_reach, w.out_px
        shift = cfg.gap + 1
        s = float(scale[0])
        half = self.amp or torch.float32  # the dtype the branches compute in (autocast's)
        pr, pc = (rows[px] - rect.r0).astype(np.int64), (cols[px] - rect.c0).astype(np.int64)
        prt, pct = torch.from_numpy(pr).to(dev), torch.from_numpy(pc).to(dev)
        N = len(px)
        rc = (rect.r0, rect.r1, rect.c0, rect.c1)
        rr, cc = rows[px], cols[px]
        mean_p, vf_p, var_p, maps_p = maps
        r_stats, r_ctx, r_wq, r_wk_all = self._rect_stats_ctx(mean_p, maps_p, rc, pad, scale, gain)
        gs_val = gain.float() / scale.float()
        tt = lambda q: torch.from_numpy(np.ascontiguousarray(q)).to(dev)  # noqa: E731
        mi, vf, vm = (tt(q[rr + pad, cc + pad])[None, :, None] for q in (mean_p, vf_p, var_p))
        B = max(1, self.pixel_block)
        span = cfg.gap + cfg.window_reach
        Bs = B
        if dev.type == "cuda":  # ~16 float32 values per pixel and frame in the statistics pass
            Bs = min(B, int(0.2 * torch.cuda.mem_get_info()[0] / ((T + 2 * span) * 4 * 16)))
        Bs = max(64, int(Bs * self._shrink))  # halved on each retry
        tim["stats_block"] = Bs
        # the rectangle's movie on the GPU once when it fits; inputs are then sliced there
        rmov = rvf = None
        plan = None
        if self.sparse:
            from .sparse import MOST_FRAMES, PooledSums, SparseCausal, SparseHalfPlane, SparsePlan, chunk_frames
            plan = SparsePlan(self, rect, prt, pct, movie, (mean_p, vf_p, var_p), pad, scale, gain)
        elif dev.type == "cuda" and (T + 2 * tR) * rect.area * 4 < 0.15 * torch.cuda.mem_get_info()[0]:
            rmov = tt(self._movie_rect(movie, -tR, T + tR, *rc))
            if self._fvf is not None:
                rvf = tt(self._vf_rect(self._fvf, -tR, T + tR, *rc))
        rsl = (slice(rect.r0 + pad, rect.r1 + pad), slice(rect.c0 + pad, rect.c1 + pad))
        rmaps = [tt(q[rsl]) for q in (mean_p, vf_p, var_p)]

        def xin(f0, f1, win=None):
            """make_inputs of frames f0..f1-1 over the rectangle, or over the window
            win = (r0, r1, c0, c1) of the trial grid inside it."""
            mp = rmaps
            if rmov is not None:
                mv_ = rmov[f0 + tR:f1 + tR]
                vf_ = rvf[f0 + tR:f1 + tR] if rvf is not None else mp[1]
                if win is not None:
                    a0, a1, b0, b1 = win[0] - rect.r0, win[1] - rect.r0, win[2] - rect.c0, win[3] - rect.c0
                    mv_ = mv_[:, a0:a1, b0:b1]
                    mp = [q[a0:a1, b0:b1] for q in rmaps]
                    vf_ = vf_[:, a0:a1, b0:b1] if rvf is not None else mp[1]
                return make_inputs(mv_[None], mp[0][None], vf_[None], scale, mp[2][None], gain,
                                   varfac_norm=cfg.varfac_norm,
                                   frame_varfac=bool(getattr(cfg, "frame_varfac", False)))
            w_ = win or rc
            return self._x(self._movie_rect(movie, f0, f1, *w_), maps, w_, pad, scale, gain, f0=f0, f1=f1)

        # 0. per-pixel temporal statistics over the whole trial (window stats, edge features)
        t0 = time.time()
        wst = [self._store((T, N), torch.float32, 0.1) for _ in range(3)]
        est = gst = None
        if cfg.edge_features:
            est, gst = self._store((T, 6, N), torch.float32, 0.1), self._store((T, 2, N), torch.float32, 0.1)
        for k0 in range(0, N, Bs):
            k1 = min(k0 + Bs, N)
            if rmov is not None:  # frames -span .. T + span - 1 at the output pixels, on the GPU
                mvt = rmov[tR - span:tR + T + span][:, prt[k0:k1], pct[k0:k1]]
            else:
                mv = np.full((T + 2 * span, k1 - k0), np.nan, np.float32)
                mv[span:span + T] = movie[:, rr[k0:k1], cc[k0:k1]]  # (masked: NaN on discarded frames)
                mvt = tt(mv)
            x = make_inputs(mvt[None, :, :, None], mi[:, k0:k1], vf[:, k0:k1], scale, vm[:, k0:k1], gain,
                            varfac_norm=cfg.varfac_norm)
            for st_, a in zip(wst, blind_window_stats(x[:, 0], x[:, 1], cfg.gap, cfg.window_reach)):
                st_[:, k0:k1] = a[0, span:span + T, :, 0].to(st_.device)
            if cfg.edge_features:
                e, g = edge_features(x[:, 0], x[:, 1], x[:, 2, 0], cfg.gap, cfg.window_reach, cfg.edge_near,
                                     (span, span + T))
                est[:, :, k0:k1] = e[0, :, :, :, 0].permute(1, 0, 2).to(est.device)
                gst[:, :, k0:k1] = g[0, :, :, :, 0].permute(1, 0, 2).to(gst.device)
            del x
        # the per-pixel inputs the fusion reads (maps only; constant in time)
        xpx = make_inputs(torch.full((1, 1, N, 1), float("nan"), device=dev), mi, vf, scale, vm, gain,
                          varfac_norm=cfg.varfac_norm)  # (1, 5, 1, N, 1)
        tim["pixel_stats"] = tim.get("pixel_stats", 0.0) + time.time() - t0
        # 1. pooled (and motion) features per tile, on the tile's own window
        t0 = time.time()
        pf = tail_pf = None
        n_tail_pf = cfg.n_pool_weighted + cfg.n_pool_quiet
        if cfg.box:
            pf = self._store((T, cfg.n_pool + cfg.n_motion, N), half, 0.15)
            if n_tail_pf:
                tail_pf = self._store((T, n_tail_pf, N), half, 0.15)
            pos = np.full(index.max() + 1, -1, np.int64)
            pos[px] = np.arange(N)
            ns = op + 2 * sR
            Lp = 512  # frames per tile and pass: ~64 B per window voxel, within 10% of the free memory
            if dev.type == "cuda":
                Lp = min(Lp, int(0.1 * torch.cuda.mem_get_info()[0] / (ns * ns * 64)))
            Lp = max(16, int(Lp * self._shrink))  # smaller on retries
            tim["pooled_frames"] = Lp
            tiles = rect.tiles
            if plan is not None and self.m.pool_w is None and not cfg.motion_features:  # all tiles at once
                win = torch.zeros((4, N), dtype=torch.long)
                for r0, c0 in tiles:
                    sub = index[r0:r0 + op, c0:c0 + op]
                    lo = r0 - sR - rect.r0, c0 - sR - rect.c0
                    win[:, torch.from_numpy(pos[sub[sub >= 0]])] = torch.tensor(
                        [lo[0], lo[0] + ns, lo[1], lo[1] + ns])[:, None]
                sums = PooledSums(plan, prt, pct, win.to(dev), cfg.box_radius, cfg.pool_scales,
                                  () if r_wq is None else (r_wq[0, 0],))
                room = 0.2 * torch.cuda.mem_get_info()[0] if dev.type == "cuda" else 1e9
                Lp = max(16, int(sums.frames_per_pass(room) * self._shrink))
                tim["pooled_frames"] = Lp
                for a in range(0, T, Lp):
                    b = min(a + Lp, T)
                    fe = sums(a, b).to(half)
                    pf[a:b] = fe[:, :cfg.n_pool].to(pf.device)
                    if tail_pf is not None:
                        tail_pf[a:b] = fe[:, cfg.n_pool:].to(tail_pf.device)
                del sums, fe
                tiles = ()
            for r0, c0 in tiles:
                sub = index[r0:r0 + op, c0:c0 + op]
                ok = sub >= 0
                if not ok.any():
                    continue
                ii, jj = (torch.from_numpy(v).to(dev) for v in np.nonzero(ok))
                k = torch.from_numpy(pos[sub[ok]]).to(pf.device)
                k_tail = None if tail_pf is None else torch.from_numpy(pos[sub[ok]]).to(tail_pf.device)
                wrc = (r0 - sR, r0 - sR + ns, c0 - sR, c0 - sR + ns)
                wk_tile, wq_tile = self._tile_pool_weights(r_stats, r_wq, r0 - sR - rect.r0, c0 - sR - rect.c0, ns)
                for a in range(0, T, Lp):
                    b = min(a + Lp, T)
                    x = xin(a - 3, b + 4, wrc) if plan is None else plan.window(a - 3, b + 4, wrc, rmaps)
                    region = torch.arange(sR, sR + op, device=dev)
                    feats = [pooled_features_at(x, 3, 3 + b - a, cfg.box_radius, cfg.pool_scales, region, region)]
                    if cfg.motion_features:
                        mf = motion_features(x, 3, 3 + b - a, cfg.box_radius, cfg.pool_scales)
                        feats.append(mf[:, :, :, sR:sR + op, sR:sR + op])
                    fe = torch.cat(feats, 1)[0][:, :, ii, jj]  # (npool, frames, K)
                    pf[a:b, :, k] = fe.permute(1, 0, 2).to(half).to(pf.device)
                    if tail_pf is not None:
                        t_feats = []
                        if wk_tile is not None:
                            t_feats.append(pooled_features_at(
                                x, 3, 3 + b - a, cfg.box_radius, cfg.pool_scales, region, region, weights=wk_tile))
                        if wq_tile is not None:
                            t_feats.append(pooled_features_at(
                                x, 3, 3 + b - a, cfg.box_radius, cfg.pool_scales, region, region, weights=wq_tile))
                        t_fe = torch.cat(t_feats, 1)[0][:, :, ii, jj]
                        tail_pf[a:b, :, k_tail] = t_fe.permute(1, 0, 2).to(half).to(tail_pf.device)
                        del t_feats, t_fe
                    del x, feats, fe
        # and the changes that the whole field shares: 6 per frame, the others constant in time
        sh_f = sh_const = None
        n_sh = len(SHARED_START)
        if cfg.shared_change:
            from .sparse import SharedSums
            sh_f = self._store((T, n_sh, N), half, 0.15)
            sums = SharedSums(plan, prt, pct, cfg.box_radius, self._shared)
            Lp = max(16, int(sums.frames_per_pass(0.2 * torch.cuda.mem_get_info()[0] if dev.type == "cuda" else 1e9)
                             * self._shrink))
            for a in range(0, T, Lp):
                b = min(a + Lp, T)
                fe = sums(a, b)  # (N_SHARED, frames, N)
                sh_f[a:b] = fe[:n_sh].permute(1, 0, 2).to(half).to(sh_f.device)
                sh_const = fe[n_sh:, :1].clone()
            del sums, fe
        del r_stats, r_wq
        tim["same_frame"] += time.time() - t0
        if dev.type == "cuda":  # the chunk again, now that the stores and the movie hold their memory
            if plan is not None:
                torch.cuda.empty_cache()
            room = self.mem_fraction * torch.cuda.mem_get_info()[0] * self._shrink
            if plan is None:
                L = max(16, min(L, int(room / (self.bytes_per_voxel * rect.area))))
            else:
                L = chunk_frames(room, plan.full.n, plan.px.n, min(MOST_FRAMES, int(self.chunk * self._shrink)))
        # 2. future branch, backwards over trial frames [shift, T + tR): kept at the output pixels
        t0 = time.time()
        k_arm, hp_store, hf_store = cfg.arm_rate, None, None
        if k_arm > 1:  # both branches on blocks of frames (``ModelConfig.arm_rate``)
            blocks = plan.blocks(k_arm)
            hf_store = self._arm_blocks(self.m.future, blocks, r_ctx, gs_val, L, N, half, True)
            tim["future"] += time.time() - t0
            tp = time.time()
            hp_store = self._arm_blocks(self.m.past, blocks, r_ctx, gs_val, L, N, half, False)
            tim["past"] += time.time() - tp
            t0 = time.time()
            del blocks
        else:
            hf_store = self._store((T, cfg.width, N), half, 0.25)
            with self._autocast():
                fut = (_CausalStateCL(self.m.future, r_ctx) if plan is None
                       else SparseCausal(self.m.future, plan, r_ctx, self._autocast))
        hi = T + tR if k_arm == 1 else shift
        while hi > shift:
            lo = max(hi - L, shift)
            ti = time.time()
            x = (self._branch_in(xin(lo, hi), gs_val, r_wk_all, arms=True) if plan is None
                 else plan.inputs(lo, hi, gs_val))
            tim["inputs"] += time.time() - ti
            with self._autocast():
                g = (self._branch(fut, x, pr, pc, flip=True) if plan is None
                     else fut.step(x.flip(0)).flip(0).permute(2, 0, 1))
            del x
            a, b = max(lo - shift, 0), min(hi - shift, T)
            if a < b:
                hf_store[a:b] = g[:, a + shift - lo:b + shift - lo].permute(1, 0, 2).to(half).to(hf_store.device)
            del g
            hi = lo
        fut = None
        tim["future"] += time.time() - t0
        # 3. past branch and half-planes forwards on the same input chunks; fusion as outputs arrive
        R = cfg.hp_temporal_reach if cfg.box else 0
        with self._autocast():
            past = (None if k_arm > 1 else _CausalStateCL(self.m.past, r_ctx) if plan is None
                    else SparseCausal(self.m.past, plan, r_ctx, self._autocast))
        hps = []
        if cfg.box:
            H, W = rect.r1 - rect.r0, rect.c1 - rect.c0
            if H % 2 or W % 2:
                raise ValueError("rectangle sizes must be even")
            idx = torch.arange(H * W).view(H, W)
            for k in range(4):
                br = self.m.hp_views[k] if self.m.hp_views is not None else self.m.hp
                ridx = torch.rot90(idx, k, (0, 1))
                inv = torch.empty(H * W, dtype=torch.long)
                inv[ridx.flatten()] = torch.arange(H * W)
                p = inv[torch.from_numpy(pr * W + pc)]
                ctx_k = None if r_ctx is None else torch.rot90(r_ctx, k, (2, 3))
                i, j = (p // ridx.shape[1]).to(dev) - (cfg.box_radius + 1), (p % ridx.shape[1]).to(dev)
                with self._autocast():
                    hp_st = (_HalfPlaneStreamCL(br, i, j, ctx_k) if plan is None
                             else SparseHalfPlane(br, plan, k, i, j, ctx_k, self._autocast))
                hps.append((k, hp_st))
        ctx_px = None if r_ctx is None else r_ctx[0, :, prt, pct]  # (sw, N)
        fuse_gb = None
        if self.m.fuse_mod is not None and r_ctx is not None:
            ctx_4d = r_ctx[:, :, prt, pct][..., None]  # (1, sw, N, 1)
            with self._autocast():
                fuse_gb = [layer(ctx_4d)[0, :, :, 0].permute(1, 0).unsqueeze(0).chunk(2, -1)
                           for layer in self.m.fuse_mod.layers]
        del r_ctx
        parts = None if self.change is None else FitParts(self.change, rr, cc, dev)
        pend_p, pend_h = None, [None] * len(hps)  # outputs from frame out_t on
        got_p = 0 if past is not None else T  # past outputs for frames < got_p are in pend_p (or fused)
        got_h = [-R] * len(hps)  # half-plane streams start at frame -R
        out_t = 0
        f_end = T + R  # last input frame + 1 the half-planes need; the past branch needs T - shift
        f_in = -tR if past is not None else -R if hps else f_end
        n_hp_ch = cfg.branch_inputs
        while out_t < T:
            t0 = time.time()
            if f_in < f_end:
                fe = min(f_in + L, f_end)
                ti = time.time()
                need_arms = past is not None and f_in < T - shift
                if plan is None:
                    x = self._branch_in(xin(f_in, fe), gs_val, r_wk_all, arms=need_arms)
                    xc = x[0].permute(1, 2, 3, 0).contiguous()  # (frames, H, W, C_in)
                    del x
                else:
                    xc = plan.inputs(f_in, fe, gs_val)  # (frames, 1, valid pixels, C_in)
                tim["inputs"] += time.time() - ti
                with self._autocast():
                    if past is not None and f_in < T - shift:  # past branch: pre-shift frame f -> output f + shift
                        n_p = min(fe, T - shift) - f_in
                        if plan is None:
                            full, low = past.step(xc[:n_p])
                            g = full[:, prt, pct]
                            if low is not None:
                                f = past.b.cfg.spatial_factor
                                g = g + low[:, prt // f, pct // f]
                            del full, low
                        else:
                            g = past.step(xc[:n_p])
                        first = f_in + shift
                        g = g.permute(2, 0, 1)[:, max(out_t - first, 0):]
                        if first + n_p > out_t:
                            pend_p = g if pend_p is None else torch.cat([pend_p, g], 1)
                        got_p = first + n_p
                    tt0 = time.time()
                    a = max(f_in, -R)  # half-planes see frames -R .. T + R - 1
                    if hps and fe > a:
                        xhp = xc[a - f_in:, :, :, :n_hp_ch]
                        for n_k, (k, hs) in enumerate(hps):
                            g = hs.step(torch.rot90(xhp, k, (1, 2)).contiguous() if plan is None else xhp)  # (n, N, C)
                            first = got_h[n_k]
                            got_h[n_k] += g.shape[0]
                            g = g.permute(2, 0, 1)[:, max(out_t - first, 0):]
                            if got_h[n_k] > out_t and g.shape[1]:
                                pend_h[n_k] = g if pend_h[n_k] is None else torch.cat([pend_h[n_k], g], 1)
                    tim["same_frame"] += time.time() - tt0
                del xc
                f_in = fe
            tim["past"] += time.time() - t0
            ready = min([got_p] + got_h + [T])
            piece = max(L, int(128 * self._shrink), 16)  # frames fused at a time (smaller on retries)
            if ready - out_t < min(piece, T - out_t) and f_in < f_end:
                continue
            t1 = min(ready, T, out_t + piece)
            n = t1 - out_t
            if n <= 0:
                raise RuntimeError("stream engine: no output frames became ready")
            tf = time.time()
            if past is not None:
                hp_c, pend_p = pend_p[:, :n], pend_p[:, n:].clone()  # a copy: a view would keep the fused frames
            else:
                hp_c = _at_frames(hp_store, out_t, t1, k_arm, dev)
            extra = []
            if hps:
                hh = torch.cat([ph[:, :n] for ph in pend_h], 0)  # direction order 0..3, as the reference
                pend_h = [ph[:, n:].clone() for ph in pend_h]
                extra = [hh, pf[out_t:t1].to(dev, non_blocking=True).permute(1, 0, 2)]
            mus, vars_ = [], []
            # this piece's frames of each store, moved once as contiguous blocks
            hf_p = (hf_store[out_t:t1].to(dev, non_blocking=True).permute(1, 0, 2) if past is not None  # (C, n, N)
                    else _at_frames(hf_store, out_t, t1, k_arm, dev))
            ws_p = [st_[out_t:t1].to(dev, non_blocking=True) for st_ in wst]
            est_p = None if est is None else est[out_t:t1].to(dev, non_blocking=True).permute(1, 0, 2)
            gst_p = None if gst is None else gst[out_t:t1].to(dev, non_blocking=True).permute(1, 0, 2)
            tpf_p = None if tail_pf is None else tail_pf[out_t:t1].to(dev, non_blocking=True).permute(1, 0, 2)
            sh_p = None
            if sh_f is not None:
                sh_p = torch.cat([sh_f[out_t:t1].to(dev, non_blocking=True).permute(1, 0, 2).float(),
                                  sh_const.expand(-1, n, -1)])
            for k0 in range(0, N, B):
                k1 = min(k0 + B, N)
                tail = []
                if ctx_px is not None:
                    tail.append(ctx_px[:, None, k0:k1].expand(-1, n, -1))
                if tpf_p is not None:
                    tail.append(tpf_p[:, :, k0:k1])
                if cfg.subpixel_features:
                    tail.append(self._sub_t[:, out_t:t1, None].expand(-1, -1, k1 - k0))
                if sh_p is not None:
                    tail.append(sh_p[:, :, k0:k1])
                fit_k = None
                if parts is not None:
                    fit_k = parts(k0, k1, out_t, t1)  # (2, n, P)
                    tail.append(fit_inputs(fit_k))
                fgb_k = (None if fuse_gb is None
                         else [(g_i[:, k0:k1], b_i[:, k0:k1]) for g_i, b_i in fuse_gb])
                if getattr(cfg, "frame_varfac", False):
                    mv_f = movie[out_t:t1, rr[k0:k1], cc[k0:k1]]
                    vf_f = (tt(self._fvf[out_t:t1, rr[k0:k1], cc[k0:k1]].astype(np.float32, copy=False))[None, :, :, None]
                            if self._fvf is not None else vf[:, k0:k1])
                    x_piece = make_inputs(tt(mv_f)[None, :, :, None], mi[:, k0:k1], vf_f, scale, vm[:, k0:k1], gain,
                                          varfac_norm=cfg.varfac_norm, frame_varfac=True)
                else:
                    x_piece = xpx[:, :, :, k0:k1].expand(-1, -1, n, -1, -1)
                with self._autocast():
                    mu, var = self._head_cl(
                        hp_c[:, :, k0:k1], hf_p[:, :, k0:k1], [e[:, :, k0:k1] for e in extra],
                        None if est_p is None else est_p[:, :, k0:k1],
                        None if gst_p is None else gst_p[:, :, k0:k1],
                        [w[:, k0:k1] for w in ws_p], x_piece,
                        scale.float(), gain.float(), tail=tail, fuse_gb=fgb_k,
                        shared=None if sh_p is None else sh_p[:n_sh, :, k0:k1], fit=fit_k)
                mus.append(mu.float().cpu().numpy())
                vars_.append(var.float().cpu().numpy())
            mu_out[out_t:t1, px] = np.concatenate(mus, 1) * s
            var_out[out_t:t1, px] = np.concatenate(vars_, 1) * s * s
            # the fusion's inputs are not needed while the branches run on (2 GB for 25,000 pixels)
            hh = hp_c = extra = hf_p = ws_p = est_p = gst_p = tpf_p = sh_p = x_piece = tail = mu = var = None
            tim["fusion"] += time.time() - tf
            out_t = t1
        if plan is not None:  # noted once done: a pass that runs out of memory starts again
            tim["active_px"] = tim.get("active_px", []) + [plan.full.n]
        tim["chunks_used"] = tim.get("chunks_used", []) + [L]

    def _arm_blocks(self, branch, blocks, ctx, gs, L, N, half, flip: bool) -> torch.Tensor:
        """The past or (``flip``: run backwards) future branch on blocks of frames (``SparsePlan.blocks``): its
        outputs at every block and output pixel, (blocks, C, N)."""
        from .sparse import SparseCausal
        cfg = self.cfg
        n, shift, reach = blocks.T, cfg.arm_gap + 1, cfg.window_frames // cfg.arm_rate
        store = self._store((n, cfg.width, N), half, 0.25)
        with self._autocast():
            state = SparseCausal(branch, blocks, ctx, self._autocast)
        for i in range(-reach, n - shift, L):  # inputs i..j-1 give the outputs i + shift .. j + shift - 1
            j = min(i + L, n - shift)
            x = blocks.inputs(n - j, n - i, gs).flip(0) if flip else blocks.inputs(i, j, gs)
            with self._autocast():
                g = state.step(x)  # (j - i, N, C)
            a = max(i + shift, 0)
            if j + shift > a:
                g = g[a - i - shift:].permute(0, 2, 1).to(half).to(store.device)
                if flip:
                    store[n - (j + shift):n - a] = g.flip(0)
                else:
                    store[a:j + shift] = g
        return store

    def _head_cl(self, hp, hf, extra, edge, gates, ws, x, s, g, tail=(), fuse_gb=None, shared=None, fit=None):
        """``SlabBlindSpotNet.head`` on flat pixels, channels last: the same
        features (the model's ``_features``) and layers (its 1 x 1 x 1 weights
        as matrix products). hp, hf (C, n, P); extra, edge (C', n, P); gates
        (2, n, P); ws = window mean, variance, count (n, P); x (1, 5, n, P, 1)
        inputs at the voxels; s, g (1,); shared (6, n, P): the changes that the field shares; fit (2, n, P): those that were
        taken out before (``fieldfit``). Returns mu and var (n, P), scale units."""
        m, cfg = self.m, self.cfg
        gs = (g / s).view(-1, 1, 1, 1)
        wm, wv, nn_ = (a[None, :, :, None] for a in ws)
        feats = m._features(x.float(), wm, wv, nn_, gs).to(hp.dtype)[0, :, :, :, 0]  # (6, n, P)
        ed = [] if edge is None else [edge]
        parts = [hp, hf, feats] + [e.to(hp.dtype) for e in extra + ed + list(tail)]
        z = torch.cat([q.permute(1, 2, 0) for q in parts], -1)  # (n, P, inputs), ModelConfig.fusion_inputs order
        h = F.gelu(_lin(F.gelu(_lin(z, m.fuse[0])), m.fuse[2]))
        del z
        for i, blk in enumerate(m.fuse_more or ()):
            h = _residual_cl(h, blk.alpha, _lin(_gelu_fresh(_lin(h, blk.w1)), blk.w2))
            if fuse_gb is not None:
                h = _apply_mod_cl(h, fuse_gb[i])
        mi = x[0, 2, :, :, 0].float()
        wm = torch.where(ws[2] > 0, ws[0], mi)
        mix = torch.tanh(_lin(h, m.head_mix)[..., 0].float())
        base = (mi + mix * (wm - mi)).clamp_min(1e-4)
        c_mu, c_var = _lin(h, m.head_mu)[..., 0].float(), _lin(h, m.head_var)[..., 0].float()
        if m.head_edge is not None:
            e, gt = _lin(h, m.head_edge).float(), gates.float()
            c_mu = c_mu + gt[0] * e[..., 0] + gt[1] * e[..., 1]
            c_var = c_var + gt[0] * e[..., 2] + gt[1] * e[..., 3]
        if m.head_shared is not None:
            c_mu = c_mu + (_lin(h, m.head_shared).float() * shared.permute(1, 2, 0)).sum(-1)
        if fit is not None:
            c_mu = c_mu + (_lin(h, m.head_fit).float() * fit.permute(1, 2, 0)).sum(-1)
        mu = base * torch.exp(soft_cap(c_mu, cfg.max_log_correction))
        if fit is not None:
            mu = mu * fit_factor(fit[0], fit[1])
        var = (gs[0, 0] * mu + m.log_floor.exp() / s.view(-1, 1) ** 2) * torch.exp(soft_cap(c_var, cfg.max_log_var))
        return mu, var

    def _rect(self, movie, maps, pad, rect, index, rows, cols, px, L, scale, gain, mu_out, var_out, tim):
        """One rectangle in chunks of L frames: the future branch backwards
        (kept at the output pixels), then the past branch forwards with the
        same-frame parts and the fusion; fills mu_out and var_out at px."""
        cfg, w = self.cfg, self.w
        dev = self.device
        T = movie.shape[0]
        tR = w.t_reach
        shift = cfg.gap + 1
        s = float(scale[0])
        gs_val = gain.float() / scale.float()
        pr, pc = rows[px] - rect.r0, cols[px] - rect.c0  # positions in the rectangle
        pr, pc = pr.astype(np.int64), pc.astype(np.int64)
        prt, pct = torch.from_numpy(pr).to(dev), torch.from_numpy(pc).to(dev)
        N = len(px)
        rc = (rect.r0, rect.r1, rect.c0, rect.c1)
        mean_p, _, _, maps_p = maps
        r_stats, r_ctx, r_wq, r_wk_all = self._rect_stats_ctx(mean_p, maps_p, rc, pad, scale, gain)
        # 1. future branch, backwards over trial frames [shift, T + tR): keep it at the output pixels
        t0 = time.time()
        budget = (float("inf") if self.keep_future_on_gpu
                  else (-1.0 if self.keep_future_on_gpu is False else 0.25))
        hf_store = self._store((cfg.width, T, N), self.amp or torch.float32, budget)
        on_gpu = hf_store.device.type == dev.type
        with self._autocast():
            fut = (_CausalStateCL if self.cl else _CausalState)(self.m.future, r_ctx)
        hi = T + tR  # exclusive end of the reversed sequence's first chunk
        while hi > shift:  # pre-shift frames shift..T-1+shift give outputs 0..T-1
            lo = max(hi - L, shift)
            ti = time.time()
            xm = self._movie_rect(movie, lo, hi, *rc)
            x = self._branch_in(self._x(xm, maps, rc, pad, scale, gain, f0=lo, f1=hi), gs_val, r_wk_all, arms=True)
            tim["inputs"] += time.time() - ti
            with self._autocast():
                g = self._branch(fut, x, pr, pc, flip=True)  # (C, frames lo..hi-1, N)
            del x
            # pre-shift frame f -> output frame f - shift
            a, b = max(lo - shift, 0), min(hi - shift, T)
            if a < b:
                g = g[:, a + shift - lo:b + shift - lo]
                hf_store[:, a:b] = g.to(hf_store.dtype) if on_gpu else g.to(hf_store.dtype).cpu()
            del g
            hi = lo
        del fut
        tim["future"] += time.time() - t0
        # 2. past branch forwards from frame -tR; same-frame parts and fusion per chunk of output frames
        with self._autocast():
            past = (_CausalStateCL if self.cl else _CausalState)(self.m.past, r_ctx)
        f_in = -tR  # next pre-shift frame to process (zero state before it, as the window's padding)
        pending = None  # past branch at output frames out_t.., (C, frames, N)
        out_t = 0
        while out_t < T:
            t1 = min(out_t + L, T)  # output frames out_t..t1-1 this round
            t0 = time.time()
            while f_in < t1 - shift:  # pre-shift frame f -> output frame f + shift
                fe = min(f_in + L, t1 - shift)
                ti = time.time()
                xm = self._movie_rect(movie, f_in, fe, *rc)
                x = self._branch_in(self._x(xm, maps, rc, pad, scale, gain, f0=f_in, f1=fe), gs_val, r_wk_all,
                                    arms=True)
                tim["inputs"] += time.time() - ti
                with self._autocast():
                    g = self._branch(past, x, pr, pc)
                del x
                first = f_in + shift
                f_in = fe
                if fe + shift <= out_t:  # pre-trial outputs only
                    continue
                g = g[:, max(out_t - first, 0):]
                pending = g if pending is None else torch.cat([pending, g], 1)
            tim["past"] += time.time() - t0
            n = t1 - out_t
            hp_chunk, pending = pending[:, :n], pending[:, n:]
            mu, var = self._fuse(movie, maps, rc, pad, rect, index, px, pr, pc, prt, pct, out_t, t1, hp_chunk,
                                 hf_store[:, out_t:t1], scale, gain, tim, r_stats=r_stats, r_ctx=r_ctx, r_wq=r_wq)
            mu_out[out_t:t1, px] = mu * s
            var_out[out_t:t1, px] = var * s * s
            out_t = t1

    def _branch(self, state, x, pr, pc, flip=False):
        """A causal branch's next chunk (before its shift) at the output pixels
        (rows pr, cols pc of the rectangle): (C, frames, N). ``flip``: the
        future branch, which runs on the chunk in reversed time."""
        if not self.cl:
            dev = x.device
            prt, pct = torch.from_numpy(pr).to(dev), torch.from_numpy(pc).to(dev)
            h = state.step(x.flip(2) if flip else x)
            if flip:
                h = h.flip(2)
            return h[0][:, :, prt, pct]
        xc = x[0].permute(1, 2, 3, 0)  # (L, H, W, n_inputs)
        xc = (xc.flip(0) if flip else xc).contiguous()
        full, low = state.step(xc)
        dev = x.device
        prt, pct = torch.from_numpy(pr).to(dev), torch.from_numpy(pc).to(dev)
        g = full[:, prt, pct]
        if low is not None:
            f = state.b.cfg.spatial_factor
            g = g + low[:, prt // f, pct // f]
        if flip:
            g = g.flip(0)
        return g.permute(2, 0, 1)

    def _fuse(self, movie, maps, rc, pad, rect, index, px, pr, pc, prt, pct, t0, t1, hp, hf, scale, gain, tim,
              r_stats=None, r_ctx=None, r_wq=None):
        """mu and var (frames, N) in scale units for output frames t0..t1 of one
        rectangle, given the past and future branches there (C, frames, N)."""
        cfg, w = self.cfg, self.w
        dev = self.device
        n = t1 - t0
        N = len(px)
        tc = time.time()
        extra = []
        pw = pq = None
        if cfg.box:
            R = max(cfg.hp_temporal_reach, 4)  # the half-planes' reach; the pooled features need t-3..t+4
            xm = self._movie_rect(movie, t0 - R, t1 + R, *rc)
            x = self._x(xm, maps, rc, pad, scale, gain, f0=t0 - R, f1=t1 + R)  # (1, 5, n + 2R, H, W)
            xb = self._branch_in(x, gain.float() / scale.float(), arms=False)
            with self._autocast():
                if self.cl:
                    hh = self._half_planes_cl(xb, pr, pc, r_ctx)[:, :, R:R + n]
                else:
                    hh = self._half_planes(xb, prt, pct, r_ctx)[:, :, R:R + n]  # (1, 4 hp_width, n, N, 1)
            del xb
            # pooled (and motion) features per tile, on the tile's own window
            op, sR = w.out_px, w.s_reach
            npool = cfg.n_pool + cfg.n_motion
            pf = torch.zeros((1, npool, n, N, 1), dtype=torch.float32, device=dev)
            if cfg.n_pool_weighted:
                pw = torch.zeros((1, cfg.n_pool_weighted, n, N, 1), dtype=torch.float32, device=dev)
            if cfg.n_pool_quiet:
                pq = torch.zeros((1, cfg.n_pool_quiet, n, N, 1), dtype=torch.float32, device=dev)
            pos = {int(p): k for k, p in enumerate(px)}
            for r0, c0 in rect.tiles:
                sub = index[r0:r0 + op, c0:c0 + op]
                ok = sub >= 0
                if not ok.any():
                    continue
                wr, wc = r0 - sR - rect.r0, c0 - sR - rect.c0
                ns = op + 2 * sR
                xt = x[:, :, R - 3:R + n + 4, wr:wr + ns, wc:wc + ns]
                feats = [pooled_features(xt, 3, 3 + n, cfg.box_radius, cfg.pool_scales)]
                if cfg.motion_features:
                    feats.append(motion_features(xt, 3, 3 + n, cfg.box_radius, cfg.pool_scales))
                fe = torch.cat(feats, 1)[:, :, :, sR:sR + op, sR:sR + op][:, :, :, :sub.shape[0], :sub.shape[1]]
                ii, jj = np.nonzero(ok)
                ii_t, jj_t = torch.from_numpy(ii).to(dev), torch.from_numpy(jj).to(dev)
                k = torch.from_numpy(np.array([pos[int(p)] for p in sub[ok]], np.int64)).to(dev)
                pf[:, :, :, k, 0] = fe[:, :, :, ii_t, jj_t]
                if pw is not None or pq is not None:
                    wk_t, wq_t = self._tile_pool_weights(r_stats, r_wq, wr, wc, ns)
                    if pw is not None and wk_t is not None:
                        fe_w = pooled_features(xt, 3, 3 + n, cfg.box_radius, cfg.pool_scales, weights=wk_t)
                        fe_w = fe_w[:, :, :, sR:sR + op, sR:sR + op][:, :, :, :sub.shape[0], :sub.shape[1]]
                        pw[:, :, :, k, 0] = fe_w[:, :, :, ii_t, jj_t]
                    if pq is not None and wq_t is not None:
                        fe_q = pooled_features(xt, 3, 3 + n, cfg.box_radius, cfg.pool_scales, weights=wq_t)
                        fe_q = fe_q[:, :, :, sR:sR + op, sR:sR + op][:, :, :, :sub.shape[0], :sub.shape[1]]
                        pq[:, :, :, k, 0] = fe_q[:, :, :, ii_t, jj_t]
            del x
            extra = [hh, pf]
        tim["same_frame"] += time.time() - tc
        tf = time.time()
        # per-pixel inputs at the output pixels: frames t0 - (gap + reach) .. t1 + gap + reach
        span = cfg.gap + cfg.window_reach
        rr = np.asarray(prt.cpu().numpy() + rect.r0)
        cc = np.asarray(pct.cpu().numpy() + rect.c0)
        T = movie.shape[0]
        a, b = t0 - span, t1 + span
        mv = np.full((b - a, N), np.nan, np.float32)
        aa, bb = max(a, 0), min(b, T)
        mv[aa - a:bb - a] = movie[aa:bb, rr, cc]  # (masked: NaN on discarded frames)
        fvf_span = None
        if self._fvf is not None:
            fvf_span = np.zeros((b - a, N), np.float32)
            fvf_span[aa - a:bb - a] = self._fvf[aa:bb, rr, cc]
        mean_p, vf_p, var_p, _ = maps
        t = lambda q: torch.from_numpy(np.ascontiguousarray(q)).to(dev)  # noqa: E731
        mi, vf, vm = (t(q[rr + pad, cc + pad])[None, :, None] for q in (mean_p, vf_p, var_p))
        ctx_px = None if r_ctx is None else r_ctx[:, :, prt, pct][..., None]  # (1, sw, N, 1)
        sub_chunk = self._sub_t[None, :, t0:t1, None, None] if cfg.subpixel_features else None
        mus, vars_ = [], []
        B = max(1, self.pixel_block)
        for k0 in range(0, N, B):
            k1 = min(k0 + B, N)
            vf_k = t(fvf_span[:, k0:k1])[None, :, :, None] if fvf_span is not None else vf[:, k0:k1]
            x = make_inputs(t(mv[:, k0:k1])[None, :, :, None], mi[:, k0:k1], vf_k, scale, vm[:, k0:k1], gain,
                            varfac_norm=cfg.varfac_norm,
                            frame_varfac=bool(getattr(cfg, "frame_varfac", False)))  # (1, 5, b - a, n_px, 1)
            wm, wv, nn_ = blind_window_stats(x[:, 0], x[:, 1], cfg.gap, cfg.window_reach)
            core = slice(span, span + n)
            edge = gates = None
            if cfg.edge_features:
                edge, gates = edge_features(x[:, 0], x[:, 1], x[:, 2, 0], cfg.gap, cfg.window_reach, cfg.edge_near,
                                            (span, span + n))
            p = {"hp": hp[None, :, :, k0:k1, None], "hf": hf[None, :, :, k0:k1, None].to(hp.device),
                 "wm": wm[:, core], "wv": wv[:, core], "n": nn_[:, core],
                 "extra": [e[:, :, :, k0:k1] for e in extra], "edge": edge, "gates": gates,
                 "x": x[:, :, core], "s": scale.float(), "g": gain.float(),
                 "ctx": None if ctx_px is None else ctx_px[:, :, k0:k1],
                 "pooled_w": None if pw is None else pw[:, :, :, k0:k1].to(hp.dtype),
                 "pooled_q": None if pq is None else pq[:, :, :, k0:k1].to(hp.dtype),
                 "subpixel": None if sub_chunk is None else sub_chunk.to(hp.dtype)}
            if extra:
                p["extra"] = [e.to(extra[0].dtype) for e in p["extra"]]
            with self._autocast():
                mu, var = self.m.head(p)
            mus.append(mu[0, :, :, 0].float().cpu().numpy())
            vars_.append(var[0, :, :, 0].float().cpu().numpy())
        tim["fusion"] += time.time() - tf
        return np.concatenate(mus, 1), np.concatenate(vars_, 1)

    def _half_planes(self, x, prt, pct, ctx=None):
        """SlabBlindSpotNet._half_planes at the output pixels only: (1, 4 *
        hp_width, frames, N, 1), one direction at a time."""
        m = self.m
        H, W = x.shape[3:]
        xp = F.pad(x, (0, W % 2, 0, H % 2))
        cp = None if ctx is None else F.pad(ctx, (0, W % 2, 0, H % 2))
        outs = []
        for k in range(4):
            br = m.hp_views[k] if m.hp_views is not None else m.hp
            ck = None if cp is None else torch.rot90(cp, k, (2, 3))
            o = torch.rot90(br(torch.rot90(xp, k, (3, 4)), ck), -k, (3, 4))[..., :H, :W]
            outs.append(o[:, :, :, prt, pct][..., None])
            del o
        return torch.cat(outs, 1)

    def _half_planes_cl(self, x, pr, pc, ctx=None):
        """``_half_planes`` on channels-last frames, at the output pixels only:
        each direction runs on the rotated rectangle and is read at the output
        pixels' rotated positions (no rotation back): (1, 4 * hp_width,
        frames, N, 1)."""
        m = self.m
        H, W = x.shape[3:]
        if H % 2 or W % 2:
            raise ValueError("rectangle sizes must be even")
        s = self.cfg.box_radius + 1
        dev = x.device
        idx = torch.arange(H * W).view(H, W)
        outs = []
        for k in range(4):
            br = m.hp_views[k] if m.hp_views is not None else m.hp
            xr = torch.rot90(x[0], k, (2, 3)).permute(1, 2, 3, 0).contiguous()  # (T, H', W', n_inputs)
            ck = None if ctx is None else torch.rot90(ctx, k, (2, 3))
            ridx = torch.rot90(idx, k, (0, 1))
            Wr = ridx.shape[1]
            inv = torch.empty(H * W, dtype=torch.long)
            inv[ridx.flatten()] = torch.arange(H * W)
            pos = inv[torch.from_numpy(pr * W + pc)]
            i = (pos // Wr).to(dev) - s
            j = (pos % Wr).to(dev)
            full, low = _half_plane_cl(br, xr, ck)
            g = full[:, i, j]
            if low is not None:
                g = g + low[:, (i - 1) // 2, j // 2]
            outs.append(g)
            del full, low
        return torch.cat(outs, 2).permute(2, 0, 1)[None, :, :, :, None]
