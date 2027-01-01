"""The stream engine's branches at the pixels that carry data only.

SLAP2 images thin dendrites, but the engine (``stream``) computes its branches
on whole rectangles around them: 7 to 10 pixels for every valid one. With
``mask_branch_inputs`` every input of a pixel that is not valid is zero in every
frame. Away from the valid pixels a layer's features are therefore the same in
every frame, and they are known from one pass over a single empty frame. At each
layer, the pixels worth computing frame by frame are those that

* a valid pixel has reached through the layers so far (the others are constant
  in time), and
* a later layer still needs for an output (the others change nothing).

These are about 1.25 pixels per valid pixel at full resolution. The branches run
here on lists of such pixels: the temporal and pointwise layers are unchanged (a
list is a map one row high), and a spatial convolution gathers each pixel's
neighbours and applies its weights as one matrix product. Neighbours that are
constant in time enter as an offset per output pixel, computed once.

Every valid pixel is computed at every frame, and the outputs equal the
rectangles' to rounding (``tests/test_sparse.py``: float32 on the CPU).
"""

from __future__ import annotations

import copy
import math

import numpy as np
import torch
import torch.nn.functional as F

from . import lowrate
from .model import _pooled_ctx, make_inputs, shared_solution, with_slow
from .stream import (_apply_mod_cl, _causal_block_from, _gelu_cat, _lin, _mod_pair_cl, _ModPair, _sym_block_from,
                     _SymBlockCL)

# output pixels x frames of a convolution at a time, and the GPU bytes each takes (9 neighbours x 32 channels x
# 2 bytes, gathered once and padded once at most)
GATHER_ROWS = 250_000
GATHER_BYTES = 1200
# GPU bytes per active pixel and frame of a chunk, and per valid pixel for the states carried between chunks
# (measured with s8_ft: tests and docs/plan.md)
CHUNK_BYTES = 1000
STATE_BYTES = 25_000
# GPU bytes per pixel of the rectangle, empty ones included, while the maps constant in time are worked out
# (s8_ft: at most 1600 at a time, and 1000 kept)
AREA_BYTES = 2500


def supported(cfg) -> bool:
    """Whether a checkpoint's branches read nothing at pixels that are not valid: its inputs are masked there
    (``mask_branch_inputs``), and none is pooled over neighbouring pixels (``pool_to_arms``)."""
    return bool(cfg.mask_branch_inputs and not cfg.pool_to_arms)


def _offsets(conv, half_plane: bool = False) -> list[tuple[int, int]]:
    """Where a spatial convolution reads, relative to its output pixel, in the order of its weights.
    A half-plane's kernel (2 x 3) reads rows r - d and r."""
    kr, kc = conv.kernel_size[1:]
    dr, dc = conv.dilation[1:]
    rows = [-dr, 0] if half_plane else [(i - kr // 2) * dr for i in range(kr)]
    return [(r, (j - kc // 2) * dc) for r in rows for j in range(kc)]


def _reads_any(mask: torch.Tensor, offsets) -> torch.Tensor:
    """Pixels that find any of ``mask`` at one of the offsets."""
    H, W = mask.shape
    out = torch.zeros_like(mask)
    for dr, dc in offsets:
        a0, a1, b0, b1 = max(0, -dr), min(H, H - dr), max(0, -dc), min(W, W - dc)
        if a0 < a1 and b0 < b1:
            out[a0:a1, b0:b1] |= mask[a0 + dr:a1 + dr, b0 + dc:b1 + dc]
    return out


def _any_blocks(mask: torch.Tensor, f: int) -> torch.Tensor:
    """The mask on a grid coarser by ``f``: any pixel of each f x f block."""
    H, W = mask.shape
    return mask.view(H // f, f, W // f, f).any(3).any(1)


def active_pixels(valid: torch.Tensor, out_full: torch.Tensor, out_low: torch.Tensor | None, full: list,
                  low: list, f: int) -> tuple[torch.Tensor, torch.Tensor | None]:
    """The pixels of each resolution that some layer must compute frame by frame.

    ``valid``: where the inputs are not zero; ``out_full`` and ``out_low``: where the branch is read after its
    last full- and half-resolution layer; ``full`` and ``low``: each layer's offsets; ``f``: the ratio of the
    resolutions. One set per resolution, the union over its layers (a pixel computed at a layer that does not
    need it does no harm: only pixels that need its value could be changed by it)."""
    reached = [valid]
    for o in full:
        reached.append(reached[-1] | _reads_any(reached[-1], o))
    need_full, act_low = out_full, None
    if out_low is not None:
        reached_low = [_any_blocks(reached[-1], f)]
        for o in low:
            reached_low.append(reached_low[-1] | _reads_any(reached_low[-1], o))
        needed_low = [out_low]
        for o in reversed(low):
            needed_low.insert(0, needed_low[0] | _reads_any(needed_low[0], [(-r, -c) for r, c in o]))
        act_low = torch.zeros_like(out_low)
        for r, n in zip(reached_low, needed_low):
            act_low |= r & n
        need_full = out_full | needed_low[0].repeat_interleave(f, 0).repeat_interleave(f, 1)
    needed = [need_full]
    for o in reversed(full):
        needed.insert(0, needed[0] | _reads_any(needed[0], [(-r, -c) for r, c in o]))
    act = torch.zeros_like(valid)
    for r, n in zip(reached, needed):
        act |= r & n
    return act, act_low


class PixelList:
    """The pixels of a mask as a list; ``at`` finds pixels in it (``n`` for those that are not)."""

    def __init__(self, mask: torch.Tensor):
        self.mask = mask
        self.r, self.c = torch.nonzero(mask, as_tuple=True)
        self.n = len(self.r)
        self.index = torch.full(mask.shape, self.n, dtype=torch.long, device=mask.device)
        self.index[self.r, self.c] = torch.arange(self.n, device=mask.device)

    def at(self, r: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        H, W = self.mask.shape
        inside = (r >= 0) & (r < H) & (c >= 0) & (c < W)
        return torch.where(inside, self.index[r.clamp(0, H - 1), c.clamp(0, W - 1)], self.n)


class _ListConv:
    """A per-frame convolution from the pixels of one list to those of another."""

    def __init__(self, conv, src: PixelList, dst: PixelList, offsets, const: torch.Tensor, const_out: torch.Tensor,
                 rows: int):
        """``const``: the input where it is constant in time, (H, W, C) float32; ``const_out(x)``: the
        convolution of such a map without its bias. ``rows``: output pixels x frames computed at a time."""
        self.w = conv.weight[:, :, 0].permute(0, 2, 3, 1).flatten(1).t().contiguous()  # (offsets * C, C')
        step = conv.stride[1]
        self.near = torch.stack([src.at(dst.r * step + dr, dst.c * step + dc) for dr, dc in offsets], 1).flatten()
        still = const_out(const * ~src.mask[..., None])[dst.r, dst.c]  # what the constant neighbours add
        still = still + conv.bias.float()
        # stored over a power of two that float16 can hold, and multiplied back inside the product
        big = float(still.abs().max()) if still.numel() else 0.0
        self.scale = 2.0 ** max(0, math.ceil(math.log2(max(big, 1.0) / 32768)))
        self.offset = (still / self.scale).to(self.w.dtype)
        self.k, self.n_out, self.rows = len(offsets), dst.n, rows

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """x (T, 1, P, C) -> (T, 1, P', C')."""
        T, _, P, C = x.shape
        out = None
        step = max(1, self.rows // max(self.n_out, 1))
        for a in range(0, T, step):
            xa = x[a:a + step, 0]
            padded = xa.new_empty((xa.shape[0], P + 1, C))  # the last entry stands for every pixel not in the list
            padded[:, :P] = xa
            padded[:, P] = 0
            g = padded.index_select(1, self.near).reshape(-1, self.k * C)
            del padded
            # one product with the constant part added inside it: in float16 either part alone could overflow
            h = torch.addmm(self.offset.repeat(xa.shape[0], 1), g, self.w, beta=self.scale)
            h = h.view(xa.shape[0], 1, self.n_out, -1)
            del g  # before the next one is gathered
            if xa.shape[0] == T:
                return h
            if out is None:
                out = h.new_empty((T,) + h.shape[1:])
            out[a:a + step] = h
        return x.new_empty((0, 1, self.n_out, self.w.shape[1])) if out is None else out


def _const_conv(conv, half_plane: bool = False):
    """The convolution without its bias on a map (H, W, C) that is constant in time (float32)."""
    w, stride, dil = conv.weight[:, :, 0].float(), conv.stride[1:], conv.dilation[1:]
    if half_plane:
        pad = dil
    else:
        pad = (0, 0) if stride[0] > 1 else tuple(d * (k // 2) for d, k in zip(dil, conv.kernel_size[1:]))

    def run(x):
        y = F.conv2d(x.permute(2, 0, 1)[None], w, None, stride=stride, padding=pad, dilation=dil)[0]
        return (y[:, :x.shape[0]] if half_plane else y).permute(1, 2, 0)
    return run


def _const_lin(x: torch.Tensor, conv) -> torch.Tensor:
    """A 1 x 1 x 1 convolution on a map (H, W, C) (float32)."""
    return F.linear(x, conv.weight.float().flatten(1), conv.bias.float())


def _const_mod(x: torch.Tensor, gb) -> torch.Tensor:
    return x if gb is None else x * (1 + gb[0][0].float()) + gb[1][0].float()


def _const_block(blk, x: torch.Tensor, conv, gb) -> torch.Tensor:
    """A block and its modulation on a map constant in time: its temporal convolution then sums its weights."""
    h = F.gelu(conv(x) + blk.spatial.bias.float())
    t = F.linear(h, blk.temporal.weight[:, :, :, 0, 0].float().sum(2), blk.temporal.bias.float())
    x = x + blk.alpha.float() * F.gelu(t)
    for m in blk.mlp or ():
        x = x + m.alpha.float() * _const_lin(F.gelu(_const_lin(x, m.w1)), m.w2)
    return _const_mod(x, gb)


def _mod_at(gb, px: PixelList):
    """A modulation's factors (1, H, W, C) at the pixels of a list: (1, 1, P, C)."""
    return None if gb is None else _ModPair(q[:, px.r, px.c][:, None] for q in gb)


MOST_FRAMES = 32  # longer chunks only took more memory: 256 against 32 frames, 88.1 against 87.3 s on a T4 (1.5 GB more)


def chunk_frames(room: float, active: int, valid: int, most: int) -> int:
    """Frames per chunk (16 to ``most``) for ``room`` bytes of GPU memory: what the states kept between chunks and
    the gathered neighbours leave, over the chunk's own activations."""
    room -= STATE_BYTES * valid + GATHER_BYTES * GATHER_ROWS
    return max(16, min(most, int(room / (CHUNK_BYTES * max(active, 1)))))


class SparsePlan:
    """A rectangle's valid pixels, their movie over the whole trial, and the pixels the causal branches compute."""

    def __init__(self, engine, rect, pr: torch.Tensor, pc: torch.Tensor, movie: np.ndarray, maps, pad: int,
                 scale: torch.Tensor, gain: torch.Tensor):
        """``pr``, ``pc``: the output pixels in the rectangle; ``maps``: the padded mean image, variance factor
        and variance map; the movie is NaN on discarded frames already."""
        self.engine, self.cfg, dev = engine, engine.cfg, engine.device
        self.scale, self.gain, self.rect = scale, gain, rect
        T, R, C = movie.shape
        self.T, self.H, self.W = T, rect.r1 - rect.r0, rect.c1 - rect.c0
        valid = np.zeros((self.H, self.W), bool)
        r0, r1, c0, c1 = max(rect.r0, 0), min(rect.r1, R), max(rect.c0, 0), min(rect.c1, C)
        valid[r0 - rect.r0:r1 - rect.r0, c0 - rect.c0:c1 - rect.c0] = engine._valid[r0:r1, c0:c1]
        self.px = PixelList(torch.from_numpy(valid).to(dev))
        rr, cc = np.nonzero(valid)  # the list's order
        rr, cc = rr + rect.r0, cc + rect.c0
        self.movie = self._pixels(movie, rr, cc)
        self.varfac = None if engine._fvf is None else self._pixels(engine._fvf, rr, cc)
        self.maps = [torch.from_numpy(np.ascontiguousarray(q[rr + pad, cc + pad])).to(dev)[None, :, None]
                     for q in maps]
        self.rows = max(1, int(GATHER_ROWS * engine._shrink))
        self._windows = {}
        cfg = self.cfg
        past = engine.m.past  # both causal branches have the same layers
        out = torch.zeros_like(self.px.mask)
        out[pr, pc] = True
        self.f = cfg.spatial_factor if past.down is not None else 1
        full, low = active_pixels(self.px.mask, out, None if past.down is None else _any_blocks(out, self.f),
                                  [_offsets(b.spatial) for b in past.full], [_offsets(b.spatial) for b in past.low],
                                  self.f)
        self.full, self.low = PixelList(full), None if low is None else PixelList(low)
        self.at_full = self.full.index[pr, pc]
        self.at_low = None if low is None else self.low.index[pr // self.f, pc // self.f]

    def blocks(self, k: int) -> "SparsePlan":
        """The same pixels with the movie on blocks of k frames, an empty block before the first and after the last
        (``lowrate.block_inputs`` of a window with its halo)."""
        p = copy.copy(self)
        n = lowrate.n_blocks(self.T, k)
        p.T, p._windows = n + 2, {}
        p.movie = torch.full((n + 2, self.px.n), float("nan"), device=self.movie.device)
        for a in range(0, n, 256):
            b = min(a + 256, n)
            mv = self.movie[a * k:b * k]
            mv = F.pad(mv, (0, 0, 0, (b - a) * k - mv.shape[0]), value=float("nan"))
            p.movie[a + 1:b + 1] = mv.view(b - a, k, -1).nanmean(1)
        return p

    def _pixels(self, a: np.ndarray, rr, cc) -> torch.Tensor:
        """a (frame, row, col) at the pixels, float32, on the GPU where it fits."""
        out = self.engine._store((a.shape[0], len(rr)), torch.float32, 0.15)
        for k in range(0, a.shape[0], 512):
            out[k:k + 512] = torch.from_numpy(a[k:k + 512, rr, cc].astype(np.float32, copy=False)).to(out.device)
        return out

    def _frames(self, a: torch.Tensor, f0: int, f1: int, fill: float, px=None) -> torch.Tensor:
        """Frames f0..f1-1 of a ``_pixels`` array (at some of its pixels) on the device, ``fill`` outside the trial.
        ``px``: those pixels, by the type of the device that stores the array."""
        dev = self.engine.device
        i, j = max(f0, 0), min(f1, self.T)
        part = a[i:max(i, j)]
        if px is not None:  # where the array is stored: only these pixels go to the device
            part = part.index_select(1, px[part.device.type])
        part = part.to(dev, non_blocking=True)
        if i == f0 and j == f1:
            return part
        out = torch.full((f1 - f0, part.shape[1]), fill, device=dev)
        out[i - f0:i - f0 + part.shape[0]] = part
        return out

    def _make(self, movie, mean, varfac, var):
        return make_inputs(movie, mean, varfac, self.scale, var, self.gain, varfac_norm=self.cfg.varfac_norm,
                           frame_varfac=bool(getattr(self.cfg, "frame_varfac", False)))

    def inputs(self, f0: int, f1: int, gs: torch.Tensor) -> torch.Tensor:
        """The branches' inputs at the valid pixels, frames f0..f1-1: (frames, 1, pixels, inputs)."""
        mean, varfac, var = self.maps
        if self.varfac is not None:
            varfac = self._frames(self.varfac, f0, f1, 0.0)[None, :, :, None]
        x = self._make(self._frames(self.movie, f0, f1, float("nan"))[None, :, :, None], mean, varfac, var)
        return self.engine._branch_in(x, gs, arms=False)[0].permute(1, 3, 2, 0).contiguous()

    def window(self, f0: int, f1: int, win, maps) -> torch.Tensor:
        """``make_inputs`` of a tile's window (r0, r1, c0, c1) of the trial's grid; ``maps``: the rectangle's."""
        a0, a1, b0, b1 = (win[0] - self.rect.r0, win[1] - self.rect.r0, win[2] - self.rect.c0, win[3] - self.rect.c0)
        px = self.px
        if win not in self._windows:  # the same for every chunk of frames
            k = torch.nonzero((px.r >= a0) & (px.r < a1) & (px.c >= b0) & (px.c < b1))[:, 0]
            to = (px.r[k] - a0) * (b1 - b0) + px.c[k] - b0
            stores = {q.device for q in (self.movie, self.varfac) if q is not None}
            self._windows[win] = {d.type: k.to(d) for d in stores}, to
        k, to = self._windows[win]
        shape = (1, f1 - f0, a1 - a0, b1 - b0)

        def dense(a, fill):
            out = torch.full((f1 - f0, shape[2] * shape[3]), fill, device=px.r.device)
            return out.index_copy_(1, to, self._frames(a, f0, f1, fill, k)).view(shape)
        mean, varfac, var = (q[a0:a1, b0:b1][None] for q in maps)
        return self._make(dense(self.movie, float("nan")), mean,
                          varfac if self.varfac is None else dense(self.varfac, 0.0), var)


class PooledSums:
    """``stream.pooled_features_at`` at the output pixels, each with the window of its own tile, from one integral
    image of the whole rectangle per frame: the tiles' windows overlap several times over. In float64, as sums over
    a box are differences of sums over the rectangle."""

    def __init__(self, plan: SparsePlan, pr: torch.Tensor, pc: torch.Tensor, window: torch.Tensor, radius: int,
                 scales, weights=()):
        """``window`` (4, pixels): rows r0, r1 and columns c0, c1 of each output pixel's tile window in the
        rectangle; ``weights``: further weightings (rows, columns) of the surround, after the plain one."""
        self.plan, px = plan, plan.px
        self.size, self.n_out = (plan.H + 1) * (plan.W + 1), len(pr)
        self.to = (px.r + 1) * (plan.W + 1) + px.c + 1
        self.weights = [None] + [w[px.r, px.c].double() for w in weights]
        r0, r1, c0, c1 = window

        def corners(half):
            a, b = torch.maximum(pr - half, r0), torch.minimum(pr + half + 1, r1)
            c, d = torch.maximum(pc - half, c0), torch.minimum(pc + half + 1, c1)
            return [q * (plan.W + 1) + v for q, v in ((b, d), (a, d), (b, c), (a, c))]
        whole = max(plan.H, plan.W)  # scale 0; a radius of 0 is the pixel itself
        self.boxes = [corners(h) for h in (radius, *(s if s > 0 else whole for s in scales))]

    def frames_per_pass(self, room: float) -> int:
        """Frames at a time for ``room`` bytes: two integral images and the sums at the output pixels."""
        return max(16, min(256, int(room / (8 * (3 * self.size + 4 * len(self.boxes) * self.n_out)))))

    def _sums(self, a: torch.Tensor) -> list:
        """Sums of ``a`` (frames, valid pixels) over the boxes: for each, (frames, output pixels)."""
        im = torch.zeros((a.shape[0], self.size), dtype=torch.float64, device=a.device).index_copy_(1, self.to, a)
        im = im.view(a.shape[0], self.plan.H + 1, self.plan.W + 1).cumsum(1).cumsum(2).view(a.shape[0], -1)
        return [im.index_select(1, k[0]) - im.index_select(1, k[1]) - im.index_select(1, k[2])
                + im.index_select(1, k[3]) for k in self.boxes]

    def __call__(self, f0: int, f1: int) -> torch.Tensor:
        """Frames f0..f1-1: (frames, weightings * 2 * scales, output pixels), as ``pooled_features`` orders them."""
        plan = self.plan
        mean, varfac, var = plan.maps
        if plan.varfac is not None:
            varfac = plan._frames(plan.varfac, f0 - 3, f1 + 4, 0.0)[None, :, :, None]
        x = plan._make(plan._frames(plan.movie, f0 - 3, f1 + 4, float("nan"))[None, :, :, None], mean, varfac, var)
        m, v, mi = (x[0, i, :, :, 0].double() for i in range(3))
        num, den = v * (m - mi), v * mi.clamp_min(0)
        out = []
        for w in self.weights:
            (bn, *sn), (bd, *sd) = (self._sums(q if w is None else q * w) for q in (num, den))
            for n, d in zip(sn, sd):
                n, d = n - bn, d - bd
                n8, d8 = (F.pad(q.cumsum(0), (0, 0, 1, 0)) for q in (n, d))
                n8, d8 = n8[8:] - n8[:-8], d8[8:] - d8[:-8]  # frames t-3..t+4
                out += [torch.where(b > 1e-6, a / b.clamp_min(1e-6), 0.0).clamp(-1, 1).float()
                        for a, b in ((n[3:-4], d[3:-4]), (n8, d8))]
        return torch.stack(out, 1)


class SharedSums:
    """``model.shared_features`` at the output pixels: the changes that the whole field shares (``sharedchange``), from
    the field's sums less each output pixel's own box."""

    def __init__(self, plan: SparsePlan, pr: torch.Tensor, pc: torch.Tensor, radius: int, shared: tuple):
        """``shared``: the trial's ``SharedField`` and its sums ``rhs`` and ``gram`` (``sharedchange.trial_field``)."""
        sf, rhs, gram = shared
        dev, rect, px = pr.device, plan.rect, plan.px
        got = sf.window((rect.r0, rect.r1, rect.c0, rect.c1), rhs[:0], gram[:0], 0, 0)
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(dev)  # noqa: E731
        basis, weight = t(got["shared_basis"]), t(got["shared_weight"])
        self.plan, self.rhs, self.gram, self.gram0 = plan, t(rhs), t(gram), t(got["shared_gram0"])[None]
        whole = torch.tensor([0, plan.H, 0, plan.W], device=dev)
        self.box = PooledSums(plan, pr, pc, whole[:, None].expand(-1, len(pr)), radius, ())
        near = basis[:, px.r, px.c].double()
        self.weighted = weight[px.r, px.c].double() * near  # (images, valid pixels)
        K = len(basis)
        self.own_gram = self.box._sums((self.weighted[:, None] * near[None]).reshape(K * K, -1))[0].float().view(1, K, K, -1)
        self.basis = basis[:, pr, pc][None]
        self.mi = torch.nan_to_num(plan.maps[0][:, :, 0] / plan.scale)[:, px.at(pr, pc)]
        self.n = t(got["shared_n"])[pr, pc][None]
        self.slow = t(sf.slow_of(rhs, gram)) if sf.kind == "depth" else None  # (frames, 2)

    def frames_per_pass(self, room: float) -> int:
        """Frames at a time for ``room`` bytes: the integral images, and some 12 values per image and output pixel."""
        return max(16, min(256, int(room / (8 * 3 * self.box.size + 4 * 12 * len(self.basis[0]) * self.box.n_out))))

    def _sum(self, a: torch.Tensor, f0: int, f1: int) -> torch.Tensor:
        """Frames f0..f1-1 of the field's sums, 0 outside the trial."""
        i, j = max(f0, 0), min(f1, len(a))
        return F.pad(a[i:j], (0, 0) * (a.dim() - 1) + (i - f0, f1 - j))[None]

    def __call__(self, f0: int, f1: int) -> torch.Tensor:
        """Frames f0..f1-1: (N_SHARED, frames, output pixels)."""
        plan, a, b = self.plan, f0 - 3, f1 + 4
        x = plan._frames(plan.movie, a, b, float("nan")) / plan.scale
        d = torch.nan_to_num(x - torch.nan_to_num(plan.maps[0][0, :, 0] / plan.scale)).double()
        own = torch.stack([self.box._sums(d * w)[0].float() for w in self.weighted])[None]  # (1, images, frames, pixels)
        with torch.autocast(device_type=d.device.type, enabled=False):
            out = shared_solution(self._sum(self.rhs, a, b), self._sum(self.gram, a, b), self.gram0, own, self.own_gram,
                                  self.basis, self.mi, self.n)
            if self.slow is not None:
                out = with_slow(out, self._sum(self.slow, f0, f1), self.mi > 0)
            return out[0]


class _ListInput:
    """A branch's first layer: computed at the valid pixels, constant at the other pixels of its list."""

    def __init__(self, conv, src: torch.Tensor, dst: torch.Tensor, px: PixelList):
        """``src``: valid pixels that the list ``px`` holds, ``dst``: their places in it."""
        self.conv, self.src, self.dst, self.n = conv, src, dst, px.n
        self.fill = conv.bias.float()  # no input: the bias, the same at every pixel
        self.const = self.fill.expand(px.mask.shape + (-1,))

    def __call__(self, x):
        h = _lin(x.index_select(2, self.src), self.conv)
        out = self.fill.to(h.dtype).expand(h.shape[:2] + (self.n, -1)).clone(memory_format=torch.contiguous_format)
        out[:, :, self.dst] = h
        return out


class SparseCausal:
    """A causal branch (``stream._CausalStateCL``) at the plan's pixels."""

    def __init__(self, branch, plan: SparsePlan, ctx: torch.Tensor | None, autocast):
        self.b, self.plan = branch, plan
        n_full = len(branch.full)
        self.cache = [None] * (n_full + len(branch.low))
        gb = [None] * len(self.cache)
        if branch.mod is not None and ctx is not None:
            ctx_low = None if branch.down is None else _pooled_ctx(ctx, plan.f)
            with autocast():
                gb = [_mod_pair_cl(branch.mod, i, ctx if i < n_full else ctx_low) for i in range(len(gb))]
        with torch.autocast(device_type=plan.px.r.device.type, enabled=False):
            to = plan.full.index[plan.px.r, plan.px.c]
            src = torch.nonzero(to < plan.full.n)[:, 0]
            self.inp = _ListInput(branch.inp, src, to[src], plan.full)
            const, px = self.inp.const, plan.full
            self.convs, self.mods, self.down = [], [], None
            for i, blk in enumerate(list(branch.full) + list(branch.low)):
                if i == n_full:
                    conv = _const_conv(branch.down)
                    cells = [(r, c) for r in range(plan.f) for c in range(plan.f)]
                    self.down = _ListConv(branch.down, px, plan.low, cells, const, conv, plan.rows)
                    const, px = conv(const) + branch.down.bias.float(), plan.low
                conv = _const_conv(blk.spatial)
                self.convs.append(_ListConv(blk.spatial, px, px, _offsets(blk.spatial), const, conv, plan.rows))
                self.mods.append(_mod_at(gb[i], px))
                const = _const_block(blk, const, conv, gb[i])

    def _block(self, i: int, blk, x: torch.Tensor) -> torch.Tensor:
        out, self.cache[i] = _causal_block_from(blk, x, self.convs[i], self.cache[i])
        return _apply_mod_cl(out, self.mods[i])

    def step(self, x: torch.Tensor) -> torch.Tensor:
        """The plan's inputs of the next frames -> the branch before its shift at the output pixels,
        (frames, N, C)."""
        h = self.inp(x)
        n_full = len(self.b.full)
        for i, blk in enumerate(self.b.full):
            h = self._block(i, blk, h)
        out = h[:, 0].index_select(1, self.plan.at_full)
        if self.down is not None:
            h = self.down(h)
            for i, blk in enumerate(self.b.low, n_full):
                h = self._block(i, blk, h)
            out = out + h[:, 0].index_select(1, self.plan.at_low)
        return out


class _SymBlock(_SymBlockCL):
    """``stream._SymBlockCL`` on a list of pixels."""

    def __init__(self, blk, conv: _ListConv):
        super().__init__(blk)
        self.conv = conv

    def step(self, x):
        return x if x.shape[0] == 0 else _sym_block_from(self, x, self.conv)


class _ListRead:
    """A layer read at pixels of which some may not be in its list (no data reaches them: constant)."""

    def __init__(self, px: PixelList, r: torch.Tensor, c: torch.Tensor, const: torch.Tensor, dtype):
        at = px.index[r, c]
        self.still = torch.nonzero(at == px.n)[:, 0]
        self.const = const[r, c][self.still].to(dtype)
        self.at = at.clamp(max=max(px.n - 1, 0))

    def __call__(self, x):
        g = x[:, 0].index_select(1, self.at)
        if len(self.still):
            g[:, self.still] = self.const.to(g.dtype)
        return g


class SparseHalfPlane:
    """A half-plane branch (``stream._HalfPlaneStreamCL``) on lists: the rectangle turned by k quarter turns,
    read at rows ``i`` and columns ``j`` of the turned frame."""

    def __init__(self, br, plan: SparsePlan, k: int, i: torch.Tensor, j: torch.Tensor, ctx: torch.Tensor | None,
                 autocast):
        dev = plan.px.r.device
        i, j = i.to(dev), j.to(dev)
        nf = len(br.full)
        blocks = list(br.full) + list(br.low)
        f = 2 if br.down is not None else 1
        order = torch.full((plan.H, plan.W), -1, dtype=torch.long, device=dev)  # each valid pixel's place in plan.px
        order[plan.px.r, plan.px.c] = torch.arange(plan.px.n, device=dev)
        order = torch.rot90(order, k, (0, 1))
        out = torch.zeros_like(order, dtype=torch.bool)
        out[i, j] = True
        out_low = None
        if br.down is not None:
            li, lj = (i - 1) // 2, j // 2  # row r <- low row (r - 1) // 2
            out_low = torch.zeros((out.shape[0] // 2, out.shape[1] // 2), dtype=torch.bool, device=dev)
            out_low[li, lj] = True
        offs = [_offsets(b.spatial, half_plane=True) for b in blocks]
        full, low = active_pixels(order >= 0, out, out_low, offs[:nf], offs[nf:], f)
        px = PixelList(full)
        if px.n == 0:  # nothing imaged on this side of any output: keep one (constant) pixel, so that shapes hold
            full[i[0], j[0]] = True
            px = PixelList(full)
        px_low = None if low is None else PixelList(low)
        if px_low is not None and px_low.n == 0:
            low[li[0], lj[0]] = True
            px_low = PixelList(low)
        has = lambda m: m is not None and ctx is not None  # noqa: E731
        ctx_low = None if ctx is None or br.down is None else _pooled_ctx(ctx, 2)
        with autocast():
            gb_in = _mod_pair_cl(br.mod_in, 0, ctx) if has(br.mod_in) else None
            gb = [_mod_pair_cl(br.mod, q, ctx if q < nf else ctx_low) if has(br.mod) else None
                  for q in range(len(blocks))]
        with torch.autocast(device_type=dev.type, enabled=False):
            here = order[px.r, px.c]
            dst = torch.nonzero(here >= 0)[:, 0]
            self.inp = _ListInput(br.inp, here[dst], dst, px)
            self.mod_in = _mod_at(gb_in, px)
            const = _const_mod(self.inp.const, gb_in)
            self.full, self.low, self.mods, self.down = [], [], [], None
            dt = br.inp.weight.dtype
            for q, blk in enumerate(blocks):
                if q == nf:
                    self.read = _ListRead(px, i, j, const, dt)
                    conv = _const_conv(br.down)
                    self.down = _ListConv(br.down, px, px_low, [(0, 0), (0, 1), (1, 0), (1, 1)], const, conv, plan.rows)
                    const, px = conv(const) + br.down.bias.float(), px_low
                conv = _const_conv(blk.spatial, half_plane=True)
                (self.full if q < nf else self.low).append(
                    _SymBlock(blk, _ListConv(blk.spatial, px, px, offs[q], const, conv, plan.rows)))
                self.mods.append(_mod_at(gb[q], px))
                const = _const_block(blk, const, conv, gb[q])
            if self.down is None:
                self.read = _ListRead(px, i, j, const, dt)
            else:
                self.read_low = _ListRead(px, li, lj, const, dt)
        self.nf = nf
        self.kept = self.kept_low = None  # outputs of the two resolutions not yet combined

    def step(self, x: torch.Tensor) -> torch.Tensor:
        """The plan's inputs of the next frames -> (n, N, C) for the next n frames from the stream's start."""
        h = _apply_mod_cl(self.inp(x), self.mod_in)
        for b, gb in zip(self.full, self.mods):
            h = _apply_mod_cl(b.step(h), gb)
        g = self.read(h)
        if self.down is None:
            return g
        h = self.down(h)
        for b, gb in zip(self.low, self.mods[self.nf:]):
            h = _apply_mod_cl(b.step(h), gb)
        gl = self.read_low(h)
        self.kept = g if self.kept is None else torch.cat([self.kept, g], 0)
        self.kept_low = gl if self.kept_low is None else torch.cat([self.kept_low, gl], 0)
        n = min(self.kept.shape[0], self.kept_low.shape[0])
        out = self.kept[:n] + self.kept_low[:n]
        self.kept, self.kept_low = self.kept[n:].clone(), self.kept_low[n:].clone()  # views would keep all frames
        return out
