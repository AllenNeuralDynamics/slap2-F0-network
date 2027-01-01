"""The changes of brightness that a field's pixels share, fitted to the whole field before the network runs.

A pixel's baseline changes for reasons that the whole field tells (the tissue moves through the focus, shifts or
stretches; blood, the laser and its line change the light) and for reasons of its own (a spine grows). ``FieldFit``
takes the first kind out of a trial's movie from the field's quiet pixels, with nothing learned; the network
(``ModelConfig.field_fit``) reads the movie divided by it, estimates what is left, a pixel's own change, and the
baseline is the product. Two parts, both as fractions of the mean image:

* **motion**, frame by frame: the time courses of eight images (``IMAGES``: the response to depth, a shift, a change of
  focus, and stretch, shear and rotation: the shift's images times the position in the field), fitted together with the
  field's brightness. Each course is weighed by how far two halves of the field agree on it (``_gates``), for its slow
  part and its fast part, so an image that nothing moves in this trial adds no noise.
* **slow brightness**: that of the field over ``SLOW`` frames, and around each pixel over ``NEAR_PX`` pixels. It is the
  level that the brightness rises from (``lower_level``), not its average: what many synapses share comes on top of it.

Two things are estimated beside it and are **not** part of the fit:

* **synchronous activity**: what goes with the image of how far each pixel follows it (``sync_rel``, ``synchrony``). Light
  changes every pixel by the same fraction, synchronous activity the synapses more than the tissue between them. This
  keeps the slow brightness off activity that lasts: without the image, a third to more than half of what lasts for 4 s
  and longer would pass for light (docs/plan.md). Its course comes from how neighbouring pixels differ (``FINE_PX``) and
  is taken out of the brightness as far as the two halves of the field agree on it;
* the field's brightness that changes faster (``Change.fast``): without activity it is 0.5%.

**Blind spot**: the field is cut into tiles of ``TILE`` px, and each tile has a fit of its own without the pixels in it
and within ``MARGIN`` px around it; the brightness around a pixel leaves out the 3 x 3 cells (of ``CELL`` px) about it.
So nothing within ``MARGIN`` px of a pixel, at any frame, enters its fit: neither its noise and events nor the growth of
the spine it lies on. (The gates and the maps come from the whole trial, like the network's other maps.) The network
also reads its neighbours, divided by fits of their own, at least a blind window away in time; a pixel's value is one of
hundreds of pixels and frames in their slow brightness. Doubling one value changes those fits by up to 0.006% (GFP
recordings), where the photon noise of a pixel is 30% and more, so this tells the network nothing.

The fit is made of sums over the field that can be added up from blocks of frames (``FieldFit.summing``)."""

from __future__ import annotations

import copy
from typing import Iterable, Optional, Sequence

import numpy as np

from .othertrials import quiet
from .sharedchange import FIT_FIELDS, MODEL_ERROR, basis_images

IMAGES = ("brightness", "depth", "shift_rows", "shift_cols", "focus", "stretch_rows", "shear_rows", "shear_cols",
          "stretch_cols", "synchrony")
"""The images of the fit; a change of brightness is the mean image itself."""
N_IMAGES = len(IMAGES)
SYNC = N_IMAGES - 1
"""The image of synchronous activity: the last, and the only one that is not part of the baseline."""
FINE, N_FIT = N_IMAGES, N_IMAGES + 1
"""One more image that only the fit has, and how many it has with it: ``sync_rel`` without its average over ``FINE_PX``.
The course of synchronous activity comes from this one alone, so from how neighbouring pixels differ: light that changes
in one part of the field (a few rows, a vessel) does not look like it."""
FINE_PX = 12.0
"""SD (px) of that average. With the whole map in its place, known changes of light in a band of rows or a patch came out
with errors of 48 to 60% of their size, with this one 37 to 51%, without any image 35 to 51%."""
MAPS = ("var_ph", "fast_skew_rel", "others_fast_skew_rel", "depth_rel", "sync_rel")
"""The maps of a trial (``trialmaps.read_maps``) that a ``FieldFit`` is made of."""
TILE, MARGIN = 16, 4
"""Side of the tiles that share one fit, and how far around a tile its fit leaves pixels out (px)."""
CELL, BIN = 4, 8
"""The brightness around a pixel is made of cells of this side (px) and bins of this many frames."""
SLOW = 80.0
"""SD (frames; 1 s) of the Gaussian that slow brightness is smoothed with (``slowly``)."""
LOW, ROUNDS = 0.2, 12
"""The weight of values above the slow level, beside 1 - ``LOW`` for those below (``lower_level``), and how often the
two are found from each other. With ``SLOW`` 40 and 0.5 (a plain average) the fit followed 13% of the slow waves of a
sleeping mouse at active pixels, with these 2.8%; known changes of brightness 97 and 95%; what it explains of GFP
recordings 20.1 and 19.7% (docs/plan.md)."""
NEAR_PX = 12.0
"""SD (px) of the Gaussian that the brightness around a pixel is averaged with."""
DRAW = 3e3
"""How strongly the brightness around a pixel is drawn to the field's: the weight of a change of 0. A pixel's weight per
frame is 1 / (its relative photon variance + ``MODEL_ERROR`` ** 2), some 1 to 100."""
RIDGE = 1e-3  # added to the diagonal of the fit, whose images have a photon noise of one per frame
SEEN = 0.5  # frames with data for less than this share of the field's weight have no motion of their own
FAST = 9  # frames: a course's slow part is its mean over so many
LIMITS = (0.5, 2.0)
"""The fit's factor stays within these, as the network's own correction does (``ModelConfig.max_log_correction``)."""
FIELDS = FIT_FIELDS
"""What a window carries (``Change.window``)."""
VERSION = 6
"""Raised when the fit of the same trial changes: a cache of older ones is then not used."""


def _each(run, items: Sequence, threads: int = 1) -> list:
    """``[run(i) for i in items]``, with more than one thread for work that lets others run (numpy, scipy)."""
    if threads <= 1 or len(items) < 2:
        return [run(i) for i in items]
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(min(threads, len(items))) as pool:
        return list(pool.map(run, items))


def _smooth(a: np.ndarray, sd: float, axis: int = 0) -> np.ndarray:
    from scipy.ndimage import gaussian_filter1d

    return gaussian_filter1d(a, sd, axis=axis, mode="constant", truncate=4.0)


def slowly(value: np.ndarray, weight: np.ndarray, sd: float) -> np.ndarray:
    """``value`` ``(..., time)`` averaged over time with the weights ``weight`` (``(time,)`` or as ``value``) and a
    Gaussian of SD ``sd``, and what that leaves averaged once more and added: changes of six SDs and slower pass whole."""
    w = np.asarray(weight, np.float64)
    n = _smooth(w, sd, -1)
    f = lambda a: np.where(n > 1e-9, _smooth(a * w, sd, -1) / np.maximum(n, 1e-12), 0.0)  # noqa: E731
    once = f(np.asarray(value, np.float64))
    return once + f(value - once)


def lower_level(value: np.ndarray, weight: np.ndarray, sd: float, low: Optional[float] = None) -> tuple:
    """The slow level that ``value`` ``(..., time)`` rises from: ``slowly``, with values above it weighed by ``low``
    (default ``LOW``) and those below by 1 - ``low``, repeated until it stands still. Light that comes and goes on top of
    the level (activity that many synapses share: up-states, bursts) then hardly raises it, while blood and the laser,
    which move the level itself, are followed. Returns the level and the weights, 1 on average for ``low`` 0.5."""
    low = LOW if low is None else low
    pull = np.ones(value.shape)
    for _ in range(ROUNDS):
        level = slowly(value, weight * pull, sd)
        new = np.where(value > level, 2 * low, 2 * (1 - low))
        if np.array_equal(new, pull):
            break
        pull = new
    return level, pull


def _binned(value: np.ndarray, t0: int) -> np.ndarray:
    """``value`` ``(pixels, frames from t0 on)`` summed over the bins of ``BIN`` frames, from the one with ``t0`` on."""
    n, lead = value.shape[1], t0 % BIN
    nb = -(-(lead + n) // BIN)
    if lead or n % BIN:  # the first and the last bin have fewer frames here
        full = np.zeros((len(value), nb * BIN), value.dtype)
        full[:, lead:lead + n] = value
        value = full
    return value.reshape(len(value), nb, BIN).sum(2)


def _local(value: np.ndarray, weight: np.ndarray, sd: float) -> np.ndarray:
    """``value`` ``(rows, cols)`` averaged over a Gaussian of SD ``sd`` px with the weights ``weight``."""
    w = np.where(np.isfinite(value), weight, 0.0)
    w = w / max(w.max(), 1e-300)
    two = lambda a: _smooth(_smooth(a, sd, 0), sd, 1)  # noqa: E731
    return two(np.nan_to_num(value) * w) / np.maximum(two(w), 1e-12)


def _between_bins(value: np.ndarray, a: int, b: int, columns: Optional[np.ndarray] = None) -> np.ndarray:
    """``value`` ``(bins, ...)`` at the frames ``a`` to ``b - 1``: between the bins' centres, constant beyond them;
    ``columns``: of these columns of ``value`` ``(bins, columns)`` only."""
    nb = len(value)
    at = np.clip((np.arange(a, b) - (BIN - 1) / 2) / BIN, 0, nb - 1)
    i = np.minimum(at.astype(int), max(nb - 2, 0))
    f = (at - i).astype(np.float32).reshape((-1,) + (1,) * (value.ndim - 1))
    v = value[i[0]:min(i[-1] + 2, nb)]
    v = v if columns is None else v[:, columns]
    return v[i - i[0]] * (1 - f) + v[np.minimum(i + 1, nb - 1) - i[0]] * f


def _bands(c: np.ndarray, w: np.ndarray) -> tuple:
    """The fast and the slow part of courses ``(..., frames, images)`` over the frames of weight ``w``, 0 elsewhere."""
    from scipy.ndimage import uniform_filter1d

    f = lambda a, axis: uniform_filter1d(a, FAST, axis=axis, mode="constant")  # noqa: E731
    slow = f(c * w[:, None], -2) / np.maximum(f(w, 0), 1e-9)[:, None]
    return (c - slow) * w[:, None], slow * w[:, None]


def _slower(c: np.ndarray, w: np.ndarray) -> tuple:
    """As ``_bands``, the slow part what the slow brightness could follow: averaged with a Gaussian of SD ``SLOW`` / 2."""
    slow = _smooth(c * w[:, None], SLOW / 2, -2) / np.maximum(_smooth(w, SLOW / 2), 1e-9)[:, None]
    return (c - slow) * w[:, None], slow * w[:, None]


def _gates(a: np.ndarray, b: np.ndarray, w: np.ndarray, bands=_bands) -> list:
    """For the fast and the slow part of the courses (``bands``): the matrix that takes the courses of the whole field to
    their best guess, S (S + N / 2)^-1, from those of its two halves ``a`` and ``b`` ``(frames, images)``: what they share is
    signal (S), their differences are noise (N: of one half, twice that of the whole field)."""
    out = []
    for x, y in zip(bands(a, w), bands(b, w)):
        x, y = x[w > 0], y[w > 0]
        n = max(len(x), 1)
        x, y = x - x.mean(0), y - y.mean(0)
        s = (x.T @ y + y.T @ x) / (2 * n)
        noise = (x.T @ x + y.T @ y) / (2 * n) - s
        v, u = np.linalg.eigh(s)
        s = (u * np.maximum(v, 0)) @ u.T
        v, u = np.linalg.eigh(noise)
        noise = (u * np.maximum(v, 1e-9)) @ u.T
        out.append(s @ np.linalg.inv(s + noise / 2))
    return out


class FieldFit:
    """The images, weights and pixels of one trial's fit (module docstring).

    Parameters
    ----------
    maps : dict
        ``MAPS`` on the trial's grid ``(rows, cols)``, in the units of the movie.
    mean : ndarray
        The trial's mean image, NaN where a pixel is not valid.
    exclude : ndarray of bool, optional
        Pixels to leave out besides those that are not quiet: known sources, in simulated and injected trials.
    """

    def __init__(self, maps: dict, mean: np.ndarray, exclude: Optional[np.ndarray] = None):
        mean = np.asarray(mean, np.float64)
        var = np.asarray(maps["var_ph"], np.float64)
        ok = np.isfinite(mean) & (np.nan_to_num(mean) > 0) & np.isfinite(var) & (np.nan_to_num(var) > 0)
        use = quiet((maps["fast_skew_rel"], maps["others_fast_skew_rel"]), ok)
        if exclude is not None:
            use &= ~np.asarray(exclude, bool)
        self.shape, self.valid = mean.shape, np.isfinite(mean) & (np.nan_to_num(mean) > 0)
        base = basis_images(mean, None)
        rows, cols = np.nonzero(self.valid)
        at = [np.zeros(1) if v.size == 0 else v for v in (rows, cols)]
        y, x = ((np.arange(n) - v.mean()) / max(np.ptp(v), 1) * 2 for n, v in zip(self.shape, at))
        up, side = base[-3], base[-2]
        sync = np.asarray(maps["sync_rel"], np.float64)
        known = np.isfinite(sync) & use
        sync = np.where(np.isfinite(sync), sync, sync[known].mean()) if known.any() else np.zeros(self.shape)
        w = np.zeros(self.shape)
        w[use] = 1.0 / (var[use] + (MODEL_ERROR * mean[use]) ** 2)
        fine = np.where(use, sync - _local(sync, w * base[0] ** 2, FINE_PX), 0.0) if known.any() else sync
        images = np.stack([base[0], np.nan_to_num(np.asarray(maps["depth_rel"], np.float64)) * base[0], up, side, base[-1],
                           up * y[:, None], up * x, side * y[:, None], side * x, sync * base[0], fine * base[0]])
        size = np.sqrt((w * images * images).sum((1, 2)))
        self.known = size > 1e-9 * max(size[0], 1e-300)  # images that change nothing are left out
        images /= np.where(self.known, size, 1.0)[:, None, None]
        images[~self.known] = 0
        self.unit = np.where(self.known, 1.0 / np.where(self.known, size, 1.0), 0.0)  # an amplitude of one, in the image's units
        self.level = float(self.unit[0])  # a brightness of one, as a fraction of the mean image
        self.rel = np.where(self.valid, images[:N_IMAGES] / np.where(self.valid, mean, 1.0), 0.0).astype(np.float32)
        self.px = np.flatnonzero(use)
        r, c = np.unravel_index(self.px, self.shape)
        self.image = np.where(self.valid, mean, np.nan).astype(np.float32)
        self.mean = np.nan_to_num(self.image).reshape(-1)[self.px]
        i_px, w_px = images.reshape(N_FIT, -1)[:, self.px], w.reshape(-1)[self.px]
        self._wi = (w_px * i_px).T.astype(np.float32)  # (pixels, images)
        self._i, self._j = np.triu_indices(N_FIT)
        self._pairs = (w_px * i_px[self._i] * i_px[self._j]).T.astype(np.float32)
        gram = lambda k: self._square(self._pairs[k].sum(0, dtype=np.float64)[None])[0]  # noqa: E731
        self.gram = gram(slice(None))
        # the halves of the field: a checkerboard of tiles
        side_of = (r // TILE + c // TILE) % 2
        self._half = [np.flatnonzero(side_of == k) for k in (0, 1)]
        self._gram_half = np.stack([gram(k) for k in self._half])
        # the tiles with data, and the quiet pixels that each leaves out
        nt = tuple(-(-n // TILE) for n in self.shape)
        name = (np.arange(self.shape[0]) // TILE)[:, None] * nt[1] + np.arange(self.shape[1]) // TILE
        there = np.unique(name[self.valid])
        self.tile = np.where(self.valid, np.searchsorted(there, np.minimum(name, there.max() if there.size else 0)), -1)
        self.corner = np.stack([there // nt[1], there % nt[1]], 1) * TILE  # each tile's first row and column
        self._near = [np.flatnonzero((r >= a - MARGIN) & (r < a + TILE + MARGIN) & (c >= b - MARGIN) & (c < b + TILE + MARGIN))
                      for a, b in self.corner]
        self._gram_near = np.stack([gram(k) for k in self._near]) if len(there) else np.zeros((0, N_FIT, N_FIT))
        # the cells of the brightness around a pixel
        self.grid = tuple(-(-n // CELL) for n in self.shape)
        cell = (r // CELL) * self.grid[1] + c // CELL
        self._cell = cell
        self._cell_num, self._cell_den = ((w_px * v).astype(np.float32) for v in (self.mean, self.mean.astype(np.float64) ** 2))
        self._cell_images = (w_px * self.mean * i_px[:N_IMAGES]).astype(np.float32)  # (images, pixels)

    def _square(self, pairs: np.ndarray) -> np.ndarray:
        out = np.zeros((pairs.shape[0], N_FIT, N_FIT))
        out[:, self._i, self._j] = pairs
        out[:, self._j, self._i] = pairs
        return out

    def summing(self, n: int, skip: Optional[np.ndarray] = None) -> "Sums":
        """The sums of a trial of ``n`` frames, given some frames at a time; ``skip`` ``(n,)``: frames without data."""
        return Sums(self, n, skip)

    def sums(self, movie, block: int = 256) -> "Sums":
        """The sums of ``movie`` ``(frames, rows, cols)``: the whole field, NaN where there is no data (or a
        ``ValidMovie``)."""
        out = self.summing(movie.shape[0])
        px = np.unravel_index(self.px, self.shape) if isinstance(movie, ValidMovie) else None
        for a in range(0, movie.shape[0], block):
            if px is None:
                out.add(a, movie[a:a + block])
            else:
                out.add_pixels(a, movie[(slice(a, a + block),) + px].T)
        return out

    def sums_of_pixels(self, chunks: Iterable, n: int) -> tuple:
        """The sums (``Sums.done``) of ``n`` frames from the pixels ``px`` some at a time: ``chunks`` yields ``(slice of
        px, values (pixels, frames))``."""
        out = self.summing(n)
        for part, v in chunks:
            out.add_pixels(0, np.asarray(v, np.float32), part)
        return out.done()

    # ------------------------------------------------------------------ the fit
    def solve(self, sums: "Sums", others: bool = True, threads: int = 1) -> "Change":
        """The fit of a trial from its sums (``Change``); ``others`` False: as for a recording of one trial, without the
        two images that come from the other trials: the change with depth and synchronous activity. ``threads``: the
        result is the same with any number."""
        n = len(sums.count)
        none = self.px.size == 0 or n == 0 or not self.known[0]
        use = self.known.copy()
        use[[1, SYNC]] &= bool(others)
        sync, use[SYNC], use[FINE] = bool(use[SYNC] and use[FINE]), False, False
        k = np.flatnonzero(use)
        ks = np.append(k, FINE) if sync else k
        pairs = sums.pairs.sum(0, dtype=np.float64)
        share = np.zeros(n) if none else pairs[:, 0] / max(self.gram[0, 0], 1e-300)
        w = (share >= SEEN).astype(np.float64)
        if none or w.sum() < 2 * FAST:
            return Change.nothing(self, n)
        eye, on = RIDGE * np.eye(len(ks)), w > 0
        whole = sums.half.sum(0, dtype=np.float64)[:, ks]
        at, last = np.ix_(ks, ks), len(k)
        some = np.flatnonzero(on & (sums.count < self.px.size))  # frames in which quiet pixels are missing
        half = lambda h, j: self._of_half(sums, h, j, some)  # noqa: E731
        halves = [half(h, k) for h in (0, 1)]
        # the halves are compared where each of them has data
        both_seen = w * np.all([sums.pairs[h, :, 0] >= SEEN * self._gram_half[h][0, 0] for h in (0, 1)], 0)
        wh = both_seen if both_seen.sum() >= 2 * FAST else w
        gates = _gates(*halves, wh)
        # each tile without its own pixels and those around it, from the pixels that have data in each frame
        gram = self.gram[at][None] - self._gram_near[:, ks][:, :, ks] + eye
        cj = (whole[None] - sums.near[:, :, ks]) @ np.linalg.inv(gram)
        # what the other courses take up of synchronous activity (of the fine image, of the whole one) where the fit does
        # without it, per tile (and frame); ``c``: the products of the other images with the whole one
        takes = lambda g, c: np.linalg.solve(g[..., :last, :last], np.stack([g[..., :last, last], c], -1))  # noqa: E731
        up = np.broadcast_to(takes(gram, self.gram[k, SYNC][None] - self._gram_near[:, k, SYNC])[:, None],
                             (len(cj), n, last, 2)).copy() if sync else None
        if len(some):
            g = self._square(pairs[some])

            def without(j):  # the tile j
                a = g - self._gram_near[j]
                for t, lost in sums.lost[j]:  # those among them that the tile leaves out anyway
                    here = np.isin(t, some)
                    np.add.at(a, np.searchsorted(some, t[here]), self._square(lost[here].astype(np.float64)))
                c, a = a[:, k, SYNC], a[:, ks][:, :, ks] + eye
                cj[j, some] = np.linalg.solve(a, (whole[some] - sums.near[j, some][:, ks])[..., None])[..., 0]
                if sync:
                    up[j, some] = takes(a, c)

            _each(without, range(len(cj)), threads)
        active = None
        if sync:  # as far as the halves agree on it; the rest goes back to where it is without this image
            both = [half(h, ks)[:, last:] for h in (0, 1)]
            trust = _gates(*both, wh, _slower)
            s = cj[:, :, last:] - (cj[:, :, last:] * w[:, None]).sum(1, keepdims=True) / w.sum()
            active = sum(b * g[0, 0] for b, g in zip(_slower(s, w), trust)) * self.unit[FINE] / self.unit[SYNC]
            cj = cj[:, :, :last] + up[..., 0] * cj[:, :, last:] - up[..., 1] * active
        cj -= (cj * w[:, None]).sum(1, keepdims=True) / w.sum()
        fast, slow = _bands(cj, w)
        best = fast @ gates[0].T + slow @ gates[1].T
        nb = sums.num.shape[0]
        seen, value = np.zeros((nb, 1)), np.zeros((nb, len(cj)))
        seen += _binned(w[None], 0).T
        value += _binned(cj[:, :, 0] * w, 0).T * self.level
        level, pull = lower_level((value / np.maximum(seen, 1)).T, seen[:, 0], SLOW / BIN)
        field = _between_bins(level.T, 0, n).T
        field -= (field * w).sum(1, keepdims=True) / w.sum()
        quick = best[:, :, 0] * self.level - field * w
        course = np.zeros((len(cj), n, N_IMAGES))
        course[:, :, k[1:]] = best[:, :, 1:]
        course[:, :, 0] = field
        if sync:
            course[:, :, SYNC] = active[:, :, 0]
        near = self._around(sums, course, quick, pull, threads)
        gate = np.full((2, N_IMAGES), np.nan)
        gate[:, k] = [np.diag(q) for q in gates]
        if sync:
            gate[:, SYNC] = [g[0, 0] for g in trust]
        both = [np.zeros((n, N_IMAGES)) for _ in halves]
        for full_h, h in zip(both, halves):
            full_h[:, k] = (h - (h * w[:, None]).sum(0) / w.sum()) * w[:, None]
        return Change(self, course.astype(np.float32), near, quick.mean(0).astype(np.float32), gate, both)

    def _of_half(self, sums: "Sums", h: int, images: np.ndarray, some: np.ndarray) -> np.ndarray:
        """The courses ``(frames, images)`` of one half of the field, each frame from the pixels that it has data of:
        ``some`` are the frames that lack any. (Were the half fitted as if it had all of them, what is missing in one half
        and not in the other would pass for noise, and so for a reason to follow the field's motion less.)"""
        at, eye = np.ix_(images, images), RIDGE * np.eye(len(images))
        y = sums.half[h][:, images].astype(np.float64)
        out = y @ np.linalg.inv(self._gram_half[h][at] + eye)
        if len(some):
            gram = self._square(sums.pairs[h, some].astype(np.float64))[:, images][:, :, images]
            out[some] = np.linalg.solve(gram + eye, y[some][..., None])[..., 0]
        return out

    def _around(self, sums: "Sums", course: np.ndarray, quick: np.ndarray, pull: np.ndarray, threads: int = 1) -> np.ndarray:
        """The slow brightness around each cell beside the field's, ``(bins, cell rows, cell cols)``: of the quiet
        pixels outside the 3 x 3 cells about it, after the rest of the fit, as the cell's own tile has it, and mostly
        from the bins in which the field is at its lower level (``pull`` ``(tiles, bins)``)."""
        from scipy.ndimage import correlate1d

        nb, sp, st = sums.num.shape[0], NEAR_PX / CELL, SLOW / BIN
        reach = np.arange(-int(4 * sp + 0.5), int(4 * sp + 0.5) + 1)
        whole, hole = np.exp(-0.5 * (reach / sp) ** 2), np.exp(-0.5 * (np.arange(-1, 2) / sp) ** 2)
        two = lambda a, q: correlate1d(correlate1d(a, q, axis=-2, mode="constant"), q, axis=-1, mode="constant")  # noqa: E731
        ring = lambda a: two(a, whole) - two(a, hole)  # noqa: E731
        t = np.exp(-0.5 * (np.arange(-int(4 * st + 0.5), int(4 * st + 0.5) + 1) / st) ** 2)
        late = lambda a, axis: correlate1d(a, t, axis=axis, mode="constant")  # noqa: E731
        flat = lambda a: ring(a.astype(np.float64).reshape((nb,) + self.grid)).reshape(nb, -1)  # noqa: E731
        num, den = _each(flat, (sums.num, sums.den), threads)
        # what the fit has taken out already: the mean over a bin's frames, in units of the images, times the images of the
        # pixels around the cell that have data (those that lack it may go with the motion in another way)
        coef = course.copy()
        coef[:, :, 0] = (course[:, :, 0] + quick) / max(self.level, 1e-300)
        seen = (sums.count > 0).astype(np.float64)
        binned, there = np.zeros((len(coef), nb, N_IMAGES)), _binned(seen[None], 0).T
        for v, c in zip(binned, coef):
            v += _binned((c * seen[:, None]).T, 0).T
        binned /= np.maximum(there, 1.0)
        out = np.zeros((nb, self.grid[0] * self.grid[1]))
        per = TILE // CELL
        cells = [(np.arange(a, min(a + per, self.grid[0]))[:, None] * self.grid[1]
                  + np.arange(b, min(b + per, self.grid[1]))).reshape(-1) for a, b in self.corner // CELL]
        images = np.flatnonzero(self.known[:N_IMAGES])
        for some in (images[a:a + max(threads, 1)] for a in range(0, len(images), max(threads, 1))):  # some at a time: memory
            rings = _each(lambda i: flat(sums.images[i]), some, threads)

            def less(j):
                at, left = cells[j], num[:, cells[j]]
                for i, image in zip(some, rings):
                    left -= binned[j, :, i, None] * image[:, at]
                num[:, at] = left

            _each(less, range(len(cells)), threads)

        def level(j):
            at, v = cells[j], pull[j][:, None]
            left, weight = (late(v * a[:, at], 0) for a in (num, den))
            out[:, at] = left / (np.maximum(weight, 0) + DRAW)

        _each(level, range(len(cells)), threads)
        out -= out.mean(0)
        return out.reshape((nb,) + self.grid).astype(np.float32)


class Sums:
    """What a fit needs of a trial (``FieldFit.summing``), added up from blocks of its frames."""

    def __init__(self, fit: FieldFit, n: int, skip: Optional[np.ndarray] = None):
        self.fit, self.skip = fit, None if skip is None else np.asarray(skip, bool)
        nb = -(-n // BIN)
        self.half = np.zeros((2, n, N_FIT), np.float32)
        self.near = np.zeros((len(fit._near), n, N_FIT), np.float32)
        self.pairs = np.zeros((2, n, fit._pairs.shape[1]), np.float32)  # per half of the field
        self.count = np.zeros(n, np.int64)  # the pixels with data in each frame
        self.lost = [[] for _ in fit._near]  # per tile: frames, and the pairs of the pixels it leaves out that lack data
        self.num, self.den = (np.zeros((nb, fit.grid[0] * fit.grid[1]), np.float32) for _ in range(2))
        self.images = np.zeros((N_IMAGES,) + self.num.shape, np.float32)  # the images of the pixels that have data

    def add(self, t0: int, block: np.ndarray) -> None:
        """The frames from ``t0`` on: ``block`` ``(frames, rows, cols)`` of the whole field, NaN without data."""
        self.add_pixels(t0, block.reshape(block.shape[0], -1)[:, self.fit.px].T)

    def add_pixels(self, t0: int, x: np.ndarray, part: slice = slice(None)) -> None:
        """The same from the pixels ``FieldFit.px[part]``: ``x`` ``(pixels, frames)``."""
        f, at = self.fit, slice(t0, t0 + x.shape[1])
        p0, p1, _ = part.indices(f.px.size)
        ok = np.isfinite(x)
        if self.skip is not None and self.skip[at].any():
            ok &= ~self.skip[at]
        d = np.where(ok, x - f.mean[p0:p1, None], np.float32(0)).astype(np.float32, copy=False)
        whole = ok.all()
        wi, pairs = f._wi[p0:p1], f._pairs[p0:p1]
        mine = lambda k: k[np.searchsorted(k, p0):np.searchsorted(k, p1)] - p0  # noqa: E731
        for h, k in enumerate(map(mine, f._half)):
            self.half[h, at] += d[k].T @ wi[k]
            self.pairs[h, at] += pairs[k].sum(0) if whole else ok[k].T.astype(np.float32) @ pairs[k]
        for j, k in enumerate(map(mine, f._near)):
            if not len(k):
                continue
            self.near[j, at] += d[k].T @ wi[k]
            if not whole:
                gone = ~ok[k]
                t = np.flatnonzero(gone.any(0))
                if len(t):
                    self.lost[j].append((t + t0, gone[:, t].T.astype(np.float32) @ pairs[k]))
        self.count[at] += ok.sum(0)
        if not d.size:
            return
        from scipy.sparse import csr_matrix

        there, row = np.unique(f._cell[p0:p1], return_inverse=True)  # the cells that these pixels lie in
        b0 = t0 // BIN
        d, ok = _binned(d, t0), _binned(ok.astype(np.float32), t0)
        images = [(self.images[i], f._cell_images[i], ok) for i in np.flatnonzero(f.known[:N_IMAGES])]
        for a, w, v in [(self.num, f._cell_num, d), (self.den, f._cell_den, ok)] + images:
            cells = csr_matrix((w[p0:p1], (row, np.arange(p1 - p0))), shape=(there.size, p1 - p0))
            new = (cells @ v).T
            a[np.ix_(np.arange(b0, b0 + len(new)), there)] += new

    def done(self) -> tuple:
        """The sums themselves, as a tuple (as ``sharedchange.FieldSums.done``)."""
        return (self,)


class Fits:
    """A trial's fit with and without the images that come from the other trials (``FieldFit.solve``), each made when it
    is first asked for."""

    def __init__(self, fit: FieldFit, sums: Sums):
        self.fit, self.sums, self._made = fit, sums, {}

    def get(self, others: bool = True) -> "Change":
        if others not in self._made:
            self._made[others] = self.fit.solve(self.sums, others)
        return self._made[others]


class Grid:
    """What a ``Change`` needs of its ``FieldFit``: where the pixels lie and what the images do to them."""

    KEYS = ("image", "tile", "rel", "corner", "unit")

    def __init__(self, image, tile, rel, corner, unit):
        self.image, self.tile, self.rel, self.corner, self.unit = image, tile, rel, corner, unit
        self.valid = np.isfinite(image)
        self.shape = self.valid.shape
        self.grid = tuple(-(-n // CELL) for n in self.shape)


class Change:
    """A trial's fit: ``course`` ``(tiles, frames, N_IMAGES)``: the slow brightness of the field, then the amplitudes of
    the other images, the last that of synchronous activity, which is not part of the fit; ``near`` the slow brightness
    around each cell beside it (bins of ``BIN`` frames); ``fast`` ``(frames,)`` the field's brightness that is faster, which
    is not part of the fit; ``gate`` ``(2, N_IMAGES)`` how far the courses' fast and slow parts are trusted; ``halves``: the
    courses of the two halves of the field; ``first``: the trial's frame that is the first here (``part``)."""

    def __init__(self, fit: FieldFit, course, near, fast, gate, halves=None, first: int = 0):
        self.fit, self.course, self.near, self.fast, self.gate, self.halves = fit, course, near, fast, gate, halves
        self.first = int(first)

    @staticmethod
    def nothing(fit: FieldFit, n: int) -> "Change":
        """No change: a field without quiet pixels, or a trial without frames."""
        return Change(fit, np.zeros((len(fit.corner), n, N_IMAGES), np.float32), np.zeros((-(-n // BIN),) + fit.grid, np.float32),
                      np.zeros(n, np.float32), np.full((2, N_IMAGES), np.nan))

    @property
    def n(self) -> int:
        return self.course.shape[1]

    def part(self, a: int, b: int) -> "Change":
        """The frames ``a`` to ``b - 1``."""
        return Change(self.fit, self.course[:, a:b], self.near, self.fast[a:b], self.gate, first=self.first + a)

    def arrays(self) -> dict:
        """What ``window``, ``pixels`` and ``courses`` need (``of``)."""
        return {"course": self.course.astype(np.float16), "near": self.near.astype(np.float16), "fast": self.fast,
                "gate": self.gate, "first": np.int64(self.first), **{k: np.asarray(getattr(self.fit, k)) for k in Grid.KEYS}}

    @staticmethod
    def of(arrays) -> "Change":
        z = {k: np.asarray(arrays[k][()] if hasattr(arrays[k], "file") else arrays[k]) for k in
             ("course", "near", "fast", "gate", "first") + Grid.KEYS}
        return Change(Grid(*(z[k] for k in Grid.KEYS)), z["course"].astype(np.float32), z["near"].astype(np.float32), z["fast"],
                      z["gate"], first=int(z["first"]))

    def save(self, file) -> None:
        """``arrays`` to a file (``load``)."""
        np.savez(file, **self.arrays())

    @staticmethod
    def load(file) -> "Change":
        with np.load(file) as z:
            return Change.of(z)

    def courses(self) -> dict:
        """The trial's time courses, ``(frames,)`` each, the mean of the tiles' fits: ``field``, the slow brightness of the
        whole field as a fraction of the mean image; ``fast``, its faster brightness, and ``synchrony``, the synchronous
        activity as the relative change of the spots that show it, which the baseline does not hold; and the amplitudes
        of the motion's images, in the images' units: ``depth`` that of ``depth_rel``, ``shift_rows`` and ``shift_cols``
        px. Their sign is that of the image read at a pixel, not of the tissue's motion: +1 means that a pixel shows what
        the mean image has one row or column further on, so the tissue moved by one towards row or column 0 (its row or
        column number went down by one)."""
        mean = self.course.mean(0) if len(self.course) else np.zeros(self.course.shape[1:], np.float32)
        out = {"field": mean[:, 0], "fast": self.fast}
        return {**out, **{k: mean[:, i] * float(self.fit.unit[i]) for i, k in enumerate(IMAGES) if i}}

    def _near_at(self, cells: np.ndarray, a: int, b: int) -> np.ndarray:
        """``near`` at frames ``a`` to ``b - 1`` of the flat cell numbers ``cells``: between the bins' centres."""
        return _between_bins(self.near.reshape(len(self.near), -1), a + self.first, b + self.first, cells)

    def pixels(self, rows: np.ndarray, cols: np.ndarray, a: int, b: int) -> tuple:
        """``motion`` and ``slow`` ``(frames a to b - 1, pixels)`` at pixels of the grid; 0 where one is not valid."""
        f = self.fit
        out = np.zeros((2, b - a, len(rows)), np.float32)
        if b <= a:
            return out[0], out[1]
        of = f.tile[rows, cols]
        order = np.argsort(of, kind="stable")
        cut = np.flatnonzero(np.diff(of[order])) + 1
        for k in np.split(order, cut):
            j = of[k[0]] if len(k) else -1
            if j < 0:
                continue
            r, c = rows[k], cols[k]
            course = self.course[j, a:b]
            out[0][:, k] = course[:, 1:SYNC] @ f.rel[1:SYNC, r, c]
            out[1][:, k] = course[:, :1] + self._near_at((r // CELL) * f.grid[1] + c // CELL, a, b)
        return out[0], out[1]

    def window(self, box: Sequence[int], t0: int, nt: int, dtype=np.float32) -> dict:
        """``FIELDS`` at ``box`` ``(r0, r1, c0, c1)`` of the grid and frames ``t0`` to ``t0 + nt - 1``: ``(nt, rows,
        cols)``, 0 beyond the trial and at pixels that are not valid."""
        r0, r1, c0, c1 = (int(v) for v in box)
        out = {k: np.zeros((nt, r1 - r0, c1 - c0), dtype) for k in FIELDS}
        i0, i1, j0, j1 = max(r0, 0), min(r1, self.fit.shape[0]), max(c0, 0), min(c1, self.fit.shape[1])
        a, b = max(t0, 0), min(t0 + nt, self.n)
        if i0 < i1 and j0 < j1 and a < b:
            r, c = np.nonzero(self.fit.valid[i0:i1, j0:j1])
            for k, v in zip(FIELDS, self.pixels(r + i0, c + j0, a, b)):
                out[k][a - t0:b - t0, r + i0 - r0, c + j0 - c0] = v
        return out

    def factor(self, rows: np.ndarray, cols: np.ndarray, a: int, b: int) -> np.ndarray:
        """What the fit multiplies the mean image with, ``(frames, pixels)``."""
        motion, slow = self.pixels(rows, cols, a, b)
        return factor(motion, slow)

    def own(self, baseline: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        """The pixels' own changes in a baseline ``(frames, pixels)``: what it holds besides the mean image and the fit."""
        return baseline / (self.factor(rows, cols, 0, self.n) * self.fit.image[rows, cols])

    def divide(self, movie: np.ndarray) -> None:
        """``movie`` ``(frames, rows, cols)``, the whole trial's, divided by the fit, in place."""
        rows, cols = np.nonzero(self.fit.valid)
        for a in range(0, self.n, 512):
            b = min(a + 512, self.n)
            movie[a:b, rows, cols] /= self.factor(rows, cols, a, b)

    def light(self) -> "Change":
        """The same without what only the fit itself needs: to be sent to another process."""
        return Change(Grid(*(getattr(self.fit, k) for k in Grid.KEYS)), self.course, self.near, self.fast, self.gate, self.halves,
                      self.first)


def factor(motion, slow):
    """1 + the two parts of the fit, within ``LIMITS``; arrays or tensors."""
    f = 1 + motion + slow
    return f.clamp(*LIMITS) if hasattr(f, "clamp") else np.clip(f, *LIMITS)


class ValidMovie:
    """A trial's movie at its valid pixels alone, ``values`` ``(frames, pixels)`` in the order of ``np.nonzero(valid)``: a
    field's rectangle holds ten times as many. ``movie[a:b, rows, cols]`` with valid pixels reads it as the whole movie."""

    def __init__(self, movie, valid: np.ndarray, discard: Optional[np.ndarray] = None, threads: int = 1, block: int = 64):
        """``movie`` ``(frames, rows, cols)``, an array or a file's dataset; frames ``discard`` become NaN."""
        self.shape = tuple(movie.shape)
        self.rows, self.cols = np.nonzero(valid)
        self.index = np.full(valid.shape, -1, np.int64)
        self.index[self.rows, self.cols] = np.arange(len(self.rows))
        self.values = np.empty((self.shape[0], len(self.rows)), np.float32)
        at = np.flatnonzero(valid)

        def some(a):
            part = np.asarray(movie[a:a + block])
            out = self.values[a:a + block]
            if part.dtype == np.float32:
                np.take(part.reshape(len(part), -1), at, axis=1, out=out, mode="clip")
            else:
                out[...] = part.reshape(len(part), -1)[:, at]

        _each(some, range(0, self.shape[0], block), threads if isinstance(movie, np.ndarray) else 1)
        if discard is not None and np.any(discard):
            self.values[np.asarray(discard, bool)] = np.nan

    def without(self, discard: np.ndarray) -> "ValidMovie":
        """The same with NaN on the frames ``discard``, in values of its own; itself where they hold no data."""
        discard = np.asarray(discard, bool)
        if not np.isfinite(self.values[discard]).any():
            return self
        out = copy.copy(self)
        out.values = self.values.copy()
        out.values[discard] = np.nan
        return out

    def __getitem__(self, at) -> np.ndarray:
        frames, rows, cols = at
        k = self.index[rows, cols]
        if len(k) and k[-1] - k[0] == len(k) - 1 and np.all(np.diff(k) == 1):  # side by side: a view
            return self.values[frames, k[0]:k[-1] + 1]
        return self.values[frames][:, k]


def trial_fit(tr, maps: Optional[dict], movie=None, block: int = 256, threads: int = 1) -> Change:
    """A trial's fit for prediction: ``tr`` as ``io.TrialFile`` gives the trial, ``maps`` with ``MAPS`` on its grid;
    ``movie`` ``(frames, rows, cols)`` if it is in memory (or a ``ValidMovie``), NaN on discarded frames, else read
    from ``tr``."""
    missing = [k for k in MAPS if maps is None or k not in maps]
    if missing:
        raise ValueError(f"this model fits the changes that the field shares (field_fit): the trial's maps lack {', '.join(missing)}")
    if not np.isfinite(maps["depth_rel"]).any():
        print("this trial has no image of the change with depth (code/depth_images.py): the fit does without it", flush=True)
    fit = FieldFit(maps, np.where(tr.valid, tr.mean_image, np.nan))
    if movie is not None:
        return fit.solve(fit.sums(movie, block), threads=threads)
    sums = fit.summing(tr.n_frames, tr.discard)
    for a in range(0, tr.n_frames, block):
        sums.add(a, tr._f["movie"][tr.channel, a:a + block])
    return fit.solve(sums, threads=threads)


def empty_window(rows: int, cols: int, nt: int, dtype=np.float32) -> dict:
    """``FIELDS`` of a window that knows nothing of its field."""
    return {k: np.zeros((nt, rows, cols), dtype) for k in FIELDS}


GROUP = "components"
"""The group of a baseline file (``registered.write_baseline``) that holds the trial's fit."""


def read_components(file) -> Change:
    """The fit that a network's baseline file was made with: its ``courses``, and with ``pixels`` and ``own`` the parts of
    any pixel's baseline."""
    import h5py

    with h5py.File(file, "r") as f:
        if GROUP not in f:
            raise ValueError(f"{file} has no components: its network does not fit the field's changes first (field_fit)")
        return Change.of(f[GROUP])
