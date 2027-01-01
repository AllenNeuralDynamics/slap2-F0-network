"""How far each pixel follows the synchronous activity of its field: the map ``sync_rel``.

Light (blood, the laser) changes every pixel by the same fraction. Synchronous activity does not: the synapses brighten
most, and the tissue between them by what spills over or is out of focus, here more and there less. The fit of the
field's changes (``fieldfit``) tells the two apart by this map, for as long as the activity may last; without it,
activity that lasts for seconds looks like light.

It is learned without the movies, from the recording's **other trials**: each trial's statistics file holds the three time
courses that its pixels share (``svd``, 8-frame bins) and every pixel's weight in them. In each trial

1. what goes with the response to depth, a shift and a change of focus is taken out of the weights (fitted to the quiet
   pixels together with the mean image; the response to depth is learned without the trial that the map is for, too);
2. the course of the activity is the mean of the **active spots** (the ``ACTIVE`` most skewed of the brighter pixels that
   are not quiet) less that of the quiet pixels: light, which both have alike, is not in it. What is slower than
   ``SLOW_BINS`` is left out, too: light is mostly slow, and what is learned fast holds slowly too;
3. a pixel's product with it, over that of the spots, is how far it follows them: 1 as the spots do, 0 not at all.

The sums of the trials are pooled, averaged over ``SMOOTH_PX`` without the spots, and each pixel is **drawn to the field's
mean** by its noise, which is what the even and the odd trials do not share. The map is NaN (the fit then does without)
where the two do not agree (``MIN_R``), the activity hardly changes (``MIN_SD``, of the same course without the light: a
field that only flickers has none) or fewer than ``MIN_TRIALS`` other trials have shared courses. Paths of sensor
recordings have correlations of 0.64 to 0.95 and courses with SDs of 2.8 to 7.2%, fields with GFP correlations mostly
less than 0.35 (one 0.5) and 0.3 to 1.2%.

Of the trial that the map is for, the shared courses and the weights do not enter at any step. Its averages over all
frames do, as one of the session's: which pixels are quiet, bright and active, and how noisy, is read from the mean,
skewness and photon noise of all trials, as the fit and the network read them anyway."""

from __future__ import annotations

import hashlib
import os
from collections import OrderedDict
from pathlib import Path
from typing import Optional, Sequence

import h5py
import numpy as np

from .diskcache import publish

NAMES = ("sync_rel",)
ACTIVE = 0.15
"""Share of the brighter pixels that are taken for active spots, where they are not quiet."""
SLOW_BINS = 4.0
"""SD (bins of 8 frames) of the average that is taken off the courses: what is left is faster than some 2 s."""
SMOOTH_PX = 1.0
"""SD (px) of the average of the pixels' values."""
MIN_TRIALS, MIN_R, MIN_SD = 4, 0.4, 0.015
"""Fewest other trials, the least correlation over the quiet pixels of the maps of the even and the odd ones, and the
least SD of the activity's course (relative change of the spots beyond that of the quiet pixels)."""
CAP = 0.9
"""Pixels brighter than this quantile of the quiet ones weigh no more than it: else some of a cell body decide alone."""
VERSION = 4
"""Of what is kept on disk: raise it when it changes."""
CACHE_SIZE, CACHE_MAPS = 4, 8
_CACHE: "OrderedDict[tuple, Followed]" = OrderedDict()
_MAPS: "OrderedDict[tuple, np.ndarray]" = OrderedDict()


class Followed:
    """What the trials of a session and path have at the pixels ``px`` of the ``sessionmaps`` canvas: ``modes`` ``(trials,
    courses, pixels)`` their weights in the shared courses, ``known`` ``(trials, pixels)`` where there are any, ``fast``
    ``(trials, courses, courses)`` the products of the courses without what is slow, ``bins`` ``(trials,)`` of how many
    bins; ``mean`` ``(pixels,)``, ``images`` ``(4, pixels)`` the mean image, its gradients and Laplacian, ``per`` and
    ``weight`` ``(pixels,)`` of a change in the movie's units and of a relative one, ``quiet`` and ``spots`` which pixels
    are so."""

    ARRAYS = ("px", "modes", "known", "fast", "bins", "mean", "images", "per", "weight", "quiet", "spots")

    def __init__(self, session: dict, arrays: dict):
        self.files = [str(f) for f in session["files"]]
        self.shifts, self.shape, self.pad = session["shifts"], tuple(session["shape"]), int(session["pad"])
        self.kept = session.get("kept")
        for k in self.ARRAYS:
            setattr(self, k, arrays[k])

    @classmethod
    def read(cls, files: Sequence, channel: int) -> "Followed":
        from .sessionmaps import _session

        e = _session(files, channel)
        seen = _seen(e["files"])
        key = (tuple(e["files"]), int(channel), seen)
        if key in _CACHE:
            _CACHE.move_to_end(key)
            return _CACHE[key]
        kept = None if e.get("kept") is None else Path(e["kept"]) / f"sync_v{VERSION}_{_hash(seen)}.npz"
        arrays = None
        if kept is not None and kept.exists():
            try:
                with np.load(kept) as f:
                    arrays = {k: f[k] for k in cls.ARRAYS}
            except (OSError, ValueError, KeyError, EOFError):  # unreadable: made again
                arrays = None
        if arrays is None:
            arrays = _learn(e, channel)
            if kept is not None:
                publish(kept, lambda f: np.savez(f, **arrays))
        out = _CACHE[key] = cls(e, arrays)
        while len(_CACHE) > CACHE_SIZE:
            _CACHE.popitem(last=False)
        return out


def _seen(files: Sequence) -> tuple:
    """Names, times and sizes of files (None: there is none), not where they lie: runs that share a cache may see them
    elsewhere."""
    return tuple(None if f is None else (Path(f).name, os.stat(f).st_mtime_ns, os.stat(f).st_size) for f in files)


def _hash(what) -> str:
    return hashlib.sha1(repr(what).encode()).hexdigest()[:16]


def _fast(u: np.ndarray) -> np.ndarray:
    """Courses ``(courses, bins)`` without what is slower than ``SLOW_BINS``."""
    from scipy.ndimage import gaussian_filter1d

    return u - gaussian_filter1d(u, SLOW_BINS, axis=-1, mode="nearest")


def _learn(e: dict, channel: int) -> dict:
    """``Followed``'s arrays of the session ``e`` (``sessionmaps._session``), which hold for every trial's map."""
    from .othertrials import N_STORED, quiet
    from .sessionmaps import SUPPORT, _on_canvas, _read, moved
    from .sharedchange import MODEL_ERROR, basis_images

    canvas = lambda a, s, w=None: moved(_on_canvas(a, e["shape"]), s, *(() if w is None else (w,)))  # noqa: E731

    def ratio(a, b):
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(b > SUPPORT, a / np.maximum(b, SUPPORT), np.nan)

    trials, total = [], None
    for f in e["files"]:
        maps, s = _read(f, ("mean", "n_valid", "fast_skew_rel", "sigma8_ph"), channel), e["shifts"][f]
        with h5py.File(f, "r") as h:
            g = h.get("svd")
            w = None if g is None or "weight" not in g else np.swapaxes(np.asarray(g["weight"][channel]), -1, -2)[:N_STORED]
            u = None if g is None or "time_courses" not in g else np.nan_to_num(
                np.asarray(g["time_courses"][channel], np.float64))[:N_STORED]
        wv = np.nan_to_num(_on_canvas(maps["n_valid"], e["shape"]))
        pooled = np.stack([v for k in ("mean", "fast_skew_rel", "sigma8_ph") for v in canvas(maps[k], s, wv)])
        total = pooled if total is None else total + pooled
        modes = known = None
        if w is not None and u is not None and np.isfinite(w).any():
            got = [canvas(a.astype(np.float64), s) for a in w]
            known = np.all([n > 0.5 for _, n in got], 0)
            modes = np.stack([np.where(known, x / np.maximum(n, SUPPORT), 0.0) for x, n in got])
        trials.append((modes, u, known))
    mean, skew, sigma = (ratio(total[i], total[i + 1]) for i in (0, 2, 4))
    ok = np.isfinite(mean) & (np.nan_to_num(mean) > 0) & np.isfinite(sigma) & (np.nan_to_num(sigma) > 0)
    px, n = np.flatnonzero(ok), len(trials)
    m = mean.reshape(-1)[px]
    still = quiet((skew,), ok).reshape(-1)[px]
    lit = m > np.median(m) if px.size else np.zeros(0, bool)
    sk = skew.reshape(-1)[px]
    bright = sk[lit & np.isfinite(sk)]
    spots = lit & ~still & (np.nan_to_num(sk, nan=-np.inf) > (np.quantile(bright, 1 - ACTIVE) if bright.size else np.inf))
    per = 1.0 / (8 * sigma.reshape(-1)[px] ** 2 + (MODEL_ERROR * m) ** 2)  # of a change in the movie's units
    weight = per * m ** 2
    if still.any():
        weight = np.minimum(weight, np.quantile(weight[still], CAP))
    empty = (n, N_STORED, px.size)
    out = {"px": px, "modes": np.zeros(empty, np.float32), "known": np.zeros((n, px.size), bool),
           "fast": np.zeros((n, N_STORED, N_STORED)), "bins": np.zeros(n), "mean": m, "images": np.zeros((4, px.size)),
           "per": per, "weight": weight.astype(np.float32), "quiet": still, "spots": spots}
    if not px.size:
        return out
    b = basis_images(np.where(ok, mean, np.nan), None).reshape(-1, mean.size)[:, px]
    out["images"] = np.stack([b[0], *b[-3:]])
    for i, (modes, u, known) in enumerate(trials):
        if modes is None:
            continue
        k = len(modes)
        out["modes"][i, :k], out["known"][i] = modes.reshape(k, -1)[:, px], known.reshape(-1)[px]
        v = _fast(u[:k])
        out["fast"][i, :k, :k], out["bins"][i] = v @ v.T, (np.abs(u).sum(0) > 0).sum()
    return out


def _depths(c: Followed, channel: int, own: int):
    """Trial by trial, the response to depth of its pixels ``c.px`` (0: not known) as ``depthimage`` has it, learned
    without the trial ``own``; None for that one."""
    from .depthimage import LIMIT, Learned, _drawn, _learned, image_file

    if all(image_file(f) is None for f in c.files):
        yield from (None if j == own else np.zeros(c.px.size) for j in range(len(c.files)))
        return
    d = Learned.read(c.files, channel)
    learned, var, _ = _learned(d, np.arange(len(c.files)) != own)
    bright = d.mean > np.median(d.mean) if d.px.size else np.zeros(0, bool)
    canvas = np.zeros((c.shape[0] + 2 * c.pad) * (c.shape[1] + 2 * c.pad))
    for j, stack in enumerate(d.slope):
        if j == own:
            yield None
            continue
        canvas[d.px] = np.nan_to_num(np.clip(_drawn(learned, stack.astype(np.float64), var, bright), -LIMIT, LIMIT))
        yield canvas[c.px]


def _products(c: Followed, depths) -> tuple:
    """Each trial's ``sums`` ``(trials, pixels)``, a pixel's product with the activity's course (0: no data), ``seen``,
    which pixels have one, ``power`` ``(trials,)``, that of the spots' mean with it (0: the trial does not count), and
    ``change`` ``(trials,)``, that of the activity's course with itself. ``depths``: the trials' response to depth, None
    for a trial that is left out."""
    n, m = len(c.files), c.mean
    sums, seen = np.zeros((n, c.px.size), np.float32), np.zeros((n, c.px.size), bool)
    power, change = np.zeros(n), np.zeros(n)
    for i, depth in enumerate(depths):
        here = c.known[i]
        use, act = c.quiet & here, c.spots & here
        if depth is None or use.sum() < 100 or act.sum() < 10:
            continue
        y = c.modes[i].astype(np.float64)
        images = np.concatenate([c.images, (depth * m)[None]])
        size = np.sqrt((images[:, use] ** 2 * c.per[use]).sum(1))
        images /= np.where(size > 0, size, 1.0)[:, None]
        a = images[:, use] * c.per[use]
        part = np.linalg.solve(a @ images[:, use].T + 1e-6 * np.eye(len(images)), a @ y[:, use].T)
        rel = (y - part[1:].T @ images[1:]) / m  # without the motion; the brightness stays in
        spots, still = (np.average(rel[:, w], axis=1, weights=c.weight[w]) for w in (act, use))
        course = spots - still  # light cancels: it changes both by the same fraction
        k = c.fast[i] @ course
        if k @ spots > 0:
            sums[i], seen[i] = np.where(here, k @ rel, 0.0), here
            power[i], change[i] = k @ spots, k @ course
    return sums, seen, power, change


def _mean_of(c: Followed, products: tuple, rest: np.ndarray) -> tuple:
    """The map of the trials ``rest`` at the pixels ``c.px`` and its weight, from their ``_products``."""
    from scipy.ndimage import gaussian_filter

    sums, seen, power = (v[rest] for v in products[:3])
    power = power @ seen.astype(np.float64)
    canvas = tuple(v + 2 * c.pad for v in c.shape)
    w = np.where(c.spots, 0.0, c.weight.astype(np.float64) * power)  # a trial counts as the activity that it has
    num = np.where(c.spots, 0.0, c.weight.astype(np.float64) * sums.astype(np.float64).sum(0))

    def smooth(v):
        a = np.zeros(canvas[0] * canvas[1])
        a[c.px] = v
        return gaussian_filter(a.reshape(canvas), SMOOTH_PX, mode="constant").reshape(-1)[c.px]
    num, w = smooth(num), smooth(w)
    return np.where(w > 0, num / np.where(w > 0, w, 1.0), np.nan), w


def _best(c: Followed, products: tuple) -> Optional[np.ndarray]:
    """The map of the trials that have ``products``, drawn to the field's mean by its noise; None where they do not tell
    it."""
    rest = np.flatnonzero(products[2] > 0)
    if len(rest) < MIN_TRIALS or products[3][rest].sum() < MIN_SD ** 2 * c.bins[rest].sum():
        return None
    full, w = _mean_of(c, products, rest)
    one, two = (_mean_of(c, products, r)[0] for r in (rest[::2], rest[1::2]))
    use = c.quiet & np.isfinite(one) & np.isfinite(two) & np.isfinite(full) & (w > 0)
    if use.sum() < 100:
        return None
    k = c.weight[use].astype(np.float64)
    off = lambda a: a[use] - np.average(a[use], weights=k)  # noqa: E731
    a, b, f = off(one), off(two), off(full)
    dot = lambda x, y: float(np.average(x * y, weights=k))  # noqa: E731
    shared, mean = dot(a, b), float(np.average(full[use], weights=k))
    if not (mean > 0 and shared > MIN_R * np.sqrt(dot(a, a) * dot(b, b))):
        return None
    signal = min(shared, dot(f, f))
    noise = max(dot(f, f) - signal, 0.0) / float(np.average(1.0 / w[use], weights=k))  # of a pixel of weight one
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(np.isfinite(full), mean + signal / (signal + noise / np.maximum(w, 1e-300)) * (full - mean), mean)


def sync_maps(stats_file, names: Sequence[str] = NAMES, channel: int = 0, files: Optional[Sequence] = None) -> dict:
    """``sync_rel`` (module docstring) of the trial of ``stats_file``, ``(rows, cols)`` float64 on its own grid (``files``:
    the session's statistics files, default ``sessionmaps.siblings``)."""
    from .depthimage import _files, _on_grid, image_file, images_state
    from .sessionmaps import _read

    bad = [k for k in names if k not in NAMES]
    if bad:
        raise KeyError(f"no such maps of synchronous activity: {', '.join(bad)}")
    own, files = _files(stats_file, files)
    key = (str(own), int(channel), tuple(map(str, files)), tuple(f.stat().st_mtime_ns for f in files), images_state(files))
    if key not in _MAPS:
        c = Followed.read(files, channel)
        i = c.files.index(str(own))
        kept = None if c.kept is None else Path(c.kept) / (
            f"syncmap_v{VERSION}_{_hash((i, _seen(c.files), _seen([image_file(f) for f in c.files])))}.npy")
        found = None
        if kept is not None and kept.exists():
            try:
                found = np.load(kept)
            except (OSError, ValueError, EOFError):  # unreadable: made again
                found = None
        if found is None:
            best = _best(c, _products(c, _depths(c, channel, i)))
            found = (np.full(_read(own, ("mean",), channel)["mean"].shape, np.nan) if best is None
                     else _on_grid(c, own, channel, best)[0])
            if kept is not None:
                publish(kept, lambda f: np.save(f, found))
        _MAPS[key] = found
        while len(_MAPS) > CACHE_MAPS:
            _MAPS.popitem(last=False)
    _MAPS.move_to_end(key)
    return {k: _MAPS[key].copy() for k in names}
