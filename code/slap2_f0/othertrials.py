"""What a recording's other trials say about a trial's pixels: maps ``others_<name>``.

A trial's own maps of its slow variance and of its shared modes hold the photon noise of the very frames that the
network predicts: a pixel whose noise happened to go up and down with a shared time course has a larger weight in that
mode. On GFP the trial's own modes "explain" 3 to 4% of the residual's variance, nearly all of it such noise, and the
gain from its own ``slow_rel`` is five times that from the other trials' (docs/plan.md, "Are the inputs in a form that
the network can use?"). The maps here leave the trial out. They are served by ``trialmaps.read_maps`` like the trial's
own, on the trial's registered grid, NaN where no other trial has data (everywhere for a recording of one trial):

* ``others_slow_rel``, ``others_fast_skew_rel``: the means over the other trials of the same session and path, weighted
  by each pixel's valid frames;
* ``others_mode1..3``: the modes that the other trials share: how much each pixel changes (its RMS, in the movie's
  units) with the three time courses that explain most of the pixels' joint variance. Each trial's statistics file holds
  its own three modes (weights on the pixels, for time courses of unit norm); their stack has the same joint variance as
  the trials' movies as far as those modes hold it, and its leading modes over the quiet pixels (``quiet``) are taken, so
  that synchronous activity does not make one;
* ``others_svd_w1..3``, ``others_svd_var_share``: the same modes in units of the photon noise of an 8-frame mean and the
  sum of their squares, as ``svd_w1..3`` and ``svd_var_share`` of a trial;
* ``others_n``: how many other trials have data at the pixel (0, not NaN, without any).

The trials' grids are aligned as ``sessionmaps`` aligns them. What the trials of a session contribute is kept once per
session and path (``Contributions``; also on disk with ``diskcache``), so that a trial's maps cost a small eigenvalue
problem and one interpolation."""

from __future__ import annotations

import os
from collections import OrderedDict
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from .diskcache import publish

PREFIX = "others_"
N_STORED = 3
"""Modes that each trial's statistics file holds."""
N_MODES = 3
"""Modes taken from the other trials' stack. Six give the same gain on held-out GFP (docs/plan.md)."""
MODES = tuple(f"others_mode{k + 1}" for k in range(N_MODES))
SVD = ("others_svd_var_share", "others_svd_w1", "others_svd_w2", "others_svd_w3")
MEANS = ("others_slow_rel", "others_fast_skew_rel")
NAMES = MEANS + MODES + SVD + ("others_n",)
QUIET_SD = 1.0
"""A pixel is quiet where the skewness of its fast part (mean over 3 x 3 pixels) lies less than this many SDs above the
field's median (the SD of its lower half, which activity does not widen)."""
ACTIVE_SD, ACTIVE_PX = 5.0, 4
"""Nor are pixels within ``ACTIVE_PX`` px of one that lies more than ``ACTIVE_SD`` SDs above it."""
VERSION = 1
"""Of the contributions kept on disk: raise it when they change."""
CACHE_SIZE = 4
"""Session paths whose contributions a process keeps, and ``CACHE_MAPS`` trials' maps."""
CACHE_MAPS = 8
_CACHE: "OrderedDict[tuple, Contributions]" = OrderedDict()
_MAPS: "OrderedDict[tuple, dict]" = OrderedDict()


def is_others(name: str) -> bool:
    return name.startswith(PREFIX)


def quiet(skews: Sequence[np.ndarray], ok: np.ndarray, sd: float = QUIET_SD, active_sd: float = ACTIVE_SD,
          active_px: int = ACTIVE_PX) -> np.ndarray:
    """The pixels of ``ok`` ``(rows, cols)`` without signs of activity in any of the maps ``skews`` (the trial's own
    ``fast_skew_rel``, the other trials'; None or all NaN: not used): see ``QUIET_SD`` and ``ACTIVE_SD``."""
    from scipy import ndimage

    out = np.asarray(ok, bool).copy()
    loud = np.zeros(out.shape, bool)
    for a in skews:
        has = out if a is None else np.asarray(ok, bool) & np.isfinite(a)
        if a is None or not has.any():
            continue
        n = ndimage.uniform_filter(has.astype(np.float64), 3)
        s = ndimage.uniform_filter(np.where(has, a, 0.0).astype(np.float64), 3) / np.maximum(n, 1e-6)
        v = s[has]
        med = float(np.median(v))
        low = v[v < med]
        # a flat map (no recording has one) has no width: then any skew above the median counts, but not rounding
        width = max(1.4826 * float(np.median(med - low)) if low.size else 0.0, 1e-6 * max(1.0, abs(med)))
        out &= ~(has & (s > med + sd * width))
        loud |= has & (s > med + active_sd * width)
    if loud.any() and active_px > 0:
        out &= ~ndimage.binary_dilation(loud, structure=np.ones((3, 3)), iterations=int(active_px))
    return out


class Contributions:
    """What each trial of a session and path adds to the maps above, at the pixels ``px`` (flat indices of the
    ``sessionmaps`` canvas) where any trial has data, float32: ``modes`` ``(trials, 3, pixels)``, the modes of each
    (0 where it has none), ``frames`` its valid frames there, ``slow`` and ``skew`` its maps times those frames
    (``slow_n``, ``skew_n``: the frames where they have a value), ``noise`` the photon SD of an 8-frame mean times the
    frames; ``bins`` the 8-frame bins of each trial."""

    ARRAYS = ("px", "modes", "frames", "slow", "slow_n", "skew", "skew_n", "noise", "bins")

    def __init__(self, session: dict, arrays: dict):
        self.files = [str(f) for f in session["files"]]
        self.shifts, self.shape, self.pad = session["shifts"], tuple(session["shape"]), int(session["pad"])
        for k in self.ARRAYS:
            setattr(self, k, arrays[k])

    @classmethod
    def read(cls, files: Sequence, channel: int) -> "Contributions":
        from .sessionmaps import _session

        e = _session(files, channel)
        key = (tuple(e["files"]), int(channel), tuple(os.stat(f).st_mtime_ns for f in e["files"]))
        if key in _CACHE:
            _CACHE.move_to_end(key)
            return _CACHE[key]
        kept = None if e.get("kept") is None else Path(e["kept"]) / f"others_v{VERSION}.npz"
        arrays = None
        if kept is not None and kept.exists():
            try:
                with np.load(kept) as f:
                    arrays = {k: f[k] for k in cls.ARRAYS}
            except (OSError, ValueError, KeyError, EOFError):  # unreadable: made again
                arrays = None
        if arrays is None:
            arrays = _contributions(e, channel)
            if kept is not None:
                publish(kept, lambda f: np.savez(f, **arrays))
        out = _CACHE[key] = cls(e, arrays)
        while len(_CACHE) > CACHE_SIZE:
            _CACHE.popitem(last=False)
        return out


def _contributions(e: dict, channel: int) -> dict:
    """``Contributions``' arrays of the session ``e`` (``sessionmaps._session``)."""
    import h5py

    from .sessionmaps import SUPPORT, _on_canvas, _read, moved

    out = {k: [] for k in Contributions.ARRAYS if k != "px"}
    for f in e["files"]:
        maps = _read(f, ("n_valid", "slow_rel", "fast_skew_rel", "sigma8_ph"), channel)
        with h5py.File(f, "r") as h:
            g = h.get("svd")
            w = None if g is None or "weight" not in g else np.swapaxes(np.asarray(g["weight"][channel]), -1, -2)
            bins = 0 if g is None or "n_bins" not in g else int(np.asarray(g["n_bins"][()]))
        s = e["shifts"][f]
        wv = np.nan_to_num(_on_canvas(maps["n_valid"], e["shape"]))
        out["frames"].append(moved(wv, s)[0])
        for name, a in (("slow", maps["slow_rel"]), ("skew", maps["fast_skew_rel"]), ("noise", maps["sigma8_ph"])):
            x, n = moved(_on_canvas(a, e["shape"]), s, wv)
            out[name].append(x)
            if name != "noise":
                out[f"{name}_n"].append(n)
        modes = np.zeros((N_STORED,) + wv.shape)
        for k in range(0 if w is None or bins < 1 else min(N_STORED, w.shape[0])):
            x, n = moved(_on_canvas(w[k].astype(np.float64), e["shape"]), s)
            modes[k] = np.where(n > 0.5, x / np.maximum(n, SUPPORT), 0.0)
        out["modes"].append(modes)
        out["bins"].append(bins if modes.any() else 0)
    out = {k: np.stack(v) if k != "bins" else np.asarray(v, np.int64) for k, v in out.items()}
    px = np.flatnonzero((out["frames"] > SUPPORT).any(0))
    n = len(e["files"])
    return {"px": px, "bins": out["bins"], **{k: out[k].reshape(n, -1)[:, px].astype(np.float32)
                                              for k in out if k not in ("bins", "modes")},
            "modes": out["modes"].reshape(n, N_STORED, -1)[:, :, px].astype(np.float32)}


def top_modes(stack: np.ndarray, noise: np.ndarray, use: np.ndarray, k: int = N_MODES, how: bool = False):
    """The ``k`` leading modes of ``stack`` ``(rows, pixels)`` (each row one unit-norm time course's change of every
    pixel): the combinations of rows that hold most of the variance at the pixels ``use``, in units of the photon
    noise ``noise``, as the change of every pixel ``(k, pixels)``; zeros beyond the stack's rank. A mode is a
    combination of all rows, so it does not depend on their order, on their signs, or on how a trial's modes are
    rotated among each other. ``how``: also the combinations ``(rows, k)``."""
    out, mix = np.zeros((k, stack.shape[1])), np.zeros((stack.shape[0], k))
    use = np.asarray(use, bool) & np.isfinite(noise) & (noise > 0)
    if not use.any() or not stack.any():
        return (out, mix) if how else out
    z = stack[:, use].astype(np.float64) / noise[use]
    val, vec = np.linalg.eigh(z @ z.T)
    order = np.argsort(val)[::-1][:k]
    order = order[val[order] > 1e-9 * max(val.max(), 1e-30)]
    mix[:, :order.size] = vec[:, order]
    out[:order.size] = mix[:, :order.size].T @ stack
    # an eigenvector's sign is arbitrary: the one with which the mode brightens the field
    sign = np.where(out[:, use].sum(1) < 0, -1.0, 1.0)
    out, mix = out * sign[:, None], mix * sign
    return (out, mix) if how else out


def recording_modes(stats_file, channel: int = 0, files: Optional[Sequence] = None) -> Optional[dict]:
    """The modes that all trials of a recording share, for simulating them (``virtualdata``): ``modes``
    ``(3, rows, cols)`` on the grid of ``stats_file``'s trial (NaN: no data), their RMS in the movie's units, and
    ``courses``, the modes' time courses in each trial with modes, ``(8-frame bins, 3)``, of unit RMS over all of
    them. None for a recording with fewer than two such trials."""
    import h5py

    from .sessionmaps import SUPPORT, _fit, _read, moved, siblings

    own = Path(stats_file).resolve()
    files = [Path(f).resolve() for f in (siblings(stats_file) if files is None else files)]
    if own not in files:
        files = files + [own]
    if len(files) < 2:
        return None
    c = Contributions.read(files, channel)
    if (c.bins > 0).sum() < 2:
        return None
    canvas = tuple(v + 2 * c.pad for v in c.shape)
    frames = c.frames.sum(0, dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        noise = np.where(frames > SUPPORT, c.noise.sum(0, dtype=np.float64) / frames, np.nan)
        skew = np.where(c.skew_n.sum(0) > SUPPORT, c.skew.sum(0, dtype=np.float64) / c.skew_n.sum(0), np.nan)

    def full(v, fill=np.nan):
        a = np.full(canvas[0] * canvas[1], fill)
        a[c.px] = v
        return a.reshape(canvas)

    use = quiet((full(skew),), full(np.isfinite(noise), False).astype(bool)).reshape(-1)[c.px]
    modes, mix = top_modes(c.modes.reshape(-1, c.px.size), noise, use, how=True)
    here = np.maximum((c.bins[:, None] * (c.frames > SUPPORT)).sum(0), 1)
    modes = modes / np.sqrt(here)
    modes[:, ~np.isfinite(noise)] = np.nan
    courses = []
    for i, f in enumerate(c.files):
        if c.bins[i] > 0:
            with h5py.File(f, "r") as h:
                u = np.nan_to_num(np.asarray(h["svd/time_courses"][channel], np.float64))[:N_STORED]  # (modes, bins)
            courses.append((u.T @ mix[N_STORED * i:N_STORED * i + u.shape[0]] * np.sqrt(c.bins.sum())).astype(np.float32))
    shape, s, out = _read(own, ("mean",), channel)["mean"].shape, c.shifts[str(own)], []
    for m in modes:
        a, b = moved(full(m), -s)
        with np.errstate(invalid="ignore", divide="ignore"):
            out.append(_fit(np.where(b > SUPPORT, a / b, np.nan)[c.pad:, c.pad:], shape))
    return {"modes": np.stack(out), "courses": courses}


def others_maps(stats_file, names: Sequence[str], channel: int = 0, files: Optional[Sequence] = None) -> dict:
    """The maps ``names`` (module docstring) of the trial of ``stats_file``, ``(rows, cols)`` float64 on its own grid
    (``files``: the session's statistics files, default ``sessionmaps.siblings``)."""
    from .sessionmaps import siblings

    bad = [k for k in names if k not in NAMES]
    if bad:
        raise KeyError(f"no such maps of the other trials: {', '.join(bad)}")
    own = Path(stats_file).resolve()
    files = [Path(f).resolve() for f in (siblings(stats_file) if files is None else files)]
    if own not in files:  # a trial that failed to register, say: aligned with the others, but not one of them
        files = files + [own]
    key = (str(own), int(channel), tuple(map(str, files)), tuple(f.stat().st_mtime_ns for f in files))
    if key not in _MAPS:
        _MAPS[key] = _others(own, files, channel)
        while len(_MAPS) > CACHE_MAPS:
            _MAPS.popitem(last=False)
    _MAPS.move_to_end(key)
    return {k: _MAPS[key][k].copy() for k in names}


def _others(own: Path, files: list, channel: int) -> dict:
    from .sessionmaps import SUPPORT, _fit, _read, moved

    shape = _read(own, ("mean",), channel)["mean"].shape
    if len(files) < 2:
        out = {k: np.full(shape, np.nan) for k in NAMES}
        out["others_n"] = np.zeros(shape)
        return out
    c = Contributions.read(files, channel)
    i = c.files.index(str(own))
    rest = np.arange(len(c.files)) != i
    canvas = tuple(v + 2 * c.pad for v in c.shape)

    def full(v, fill=np.nan):
        a = np.full(canvas[0] * canvas[1], fill)
        a[c.px] = v
        return a.reshape(canvas)

    def ratio(a, b):
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(b > SUPPORT, a / b, np.nan)

    slow = ratio(c.slow[rest].sum(0, dtype=np.float64), c.slow_n[rest].sum(0, dtype=np.float64))
    skew = ratio(c.skew[rest].sum(0, dtype=np.float64), c.skew_n[rest].sum(0, dtype=np.float64))
    frames = c.frames[rest].sum(0, dtype=np.float64)
    noise = ratio(c.noise[rest].sum(0, dtype=np.float64), frames)
    seen = (c.frames[rest] > SUPPORT).sum(0).astype(np.float64)
    use = quiet((full(ratio(c.skew[i], c.skew_n[i])), full(skew)), full(np.isfinite(noise), False).astype(bool))
    bins = int(c.bins[rest].sum())
    modes = np.full((N_MODES, c.px.size), np.nan)
    if bins > 0:
        # a pixel that only some of the trials show has its modes from those: too small by their share of the bins
        here = np.maximum((c.bins[rest][:, None] * (c.frames[rest] > SUPPORT)).sum(0), 1)
        modes = top_modes(c.modes[rest].reshape(-1, c.px.size), noise, use.reshape(-1)[c.px]) / np.sqrt(here)
        modes[:, ~np.isfinite(noise)] = np.nan
    with np.errstate(invalid="ignore", divide="ignore"):
        w = modes / noise
    found = {"others_slow_rel": slow, "others_fast_skew_rel": skew, "others_svd_var_share": (w[:N_STORED] ** 2).sum(0),
             **{f"others_mode{k + 1}": modes[k] for k in range(N_MODES)},
             **{f"others_svd_w{k + 1}": w[k] for k in range(N_STORED)}}
    s = c.shifts[c.files[i]]
    out = {}
    for k, v in found.items():  # back onto the trial's grid, as sessionmaps.session_maps
        a, b = moved(full(v), -s)
        out[k] = _fit(ratio(a, b)[c.pad:, c.pad:], shape)
    a, b = moved(full(seen, 0.0), -s)
    out["others_n"] = np.nan_to_num(_fit(np.where(b > SUPPORT, a / np.maximum(b, SUPPORT), 0.0)[c.pad:, c.pad:], shape))
    return out
