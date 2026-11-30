"""Registration's summary maps for a movie, with their definitions.

GIAnT-Python's registration writes per-trial maps of the registered movie
(``<stem>_REGSTATS-80Hz.h5``): how much each pixel varies beyond photon
noise slowly and fast, and whether its fast changes are positive
transients. They are inputs of the next F0 network, so a simulated trial
must come with the same maps, with the same meaning. This module computes
them for any movie on the registered grid:

* the **moments** follow registration's definitions (``moments``);
* each moment's **expectation under photon noise** is ``mu (g2 m_q + 2 c2
  m_qa)`` (the third moment's likewise from three terms), where ``m_q``
  and ``m_qa`` depend only on how the frames are formed from the samples:
  on the raster, the frame lines and the frames' motion. A virtual trial
  has its template trial's geometry, so these terms are read from the
  template's statistics file (``read_geometry``). The gains ``g2``, ``c2``,
  ``g3``, ``c3a``, ``c3b`` at the pixel's mean are measured on the trial's
  raw samples as registration measures them (``gain_curves``, ``gains_at``),
  so that a simulated trial's maps are normalised as a recording's are,
  with that measurement's properties (its dimmest group reads low, because
  slots are grouped by the mean of the very samples that are measured).
  ``PhotonModel.gains`` gives the gains that the events themselves imply;
* the **normalised maps** read 0 under photon noise at any brightness:
  ``var_rel``, ``slow_rel``, ``fast_rel`` (moment over expectation, less 1)
  and ``fast_skew_rel`` (third moment beyond its expectation, in units of
  the fast part's photon-noise SD cubed).

Maps are ``(rows, cols)`` float64 for one channel, NaN where a pixel has
too few frames. The shares of zeros and the shared modes are not computed
here.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Union

import h5py
import numpy as np

MIN_FRAMES = 64
"""Valid frames (or fast-part centres) a pixel needs for its maps."""
MIN_BLOCKS = 8
"""Valid 64-frame blocks a pixel needs for its slow map."""
BLOCK = 64
"""Frames per block of the slow part."""
BLOCK_VALID = 48
"""Valid frames a block needs."""
HALF = 32
"""The fast part is a frame less the mean of the frames within ``HALF``
of it (65 frames)."""
WINDOW_VALID = 49
"""Valid frames that window needs."""

MAPS = ("slow_rel", "fast_rel", "fast_skew_rel", "var_ph")
"""The trial maps that training windows carry: how much a pixel varies
beyond photon noise slowly and fast, the skewness of its fast part, and
the photon variance of a frame value (in the units of the movie squared)."""

GEOMETRY = ("var_q", "var_qa", "slow_q", "slow_qa", "fast_q", "fast_qa", "fast_q3", "fast_q3a", "fast_q3b")
"""The maps of a statistics file that depend on frame formation and
registration only."""


def moments(movie: np.ndarray) -> dict:
    """The moments of a movie ``(frames, rows, cols)``, NaN where a pixel
    has no data in a frame.

    Returns
    -------
    dict
        ``n_valid``, ``mean``, ``var`` (``mean(x^2) - mean(x)^2`` over the
        valid frames), ``zero_share``; ``n_blocks`` and ``slow_var``: the
        variance (``J - 1`` in the denominator) of the means of the blocks
        of 64 frames from frame 0 that have at least 48 valid frames (a
        trailing partial block is dropped); ``n_fast``, ``fast_var`` and
        ``fast_m3``: the second and third central moments of ``z_t = x_t -
        mean of the valid frames t - 32 .. t + 32`` over the centres ``32
        <= t <= N - 33`` whose own frame is valid and whose window has at
        least 49 valid frames. ``var`` needs 64 valid frames, the slow map
        8 valid blocks, the fast maps 64 centres.
    """
    movie = np.asarray(movie)
    n_t = movie.shape[0]
    valid = np.isfinite(movie)
    x = np.where(valid, movie, 0.0).astype(np.float64)
    n = valid.sum(0)
    nn = np.maximum(n, 1)
    mean = x.sum(0) / nn
    ok = n >= MIN_FRAMES
    out = {"n_valid": n, "mean": np.where(n > 0, mean, np.nan),
           "var": np.where(ok, (x**2).sum(0) / nn - mean**2, np.nan),
           "zero_share": np.where(n > 0, ((movie == 0) & valid).sum(0) / nn, np.nan)}
    # slow part
    n_b = n_t // BLOCK
    shape = (n_b, BLOCK) + movie.shape[1:]
    count = valid[: n_b * BLOCK].reshape(shape).sum(1)
    full = count >= BLOCK_VALID
    block = np.where(full, x[: n_b * BLOCK].reshape(shape).sum(1) / np.maximum(count, 1), 0.0)
    j = full.sum(0)
    jj = np.maximum(j, 2)
    slow = ((block**2).sum(0) - block.sum(0) ** 2 / jj) / (jj - 1)
    out.update(n_blocks=j, slow_var=np.where(j >= MIN_BLOCKS, slow, np.nan))
    # fast part
    pad = np.zeros((1,) + movie.shape[1:])
    cx = np.concatenate([pad, np.cumsum(x, 0)])
    cn = np.concatenate([pad, np.cumsum(valid, 0, dtype=np.float64)])
    nf = np.zeros(movie.shape[1:])
    sums = [np.zeros(movie.shape[1:]) for _ in range(3)]
    if n_t >= 2 * HALF + 1:
        centres = np.arange(HALF, n_t - HALF)
        in_window = cn[centres + HALF + 1] - cn[centres - HALF]
        use = valid[centres] & (in_window >= WINDOW_VALID)
        z = np.where(use, x[centres] - (cx[centres + HALF + 1] - cx[centres - HALF]) / np.maximum(in_window, 1), 0.0)
        nf = use.sum(0)
        sums = [z.sum(0), (z**2).sum(0), (z**3).sum(0)]
    nn = np.maximum(nf, 1)
    m1, m2 = sums[0] / nn, sums[1] / nn
    ok = nf >= MIN_FRAMES
    out.update(n_fast=nf, fast_var=np.where(ok, m2 - m1**2, np.nan),
               fast_m3=np.where(ok, sums[2] / nn - 3 * m1 * m2 + 2 * m1**3, np.nan))
    return out


def read_maps(path: Union[str, Path], names: Sequence[str], channel: int = 0,
              box: Optional[Sequence[int]] = None) -> dict:
    """Maps of a statistics file (``<stem>_REGSTATS-80Hz.h5``) for one
    channel, as ``(rows, cols)`` on the registered grid, or its part
    ``box`` (``r0, r1, c0, c1``; NaN beyond the grid)."""
    out = {}
    with h5py.File(path, "r") as f:
        for name in names:
            full = np.asarray(f["maps"][name][channel]).T  # the file holds (cols, rows)
            if box is None:
                out[name] = full.astype(np.float64)
                continue
            r0, r1, c0, c1 = box
            a0, a1, b0, b1 = max(r0, 0), min(r1, full.shape[0]), max(c0, 0), min(c1, full.shape[1])
            part = np.full((r1 - r0, c1 - c0), np.nan)
            if a0 < a1 and b0 < b1:  # a box wholly beyond the grid has nothing to copy
                part[a0 - r0:a1 - r0, b0 - c0:b1 - c0] = full[a0:a1, b0:b1]
            out[name] = part
    return out


def read_geometry(path: Union[str, Path], channel: int = 0, box: Optional[Sequence[int]] = None) -> dict:
    """The terms of a statistics file that depend on frame formation and
    registration only (``GEOMETRY``): each moment's photon-noise
    expectation per unit of the gains."""
    return read_maps(path, GEOMETRY, channel, box)


N_BINS = 16
"""Brightness groups of a gain curve (equal numbers of slots)."""


def _groups(order: np.ndarray, n_bins: int):
    """``order`` split into ``n_bins`` groups of equal size."""
    return [g for g in np.array_split(order, min(n_bins, max(order.size, 1))) if g.size]


def gain_curves(samples: np.ndarray, slot_next: Optional[np.ndarray] = None, n_bins: int = N_BINS,
                chunk: int = 2048) -> dict:
    """The gains of a trial's raw samples over brightness, measured as
    GIAnT-Python's registration measures them
    (``registration/stats/gain.py``).

    For every slot and every three successive cycles ``x0, x1, x2``, the
    second difference ``d = 2 x1 - x0 - x2`` has ``E[d^2] = 6 kappa2`` and
    ``E[d^3] = 6 kappa3`` and does not see linear drift. Slots (with a
    positive mean) are sorted by their mean and split into ``n_bins`` groups
    of equal size; per group ``g2 = sum(d^2) / (6 sum(x1))`` and ``g3 =
    sum(d^3) / (6 sum(x1))``. For every slot and the one that shares events
    with it (``slot_next``), ``c2 = sum(d_a d_b)``, ``c3a = sum(d_a^2
    d_b)`` and ``c3b = sum(d_a d_b^2)`` over ``6 x`` the summed means of the
    pair, in groups by the pairs' mean.

    Registration pairs every sample with the next one on its line, also
    where the scan jumps to another part of the raster and the two share
    nothing (6% of the pairs on 847983); ``slot_next`` of a layout links
    neighbouring pixels only, so the pair terms here are higher by about
    that share.

    Parameters
    ----------
    samples : ndarray
        ``(slots, cycles)``, all valid.
    slot_next : ndarray of int, optional
        Each slot's sharing partner (-1: none); without it, no pair terms.

    Returns
    -------
    dict
        ``mu``, ``g2``, ``g3`` ``(groups,)``, and ``mu_pair``, ``c2``,
        ``c3a``, ``c3b`` ``(pair groups,)`` (empty without pairs).
    """
    samples = np.asarray(samples)
    n_slots, n_cycles = samples.shape
    empty = np.zeros(0)
    out = {k: empty for k in ("mu", "g2", "g3", "mu_pair", "c2", "c3a", "c3b")}
    if n_cycles < 3 or n_slots == 0:
        return out

    def second(x):
        """Second differences over successive cycles."""
        return 2 * x[:, 1:-1] - x[:, :-2] - x[:, 2:]

    total = np.zeros(n_slots)
    sums = np.zeros((n_slots, 3))  # x1, d^2, d^3 over the triples
    for a in range(0, n_slots, chunk):
        x = samples[a:a + chunk].astype(np.float64)
        d = second(x)
        total[a:a + chunk] = x.sum(1)
        sums[a:a + chunk] = np.stack([x[:, 1:-1].sum(1), (d**2).sum(1), (d**3).sum(1)], 1)
    use = np.flatnonzero(total > 0)
    order = use[np.argsort(total[use], kind="stable")]
    rows = []
    for grp in _groups(order, n_bins):
        if sums[grp, 0].sum() <= 0:
            continue
        den = 6.0 * sums[grp, 0].sum()
        rows.append((total[grp].sum() / (grp.size * n_cycles), sums[grp, 1].sum() / den, sums[grp, 2].sum() / den))
    arr = np.array(rows).reshape(-1, 3)
    out.update(mu=arr[:, 0], g2=arr[:, 1], g3=arr[:, 2])
    if slot_next is None:
        return out
    nxt = np.asarray(slot_next, dtype=np.int64)
    first = np.flatnonzero(nxt >= 0)
    if first.size == 0:
        return out
    pair = np.zeros((first.size, 4))  # x1 of both, d_a d_b, d_a^2 d_b, d_a d_b^2
    for a in range(0, first.size, chunk):
        i = first[a:a + chunk]
        xa, xb = samples[i].astype(np.float64), samples[nxt[i]].astype(np.float64)
        da, db = second(xa), second(xb)
        pair[a:a + chunk] = np.stack([(xa[:, 1:-1] + xb[:, 1:-1]).sum(1), (da * db).sum(1), (da**2 * db).sum(1),
                                      (da * db**2).sum(1)], 1)
    use = np.flatnonzero(pair[:, 0] > 0)
    order = use[np.argsort(pair[use, 0], kind="stable")]
    rows = []
    for grp in _groups(order, n_bins):
        mid = 0.5 * pair[grp, 0].sum()  # sum of the pairs' means over the triples
        den = 6.0 * mid
        rows.append((mid / (grp.size * (n_cycles - 2)), pair[grp, 1].sum() / den, pair[grp, 2].sum() / den,
                     pair[grp, 3].sum() / den))
    arr = np.array(rows).reshape(-1, 4)
    out.update(mu_pair=arr[:, 0], c2=arr[:, 1], c3a=arr[:, 2], c3b=arr[:, 3])
    return out


def gains_at(curves: dict, mean: np.ndarray) -> dict:
    """The gains of ``gain_curves`` at per-sample means ``mean``: linear in
    ``log(mean)`` between the groups' means and constant beyond the first
    and last group (0 for the pair terms of curves without pairs)."""
    mean = np.asarray(mean, dtype=np.float64)
    x = np.log(np.maximum(mean, 1e-12))
    out = {}
    for mu, keys, fill in ((curves["mu"], ("g2", "g3"), np.nan), (curves["mu_pair"], ("c2", "c3a", "c3b"), 0.0)):
        for k in keys:
            v = np.asarray(curves[k], dtype=np.float64)
            ok = np.isfinite(v) & (np.asarray(mu) > 0)
            out[k] = np.interp(x, np.log(np.asarray(mu)[ok]), v[ok]) if ok.any() else np.full(mean.shape, fill)
    return out


def trial_maps(movie: np.ndarray, geometry: dict, gains) -> dict:
    """The summary maps of a movie whose frames were formed as the
    geometry's trial formed them.

    Parameters
    ----------
    movie : ndarray
        ``(frames, rows, cols)``, NaN where a pixel has no data.
    geometry : dict
        ``read_geometry`` of the trial whose raster, frame lines and motion
        the movie has, on the movie's pixels.
    gains : dict or callable
        The gain curves of the movie's raw samples (``gain_curves``), or a
        function that gives the gains (``g2``, ``c2``, ``g3``, ``c3a``,
        ``c3b``) at an array of means, as ``PhotonModel.gains`` does.

    Returns
    -------
    dict
        The moments (``moments``), the gains at each pixel's mean
        (``gain_g2`` and so on), ``var_ph``, ``slow_var_ph``,
        ``fast_var_ph``, ``fast_m3_ph`` and the normalised maps
        ``var_rel``, ``slow_rel``, ``fast_rel``, ``fast_skew_rel``.
    """
    out = moments(movie)
    mu = out["mean"]
    g = gains(np.nan_to_num(mu)) if callable(gains) else gains_at(gains, np.nan_to_num(mu))
    out.update({f"gain_{k}": np.where(np.isfinite(mu), v, np.nan) for k, v in g.items()})
    with np.errstate(invalid="ignore", divide="ignore"):
        for name, key in (("var", "var"), ("slow", "slow_var"), ("fast", "fast_var")):
            ph = mu * (g["g2"] * geometry[f"{name}_q"] + 2 * g["c2"] * geometry[f"{name}_qa"])
            out[f"{key}_ph"] = ph
            out[f"{name}_rel"] = np.where(ph > 0, out[key] / ph, np.nan) - 1
        pairs = g["c3a"] * geometry["fast_q3a"] + g["c3b"] * geometry["fast_q3b"]
        ph3 = mu * (g["g3"] * geometry["fast_q3"] + 3 * pairs)
        out["fast_m3_ph"] = ph3
        ph2 = out["fast_var_ph"]
        out["fast_skew_rel"] = np.where(ph2 > 0, (out["fast_m3"] - ph3) / ph2**1.5, np.nan)
    return out
