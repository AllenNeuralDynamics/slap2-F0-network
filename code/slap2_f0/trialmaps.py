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

COUNT_MAPS = ("n_fast", "n_blocks")
"""Valid fast-part centres and valid 64-frame blocks per pixel."""

SVD_MAPS = ("svd_var_share", "svd_w1", "svd_w2", "svd_w3")
"""Length-normalised 8-frame shared-mode weights (``weight_ph / sqrt(n_bins)``)
and their sum of squares (``sum_j w_j^2``)."""

ALL_MAPS = MAPS + COUNT_MAPS + SVD_MAPS
"""All registration summary maps that models with extended ``StatsEncoder``
inputs may request."""

SVD_COMPONENTS = 3
SVD_BIN = 8
SVD_BIN_VALID = 6
SVD_MIN_BINS = 64
SVD_RANK_TOL = 1e-6
SVD_MAX_CONDITION = 1e8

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


def _crop_box(full: np.ndarray, box: Optional[Sequence[int]]) -> np.ndarray:
    """``full`` ``(rows, cols)`` float64, or its part ``box`` (``r0, r1, c0, c1``;
    NaN beyond the grid)."""
    if box is None:
        return full.astype(np.float64)
    r0, r1, c0, c1 = box
    a0, a1, b0, b1 = max(r0, 0), min(r1, full.shape[0]), max(c0, 0), min(c1, full.shape[1])
    part = np.full((r1 - r0, c1 - c0), np.nan)
    if a0 < a1 and b0 < b1:  # a box wholly beyond the grid has nothing to copy
        part[a0 - r0:a1 - r0, b0 - c0:b1 - c0] = full[a0:a1, b0:b1]
    return part


def _svd_from_weight_ph(weight_ph: np.ndarray, n_bins: int) -> dict:
    """Length-normalised ``SVD_MAPS`` from ``weight_ph`` ``(3, rows, cols)`` and
    ``n_bins`` (``weight_ph / sqrt(max(n_bins, 1))``). Where a trial had fewer
    than three non-zero modes, higher components are 0 at pixels with a fit and
    NaN where the pixel had too few valid bins."""
    scale = np.sqrt(max(int(n_bins), 1))
    w = np.asarray(weight_ph, dtype=np.float64) / scale
    ok = np.isfinite(w[0]) if w.shape[0] else np.zeros(w.shape[1:], dtype=bool)
    modes = []
    for j in range(SVD_COMPONENTS):
        wj = w[j] if j < w.shape[0] else np.zeros(w.shape[1:], dtype=np.float64)
        modes.append(np.where(ok, np.where(np.isfinite(wj), wj, 0.0), np.nan))
    share = np.where(ok, sum(m * m for m in modes), np.nan)
    return {"svd_var_share": share, "svd_w1": modes[0], "svd_w2": modes[1], "svd_w3": modes[2]}


def read_maps(path: Union[str, Path], names: Sequence[str], channel: int = 0,
              box: Optional[Sequence[int]] = None) -> dict:
    """Maps of a statistics file (``<stem>_REGSTATS-80Hz.h5``) for one
    channel, as ``(rows, cols)`` on the registered grid, or its part
    ``box`` (``r0, r1, c0, c1``; NaN beyond the grid). Also derives
    ``SVD_MAPS`` from ``svd/weight_ph`` and ``svd/n_bins`` when requested."""
    out = {}
    svd = None
    with h5py.File(path, "r") as f:
        for name in names:
            if name in SVD_MAPS:
                if svd is None:
                    w = np.swapaxes(np.asarray(f["svd"]["weight_ph"][channel]), -1, -2)
                    n_bins = int(np.asarray(f["svd"]["n_bins"][()]))
                    svd = _svd_from_weight_ph(w, n_bins)
                out[name] = _crop_box(svd[name], box)
                continue
            full = np.asarray(f["maps"][name][channel]).T  # the file holds (cols, rows)
            out[name] = _crop_box(full, box)
    return out


def read_geometry(path: Union[str, Path], channel: int = 0, box: Optional[Sequence[int]] = None) -> dict:
    """The terms of a statistics file that depend on frame formation and
    registration only (``GEOMETRY``): each moment's photon-noise
    expectation per unit of the gains."""
    return read_maps(path, GEOMETRY, channel, box)


def read_svd_geometry(path: Union[str, Path], channel: int = 0) -> dict:
    """Optional 8-frame bin photon-noise geometry of a statistics file for
    ``shared_modes_maps``: ``q8`` (``v8 / n8`` per pixel, recovered from
    ``sigma8_ph`` and the template's mean and gains), ``spatial_factor``
    (``kappa``) and ``pair_bin_factor`` (``lam``). Empty when the statistics
    file has no ``sigma8_ph`` (synthetic test fixtures)."""
    with h5py.File(path, "r") as f:
        maps = f.get("maps")
        if maps is None or not all(k in maps for k in ("sigma8_ph", "mean", "gain_g2", "var_q", "var_qa")):
            return {}
        s8 = np.asarray(maps["sigma8_ph"][channel], dtype=np.float64).T
        mu = np.asarray(maps["mean"][channel], dtype=np.float64).T
        g2 = np.asarray(maps["gain_g2"][channel], dtype=np.float64).T
        c2 = np.asarray(maps["gain_c2"][channel], dtype=np.float64).T if "gain_c2" in maps else np.zeros_like(g2)
        vq = np.asarray(maps["var_q"][channel], dtype=np.float64).T
        vqa = np.asarray(maps["var_qa"][channel], dtype=np.float64).T
        with np.errstate(invalid="ignore", divide="ignore"):
            r = np.where(vq > 0, vqa / vq, 0.0)
            den = mu * (g2 + 2.0 * c2 * r)
            q8 = np.where((den > 0) & np.isfinite(s8), (s8 ** 2) / den, np.nan)
        kappa = float(f.attrs.get("spatial_factor", 1.0))
        lam = float(f.attrs.get("pair_bin_factor", 0.0))
        return {"q8": q8,
                "spatial_factor": kappa if np.isfinite(kappa) else 1.0,
                "pair_bin_factor": lam if np.isfinite(lam) else 0.0}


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


def _bin_members(idx: np.ndarray, shape: tuple) -> np.ndarray:
    """``(n_space, 4)`` compact positions of every 2 x 2 spatial bin whose four
    pixels are all in ``idx``, matching ``registration/stats/svd.py``."""
    h, w = shape
    h2, w2 = h // 2, w // 2
    if h2 == 0 or w2 == 0 or idx.size == 0:
        return np.zeros((0, 4), dtype=np.int64)
    pos = np.full(h * w, -1, dtype=np.int64)
    pos[idx] = np.arange(idx.size)
    grid = pos.reshape(h, w)[: 2 * h2, : 2 * w2]
    four = grid.reshape(h2, 2, w2, 2).transpose(0, 2, 1, 3).reshape(-1, 4)
    return four[(four >= 0).all(1)]


def _svd_components(y: np.ndarray, k: int) -> tuple:
    """Top ``k`` signed left singular vectors and singular values of ``y``
    ``(n_bins, n_space)``, matching ``registration/stats/svd.py``."""
    tall = y.shape[0] > y.shape[1]
    gram = y.T @ y if tall else y @ y.T
    evals, evecs = np.linalg.eigh(gram)
    order = np.argsort(evals)[::-1][: min(k, evals.size)]
    s = np.sqrt(np.maximum(evals[order], 0.0))
    keep = s > (s[0] if s.size else 0.0) * SVD_RANK_TOL
    s, u = s[keep], evecs[:, order[keep]]
    if tall:
        u = (y @ u) / s
    sign = np.sign((y.T @ u).sum(0))
    sign[sign == 0] = 1
    return u * sign, s


def _regression_weights(y: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Least-squares coefficients of ``u`` ``(n_bins, k)`` (with an intercept)
    for every pixel's 8-frame bin means ``y`` ``(n_bins, n_px)``."""
    nb, k = u.shape
    out = np.full((y.shape[1], k), np.nan)
    if k == 0 or not np.isfinite(u).all():
        return out
    d = np.concatenate([np.ones((nb, 1)), u], 1)
    m = np.isfinite(y).astype(np.float64)
    prod = (d[:, :, None] * d[:, None, :]).reshape(nb, -1)
    gram = (m.T @ prod).reshape(-1, k + 1, k + 1)
    rhs = np.where(m > 0, y, 0.0).T @ d
    ok = m.sum(0) >= SVD_MIN_BINS
    if ok.any():
        sv = np.linalg.svd(gram[ok], compute_uv=False)
        ok[ok] = sv[:, -1] > sv[:, 0] / SVD_MAX_CONDITION
    if ok.any():
        sol = np.linalg.solve(gram[ok], rhs[ok][:, :, None])[:, :, 0]
        out[ok] = sol[:, 1:]
    return out


def shared_modes_maps(movie: np.ndarray, mu: np.ndarray, g: dict, geometry: dict,
                      svd_geometry: Optional[dict] = None) -> dict:
    """Length-normalised shared-mode maps (``SVD_MAPS``) of a movie
    ``(frames, rows, cols)``, matching GIAnT-Python's
    ``registration/stats/svd.py`` divided by ``sqrt(n_bins)``."""
    movie = np.asarray(movie)
    n_t, h, w = movie.shape
    n_bins = n_t // SVD_BIN
    empty = {k: np.full((h, w), np.nan) for k in SVD_MAPS}
    if n_bins < SVD_MIN_BINS:
        return empty
    part = movie[: n_bins * SVD_BIN].reshape(n_bins, SVD_BIN, h * w)
    valid = np.isfinite(part)
    cnt = valid.sum(1)
    has_bin = cnt >= SVD_BIN_VALID
    with np.errstate(invalid="ignore", divide="ignore"):
        bins = np.where(has_bin, np.where(valid, part, 0.0).astype(np.float64).sum(1) / np.maximum(cnt, 1), np.nan)
    mu_flat = np.asarray(mu, dtype=np.float64).ravel()
    idx = np.flatnonzero(has_bin.any(0) & np.isfinite(mu_flat) & (mu_flat > 0))
    if idx.size == 0:
        return empty
    full = bins[:, idx]
    g2 = np.asarray(g["g2"], dtype=np.float64).ravel()[idx]
    c2 = np.asarray(g["c2"], dtype=np.float64).ravel()[idx]
    vq = np.asarray(geometry["var_q"], dtype=np.float64).ravel()[idx]
    vqa = np.asarray(geometry["var_qa"], dtype=np.float64).ravel()[idx]
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(vq > 0, vqa / vq, 0.0)
        if svd_geometry and "q8" in svd_geometry:
            q8 = np.asarray(svd_geometry["q8"], dtype=np.float64).ravel()[idx]
            kappa = float(svd_geometry.get("spatial_factor", 1.0))
            lam = float(svd_geometry.get("pair_bin_factor", 0.0))
        else:
            inv_c = np.where(cnt[:, idx] >= SVD_BIN_VALID, 1.0 / np.maximum(cnt[:, idx], 1), np.nan)
            q8 = np.nanmean(inv_c, axis=0)
            kappa, lam = 1.0, 0.0
        mu_i = mu_flat[idx]
        sigma8 = np.sqrt(np.maximum(mu_i * q8 * (g2 + 2.0 * c2 * r), 0.0))
        sigma8 = np.where(q8 > 0, sigma8, np.nan)
        bin_var = np.where(q8 > 0, mu_i * q8 * (g2 * kappa + 2.0 * c2 * lam), np.nan)
    members = _bin_members(idx, (h, w))
    if members.shape[0] < SVD_COMPONENTS or n_bins <= SVD_COMPONENTS:
        return empty
    b = full[:, members].mean(-1)
    with np.errstate(invalid="ignore"):
        sd = np.sqrt(bin_var[members].sum(-1) / 16.0)
    use = np.isfinite(b).all(0) & np.isfinite(sd) & (sd > 0)
    if use.sum() < SVD_COMPONENTS:
        return empty
    y = (b[:, use] - b[:, use].mean(0)) / sd[use]
    u, s = _svd_components(y, SVD_COMPONENTS)
    if s.size == 0:
        return empty
    wts = _regression_weights(full, u)
    dense = np.full((SVD_COMPONENTS, h * w), np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        dense[: s.size, idx] = (wts / sigma8[:, None]).T
    return _svd_from_weight_ph(dense.reshape(SVD_COMPONENTS, h, w), n_bins)


def trial_maps(movie: np.ndarray, geometry: dict, gains, svd_geometry: Optional[dict] = None,
               names: Optional[Sequence[str]] = None) -> dict:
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
    svd_geometry : dict, optional
        ``read_svd_geometry`` of the template trial on the movie's pixels
        (without it, frames in each 8-frame bin are treated as unshared).
    names : sequence of str, optional
        Map names requested by the caller; when given without any entry of
        ``SVD_MAPS``, ``shared_modes_maps`` is skipped.

    Returns
    -------
    dict
        The moments (``moments``), the gains at each pixel's mean
        (``gain_g2`` and so on), ``var_ph``, ``slow_var_ph``,
        ``fast_var_ph``, ``fast_m3_ph``, the normalised maps ``var_rel``,
        ``slow_rel``, ``fast_rel``, ``fast_skew_rel``, and (when requested
        or ``names`` is None) the shared-mode maps ``SVD_MAPS``.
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
    if names is None or any(k in SVD_MAPS for k in names):
        out.update(shared_modes_maps(movie, mu, g, geometry, svd_geometry))
    return out
