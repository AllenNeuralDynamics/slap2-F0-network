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


MOMENTS = ("n_valid", "mean", "var", "zero_share", "n_blocks", "slow_var", "n_fast", "fast_var", "fast_m3")
"""What ``moments`` gives."""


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
    some = valid.any(0)
    if some.mean() < 0.9:  # only the pixels with data: most of a window's may have none
        part = moments(movie[:, some][:, :, None]) if some.any() else {}
        out = {}
        for k in MOMENTS:
            out[k] = np.zeros(some.shape, np.int64) if k.startswith("n_") else np.full(some.shape, np.nan)
            if part:
                out[k][some] = part[k][:, 0]
        return out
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
    ``SVD_MAPS`` from ``svd/weight_ph`` and ``svd/n_bins`` when requested,
    the session's maps for names ``sess_<map>`` (``sessionmaps``), the
    other trials' for names ``others_<map>`` (``othertrials``), the
    response to depth for ``depth_rel`` and ``depth_n`` (``depthimage``)
    and to synchronous activity for ``sync_rel`` (``synchrony``)."""
    out = {}
    depth = [n for n in names if n.startswith("depth_")]
    if depth:  # how each pixel changes with depth (depthimage), on this trial's grid
        from .depthimage import depth_maps

        for k, v in depth_maps(path, depth, channel).items():
            out[k] = _crop_box(v, box)
        names = [n for n in names if not n.startswith("depth_")]
    sync = [n for n in names if n.startswith("sync_")]
    if sync:  # how far each pixel follows synchronous activity (synchrony), on this trial's grid
        from .synchrony import sync_maps

        for k, v in sync_maps(path, sync, channel).items():
            out[k] = _crop_box(v, box)
        names = [n for n in names if not n.startswith("sync_")]
    others = [n for n in names if n.startswith("others_")]
    if others:  # what the recording's other trials say (othertrials), on this trial's grid
        from .othertrials import others_maps

        for k, v in others_maps(path, others, channel).items():
            out[k] = _crop_box(v, box)
        names = [n for n in names if not n.startswith("others_")]
    session = [n for n in names if n.startswith("sess_")]
    if session:  # the session's maps (sessionmaps), on this trial's grid
        from .sessionmaps import session_maps

        for k, v in session_maps(path, session, channel).items():
            out[k] = _crop_box(v, box)
        names = [n for n in names if not n.startswith("sess_")]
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
    ``shared_modes_maps``: ``v8_q`` (``v8 / n8``) and ``v8_qa``
    (``(v8q + r * v8l) / n8``), plus ``spatial_factor`` (``kappa``) and
    ``pair_bin_factor`` (``lam``). Empty when the file does not store
    separate 8-frame own and pair maps."""
    with h5py.File(path, "r") as f:
        maps = f.get("maps")
        if maps is None or not all(k in maps for k in ("v8_q", "v8_qa")):
            return {}
        v8_q = np.asarray(maps["v8_q"][channel], dtype=np.float64).T
        v8_qa = np.asarray(maps["v8_qa"][channel], dtype=np.float64).T
        kappa = float(f.attrs.get("spatial_factor", 1.0))
        lam = float(f.attrs.get("pair_bin_factor", 0.0))
        return {"v8_q": v8_q, "v8_qa": v8_qa,
                "spatial_factor": kappa if np.isfinite(kappa) else 1.0,
                "pair_bin_factor": lam if np.isfinite(lam) else 0.0}


def stored_svd_geometry(path: Union[str, Path], channel: int = 0, gains: Optional[dict] = None) -> dict:
    """``read_svd_geometry``, or for a file without the separate maps the same terms from its photon SD of an
    8-frame mean: ``v8_q = sigma8_ph^2 / (mean (g2 + 2 c2 r))`` and ``v8_qa = r v8_q``, ``r = var_qa / var_q``
    (as ``shared_modes_from_bins`` takes it). ``gains`` ``{"g2", "c2"}`` at the file's mean (default: the file's
    own ``gain_g2`` and ``gain_c2``). Empty when the file has neither."""
    geo = read_svd_geometry(path, channel)
    if geo:
        return geo
    names = ("sigma8_ph", "mean", "var_q", "var_qa") + (("gain_g2", "gain_c2") if gains is None else ())
    with h5py.File(path, "r") as f:
        if not all(k in f["maps"] for k in names):
            return {}
        kappa, lam = float(f.attrs.get("spatial_factor", 1.0)), float(f.attrs.get("pair_bin_factor", 0.0))
    m = read_maps(path, names, channel)
    g2, c2 = (m["gain_g2"], m["gain_c2"]) if gains is None else (gains["g2"], gains["c2"])
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(m["var_q"] > 0, m["var_qa"] / m["var_q"], 0.0)
        v8 = m["sigma8_ph"] ** 2 / (m["mean"] * (g2 + 2 * c2 * r))
    return {"v8_q": v8, "v8_qa": r * v8, "spatial_factor": kappa if np.isfinite(kappa) else 1.0,
            "pair_bin_factor": lam if np.isfinite(lam) else 0.0}


_CORNERS = ((0, 0), (0, 1), (1, 0), (1, 1))


def svd_geometry_from_engine(eng, valid_mask: np.ndarray, chunk_bins: int = 8) -> dict:
    """Exact 8-frame own (``v8_q = v8 / n8``) and pair
    (``v8_qa = (v8q + r * v8l) / n8``) variance terms, ``spatial_factor`` and
    ``pair_bin_factor`` of a ``rawsim.FrameEngine`` and either a 3-D
    ``(frames, rows, cols)`` or 2-D ``(rows, cols)`` bool ``valid_mask``,
    matching GIAnT-Python's ``registration/stats/geometry.py``,
    ``accumulate.py`` and ``maps.py`` without allocating a full-FOV movie."""
    valid_mask = np.asarray(valid_mask, dtype=bool)
    mask_2d = valid_mask.ndim == 2
    if mask_2d:
        n_t = int(eng.shape[0])
        h, w = valid_mask.shape
    else:
        n_t, h, w = valid_mask.shape
    n_bins = n_t // SVD_BIN
    if n_bins == 0 or eng.slots.size == 0:
        return {}
    n_own = eng.slots.size
    nxt = eng.photon_next[:n_own]
    ok_p = (nxt >= 0) & (nxt < n_own)
    dr_p = eng.photon_row[nxt[ok_p]] - eng.photon_row[:n_own][ok_p]
    dc_p = eng.photon_col[nxt[ok_p]] - eng.photon_col[:n_own][ok_p]
    near = (np.abs(dr_p) <= 1) & (np.abs(dc_p) <= 1) & ((dr_p != 0) | (dc_p != 0))
    pi = {}
    if near.any():
        dirs, cnts = np.unique(np.stack([dr_p[near], dc_p[near]], 1), axis=0, return_counts=True)
        pi = {(int(d[0]), int(d[1])): float(c) / n_own for d, c in zip(dirs, cnts)}
    if eng.moved.any():
        fr = eng._frac[eng.moved, 0].astype(np.float64)
        fc = eng._frac[eng.moved, 1].astype(np.float64)
        qr, qc = (1 - fr) ** 2 + fr ** 2, (1 - fc) ** 2 + fc ** 2
        ar, ac = (1 - fr) ** 2 + 1 + fr ** 2, (1 - fc) ** 2 + 1 + fc ** 2
        kappa = float(np.mean((1 + fr * (1 - fr) / qr) * (1 + fc * (1 - fc) / qc)))
        lam_v = np.zeros_like(qr)
        for (rd, cd), sh in pi.items():
            lam_v += sh * (ar if rd == 0 else 1.0) * (ac if cd == 0 else 1.0) / (4.0 * qr * qc)
        lam = float(np.mean(lam_v))
    else:
        kappa, lam = 1.0, 0.0

    n_raw = eng._pixel_flat.size
    raw_w = eng.raw_shape[1]
    raw_r, raw_c = divmod(eng._pixel_flat, raw_w)
    f2 = np.zeros((n_raw, n_t), dtype=np.float32)
    fq: dict = {}
    k_max = eng._weight.shape[2]
    t_used = n_bins * SVD_BIN
    lag_ts = {lag: np.flatnonzero((np.arange(t_used - lag) // SVD_BIN)
                                  == ((np.arange(t_used - lag) + lag) // SVD_BIN))
              for lag in range(1, min(SVD_BIN, t_used))}
    fl = {lag: np.zeros((n_raw, ts.size), dtype=np.float32) for lag, ts in lag_ts.items() if ts.size}

    for a, (s0_i, s1_i) in enumerate(zip(eng._runs[:-1], eng._runs[1:])):
        cmin = eng._cycle[a, :, 0]
        slot_nxt = eng.photon_next[s0_i:s1_i]
        has_nxt = (slot_nxt >= s0_i) & (slot_nxt < s1_i)
        rel_nxt = np.where(has_nxt, slot_nxt - s0_i, 0)
        for frames, weight, dest in eng._land[a]:
            at = dest >= 0
            if not at.any():
                continue
            w_sub = weight.astype(np.float64)
            w2 = (w_sub ** 2).sum(1).astype(np.float32)
            if frames is None:
                np.add.at(f2, dest[at], w2[None, :])
            else:
                np.add.at(f2, (dest[at][:, None], frames[None, :]), w2[None, :])
            if has_nxt.any():
                both = has_nxt & at & (dest[rel_nxt] >= 0)
                if both.any():
                    d1, d2 = dest[both], dest[rel_nxt[both]]
                    dd = np.stack([raw_r[d2] - raw_r[d1], raw_c[d2] - raw_c[d1]], 1)
                    ok_d = (np.abs(dd) <= 1).all(1)
                    for idx_d in np.flatnonzero(ok_d):
                        key = (int(dd[idx_d, 0]), int(dd[idx_d, 1]))
                        arr = fq.get(key)
                        if arr is None:
                            arr = fq[key] = np.zeros((n_raw, n_t), dtype=np.float32)
                        if frames is None:
                            arr[d1[idx_d]] += w2
                        else:
                            arr[d1[idx_d], frames] += w2
            if fl:
                w_full = w_sub if frames is None else np.zeros((n_t, k_max), dtype=np.float64)
                if frames is not None:
                    w_full[frames] = w_sub
                for lag, arr_l in fl.items():
                    ts = lag_ts[lag]
                    shift = cmin[ts + lag] - cmin[ts]
                    kk = np.arange(k_max)[None, :] - shift[:, None]
                    wb = np.where((kk >= 0) & (kk < k_max),
                                  np.take_along_axis(w_full[ts + lag], np.clip(kk, 0, k_max - 1), 1), 0.0)
                    wl = (w_full[ts] * wb).sum(1).astype(np.float32)
                    np.add.at(arr_l, dest[at], wl[None, :])

    vidx = np.flatnonzero((valid_mask if mask_2d else valid_mask.any(0)).ravel())
    if vidx.size == 0:
        nan_m = np.full((h, w), np.nan)
        return {"v8_q": nan_m, "v8_qa": nan_m.copy(), "spatial_factor": kappa, "pair_bin_factor": lam}
    vr, vc = divmod(vidx, w)
    n_px = vidx.size
    r0_box, _, c0_box, _ = eng.box
    raw_h = eng.raw_shape[0]
    group_of = {}
    for g_key, g_frames in eng._group:
        for tf in g_frames:
            group_of[int(tf)] = g_key

    corner_delta = {}
    for key in fq:
        pairs = []
        for k1, (ar1, ac1) in enumerate(_CORNERS):
            ar2, ac2 = ar1 + key[0], ac1 + key[1]
            if 0 <= ar2 <= 1 and 0 <= ac2 <= 1:
                pairs.append((k1, 2 * ar2 + ac2))
        if pairs:
            corner_delta[key] = pairs

    s0_acc = np.zeros(n_px, dtype=np.float64)
    sq_acc = np.zeros(n_px, dtype=np.float64)
    v8_acc = np.zeros(n_px, dtype=np.float64)
    v8l_acc = np.zeros(n_px, dtype=np.float64)
    v8q_acc = np.zeros(n_px, dtype=np.float64)
    n8_acc = np.zeros(n_px, dtype=np.float64)

    lag_pos = {}
    for lag, ts in lag_ts.items():
        if lag in fl:
            mp = np.full(t_used, -1, dtype=np.int64)
            mp[ts] = np.arange(ts.size)
            lag_pos[lag] = mp

    chunk_bins = max(1, int(chunk_bins))
    for b0 in range(0, n_bins, chunk_bins):
        b1 = min(b0 + chunk_bins, n_bins)
        nb_c = b1 - b0
        f0, f1 = b0 * SVD_BIN, b1 * SVD_BIN
        clen = f1 - f0
        k_idx = np.full((4, clen, n_px), -1, dtype=np.int32)
        alpha = np.zeros((4, clen, n_px), dtype=np.float32)
        for tl in range(clen):
            tf = f0 + tl
            if tf not in group_of:
                continue
            ok_px = np.ones(n_px, dtype=bool) if mask_2d else valid_mask[tf, vr, vc]
            if not ok_px.any():
                continue
            lo_r, lo_c, step_r, step_c = group_of[tf]
            fr_t = float(eng._frac[tf, 0])
            fc_t = float(eng._frac[tf, 1])
            coefs = ((1 - fc_t) * (1 - fr_t), fc_t * (1 - fr_t), (1 - fc_t) * fr_t, fc_t * fr_t)
            base_r = r0_box - eng.margin + lo_r - eng.raw_r0 + vr
            base_c = c0_box - eng.margin + lo_c - eng.raw_c0 + vc
            offs = ((0, 0), (0, step_c), (step_r, 0), (step_r, step_c))
            ks, f1s = [], []
            all_ok = ok_px.copy()
            for (dr_o, dc_o) in offs:
                rr, cc = base_r + dr_o, base_c + dc_o
                in_raw = (rr >= 0) & (rr < raw_h) & (cc >= 0) & (cc < raw_w)
                ki = np.where(in_raw, eng._lookup[np.where(in_raw, rr * raw_w + cc, 0)], -1)
                valid_k = in_raw & (ki >= 0)
                f1_v = np.where(valid_k, eng.freshness[np.maximum(ki, 0), tf], 0.0)
                all_ok &= valid_k & (f1_v > 0)
                ks.append(ki)
                f1s.append(f1_v)
            if not all_ok.any():
                continue
            den = sum(c_w * f1_v for c_w, f1_v in zip(coefs, f1s))
            all_ok &= den > 0
            inv_d = np.where(all_ok, 1.0 / np.maximum(den, 1e-30), 0.0)
            for ab in range(4):
                k_idx[ab, tl] = np.where(all_ok, ks[ab], -1)
                alpha[ab, tl] = coefs[ab] * inv_d

        t_arange = np.arange(f0, f1)[:, None]
        a2_own = np.zeros((clen, n_px), dtype=np.float64)
        for ab in range(4):
            valid_a = k_idx[ab] >= 0
            a2_own += np.where(valid_a, (alpha[ab] ** 2) * f2[np.maximum(k_idx[ab], 0), t_arange], 0.0)
        qa2 = np.zeros((clen, n_px), dtype=np.float64)
        for key, pairs in corner_delta.items():
            fq_k = fq[key]
            for ab1, ab2 in pairs:
                valid_q = (k_idx[ab1] >= 0) & (k_idx[ab2] >= 0)
                qa2 += np.where(valid_q, alpha[ab1] * alpha[ab2] * fq_k[np.maximum(k_idx[ab1], 0), t_arange], 0.0)

        s0_acc += a2_own.sum(0)
        sq_acc += qa2.sum(0)

        ok_b = (k_idx[0] >= 0).reshape(nb_c, SVD_BIN, n_px) if mask_2d else valid_mask[f0:f1, vr, vc].reshape(nb_c, SVD_BIN, n_px)
        cnt_b = ok_b.sum(1)
        use_b = cnt_b >= SVD_BIN_VALID
        g_b = a2_own.reshape(nb_c, SVD_BIN, n_px).sum(1)
        qa_b = qa2.reshape(nb_c, SVD_BIN, n_px).sum(1)
        lag_b = np.zeros((nb_c, n_px), dtype=np.float64)
        if lag_pos:
            k_b = k_idx.reshape(4, nb_c, SVD_BIN, n_px)
            al_b = alpha.reshape(4, nb_c, SVD_BIN, n_px)
            b_idx = np.arange(b0, b1)
            for u in range(SVD_BIN):
                for v in range(u + 1, SVD_BIN):
                    lag = v - u
                    if lag not in lag_pos:
                        continue
                    pos_u = lag_pos[lag][b_idx * SVD_BIN + u][:, None]
                    fl_l = fl[lag]
                    for ab1 in range(4):
                        k1 = k_b[ab1, :, u]
                        for ab2 in range(4):
                            same = (k1 >= 0) & (k1 == k_b[ab2, :, v])
                            if same.any():
                                lag_b += 2.0 * np.where(
                                    same,
                                    al_b[ab1, :, u] * al_b[ab2, :, v] * fl_l[np.maximum(k1, 0), pos_u],
                                    0.0,
                                )
        n2 = np.maximum(cnt_b, 1) ** 2
        v8_acc += np.where(use_b, (g_b + lag_b) / n2, 0.0).sum(0)
        v8l_acc += np.where(use_b, lag_b / n2, 0.0).sum(0)
        v8q_acc += np.where(use_b, qa_b / n2, 0.0).sum(0)
        n8_acc += use_b.sum(0)

    # Include any trailing partial-bin frames in s0 and sq so r matches accumulate.py
    if t_used < n_t:
        for tf in range(t_used, n_t):
            if tf not in group_of:
                continue
            ok_px = np.ones(n_px, dtype=bool) if mask_2d else valid_mask[tf, vr, vc]
            if not ok_px.any():
                continue
            lo_r, lo_c, step_r, step_c = group_of[tf]
            fr_t, fc_t = float(eng._frac[tf, 0]), float(eng._frac[tf, 1])
            coefs = ((1 - fc_t) * (1 - fr_t), fc_t * (1 - fr_t), (1 - fc_t) * fr_t, fc_t * fr_t)
            base_r = r0_box - eng.margin + lo_r - eng.raw_r0 + vr
            base_c = c0_box - eng.margin + lo_c - eng.raw_c0 + vc
            offs = ((0, 0), (0, step_c), (step_r, 0), (step_r, step_c))
            ks, f1s = [], []
            all_ok = ok_px.copy()
            for (dr_o, dc_o) in offs:
                rr, cc = base_r + dr_o, base_c + dc_o
                in_raw = (rr >= 0) & (rr < raw_h) & (cc >= 0) & (cc < raw_w)
                ki = np.where(in_raw, eng._lookup[np.where(in_raw, rr * raw_w + cc, 0)], -1)
                valid_k = in_raw & (ki >= 0)
                f1_v = np.where(valid_k, eng.freshness[np.maximum(ki, 0), tf], 0.0)
                all_ok &= valid_k & (f1_v > 0)
                ks.append(ki)
                f1s.append(f1_v)
            den = sum(c_w * f1_v for c_w, f1_v in zip(coefs, f1s))
            all_ok &= den > 0
            inv_d = np.where(all_ok, 1.0 / np.maximum(den, 1e-30), 0.0)
            al_t = [coefs[ab] * inv_d for ab in range(4)]
            kt_t = [np.where(all_ok, ks[ab], -1) for ab in range(4)]
            for ab in range(4):
                s0_acc += np.where(kt_t[ab] >= 0, (al_t[ab] ** 2) * f2[np.maximum(kt_t[ab], 0), tf], 0.0)
            for key, pairs in corner_delta.items():
                fq_k = fq[key]
                for ab1, ab2 in pairs:
                    vq_t = (kt_t[ab1] >= 0) & (kt_t[ab2] >= 0)
                    sq_acc += np.where(vq_t, al_t[ab1] * al_t[ab2] * fq_k[np.maximum(kt_t[ab1], 0), tf], 0.0)

    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(s0_acc > 0, sq_acc / s0_acc, 0.0)
        v8_q_c = np.where(n8_acc > 0, v8_acc / n8_acc, np.nan)
        v8_qa_c = np.where(n8_acc > 0, (v8q_acc + r * v8l_acc) / n8_acc, np.nan)
    v8_q = np.full(h * w, np.nan)
    v8_qa = np.full(h * w, np.nan)
    v8_q[vidx] = v8_q_c
    v8_qa[vidx] = v8_qa_c
    return {"v8_q": v8_q.reshape(h, w), "v8_qa": v8_qa.reshape(h, w),
            "spatial_factor": kappa, "pair_bin_factor": lam}


N_BINS = 16
"""Brightness groups of a gain curve (equal numbers of slots)."""


def _groups(order: np.ndarray, n_bins: int):
    """``order`` split into ``n_bins`` groups of equal size."""
    return [g for g in np.array_split(order, min(n_bins, max(order.size, 1))) if g.size]


def gain_curves(samples: np.ndarray, slot_next: Optional[np.ndarray] = None, n_bins: int = N_BINS,
                chunk: int = 64) -> dict:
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
        d2 = d * d
        sums[a:a + chunk] = np.stack([x[:, 1:-1].sum(1), d2.sum(1), (d2 * d).sum(1)], 1)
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
        ab = da * db
        pair[a:a + chunk] = np.stack([xa[:, 1:-1].sum(1) + xb[:, 1:-1].sum(1), ab.sum(1), (da * ab).sum(1),
                                      (ab * db).sum(1)], 1)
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


def _regression_weights(y: np.ndarray, u: np.ndarray, col_chunk: int = 32768) -> np.ndarray:
    """Least-squares coefficients of ``u`` ``(n_bins, k)`` (with an intercept)
    for every pixel's 8-frame bin means ``y`` ``(n_bins, n_px)``, evaluated in
    column chunks to avoid full-field float64 copies."""
    nb, k = u.shape
    n_px = y.shape[1]
    out = np.full((n_px, k), np.nan)
    if k == 0 or not np.isfinite(u).all():
        return out
    d = np.concatenate([np.ones((nb, 1)), u], 1)
    prod = (d[:, :, None] * d[:, None, :]).reshape(nb, -1)
    for c0 in range(0, n_px, col_chunk):
        c1 = min(n_px, c0 + col_chunk)
        yc = y[:, c0:c1].astype(np.float64, copy=False)
        m = np.isfinite(yc).astype(np.float64)
        gram = (m.T @ prod).reshape(-1, k + 1, k + 1)
        rhs = np.where(m > 0, yc, 0.0).T @ d
        ok = m.sum(0) >= SVD_MIN_BINS
        if ok.any():
            sv = np.linalg.svd(gram[ok], compute_uv=False)
            ok[ok] = sv[:, -1] > sv[:, 0] / SVD_MAX_CONDITION
        if ok.any():
            sol = np.linalg.solve(gram[ok], rhs[ok][:, :, None])[:, :, 0]
            out_c = np.full((c1 - c0, k), np.nan)
            out_c[ok] = sol[:, 1:]
            out[c0:c1] = out_c
    return out


def shared_modes_from_bins(bins: np.ndarray, cnt: Optional[np.ndarray], mu: np.ndarray, g: dict, geometry: dict,
                           svd_geometry: Optional[dict] = None) -> dict:
    """Length-normalised shared-mode maps (``SVD_MAPS``) from 8-frame bin means
    ``bins`` ``(n_bins, rows * cols)`` and frame mean ``mu`` ``(rows, cols)``."""
    h, w = mu.shape
    n_bins = bins.shape[0]
    empty = {k: np.full((h, w), np.nan) for k in SVD_MAPS}
    if n_bins < SVD_MIN_BINS:
        return empty
    has_bin = np.isfinite(bins)
    mu_flat = np.asarray(mu, dtype=np.float64).ravel()
    idx = np.flatnonzero(has_bin.any(0) & np.isfinite(mu_flat) & (mu_flat > 0))
    if idx.size == 0:
        return empty
    full = bins[:, idx]  # keep original dtype (float32 from register_8bins) to bound RAM
    g2 = np.asarray(g["g2"], dtype=np.float64).ravel()[idx]
    c2 = np.asarray(g["c2"], dtype=np.float64).ravel()[idx]
    vq = np.asarray(geometry["var_q"], dtype=np.float64).ravel()[idx]
    vqa = np.asarray(geometry["var_qa"], dtype=np.float64).ravel()[idx]
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(vq > 0, vqa / vq, 0.0)
        if svd_geometry and "v8_q" in svd_geometry and "v8_qa" in svd_geometry:
            v8_q = np.asarray(svd_geometry["v8_q"], dtype=np.float64).ravel()[idx]
            v8_qa = np.asarray(svd_geometry["v8_qa"], dtype=np.float64).ravel()[idx]
            kappa = float(svd_geometry.get("spatial_factor", 1.0))
            lam = float(svd_geometry.get("pair_bin_factor", 0.0))
        else:
            c_sub = cnt[:, idx] if cnt is not None else np.where(np.isfinite(full), SVD_BIN, 0)
            inv_c = np.where(c_sub >= SVD_BIN_VALID, 1.0 / np.maximum(c_sub, 1), np.nan)
            v8_q = np.nanmean(inv_c, axis=0)
            v8_qa = r * v8_q
            kappa, lam = 1.0, 0.0
        mu_i = mu_flat[idx]
        sigma8 = np.sqrt(np.maximum(mu_i * (g2 * v8_q + 2.0 * c2 * v8_qa), 0.0))
        sigma8 = np.where(v8_q > 0, sigma8, np.nan)
        bin_var = np.where(v8_q > 0, mu_i * v8_q * (g2 * kappa + 2.0 * c2 * lam), np.nan)
    members = _bin_members(idx, (h, w))
    if members.shape[0] < SVD_COMPONENTS or n_bins <= SVD_COMPONENTS:
        return empty
    n_sp = members.shape[0]
    b = np.empty((n_bins, n_sp), dtype=np.float64)
    for m0 in range(0, n_sp, 8192):
        m1 = min(n_sp, m0 + 8192)
        b[:, m0:m1] = full[:, members[m0:m1]].mean(-1, dtype=np.float64)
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


def shared_modes_maps(movie: np.ndarray, mu: np.ndarray, g: dict, geometry: dict,
                      svd_geometry: Optional[dict] = None) -> dict:
    """Length-normalised shared-mode maps (``SVD_MAPS``) of a movie
    ``(frames, rows, cols)``, matching GIAnT-Python's
    ``registration/stats/svd.py`` divided by ``sqrt(n_bins)``."""
    movie = np.asarray(movie)
    n_t, h, w = movie.shape
    n_bins = n_t // SVD_BIN
    if n_bins < SVD_MIN_BINS:
        return {k: np.full((h, w), np.nan) for k in SVD_MAPS}
    part = movie[: n_bins * SVD_BIN].reshape(n_bins, SVD_BIN, h * w)
    valid = np.isfinite(part)
    cnt = valid.sum(1)
    has_bin = cnt >= SVD_BIN_VALID
    with np.errstate(invalid="ignore", divide="ignore"):
        bins = np.where(has_bin, np.where(valid, part, 0.0).astype(np.float64).sum(1) / np.maximum(cnt, 1), np.nan)
    return shared_modes_from_bins(bins, cnt, mu, g, geometry, svd_geometry)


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
