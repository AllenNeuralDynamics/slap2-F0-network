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
  template's statistics file (``read_geometry``); the gains ``g2``, ``c2``,
  ``g3``, ``c3a``, ``c3b`` at the pixel's mean are those of the photon
  model that drew the samples (``PhotonModel.gains``), where registration
  measures them on the recording;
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
            part[a0 - r0:a1 - r0, b0 - c0:b1 - c0] = full[a0:a1, b0:b1]
            out[name] = part
    return out


def read_geometry(path: Union[str, Path], channel: int = 0, box: Optional[Sequence[int]] = None) -> dict:
    """The terms of a statistics file that depend on frame formation and
    registration only (``GEOMETRY``): each moment's photon-noise
    expectation per unit of the gains."""
    return read_maps(path, GEOMETRY, channel, box)


def trial_maps(movie: np.ndarray, geometry: dict, model) -> dict:
    """The summary maps of a movie whose frames were formed as the
    geometry's trial formed them.

    Parameters
    ----------
    movie : ndarray
        ``(frames, rows, cols)``, NaN where a pixel has no data.
    geometry : dict
        ``read_geometry`` of the trial whose raster, frame lines and motion
        the movie has, on the movie's pixels.
    model : PhotonModel
        The photon events that the movie's samples were drawn from (its
        ``gains``).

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
    g = model.gains(np.nan_to_num(mu))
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
