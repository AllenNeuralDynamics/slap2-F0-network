"""The other channel's bleed-through, taken out of the activity channel before the network reads it.

In a two-colour recording a red indicator (RCaMP3, say) bleeds into the
activity channel. Its transients outlast the network's blind window, so the
network takes part of them into the baseline, and an extraction that unmixes
the channels around that baseline (GIAnT-Python's SILo with an
``unmixing_matrix``) then subtracts that part a second time.
``predict-registered --unmix_alpha A`` therefore subtracts, frame by frame,
``A`` times the other channel's excess over its level between transients
(:func:`clean`); the static level stays. No retraining is needed: the
checkpoints were trained on movies with the bleed-through and predict on movies
without it (GIAnT-Python#175).

The subtraction adds the other channel's noise, which the network then counts
in ``/sd``. SILo unmixes the raw samples and adds that noise itself, so it is
taken out of ``/sd`` again (:func:`added_variance`, :func:`deflation`); counted
twice it raises SILo's event penalty, and small events are lost.

A port of GIAnT-Python's ``numerics.unmixing`` (``preclean_activity_movie_80hz``,
``subtracted_noise_var_80hz``, ``_deflation``), which gives the reasons for
each step. It works on the imaged pixels only, for sparse fields several times
faster. The two are kept equal (``tests/test_redfree.py``): GIAnT-Python does not
import slap2-f0, and slap2-f0 does not import GIAnT.
"""

from __future__ import annotations

import warnings

import numpy as np

WINDOW_S = 20.0
"""Sliding window of the other channel's level (seconds)."""

BIN_S = 0.25
"""Time bin in which quiet moments are chosen (seconds)."""

POOL_PX, SKIP_PX = 5, 3
"""Quiet moments are chosen on the ring around a pixel: this square without the inner one."""

MIN_NEIGHBORS = 4.0
"""Fewest measured ring pixels, in units of the pixel's own samples, to choose quiet moments."""

LAG_S = 0.125
"""Distance of the frames compared for the noise (seconds): neighbouring 80 Hz frames share samples."""

MIN_COMPARISONS = 256
"""Fewest comparisons in a time block of the noise estimate."""


def _sorted_quantile(s: np.ndarray, n: np.ndarray, q: float) -> np.ndarray:
    """np.nanquantile(axis=0) of ``s``, sorted along axis 0 with its ``n`` finite values first."""
    at = q * np.maximum(n - 1, 0)
    lo = np.floor(at).astype(np.int64)
    hi = np.minimum(lo + 1, np.maximum(n - 1, 0))
    col = np.arange(s.shape[1])
    a, b = s[lo, col], s[hi, col]
    return np.where(n > 0, a + (b - a) * (at - lo), np.nan)


def _nanquantiles(x: np.ndarray, *qs: float) -> list:
    """np.nanquantile(x, q, axis=0) for each q (linear), by one sort instead of a call per column."""
    s = np.sort(x, axis=0)  # NaN last
    n = np.isfinite(x).sum(axis=0)
    return [_sorted_quantile(s, n, q) for q in qs]


def _quiet_bins(pooled: np.ndarray, passes: int = 8, z: float = 2.5) -> np.ndarray:
    """The bins of pooled traces ``(bins, pixels)`` without a transient (True), NaN where not measured."""
    quiet = np.isfinite(pooled)
    for k in range(passes):
        with np.errstate(invalid="ignore"):
            if k == 0:
                q10, q25 = _nanquantiles(pooled, 0.10, 0.25)
                sd = (q25 - q10) / (1.2815515655446004 - 0.6744897501960817)
                mid = q25 + 0.6744897501960817 * sd
            else:
                mid, = _nanquantiles(np.where(quiet, pooled, np.nan), 0.5)
                low = np.where(pooled < mid, mid - pooled, np.nan)
                sd = _nanquantiles(low, 0.5)[0] / 0.6744897501960817
            high = pooled > mid + z * np.nan_to_num(sd)
        high[1:] |= high[:-1].copy()
        new = np.isfinite(pooled) & ~high
        new = np.where(new.any(axis=0), new, quiet)  # a column without a quiet bin keeps the last round's
        if np.array_equal(new, quiet):
            break
        quiet = new
    return quiet


def _level(sec: np.ndarray, rows: np.ndarray, cols: np.ndarray, shape: tuple, good: np.ndarray,
           hz: float) -> tuple[np.ndarray, np.ndarray]:
    """The level between transients of ``sec`` ``(frames, pixels)``: the frames it is given at, and ``(k, pixels)``."""
    from scipy.ndimage import uniform_filter

    n_f, n_px = sec.shape
    nb = max(1, int(round(BIN_S * hz)))
    n_bin = max(1, n_f // nb)
    w = max(4, min(int(round(WINDOW_S / BIN_S)), n_bin))
    centers = np.unique(np.concatenate([np.arange(0, n_bin, max(1, w // 4)), [n_bin - 1]]))
    total, count = np.zeros((n_bin, n_px)), np.zeros((n_bin, n_px))
    for k in range(n_bin):
        a, b = k * nb, n_f if k == n_bin - 1 else (k + 1) * nb  # the last bin takes the rest
        block = sec[a:b][good[a:b]]
        fin = np.isfinite(block)
        total[k] = np.where(fin, block, 0.0).sum(axis=0, dtype=np.float64)
        count[k] = fin.sum(axis=0)
    mean = total.sum(axis=0) / np.maximum(count.sum(axis=0), 1.0)
    excess = total - count * mean  # relative to the pixel's own mean: a pixel missing in some bins moves nothing
    pool_n, pool_y = np.empty_like(total), np.empty_like(total)
    grid = np.zeros(shape)
    for k in range(n_bin):
        for values, out in ((count[k], pool_n), (excess[k], pool_y)):
            grid[rows, cols] = values
            ring = (uniform_filter(grid, POOL_PX, mode="constant") * POOL_PX**2
                    - uniform_filter(grid, SKIP_PX, mode="constant") * SKIP_PX**2)
            out[k] = ring[rows, cols]
    seen = pool_n > 0.5
    pooled = np.where(seen, pool_y / np.where(seen, pool_n, 1.0), np.nan)
    level = np.empty((centers.size, n_px))
    for i, c in enumerate(centers):
        lo = int(np.clip(c - w // 2, 0, max(0, n_bin - w)))  # a full window at the movie's ends too
        sl = slice(lo, min(n_bin, lo + w))
        own = count[sl].sum(axis=0)
        enough = pool_n[sl].sum(axis=0) >= MIN_NEIGHBORS * np.maximum(own, 1.0)
        quiet = np.where(enough, _quiet_bins(pooled[sl]), True)
        quiet |= ((count[sl] * quiet).sum(axis=0) == 0) & (own > 0)
        n = (count[sl] * quiet).sum(axis=0)
        level[i] = np.where(n > 0, (total[sl] * quiet).sum(axis=0) / np.maximum(n, 1.0), mean)
    return (centers + 0.5) * nb - 0.5, level


def added_variance(act: np.ndarray, sec: np.ndarray, alpha: float, good: np.ndarray, hz: float) -> np.ndarray:
    """The noise variance per frame that :func:`clean` adds to each pixel, from both channels at the
    imaged pixels ``(frames, pixels)``.

    The other channel's noise is a constant times its brightness (photon
    counts); the constant, one for the movie, comes from frames :data:`LAG_S`
    apart, without the moments when the whole field changes."""
    n_f, n_px = sec.shape
    lag = max(1, int(round(LAG_S * hz)))
    pairs = np.flatnonzero(good[lag:] & good[:-lag]) if n_f > lag else np.empty(0, np.int64)
    v = sec[good]
    fin = np.isfinite(v)
    v0 = np.where(fin, v, 0.0)
    n = fin.sum(axis=0)
    mean = np.where(n > 0, v0.sum(axis=0, dtype=np.float64) / np.maximum(n, 1), np.nan)
    seen = np.isfinite(act[good])  # the mean over the activity channel's own frames
    added = np.where(n > 0, np.where(seen, v0, 0.0).sum(axis=0, dtype=np.float64) / np.maximum(seen.sum(axis=0), 1),
                     np.nan)
    del v, v0, fin, seen
    per_count = None  # variance per unit of level, once measured
    if pairs.size:
        d = sec[pairs + lag] - sec[pairs]
        fin = np.isfinite(d)
        sq = 0.5 * np.square(np.where(fin, d, 0.0), dtype=np.float32)
        del d
        blocks = pairs // max(1, int(round(0.25 * hz)))
        n_block = int(blocks[-1]) + 1
        num = np.bincount(blocks, sq.sum(axis=1, dtype=np.float64), n_block)
        den = np.bincount(blocks, fin @ np.maximum(np.nan_to_num(mean), 0.0), n_block)
        n_cmp = np.bincount(blocks, fin.sum(axis=1), n_block).astype(np.int64)
        if np.any(den > 0):
            # blocks joined until each holds enough comparisons: with fewer, most blocks of a dim movie hold no
            # photon, and the others would stand out
            group, held = np.zeros(n_block, np.int64), 0
            for k in range(1, n_block):
                held += n_cmp[k - 1]
                group[k] = group[k - 1] + (held >= MIN_COMPARISONS)
                held *= held < MIN_COMPARISONS
            if n_cmp[group == group[-1]].sum() < MIN_COMPARISONS:  # the rest joins the block before it
                group = np.minimum(group, max(0, group[-1] - 1))
            num, den = np.bincount(group, num), np.bincount(group, den)
            pooled = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)
            still = _quiet_bins(pooled[:, None])[group[blocks], 0]
            at = pairs[still]
            pair_mean = np.where(fin[still], 0.5 * (sec[at + lag] + sec[at]), 0.0).sum(axis=0, dtype=np.float64)
            use = pair_mean > 0
            if use.any():
                ratio = sq[still].sum(axis=0, dtype=np.float64)[use] / pair_mean[use]
                m = fin[still].sum(axis=0)[use]
                # pixels measured less often than half the best one have uncertain ratios
                per_count = float(np.median(ratio[m >= 0.5 * m.max()]))
    if per_count is None and np.any(mean > 0):
        warnings.warn(f"no pixel of the other channel is measured in two frames {lag} apart: its noise is not "
                      "estimated", RuntimeWarning, stacklevel=2)
    return (float(alpha) ** 2 * (per_count or 0.0) * np.maximum(added, 0.0)).astype(np.float32)


def clean(act: np.ndarray, sec: np.ndarray, alpha: float, discard: np.ndarray, hz: float) -> np.ndarray:
    """Subtract ``alpha`` times ``sec``'s excess over its level between transients from ``act``, in place.

    Both ``(frame, row, col)``, NaN where not imaged; ``discard`` frames are
    left out of the level. Returns the noise variance this adds to each pixel
    (:func:`added_variance`), ``(row, col)``, NaN at pixels without a sample.
    """
    if act.shape != sec.shape:
        raise ValueError(f"the channels' movies differ in shape: {act.shape}, {sec.shape}")
    good = ~np.asarray(discard, bool)
    out = np.full(act.shape[1:], np.nan, np.float32)
    imaged = np.zeros(act.shape[1:], bool)
    for a in range(0, act.shape[0], 256):
        imaged |= np.isfinite(sec[a:a + 256][good[a:a + 256]]).any(axis=0)
    rows, cols = np.nonzero(imaged)
    if not rows.size:
        return out
    y, x = sec[:, rows, cols], act[:, rows, cols]
    knots, level = _level(y, rows, cols, act.shape[1:], good, hz)
    n_f = act.shape[0]
    for a in range(0, n_f, 256):
        t = np.arange(a, min(n_f, a + 256), dtype=np.float64)
        at = np.interp(t, knots, np.arange(knots.size, dtype=np.float64))
        i0 = np.minimum(at.astype(np.int64), max(0, knots.size - 2))
        i1 = np.minimum(i0 + 1, knots.size - 1)
        f = (at - i0)[:, None]
        excess = y[a:a + t.size] - ((1.0 - f) * level[i0] + f * level[i1])
        x[a:a + t.size] -= np.where(np.isfinite(excess), alpha * excess, 0.0).astype(np.float32)
    act[:, rows, cols] = x
    out[rows, cols] = added_variance(x, y, alpha, good, hz)
    return out


def deflation(mean_var: np.ndarray, added_var: np.ndarray) -> np.ndarray:
    """The factor on ``/sd`` that lowers its mean variance ``mean_var`` by ``added_var`` (0.5 to 1; 1 where
    either is not usable)."""
    var = np.asarray(added_var, np.float64)
    usable = np.isfinite(mean_var) & (mean_var > 0) & np.isfinite(var) & (var > 0)
    share = np.where(usable, var / np.where(usable, mean_var, 1.0), 0.0)
    return np.sqrt(np.clip(1.0 - share, 0.25, 1.0)).astype(np.float32)
