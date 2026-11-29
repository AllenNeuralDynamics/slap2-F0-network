"""Registered frames from raw SLAP2 samples, with a real trial's geometry.

SLAP2 samples every raster pixel at its own times, a few times per cycle of
``P`` lines, and forms a frame at a reference line ``t`` as each raw pixel's
weighted mean of its samples within ``reach`` lines, with weights
``exp(-|t - line| / dt)``. Registration then resamples the raw pixels by the
frame's rigid shift, bilinear over four raw pixels, each weighted by its
summed sample weights (its freshness). A registered frame is therefore
linear in the raw samples, and the map is fixed by the raster's layout, the
frame lines and the frames' motion. GIAnT-Python writes these per trial
(``giant export-f0-layout``, ``<stem>_F0LAYOUT.h5``); ``read_layout`` reads
the file and ``FrameEngine`` applies the map.

The simulator uses it to give simulated photon noise each pixel's own
sampling: it draws raw samples for the slots under a window and forms the
window's frames from them. Because the map is linear, the same engine turns
expected sample values into the noise-free movie.

Conventions (the layout file's): frame lines and a slot's line within the
cycle are one-based; cycles, slots and pixel positions are zero-based. The
registered grid is the registration window padded by ``margin`` pixels on
every side: registered pixel ``(i, j)`` reads the window at ``(i - margin +
motion_r, j - margin + motion_c)``. Every sample is taken as valid; a real
recording's invalid samples (a few per cent at most) are not reproduced.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Tuple, Union

import h5py
import numpy as np

LAYOUT_VERSION = 2  # slots/next links neighbouring pixels only


def read_layout(path: Union[str, Path]) -> dict:
    """Read a layout file (``giant export-f0-layout``).

    Returns ``attrs`` (dict) and every dataset under its path
    (``frames/lines``, ``slots/line`` and so on) as NumPy arrays.
    """
    out = {}
    with h5py.File(path, "r") as f:
        version = int(f.attrs.get("layout_version", 0))
        if version != LAYOUT_VERSION:
            raise ValueError(f"{path}: layout version {version}, expected {LAYOUT_VERSION}")
        if bool(f.attrs.get("compensated", False)):
            raise ValueError(f"{path}: registrations with online compensation are not supported")
        out["attrs"] = {k: (v.item() if isinstance(v, np.generic) else v) for k, v in f.attrs.items()}

        def visit(name, obj):
            if isinstance(obj, h5py.Dataset):
                out[name] = obj[()]

        f.visititems(visit)
    return out


class FrameEngine:
    """The map from the raw samples under a window to its registered frames.

    Parameters
    ----------
    layout : dict
        A layout file's contents (``read_layout``).
    box : (r0, r1, c0, c1), optional
        The window on the registered grid, rows ``r0:r1`` and columns
        ``c0:c1`` (default: the whole registered frame).
    frames : sequence of int, optional
        The trial's frames to form (default: all). The samples, their
        motion and the tissue they show are the whole trial's whatever is
        selected here.
    upstream : int
        How many slots before the window's own, along each run of samples
        that share pulses, are simulated too (default 1). A slot's samples
        hold parts of the pulses of the slot before it, so that slot needs
        photons of its own even when the window's frames do not use it; 1
        is enough for a draw from given rates, and ``PhotonModel.rates``,
        which solves along the run, is accurate to ``(spill / own) **
        upstream`` (4 leaves about 1%).

    Attributes
    ----------
    slots : ndarray of int
        The layout's slots whose samples the window's frames use, ordered by
        their line.
    slot_line : ndarray of int
        Their one-based line within the cycle.
    slot_pixel : ndarray of int
        Their raw pixel, an index into ``pixel_row`` / ``pixel_col``.
    photon_slots : ndarray of int
        The layout's slots to draw photons for: ``slots`` first, in the same
        order, then the upstream slots. Per-sample arrays (``sample_lines``,
        ``tissue_samples``, a ``PhotonModel`` draw) have one row per photon
        slot; ``frames`` and ``pixel_sums`` use the first ``slots.size``
        rows.
    photon_line, photon_row, photon_col : ndarray of int
        Their line within the cycle and their raw pixel's position in the
        registration window.
    photon_next : ndarray of int
        The slot that shares photon pulses with each: the one sampled right
        after it on its line, if that is a neighbouring raw pixel, as an
        index into ``photon_slots`` (-1: none, or not simulated).
        Consecutive samples of pixels that are not neighbours (the scan
        jumps from one ROI to the next) share no pulses: on GFP 847983 their
        correlation is -0.01, against 0.17-0.22 for neighbouring pixels.
    pixel_row, pixel_col : ndarray of int
        The positions in the registration window of the raw pixels that the
        frames use.
    n_cycles, cycle0 : int
        The samples' cycles: ``cycle0 ... cycle0 + n_cycles - 1``.
    shape : (frames, rows, cols)
        Shape of the frames the engine forms.
    """

    def __init__(self, layout: dict, box: Optional[Sequence[int]] = None,
                 frames: Optional[Sequence[int]] = None, upstream: int = 1):
        at = layout["attrs"]
        self.upstream = int(upstream)
        self.p = int(at["lines_per_cycle"])
        self.dt = int(at["kernel_dt_lines"])
        self.reach = int(at["reach_lines"])
        self.margin = int(at["margin"])
        self.cycle0 = int(at["cycle0"])
        self.n_cycles = int(at["n_cycles"])
        self.total_lines = int(at["total_lines"])
        win = (int(at["window_rows"]), int(at["window_cols"]))
        full = (0, win[0] + 2 * self.margin, 0, win[1] + 2 * self.margin)
        self.box = tuple(int(v) for v in (box if box is not None else full))
        r0, r1, c0, c1 = self.box
        if not (full[0] <= r0 < r1 <= full[1] and full[2] <= c0 < c1 <= full[3]):
            raise ValueError(f"box {self.box} is not inside the registered frame {full}")
        index = np.arange(layout["frames/lines"].size) if frames is None else np.asarray(frames, dtype=np.int64)
        self.frame_index = index
        # the whole trial's frames: the samples' motion and the tissue they
        # show do not depend on which frames are formed
        self._all_lines = np.asarray(layout["frames/lines"], dtype=np.int64)
        self._all_motion = np.asarray(layout["frames/motion"], dtype=np.float64)
        self.lines = self._all_lines[index]
        self.motion = self._all_motion[index]
        self.moved = np.isfinite(self.motion).all(1)
        self.shape = (index.size, r1 - r0, c1 - c0)
        self._select(layout, win)
        self._kernel()
        self._groups()

    # ------------------------------------------------------------ set-up

    def _select(self, layout: dict, win: Tuple[int, int]) -> None:
        """The raw pixels the window reads over the trial, and their slots."""
        r0, r1, c0, c1 = self.box
        m = self.margin
        mot = self.motion[self.moved]
        if mot.size == 0:
            mot = np.zeros((1, 2))
        lo = np.floor(mot.min(0)).astype(int)
        hi = np.ceil(mot.max(0)).astype(int)
        self.raw_r0, self.raw_c0 = r0 - m + lo[0], c0 - m + lo[1]
        self.raw_shape = (r1 - 1 - m + hi[0] - self.raw_r0 + 1, c1 - 1 - m + hi[1] - self.raw_c0 + 1)
        row = np.asarray(layout["pixels/row"], dtype=np.int64)
        col = np.asarray(layout["pixels/col"], dtype=np.int64)
        rr, cc = row - self.raw_r0, col - self.raw_c0
        inside = (rr >= 0) & (rr < self.raw_shape[0]) & (cc >= 0) & (cc < self.raw_shape[1])
        pixels = np.flatnonzero(inside)
        renumber = np.full(row.size, -1, dtype=np.int64)
        renumber[pixels] = np.arange(pixels.size)
        slot_pixel = renumber[np.asarray(layout["slots/pixel"], dtype=np.int64)]
        line = np.asarray(layout["slots/line"], dtype=np.int64)
        keep = np.flatnonzero(slot_pixel >= 0)
        keep = keep[np.argsort(line[keep], kind="stable")]
        self.slots = keep
        self.slot_line = line[keep]
        self.slot_pixel = slot_pixel[keep]
        self.pixel_row, self.pixel_col = row[pixels], col[pixels]
        self._pixel_flat = rr[pixels] * self.raw_shape[1] + cc[pixels]
        nxt = np.asarray(layout["slots/next"], dtype=np.int64)
        pix = np.asarray(layout["slots/pixel"], dtype=np.int64)
        to = np.maximum(nxt, 0)
        near = (np.abs(row[pix[to]] - row[pix]) <= 1) & (np.abs(col[pix[to]] - col[pix]) <= 1)
        nxt = np.where((nxt >= 0) & near, nxt, -1)
        # the slots to draw photons for: the frames' own, then the slots
        # before them along the sharing runs, whose pulses reach into them
        prev = np.full(line.size, -1, dtype=np.int64)
        prev[nxt[nxt >= 0]] = np.flatnonzero(nxt >= 0)
        member = np.zeros(line.size, dtype=bool)
        member[keep] = True
        parts, frontier = [keep], keep
        for _ in range(self.upstream):
            before = np.unique(prev[frontier])
            before = before[before >= 0]
            before = before[~member[before]]
            if before.size == 0:
                break
            member[before] = True
            parts.append(before)
            frontier = before
        photon = np.concatenate(parts)
        new = np.full(line.size, -1, dtype=np.int64)
        new[photon] = np.arange(photon.size)
        self.photon_slots = photon
        self.photon_line = line[photon]
        self.photon_row, self.photon_col = row[pix[photon]], col[pix[photon]]
        self.photon_next = np.where(nxt[photon] >= 0, new[np.maximum(nxt[photon], 0)], -1)
        # slots of each line, as a run of the line-sorted slot order
        self._lines, start = np.unique(self.slot_line, return_index=True)
        self._runs = np.append(start, keep.size)

    def _kernel(self) -> None:
        """Per line of the cycle and frame: the cycles in reach and their
        weights, and each raw pixel's summed weights (its freshness)."""
        p, dt, reach = self.p, self.dt, self.reach
        t = self.lines[None, :, None]
        j = self._lines[:, None, None]
        k_max = 2 * reach // p + 1
        lo = np.maximum(1, t - reach)
        hi = np.minimum(self.total_lines, t + reach)
        c_min = -((j - lo) // p)  # ceil((lo - j) / p)
        c_max = (hi - j) // p
        c = c_min + np.arange(k_max)[None, None, :]
        local = c - self.cycle0
        ok = (c <= c_max) & (local >= 0) & (local < self.n_cycles)
        w = np.where(ok, np.exp(-np.abs(t - (c * p + j)) / dt), 0.0)
        self._cycle = np.clip(local, 0, self.n_cycles - 1).astype(np.int32)
        self._weight = w.astype(np.float32)
        fresh = np.zeros((self._pixel_flat.size, self.lines.size), dtype=np.float64)
        per_line = w.sum(2)
        for a, (s0, s1) in enumerate(zip(self._runs[:-1], self._runs[1:])):
            np.add.at(fresh, self.slot_pixel[s0:s1], per_line[a][None, :])
        self.freshness = fresh.astype(np.float32)
        self._stale = self.freshness <= 0  # no sample in reach (trial ends)

    def _groups(self) -> None:
        """Frames that read the same raw rows and columns."""
        mot = np.where(self.moved[:, None], self.motion, 0.0)
        lo = np.floor(mot).astype(np.int64)
        frac = mot - lo
        step = (frac > 0).astype(np.int64)  # ceil == floor for whole shifts
        key = np.concatenate([lo, step], 1)
        self._frac = frac.astype(np.float32)
        uniq, inv = np.unique(key[self.moved], axis=0, return_inverse=True)
        moved = np.flatnonzero(self.moved)
        self._group = [(tuple(int(v) for v in u), moved[inv.ravel() == g]) for g, u in enumerate(uniq)]

    # ------------------------------------------------------------- frames

    def sample_lines(self) -> np.ndarray:
        """Global one-based line of every sample, ``(photon slots,
        cycles)``."""
        cyc = (self.cycle0 + np.arange(self.n_cycles, dtype=np.int64)) * self.p
        return cyc[None, :] + self.photon_line[:, None]

    def _motion_range(self) -> Tuple[np.ndarray, np.ndarray]:
        """Whole-pixel bounds of the trial's motion (rows, cols)."""
        mot = self._all_motion[np.isfinite(self._all_motion).all(1)]
        if mot.size == 0:
            mot = np.zeros((1, 2))
        return np.floor(mot.min(0)).astype(int), np.ceil(mot.max(0)).astype(int)

    def tissue_area(self) -> Tuple[int, int, int, int]:
        """The part of the registered grid, rows ``r0:r1`` and columns
        ``c0:c1``, that the simulated raw pixels show over the trial: the
        tissue image given to ``tissue_samples`` must cover it. It is the
        raw pixels' extent widened by the range of the whole trial's motion
        (a raw pixel shows other tissue as the brain moves)."""
        lo, hi = self._motion_range()
        m = self.margin
        r0 = int(self.photon_row.min()) + m - hi[0]
        c0 = int(self.photon_col.min()) + m - hi[1]
        r1 = int(self.photon_row.max()) + m - lo[0] + 2
        c1 = int(self.photon_col.max()) + m - lo[1] + 2
        return int(r0), int(r1), int(c0), int(c1)

    def line_motion(self, extra: Optional[np.ndarray] = None) -> np.ndarray:
        """The motion at every line of the samples' cycles, ``(cycles x P,
        2)``: the motion of all the trial's frames (plus ``extra``, one row
        per frame of the trial, if given) interpolated linearly between the
        frames with motion and held beyond the first and last. It does not
        depend on the frames the engine forms."""
        lines = (self.cycle0 * self.p + 1) + np.arange(self.n_cycles * self.p)
        mot = self._all_motion if extra is None else self._all_motion + np.asarray(extra, dtype=np.float64)
        ok = np.isfinite(mot).all(1)
        if not ok.any():
            return np.zeros((lines.size, 2))
        t = self._all_lines[ok].astype(np.float64)
        return np.stack([np.interp(lines, t, mot[ok, a]) for a in range(2)], 1)

    def tissue_samples(self, image: np.ndarray, origin: Sequence[int],
                       motion: Optional[np.ndarray] = None) -> np.ndarray:
        """What every sample shows of a tissue image that moves with the
        brain.

        Registration reads the raw window at ``(i - margin + motion_r, j -
        margin + motion_c)`` for the registered pixel ``(i, j)``, so that
        the tissue stays in place on the registered grid. A raw pixel at
        window position ``(r, c)``, sampled on a line at which the motion is
        ``(m_r, m_c)``, therefore shows the registered grid at ``(r +
        margin - m_r, c + margin - m_c)``.

        Parameters
        ----------
        image : ndarray
            ``(rows, cols)`` tissue brightness on the registered grid,
            without NaN, covering ``tissue_area()``.
        origin : (row, col)
            The registered-grid position of ``image[0, 0]``.
        motion : ndarray, optional
            ``(cycles x P, 2)`` motion at every line (default:
            ``line_motion()``, the registration's).

        Returns
        -------
        ndarray of float32
            ``(photon slots, cycles)``, the image interpolated bilinearly at
            every sample's position (positions outside the image are held at
            its border).
        """
        image = np.asarray(image, dtype=np.float32)
        if not np.isfinite(image).all():
            raise ValueError("the tissue image has NaN or infinite values")
        motion = self.line_motion() if motion is None else np.asarray(motion, dtype=np.float64)
        h, w = image.shape
        out = np.empty((self.photon_slots.size, self.n_cycles), dtype=np.float32)
        base_r = self.photon_row + self.margin - origin[0]
        base_c = self.photon_col + self.margin - origin[1]
        cyc = np.arange(self.n_cycles) * self.p
        order = np.argsort(self.photon_line, kind="stable")
        lines, start = np.unique(self.photon_line[order], return_index=True)
        for ln, s0, s1 in zip(lines, start, np.append(start[1:], order.size)):
            sel = order[s0:s1]
            mot = motion[cyc + (ln - 1)]  # this line of the cycle, at every cycle
            y = np.clip(base_r[sel, None] - mot[None, :, 0], 0, h - 1.001)
            x = np.clip(base_c[sel, None] - mot[None, :, 1], 0, w - 1.001)
            y0, x0 = np.floor(y).astype(np.int64), np.floor(x).astype(np.int64)
            fy, fx = (y - y0).astype(np.float32), (x - x0).astype(np.float32)
            top = image[y0, x0] * (1 - fx) + image[y0, x0 + 1] * fx
            bottom = image[y0 + 1, x0] * (1 - fx) + image[y0 + 1, x0 + 1] * fx
            out[sel] = top * (1 - fy) + bottom * fy
        return out

    def pixel_sums(self, samples: np.ndarray) -> np.ndarray:
        """Each raw pixel's weighted sample sum at every frame.

        Parameters
        ----------
        samples : ndarray
            ``(slots, cycles)`` values of the engine's slots; further rows
            (the upstream slots of ``photon_slots``) are not used.

        Returns
        -------
        ndarray of float32
            ``(pixels, frames)``.
        """
        samples = np.asarray(samples)
        if samples.ndim != 2 or samples.shape[0] < self.slots.size or samples.shape[1] != self.n_cycles:
            raise ValueError(f"samples are {samples.shape}, expected {(self.slots.size, self.n_cycles)} "
                             f"or {(self.photon_slots.size, self.n_cycles)}")
        out = np.zeros((self._pixel_flat.size, self.lines.size), dtype=np.float32)
        for a, (s0, s1) in enumerate(zip(self._runs[:-1], self._runs[1:])):
            x = samples[s0:s1]
            acc = np.zeros((s1 - s0, self.lines.size), dtype=np.float32)
            for k in range(self._weight.shape[2]):
                w = self._weight[a, :, k]
                if w.any():
                    acc += x[:, self._cycle[a, :, k]] * w[None, :]
            np.add.at(out, self.slot_pixel[s0:s1], acc)
        return out

    def _images(self, values: np.ndarray, frames: np.ndarray) -> np.ndarray:
        """Per-pixel values ``(pixels, frames)`` of some frames as raw images
        ``(frames, rows, cols)``, NaN where the raster has no pixel."""
        img = np.full((frames.size, self.raw_shape[0] * self.raw_shape[1]), np.nan, dtype=np.float32)
        img[:, self._pixel_flat] = values[:, frames].T
        return img.reshape(frames.size, *self.raw_shape)

    def register(self, sums: np.ndarray) -> np.ndarray:
        """Registered frames from the raw pixels' sample sums.

        Parameters
        ----------
        sums : ndarray
            ``(pixels, frames)`` (``pixel_sums``).

        Returns
        -------
        ndarray of float32
            ``(frames, rows, cols)`` of the engine's box: NaN where one of
            the four raw pixels a registered pixel reads is not on the
            raster, and in frames without motion.
        """
        n, h, w = self.shape
        out = np.full((n, h, w), np.nan, dtype=np.float32)
        if self._stale.any():  # a raw pixel without samples has no value
            sums = np.where(self._stale, np.nan, sums)
        r0, _, c0, _ = self.box
        for (lo_r, lo_c, step_r, step_c), frames in self._group:
            num = self._images(sums, frames)
            den = self._images(self.freshness, frames)
            a = r0 - self.margin + lo_r - self.raw_r0
            b = c0 - self.margin + lo_c - self.raw_c0
            fr = self._frac[frames, 0][:, None, None]
            fc = self._frac[frames, 1][:, None, None]
            top, bottom = slice(a, a + h), slice(a + step_r, a + step_r + h)
            left, right = slice(b, b + w), slice(b + step_c, b + step_c + w)
            total = np.zeros((frames.size, h, w), dtype=np.float32)
            weight = np.zeros((frames.size, h, w), dtype=np.float32)
            for rows, cols, coef in ((top, left, (1 - fc) * (1 - fr)), (top, right, fc * (1 - fr)),
                                     (bottom, left, (1 - fc) * fr), (bottom, right, fc * fr)):
                total += coef * num[:, rows, cols]
                weight += coef * den[:, rows, cols]
            with np.errstate(invalid="ignore", divide="ignore"):
                out[frames] = total / weight
        out[~np.isfinite(out)] = np.nan
        return out

    def frames(self, samples: np.ndarray) -> np.ndarray:
        """Registered frames ``(frames, rows, cols)`` of ``samples``, one row
        per slot (or per photon slot) and one column per cycle."""
        return self.register(self.pixel_sums(samples))


class PhotonModel:
    """Raw samples of Poisson photons, with a recording's measured pulses.

    A raw sample is the summed height of the photon pulses that arrived in
    it. A pulse falls into one sample or, with probability ``p_split``, is
    split between its sample and the next one on the line, the earlier
    sample getting the fraction ``u``. Heights of unsplit and of split
    pulses and ``u`` are drawn from the histograms that GIAnT-Python measures
    on dim, isolated pairs of consecutive samples (the layout file's
    ``photon/`` group). They count the pulses that arrived in the pair's
    earlier slot, so the share of split pulses among them is ``p_split``.

    Parameters
    ----------
    height_single, height_split : array_like
        Histograms of pulse heights, bin ``i`` holding the height ``i + 1``
        (raw units).
    split_fraction : array_like
        Histogram of ``u`` over equal bins of (0, 1).

    Attributes
    ----------
    p_split : float
    own, spill : float
        Mean raw units per photon that stay in the photon's sample and that
        go to the next one; ``own + spill`` is the mean pulse height.
    var_own, var_spill, cov_next : float
        Per photon of a sample: the second moment of what stays in it, of
        what it passes on, and their product's mean (the covariance of
        consecutive samples per photon of the earlier one).
    """

    TABLE = 1 << 16

    def __init__(self, height_single, height_split, split_fraction):
        hs = np.asarray(height_single, dtype=np.float64)
        hp = np.asarray(height_split, dtype=np.float64)
        fr = np.asarray(split_fraction, dtype=np.float64)
        if hs.sum() <= 0:
            raise ValueError("no pulses were measured")
        n1, n2 = hs.sum(), hp.sum()
        self.p_split = float(n2 / (n1 + n2))
        if n2 <= 0 or fr.sum() <= 0:
            hp, fr, self.p_split = hs, np.ones(1), 0.0
        q = (np.arange(self.TABLE) + 0.5) / self.TABLE
        heights = np.arange(1, hs.size + 1, dtype=np.float32)
        self._single = heights[np.searchsorted(np.cumsum(hs) / n1, q).clip(0, hs.size - 1)]
        self._split = heights[np.searchsorted(np.cumsum(hp) / hp.sum(), q).clip(0, hp.size - 1)]
        # u: the quantile's bin, and linearly within it
        cdf = np.concatenate([[0.0], np.cumsum(fr) / fr.sum()])
        b = np.searchsorted(cdf, q, side="right").clip(1, fr.size) - 1
        width = np.maximum(cdf[b + 1] - cdf[b], 1e-12)
        self._frac = ((b + (q - cdf[b]) / width) / fr.size).astype(np.float32)
        self._p16 = int(round(self.p_split * self.TABLE))
        e1, e2 = float(self._single.mean()), float(self._split.mean())
        m1, m2 = float((self._single**2).mean()), float((self._split**2).mean())
        u = self._frac.astype(np.float64)
        p = self.p_split
        self.own = (1 - p) * e1 + p * e2 * float(u.mean())
        self.spill = p * e2 * float((1 - u).mean())
        self.var_own = (1 - p) * m1 + p * m2 * float((u**2).mean())
        self.var_spill = p * m2 * float(((1 - u) ** 2).mean())
        self.cov_next = p * m2 * float((u * (1 - u)).mean())

    @classmethod
    def from_layout(cls, layout: dict, channel: int = 0) -> "PhotonModel":
        """The model of one channel of a layout file."""
        return cls(layout["photon/height_single"][channel], layout["photon/height_split"][channel],
                   layout["photon/split_fraction"][channel])

    @staticmethod
    def _previous(slot_next: np.ndarray) -> np.ndarray:
        """The slot sampled right before each (-1: none)."""
        nxt = np.asarray(slot_next, dtype=np.int64)
        prev = np.full(nxt.size, -1, dtype=np.int64)
        has = nxt >= 0
        prev[nxt[has]] = np.flatnonzero(has)
        return prev

    def expected(self, rate: np.ndarray, slot_next: np.ndarray) -> np.ndarray:
        """Expected samples for photon rates ``(slots, ...)`` per sample: each
        slot's own part, plus what the slot before it passes on."""
        rate = np.asarray(rate)
        prev = self._previous(slot_next)
        out = self.own * rate
        has = prev >= 0
        out[has] += self.spill * rate[prev[has]]
        return out

    def rates(self, mean: np.ndarray, slot_next: np.ndarray) -> np.ndarray:
        """Photon rates whose expected samples are ``mean`` ``(slots, ...)``,
        solved along each line from its first slot; a negative rate is set
        to 0 (the expectation then exceeds ``mean`` there)."""
        mean = np.asarray(mean, dtype=np.float64)
        nxt = np.asarray(slot_next, dtype=np.int64)
        prev = self._previous(nxt)
        rate = np.zeros_like(mean)
        cur = np.flatnonzero(prev < 0)
        first = True
        while cur.size:
            passed = 0.0 if first else self.spill * rate[prev[cur]]
            rate[cur] = np.maximum(mean[cur] - passed, 0.0) / self.own
            cur = nxt[cur]
            cur = cur[cur >= 0]
            first = False
        return rate

    def draw(self, rate: np.ndarray, slot_next: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Samples ``(slots, cycles)`` float32 of Poisson photons at ``rate``
        photons per sample.

        A pulse of a slot without a next slot (-1) is split like any other
        and the part that would go on is lost. This is what the recordings
        show at the end of a run of sharing samples, where the scan jumps or
        the line ends: with the slot before them at zero, the samples of
        run-end slots average 95.5 (847983) and 97.1 (780125) raw units, as
        the own parts of the pulses of slots inside a run do (96.2, 97.1),
        not the 118.6 and 118.9 of pulses that were not split. A slot whose
        next is not simulated loses that part in the same way; give the
        model the engine's ``photon_slots`` and ``photon_next``, which
        include the slots before the window's, so that nothing is missing
        on the way in."""
        rate = np.asarray(rate)
        n_slots, n_cycles = rate.shape
        counts = rng.poisson(rate)
        flat = np.flatnonzero(counts)
        idx = np.repeat(flat, counts.ravel()[flat])  # one entry per pulse
        r = rng.integers(0, self.TABLE, size=(3, idx.size), dtype=np.uint16)
        split = r[0] < self._p16
        height = np.where(split, self._split[r[1]], self._single[r[1]])
        u = self._frac[r[2]]
        out = np.bincount(idx, weights=np.where(split, height * u, height), minlength=rate.size)
        moved = idx[split]
        nxt = np.asarray(slot_next, dtype=np.int64)[moved // n_cycles]
        ok = nxt >= 0
        out += np.bincount(nxt[ok] * n_cycles + moved[ok] % n_cycles,
                           weights=(height[split] * (1 - u[split]))[ok], minlength=rate.size)
        return out.reshape(n_slots, n_cycles).astype(np.float32)
