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

LAYOUT_VERSION = 1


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
        The trial's frames to form (default: all).

    Attributes
    ----------
    slots : ndarray of int
        The layout's slots whose samples the window's frames use, ordered by
        their line; ``samples`` given to the engine are in this order.
    slot_line : ndarray of int
        Their one-based line within the cycle.
    slot_pixel : ndarray of int
        Their raw pixel, an index into ``pixel_row`` / ``pixel_col``.
    slot_next : ndarray of int
        The slot sampled right after each on its line, as an index into
        ``slots`` (-1: none, or outside the window's slots).
    pixel_row, pixel_col : ndarray of int
        The raw pixels' positions in the registration window.
    n_cycles, cycle0 : int
        The samples' cycles: ``cycle0 ... cycle0 + n_cycles - 1``.
    shape : (frames, rows, cols)
        Shape of the frames the engine forms.
    """

    def __init__(self, layout: dict, box: Optional[Sequence[int]] = None,
                 frames: Optional[Sequence[int]] = None):
        at = layout["attrs"]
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
        self.lines = np.asarray(layout["frames/lines"], dtype=np.int64)[index]
        self.motion = np.asarray(layout["frames/motion"], dtype=np.float64)[index]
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
        new = np.full(line.size, -1, dtype=np.int64)
        new[keep] = np.arange(keep.size)
        nxt = np.asarray(layout["slots/next"], dtype=np.int64)[keep]
        self.slot_next = np.where(nxt >= 0, new[np.maximum(nxt, 0)], -1)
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
        """Global one-based line of every sample, ``(slots, cycles)``."""
        cyc = (self.cycle0 + np.arange(self.n_cycles, dtype=np.int64)) * self.p
        return cyc[None, :] + self.slot_line[:, None]

    def pixel_sums(self, samples: np.ndarray) -> np.ndarray:
        """Each raw pixel's weighted sample sum at every frame.

        Parameters
        ----------
        samples : ndarray
            ``(slots, cycles)`` values of the engine's slots.

        Returns
        -------
        ndarray of float32
            ``(pixels, frames)``.
        """
        samples = np.asarray(samples)
        if samples.shape != (self.slots.size, self.n_cycles):
            raise ValueError(f"samples are {samples.shape}, expected {(self.slots.size, self.n_cycles)}")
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
        """Registered frames ``(frames, rows, cols)`` of ``samples``
        ``(slots, cycles)``."""
        return self.register(self.pixel_sums(samples))
