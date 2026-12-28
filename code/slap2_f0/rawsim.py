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

A registration that undid the online motion correction (GIAnT's
``compensateOnline``; layout files from version 4) does not place a sample
at its slot's raster pixel: it moves it by its line's online offset less
the frame's own, rows following y and columns x, and leaves it out if that
lies outside the window. The engine does the same, and it knows where such
a sample looked: the brain's motion in the DMD's own coordinates is the
frame's shift plus the frame's offset, which changes smoothly from frame to
frame, and a sample's line saw it less the line's offset, which steps at
the lines where the correction switched (``FrameEngine.line_motion``).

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
from scipy import sparse

LAYOUT_VERSIONS = (3, 4)
"""Layout versions that are read. 3: slots/next links neighbouring pixels
only; photon/burst_*, strata_* and level_*. 4: every slot's raster position
(slots/row, slots/col), and registrations with online compensation
(lines/x, lines/y_eff, frames/ref_xy)."""


def read_layout(path: Union[str, Path]) -> dict:
    """Read a layout file (``giant export-f0-layout``).

    Returns ``attrs`` (dict) and every dataset under its path
    (``frames/lines``, ``slots/line`` and so on) as NumPy arrays. A version
    3 file is returned with ``slots/row`` and ``slots/col`` (its slots'
    pixels in its pixel list), as version 4 stores them.
    """
    out = {}
    with h5py.File(path, "r") as f:
        version = int(f.attrs.get("layout_version", 0))
        if version not in LAYOUT_VERSIONS:
            raise ValueError(f"{path}: layout version {version}, expected one of {LAYOUT_VERSIONS}")
        if bool(f.attrs.get("compensated", False)) and version < 4:
            raise ValueError(f"{path}: a compensated registration in a version {version} file")
        out["attrs"] = {k: (v.item() if isinstance(v, np.generic) else v) for k, v in f.attrs.items()}

        def visit(name, obj):
            if isinstance(obj, h5py.Dataset):
                out[name] = obj[()]

        f.visititems(visit)
    _slot_positions(out)
    return out


def _slot_positions(layout: dict) -> None:
    """Give a layout without them its slots' raster positions (version 3:
    every slot's own pixel is in the pixel list)."""
    if "slots/row" not in layout:
        pix = np.asarray(layout["slots/pixel"], dtype=np.int64)
        layout["slots/row"] = np.asarray(layout["pixels/row"])[pix]
        layout["slots/col"] = np.asarray(layout["pixels/col"])[pix]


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
        that share pulses, are simulated too (default 3). A slot's samples
        hold parts of the events of the slots before it, so those slots need
        photons of their own even when the window's frames do not use them.
        An event of the layout file's library spans up to four samples, so
        3 is enough for a draw from given rates (``PhotonModel.reach`` for a
        given model); ``PhotonModel.rates``, which solves along the run, is
        accurate to about ``(spill / own) ** upstream`` (4 leaves about 1%).

    Attributes
    ----------
    slots : ndarray of int
        The layout's slots whose samples the window's frames use, ordered by
        their line.
    slot_line : ndarray of int
        Their one-based line within the cycle.
    slot_pixel : ndarray of int
        Their raw pixel, an index into ``pixel_row`` / ``pixel_col`` (-1
        with online compensation for a slot whose own pixel no frame of the
        window reads: its samples land on other pixels).
    compensated : bool
        Whether the registration undid the online motion correction: a
        sample then belongs to its slot's pixel moved by its line's offset
        less the frame's own.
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
                 frames: Optional[Sequence[int]] = None, upstream: int = 3):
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
        self.compensated = bool(at.get("compensated", False))
        if self.compensated:
            # as (row, col): rows follow y, columns x. The offsets of every line of the samples' cycles,
            # and the offset each frame mostly saw
            self._off = np.stack([np.asarray(layout["lines/y_eff"], dtype=np.int64),
                                  np.asarray(layout["lines/x"], dtype=np.int64)], 1)
            if self._off.shape[0] != self.n_cycles * self.p:
                raise ValueError(f"{self._off.shape[0]} line offsets for {self.n_cycles} cycles of {self.p} lines")
            self._all_ref = np.asarray(layout["frames/ref_xy"], dtype=np.int64)[:, ::-1]
            self.ref = self._all_ref[index]
        self._looked = None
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
        h, w = self.raw_shape
        inside = (rr >= 0) & (rr < h) & (cc >= 0) & (cc < w)
        pixels = np.flatnonzero(inside)
        self.pixel_row, self.pixel_col = row[pixels], col[pixels]
        self._pixel_flat = rr[pixels] * w + cc[pixels]
        # the raw window's pixels by position: where a sample lands
        self._lookup = np.full(h * w, -1, dtype=np.int64)
        self._lookup[self._pixel_flat] = np.arange(pixels.size)
        _slot_positions(layout)
        srow = np.asarray(layout["slots/row"], dtype=np.int64)
        scol = np.asarray(layout["slots/col"], dtype=np.int64)
        sr, sc = srow - self.raw_r0, scol - self.raw_c0
        own = (sr >= 0) & (sr < h) & (sc >= 0) & (sc < w)
        slot_pixel = np.where(own, self._lookup[np.where(own, sr * w + sc, 0)], -1)
        line = np.asarray(layout["slots/line"], dtype=np.int64)
        if self.compensated:
            # every slot whose samples can land in the raw window at some line's offset and frame's own
            ref = self.ref[self.moved] if self.moved.any() else np.zeros((1, 2), dtype=np.int64)
            d_lo, d_hi = self._off.min(0) - ref.max(0), self._off.max(0) - ref.min(0)
            keep = np.flatnonzero((sr + d_hi[0] >= 0) & (sr + d_lo[0] < h) & (sc + d_hi[1] >= 0) & (sc + d_lo[1] < w))
        else:
            keep = np.flatnonzero(slot_pixel >= 0)
        keep = keep[np.argsort(line[keep], kind="stable")]
        self.slots = keep
        self.slot_line = line[keep]
        self.slot_pixel = slot_pixel[keep]
        self._slot_r, self._slot_c = sr[keep], sc[keep]
        nxt = np.asarray(layout["slots/next"], dtype=np.int64)
        to = np.maximum(nxt, 0)
        near = (np.abs(srow[to] - srow) <= 1) & (np.abs(scol[to] - scol) <= 1)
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
        self.photon_row, self.photon_col = srow[photon], scol[photon]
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
        self._landings(ok)
        fresh = np.zeros((self._pixel_flat.size, self.lines.size), dtype=np.float64)
        for parts in self._land:
            for frames, weight, dest in parts:
                at = dest >= 0
                if not at.any():
                    continue
                per = weight.sum(1, dtype=np.float64)
                if frames is None:
                    np.add.at(fresh, dest[at], per[None, :])
                else:
                    np.add.at(fresh, (dest[at][:, None], frames[None, :]), per[None, :])
        self.freshness = fresh.astype(np.float32)
        self._stale = self.freshness <= 0  # no sample in reach (trial ends)

    def _landings(self, ok: np.ndarray) -> None:
        """Where the samples of each line of the cycle go. ``_land[a]``, for
        the engine's ``a``-th line, lists ``(frames, weights, pixels)``:
        the frames concerned (None: all), the weights of their cycles in
        reach ``(those frames, cycles in reach)`` and each of the line's
        slots' raw pixel (-1: outside the raw window or off the raster).
        Without online compensation there is one entry per line, the slots'
        own pixels. With it a sample is moved by its line's offset less the
        frame's own, so a line has one entry per displacement that occurs:
        (0, 0) for nearly all frames, and others for the frames whose reach
        spans a switch of the correction."""
        self._land = []
        runs = list(zip(self._runs[:-1], self._runs[1:]))
        if not self.compensated:
            self._land = [[(None, self._weight[a], self.slot_pixel[s0:s1])] for a, (s0, s1) in enumerate(runs)]
            return
        h, w = self.raw_shape
        at_line = self._cycle.astype(np.int64) * self.p + (self._lines[:, None, None] - 1)
        for a, (s0, s1) in enumerate(runs):
            disp = self._off[at_line[a]] - self.ref[:, None, :]  # (frames, cycles in reach, 2)
            used = ok[a] & (self._weight[a] > 0)
            parts = []
            for d in np.unique(disp[used], axis=0):
                m = used & (disp[..., 0] == d[0]) & (disp[..., 1] == d[1])
                frames = np.flatnonzero(m.any(1))
                r, c = self._slot_r[s0:s1] + d[0], self._slot_c[s0:s1] + d[1]
                on = (r >= 0) & (r < h) & (c >= 0) & (c < w)
                dest = np.where(on, self._lookup[np.where(on, r * w + c, 0)], -1)
                parts.append((frames, np.where(m[frames], self._weight[a][frames], 0).astype(np.float32), dest))
            self._land.append(parts)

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
        """Whole-pixel bounds of the trial's motion (rows, cols): the
        frames', or with online compensation the lines' (``line_motion``),
        which step by the correction's offsets."""
        if self.compensated:
            mot = self.line_motion()
        else:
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
        depend on the frames the engine forms.

        With online compensation a frame's shift is measured in the DMD
        coordinates of its own offset, so what moves smoothly is the shift
        plus that offset: this is interpolated, and each line's own offset
        is taken off. A raw pixel sampled on a line then shows the
        registered grid at its position less this motion, as without
        compensation, and the motion steps where the correction
        switched."""
        lines = (self.cycle0 * self.p + 1) + np.arange(self.n_cycles * self.p)
        mot = self._all_motion if extra is None else self._all_motion + np.asarray(extra, dtype=np.float64)
        if self.compensated:
            mot = mot + self._all_ref
        ok = np.isfinite(mot).all(1)
        if not ok.any():
            out = np.zeros((lines.size, 2))
        else:
            t = self._all_lines[ok].astype(np.float64)
            out = np.stack([np.interp(lines, t, mot[ok, a]) for a in range(2)], 1)
        return out - self._off if self.compensated else out

    def line_course(self, values: np.ndarray) -> np.ndarray:
        """A course given at the trial's frames, at every line of the
        samples' cycles: ``values`` ``(..., frames of the trial)``
        interpolated linearly between the frames' lines and held beyond the
        first and last; ``(..., cycles x P)``."""
        values = np.asarray(values, dtype=np.float64)
        if values.shape[-1] != self._all_lines.size:
            raise ValueError(f"{values.shape[-1]} values for the trial's {self._all_lines.size} frames")
        lines = (self.cycle0 * self.p + 1) + np.arange(self.n_cycles * self.p)
        flat = values.reshape(-1, values.shape[-1])
        out = np.stack([np.interp(lines, self._all_lines.astype(np.float64), v) for v in flat])
        return out.reshape(values.shape[:-1] + (lines.size,))

    def _where(self, rows: np.ndarray, origin: Sequence[int], motion: np.ndarray):
        """Positions ``(y, x)`` on an image with ``origin`` of the samples of
        the photon slots ``rows``, and each sample's index into the lines of
        the samples' cycles; all ``(rows, cycles)``."""
        lines = (np.arange(self.n_cycles) * self.p)[None, :] + (self.photon_line[rows, None] - 1)
        mot = motion[lines]
        y = (self.photon_row[rows, None] + self.margin - origin[0]) - mot[..., 0]
        x = (self.photon_col[rows, None] + self.margin - origin[1]) - mot[..., 1]
        return y, x, lines

    def tissue_series(self, images: np.ndarray, origin: Sequence[int], courses=None,
                      motion: Optional[np.ndarray] = None) -> np.ndarray:
        """What every sample shows of a tissue that moves with the brain and
        whose brightness changes in time: the sum over ``q`` of ``images[q]``
        at the sample's position times ``courses[q]`` at the sample's line.

        Registration reads the raw window at ``(i - margin + motion_r, j -
        margin + motion_c)`` for the registered pixel ``(i, j)``, so that
        the tissue stays in place on the registered grid. A raw pixel at
        window position ``(r, c)``, sampled on a line at which the motion is
        ``(m_r, m_c)``, therefore shows the registered grid at ``(r +
        margin - m_r, c + margin - m_c)``.

        Parameters
        ----------
        images : ndarray
            ``(n, rows, cols)`` tissue brightness on the registered grid,
            without NaN, covering ``tissue_area()``.
        origin : (row, col)
            The registered-grid position of ``images[:, 0, 0]``.
        courses : sequence, optional
            Per image, its course at every line of the samples' cycles
            (``(cycles x P,)``, as ``line_course`` gives), or None for an
            image that does not change (default: none changes).
        motion : ndarray, optional
            ``(cycles x P, 2)`` motion at every line (default:
            ``line_motion()``, the registration's).

        Returns
        -------
        ndarray of float32
            ``(photon slots, cycles)``; each image is interpolated
            bilinearly at every sample's position (positions outside it are
            held at its border).
        """
        images = np.asarray(images, dtype=np.float32)
        if images.ndim != 3:
            raise ValueError(f"images are {images.shape}, expected (n, rows, cols)")
        if not np.isfinite(images).all():
            raise ValueError("the tissue image has NaN or infinite values")
        if courses is None:
            courses = [None] * images.shape[0]
        if len(courses) != images.shape[0]:
            raise ValueError(f"{len(courses)} courses for {images.shape[0]} images")
        courses = [None if c is None else np.asarray(c, dtype=np.float32) for c in courses]
        motion = self.line_motion() if motion is None else np.asarray(motion, dtype=np.float64)
        out = np.zeros((self.photon_slots.size, self.n_cycles), dtype=np.float32)
        self._show(out, None, images, origin, courses, motion, "edge")
        return out

    def _looks(self, motion: np.ndarray) -> list:
        """The samples of each line of the cycle by the whole-pixel step from their slot's position to the pixel
        they see: per line ``(photon slots, lines, [(step rows, step cols, cycles)], weights)`` with the bilinear
        weights ``(4, cycles)`` of the pixels (0, 0), (0, 1), (1, 0) and (1, 1) from there. All slots of a line
        are sampled at once, so they share the steps and the weights. The last ``motion``'s are kept."""
        if self._looked is not None and np.array_equal(self._looked[0], motion):
            return self._looked[1]
        order = np.argsort(self.photon_line, kind="stable")
        at, start = np.unique(self.photon_line[order], return_index=True)
        looks = []
        for line, rows in zip(at, np.split(order, start[1:])):
            lines = np.arange(self.n_cycles) * self.p + (line - 1)
            pos = -motion[lines]
            step = np.floor(pos)
            fy, fx = (pos - step).astype(np.float32).T
            step = step.astype(np.int64)
            key = (step[:, 0] - step[:, 0].min()) * (np.ptp(step[:, 1]) + 1) + step[:, 1] - step[:, 1].min()
            by = np.argsort(key, kind="stable")
            cuts = np.flatnonzero(np.diff(key[by])) + 1
            groups = [(int(step[c[0], 0]), int(step[c[0], 1]), c) for c in np.split(by, cuts)]
            looks.append((rows, lines, groups,
                          np.stack([(1 - fy) * (1 - fx), (1 - fy) * fx, fy * (1 - fx), fy * fx])))
        self._looked = (motion.copy(), looks)  # a copy: the caller may change its array
        return looks

    def _show(self, out: np.ndarray, rows: Optional[np.ndarray], images: np.ndarray, origin: Sequence[int], courses,
              motion: np.ndarray, beyond: str) -> None:
        """Add to ``out`` ``(photon slots, cycles)`` the sum over the images of what the samples of the slots
        ``rows`` (a bool per slot, or all) show of each, times its course: bilinear, and beyond an image its border
        (``beyond`` "edge") or 0 ("zero"). The slots of a line that look the same whole-pixel step away have
        common weights, so their samples are a matrix product."""
        q, h, w = images.shape
        r = self.photon_row + self.margin - int(origin[0])
        c = self.photon_col + self.margin - int(origin[1])
        stack = np.moveaxis(images, 0, -1).reshape(h * w, q)  # (pixels, images)
        for members, lines, groups, weight in self._looks(motion):
            at = members if rows is None else members[rows[members]]
            if not at.size:
                continue
            course = np.stack([np.ones(lines.size, np.float32) if x is None else x[lines] for x in courses])
            lit = None if course.all() else course.any(0)
            part = np.zeros((at.size, lines.size), dtype=np.float32)
            some = False
            for dy, dx, cycles in groups:
                if lit is not None:
                    cycles = cycles[lit[cycles]]
                    if not cycles.size:
                        continue
                y0, x0 = r[at] + dy, c[at] + dx
                seen = []
                for dr, dc in ((0, 0), (0, 1), (1, 0), (1, 1)):
                    y, x = y0 + dr, x0 + dc
                    yc, xc = np.clip(y, 0, h - 1), np.clip(x, 0, w - 1)
                    v = stack[yc * w + xc]
                    if beyond == "zero":
                        v[(y != yc) | (x != xc)] = 0
                    seen.append(v)
                seen = np.concatenate(seen, 1)  # (slots, 4 x images)
                if beyond == "zero" and not seen.any():
                    continue
                gain = (weight[:, None, cycles] * course[None][:, :, cycles]).reshape(4 * q, cycles.size)
                part[:, cycles] = seen @ gain
                some = True
            if some:
                out[at] += part

    def tissue_samples(self, image: np.ndarray, origin: Sequence[int],
                       motion: Optional[np.ndarray] = None) -> np.ndarray:
        """What every sample shows of one tissue image that moves with the
        brain (``tissue_series`` of a single image that does not change):
        ``(photon slots, cycles)`` float32."""
        return self.tissue_series(np.asarray(image, dtype=np.float32)[None], origin, None, motion)

    def add_source(self, out: np.ndarray, footprint: np.ndarray, origin: Sequence[int], course: np.ndarray,
                   motion: Optional[np.ndarray] = None) -> np.ndarray:
        """Add to ``out`` what the samples show of a small source: its
        footprint, which is zero beyond its array, times its course.

        Parameters
        ----------
        out : ndarray
            ``(photon slots, cycles)``, changed in place.
        footprint : ndarray
            ``(rows, cols)`` brightness on the registered grid per unit of
            the course.
        origin : (row, col)
            The registered-grid position of ``footprint[0, 0]``.
        course : ndarray
            ``(cycles x P,)`` the source's course at every line of the
            samples' cycles.
        motion : ndarray, optional
            As for ``tissue_series``.

        Returns
        -------
        ndarray of int
            The photon slots that can see the source (the rows of ``out``
            that were added to).
        """
        footprint = np.asarray(footprint, dtype=np.float32)
        if not np.isfinite(footprint).all():
            raise ValueError("the footprint has NaN or infinite values")
        motion = self.line_motion() if motion is None else np.asarray(motion, dtype=np.float64)
        course = np.asarray(course, dtype=np.float32)
        lo, hi = motion.min(0), motion.max(0)
        y = self.photon_row + self.margin - (origin[0] - 1)
        x = self.photon_col + self.margin - (origin[1] - 1)
        can = ((y - lo[0] > 0) & (y - hi[0] < footprint.shape[0] + 2)
               & (x - lo[1] > 0) & (x - hi[1] < footprint.shape[1] + 2))
        if can.any():
            self._show(out, can, footprint[None], origin, [course], motion, "zero")
        return np.flatnonzero(can)

    def slots_of(self, sub_box: Sequence[int]) -> np.ndarray:
        """The engine's slots (a bool for each) whose samples reach the registered pixels of ``sub_box`` in some
        frame: those that land on a raw pixel the frames read for it."""
        r0, r1, c0, c1 = (int(v) for v in sub_box)
        want = np.zeros(self.raw_shape, dtype=bool)
        for (lo_r, lo_c, step_r, step_c), _ in self._group:
            a, b = r0 - self.margin + lo_r - self.raw_r0, c0 - self.margin + lo_c - self.raw_c0
            want[max(a, 0):a + r1 - r0 + step_r, max(b, 0):b + c1 - c0 + step_c] = True
        want = np.append(want.ravel()[self._pixel_flat], False)  # -1: no pixel
        out = np.zeros(self.slots.size, dtype=bool)
        for s0, s1, parts in zip(self._runs[:-1], self._runs[1:], self._land):
            for _, _, dest in parts:
                out[s0:s1] |= want[dest]
        return out

    def pixel_sums(self, samples: np.ndarray, slots: Optional[np.ndarray] = None) -> np.ndarray:
        """Each raw pixel's weighted sample sum at every frame.

        Parameters
        ----------
        samples : ndarray
            ``(slots, cycles)`` values of the engine's slots; further rows
            (the upstream slots of ``photon_slots``) are not used.
        slots : ndarray of bool, optional
            Only these of the engine's slots are summed (``slots_of``: the
            ones a part of the frames needs).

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
            some = samples[s0:s1].any(1) if slots is None else np.asarray(slots[s0:s1], dtype=bool)
            if not some.any():  # a slot of zeros (no event near it) adds nothing
                continue
            for frames, weight, dest in self._land[a]:
                at = np.flatnonzero((dest >= 0) & some)
                if not at.size:
                    continue
                cycle = self._cycle[a] if frames is None else self._cycle[a][frames]
                n, k = weight.shape
                per = sparse.csr_matrix((weight.ravel(), cycle.ravel(), np.arange(n + 1) * k),
                                        shape=(n, self.n_cycles))
                used, near = np.unique(cycle, return_inverse=True)  # only the cycles these frames read
                if used.size < 0.5 * self.n_cycles:
                    per = sparse.csr_matrix((weight.ravel(), near.ravel(), np.arange(n + 1) * k), shape=(n, used.size))
                    x = samples[s0:s1][np.ix_(at, used)]
                else:
                    x = samples[s0:s1][at]
                acc = np.ascontiguousarray((per @ np.ascontiguousarray(x.T, dtype=np.float32)).T)
                to = dest[at]
                once = np.unique(to).size == to.size
                if frames is None and once:
                    out[to] += acc
                elif frames is None:
                    np.add.at(out, to, acc)
                elif once:
                    out[np.ix_(to, frames)] += acc
                else:
                    np.add.at(out, (to[:, None], frames[None, :]), acc)
        return out

    def _images(self, values: np.ndarray, frames: np.ndarray, part: Optional[tuple] = None) -> np.ndarray:
        """Per-pixel values ``(pixels, frames)`` of some frames as raw images
        ``(frames, rows, cols)``, NaN where the raster has no pixel; ``part``
        ``(r0, r1, c0, c1)``: of these rows and columns of the raw window."""
        if part is None:
            img = np.full((frames.size, self.raw_shape[0] * self.raw_shape[1]), np.nan, dtype=np.float32)
            img[:, self._pixel_flat] = values[:, frames].T
            return img.reshape(frames.size, *self.raw_shape)
        r0, r1, c0, c1 = part
        r, c = np.divmod(self._pixel_flat, self.raw_shape[1])
        at = np.flatnonzero((r >= r0) & (r < r1) & (c >= c0) & (c < c1))
        img = np.full((frames.size, (r1 - r0) * (c1 - c0)), np.nan, dtype=np.float32)
        img[:, (r[at] - r0) * (c1 - c0) + c[at] - c0] = values[np.ix_(at, frames)].T
        return img.reshape(frames.size, r1 - r0, c1 - c0)

    def register(
        self,
        sums: np.ndarray,
        sub_box: Optional[Tuple[int, int, int, int]] = None,
        frame_range: Optional[Tuple[int, int]] = None,
        frame_chunk: int = 256,
    ) -> np.ndarray:
        """Registered frames from the raw pixels' sample sums onto ``self.box``
        (or ``sub_box`` within it) for all frames (or ``frame_range``), chunked
        in time to bound full-field temporaries."""
        n_total = self.shape[0]
        f0, f1 = (0, n_total) if frame_range is None else (int(frame_range[0]), int(frame_range[1]))
        r0, r1, c0, c1 = self.box if sub_box is None else tuple(int(v) for v in sub_box)
        h, w = r1 - r0, c1 - c0
        out = np.full((f1 - f0, h, w), np.nan, dtype=np.float32)
        if f1 <= f0 or h <= 0 or w <= 0:
            return out
        if self._stale.any():  # a raw pixel without samples has no value
            sums = np.where(self._stale, np.nan, sums)
        for (lo_r, lo_c, step_r, step_c), grp_frames in self._group:
            in_rng = (grp_frames >= f0) & (grp_frames < f1)
            if not in_rng.any():
                continue
            frames_all = grp_frames[in_rng]
            a = r0 - self.margin + lo_r - self.raw_r0
            b = c0 - self.margin + lo_c - self.raw_c0
            part = (a, a + step_r + h, b, b + step_c + w)  # the raw rows and columns these frames read
            top, bottom = slice(0, h), slice(step_r, step_r + h)
            left, right = slice(0, w), slice(step_c, step_c + w)
            for k0 in range(0, frames_all.size, frame_chunk):
                frames = frames_all[k0:k0 + frame_chunk]
                num = self._images(sums, frames, part)
                den = self._images(self.freshness, frames, part)
                fr = self._frac[frames, 0][:, None, None]
                fc = self._frac[frames, 1][:, None, None]
                total = np.zeros((frames.size, h, w), dtype=np.float32)
                weight = np.zeros((frames.size, h, w), dtype=np.float32)
                for rows, cols, coef in ((top, left, (1 - fc) * (1 - fr)), (top, right, fc * (1 - fr)),
                                         (bottom, left, (1 - fc) * fr), (bottom, right, fc * fr)):
                    total += coef * num[:, rows, cols]
                    weight += coef * den[:, rows, cols]
                with np.errstate(invalid="ignore", divide="ignore"):
                    out[frames - f0] = total / weight
        out[~np.isfinite(out)] = np.nan
        return out

    def reached(self, sums: np.ndarray) -> list:
        """Where on ``self.box`` the registered frames of ``sums`` can differ from zero, for ``add_registered``:
        per group of frames that read the same raw rows and columns, the box's flat pixel indices of which any of
        the four raw pixels has a nonzero sum in some frame, and those raw pixels ``(4, pixels)`` (their rows of
        ``sums``; -1: the raster has no pixel there)."""
        r0, r1, c0, c1 = self.box
        h, w = r1 - r0, c1 - c0
        H, W = self.raw_shape
        hot = np.zeros(H * W, dtype=bool)
        hot[self._pixel_flat[(sums != 0).any(1)]] = True  # NaN (a stale pixel's) counts as reached
        rows, cols = np.divmod(np.flatnonzero(hot), W)
        out = []
        for (lo_r, lo_c, step_r, step_c), _ in self._group:
            a, b = r0 - self.margin + lo_r - self.raw_r0, c0 - self.margin + lo_c - self.raw_c0
            px = np.zeros((h, w), dtype=bool)
            for dr in {0, step_r}:
                for dc in {0, step_c}:  # the registered pixels that read the raw pixel as this corner
                    i, j = rows - a - dr, cols - b - dc
                    on = (i >= 0) & (i < h) & (j >= 0) & (j < w)
                    px[i[on], j[on]] = True
            px = np.flatnonzero(px)
            i, j = np.divmod(px, w)
            i, j = i + a, j + b
            out.append((px, np.stack([self._lookup[(i + dr) * W + j + dc]
                                      for dr, dc in ((0, 0), (0, step_c), (step_r, 0), (step_r, step_c))])))
        return out

    def add_registered(self, out: np.ndarray, sums: np.ndarray, reached: list, frame_range: Tuple[int, int],
                       chunk: int = 4096) -> None:
        """Add the registered frames ``frame_range`` of ``sums`` to ``out`` ``(those frames, rows, cols)`` of
        ``self.box``, in place: ``out += nan_to_num(register(sums, frame_range=...))``, the same numbers, formed at
        the pixels ``reached(sums)`` alone (elsewhere they are 0 or NaN)."""
        f0, f1 = (int(v) for v in frame_range)
        flat = out.reshape(out.shape[0], -1)
        if not np.shares_memory(flat, out):
            raise ValueError("out must be contiguous")
        for (_, frames), (px, raw) in zip(self._group, reached):
            frames = frames[(frames >= f0) & (frames < f1)]
            if not frames.size or not px.size:
                continue
            fr, fc = self._frac[frames, 0][:, None], self._frac[frames, 1][:, None]
            coefs = ((1 - fc) * (1 - fr), fc * (1 - fr), (1 - fc) * fr, fc * fr)
            for k in range(0, px.size, chunk):
                part = raw[:, k:k + chunk]
                total = np.zeros((frames.size, part.shape[1]), dtype=np.float32)
                weight = np.zeros_like(total)
                for at, coef in zip(part, coefs):
                    ij = np.ix_(np.maximum(at, 0), frames)
                    num, den = sums[ij].T, self.freshness[ij].T
                    num = np.where((at < 0)[None] | (den <= 0), np.nan, num)  # no pixel, or without samples: no value
                    total += coef * num
                    weight += coef * den
                with np.errstate(invalid="ignore", divide="ignore"):
                    v = total / weight
                v[~np.isfinite(v)] = 0
                flat[np.ix_(frames - f0, px[k:k + chunk])] += v

    def register_varfac(
        self, sub_box: Optional[Tuple[int, int, int, int]] = None, frame_chunk: int = 256
    ) -> np.ndarray:
        """Per-frame ``varFacDS = 1 / weight`` ``(frames, rows, cols)`` float32
        on ``self.box`` (or ``sub_box`` within it)."""
        n_total = self.shape[0]
        r0, r1, c0, c1 = self.box if sub_box is None else tuple(int(v) for v in sub_box)
        h, w = r1 - r0, c1 - c0
        out = np.zeros((n_total, h, w), dtype=np.float32)
        if h <= 0 or w <= 0:
            return out
        fresh = np.where(self._stale, np.nan, self.freshness) if self._stale.any() else self.freshness
        for (lo_r, lo_c, step_r, step_c), grp_frames in self._group:
            a = r0 - self.margin + lo_r - self.raw_r0
            b = c0 - self.margin + lo_c - self.raw_c0
            part = (a, a + step_r + h, b, b + step_c + w)
            top, bottom = slice(0, h), slice(step_r, step_r + h)
            left, right = slice(0, w), slice(step_c, step_c + w)
            for k0 in range(0, grp_frames.size, frame_chunk):
                frames = grp_frames[k0:k0 + frame_chunk]
                den = self._images(fresh, frames, part)
                fr = self._frac[frames, 0][:, None, None]
                fc = self._frac[frames, 1][:, None, None]
                weight = np.zeros((frames.size, h, w), dtype=np.float32)
                for rows, cols, coef in ((top, left, (1 - fc) * (1 - fr)), (top, right, fc * (1 - fr)),
                                         (bottom, left, (1 - fc) * fr), (bottom, right, fc * fr)):
                    weight += coef * den[:, rows, cols]
                with np.errstate(invalid="ignore", divide="ignore"):
                    vf = np.where(weight > 0, 1.0 / weight, 0.0)
                out[frames] = np.nan_to_num(vf, nan=0.0, posinf=0.0, neginf=0.0)
        return out

    def _at_pixels(self, px: np.ndarray, sums: Optional[np.ndarray] = None, chunk: int = 256):
        """The registered frames at the flat pixel indices ``px`` of ``self.box``, some pixels at a time: yields
        ``(slice of px, values, weight)``, float32 ``(pixels, frames)``, with ``register(sums)``'s numbers (NaN:
        no value; None without ``sums``) and the summed weight they are divided by (NaN: a raw pixel is missing)."""
        if not self._pixel_flat.size:  # no raster pixel shows in the box: no pixel has a value
            return
        n, _, w = self.shape
        r0, _, c0, _ = self.box
        H, W = self.raw_shape
        i, j = np.divmod(np.asarray(px, dtype=np.int64), w)
        stale = bool(self._stale.any())
        groups = []
        for (lo_r, lo_c, step_r, step_c), frames in self._group:
            a, b = i + r0 - self.margin + lo_r - self.raw_r0, j + c0 - self.margin + lo_c - self.raw_c0
            fr, fc = self._frac[frames, 0], self._frac[frames, 1]
            coefs = ((1 - fc) * (1 - fr), fc * (1 - fr), (1 - fc) * fr, fc * fr)
            # consecutive frames as a slice: read in place rather than gathered
            run = frames.size and frames[-1] - frames[0] + 1 == frames.size
            at = slice(int(frames[0]), int(frames[-1]) + 1) if run else frames
            corners = []
            for (dr, dc), coef in zip(((0, 0), (0, step_c), (step_r, 0), (step_r, step_c)), coefs):
                y, x = a + dr, b + dc
                on = (y >= 0) & (y < H) & (x >= 0) & (x < W)
                corners.append((np.where(on, self._lookup[np.where(on, y * W + x, 0)], -1), coef))
            groups.append((at, corners))
        for k in range(0, i.size, chunk):
            part = slice(k, min(k + chunk, i.size))
            size = part.stop - k
            values = None if sums is None else np.full((size, n), np.nan, dtype=np.float32)
            weight = np.full((size, n), np.nan, dtype=np.float32)
            for at, corners in groups:
                den = num = np.float32(0)
                for raw, coef in corners:
                    raw = raw[part]
                    rows, none = np.maximum(raw, 0), raw < 0
                    ij = (rows, at) if isinstance(at, slice) else np.ix_(rows, at)
                    d = self.freshness[ij]
                    if none.any():
                        d[none] = np.nan
                    if stale:  # a raw pixel without samples has no value
                        d[d <= 0] = np.nan
                    den = den + coef * d
                    if sums is not None:
                        v = sums[ij]
                        if none.any():
                            v[none] = np.nan
                        num = num + coef * v
                weight[:, at] = den
                if sums is not None:
                    with np.errstate(invalid="ignore", divide="ignore"):
                        v = num / den
                    v[~np.isfinite(v)] = np.nan
                    values[:, at] = v
            yield part, values, weight

    def mean_varfac(self, shown: np.ndarray) -> np.ndarray:
        """``register_varfac``'s mean over the frames that have a value, ``(rows, cols)`` float32 on ``self.box``,
        at the pixels ``shown`` (NaN elsewhere), without the movie."""
        out = np.full(self.shape[1] * self.shape[2], np.nan, dtype=np.float32)
        px = np.flatnonzero(shown)
        for part, _, weight in self._at_pixels(px):
            with np.errstate(invalid="ignore", divide="ignore"):
                v = 1.0 / weight
            on = np.isfinite(v) & (weight > 0)
            count = on.sum(1)
            total = np.where(on, v, 0).sum(1, dtype=np.float64)
            out[px[part]] = np.where(count > 0, total / np.maximum(count, 1), np.nan)
        return out.reshape(self.shape[1:])

    def register_8bins(
        self, sums: np.ndarray, hidden: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``register(sums)`` as its mean over the frames ``mu`` ``(rows, cols)``, the means of its 8-frame bins
        ``(bins, rows * cols)`` (NaN with fewer than 6 values) and their counts, formed at the pixels that are
        not ``hidden`` alone (NaN and 0 there) and without the movie."""
        n, h, w = self.shape
        n_bins = n // 8
        mu = np.full(h * w, np.nan, dtype=np.float64)
        bins = np.full((n_bins, h * w), np.nan, dtype=np.float32)
        cnt_8 = np.zeros((n_bins, h * w), dtype=np.uint8)
        px = np.arange(h * w) if hidden is None else np.flatnonzero(~np.asarray(hidden, dtype=bool))
        for part, v, _ in self._at_pixels(px, sums):
            fin = np.isfinite(v)
            v[~fin] = 0
            count = fin.sum(1)
            mu[px[part]] = np.where(count > 0, v.sum(1, dtype=np.float64) / np.maximum(count, 1), np.nan)
            if n_bins:
                c = fin[:, :n_bins * 8].reshape(-1, n_bins, 8).sum(2, dtype=np.uint8)
                s = v[:, :n_bins * 8].reshape(-1, n_bins, 8).sum(2, dtype=np.float64)
                cnt_8[:, px[part]] = c.T
                bins[:, px[part]] = np.where(c >= 6, s / np.maximum(c, 1), np.nan).astype(np.float32).T
        return mu.reshape(h, w), bins, cnt_8

    def frames(self, samples: np.ndarray, sub_box: Optional[Tuple[int, int, int, int]] = None) -> np.ndarray:
        """Registered frames ``(frames, rows, cols)`` of ``samples``, one row
        per slot (or per photon slot) and one column per cycle."""
        return self.register(self.pixel_sums(samples, None if sub_box is None else self.slots_of(sub_box)),
                             sub_box=sub_box)


class _Bursts:
    """A library of bursts: examples by length, how often each length
    occurs, and the moments that follow."""

    TABLE = 1 << 16

    def __init__(self, bursts, counts):
        counts = np.asarray(counts, dtype=np.float64)[: len(bursts)]
        keep = [n for n in range(len(bursts)) if counts[n] > 0 and len(bursts[n]) > 0]
        if not keep:
            raise ValueError("no pulses were measured")
        size = keep[-1] + 1
        self.bursts = [np.asarray(bursts[n], dtype=np.float32).reshape(-1, n + 1) for n in range(size)]
        share = np.where(np.isin(np.arange(size), keep), counts[:size], 0.0)
        self.share = share / share.sum()
        length = np.searchsorted(np.cumsum(self.share), (np.arange(self.TABLE) + 0.5) / self.TABLE)
        self._length = length.clip(0, size - 1).astype(np.int64)
        self.mean_parts = np.zeros(size)
        self.moments = np.zeros((size, size))
        # per event, summed over its samples: cube of a part, and the products of consecutive parts with
        # the earlier and with the later one squared
        self.third = np.zeros(3)
        for n in keep:
            b = self.bursts[n].astype(np.float64)
            self.mean_parts[: n + 1] += self.share[n] * b.mean(0)
            self.moments[: n + 1, : n + 1] += self.share[n] * (b.T @ b) / b.shape[0]
            self.third += self.share[n] * np.array([(b**3).sum(1).mean(), (b[:, :-1] ** 2 * b[:, 1:]).sum(1).mean(),
                                                    (b[:, :-1] * b[:, 1:] ** 2).sum(1).mean()])

    def before(self, slot_next: np.ndarray) -> list:
        """For each slot, the slots 1, 2, ... samples before it along the
        scan (-1: none), as far as a burst reaches."""
        nxt = np.asarray(slot_next, dtype=np.int64)
        prev = np.full(nxt.size, -1, dtype=np.int64)
        has = nxt >= 0
        prev[nxt[has]] = np.flatnonzero(has)
        out = []
        for _ in range(self.mean_parts.size - 1):
            last = out[-1] if out else np.arange(nxt.size)
            out.append(np.where(last >= 0, prev[np.maximum(last, 0)], -1))
        return out

    def expected(self, rate: np.ndarray, slot_next: np.ndarray, rows: Optional[np.ndarray] = None) -> np.ndarray:
        """Expected samples for event rates ``(slots, ...)``; ``rows``: of these slots (indices) alone."""
        rate = np.asarray(rate)
        out = self.mean_parts[0] * (rate if rows is None else rate[rows])
        for k, before in enumerate(self.before(slot_next), start=1):
            before = before if rows is None else before[rows]
            has = np.flatnonzero(before >= 0)
            out[has] += self.mean_parts[k] * rate[before[has]]
        return out

    CHUNK = 1 << 18  # samples that deposit_many draws at a time
    FEW = 16  # bursts of one length in a sample below which deposit_many draws each of them

    @staticmethod
    def _add(parts, idx, n_cycles, nxt, out) -> None:
        """Add the bursts ``parts`` (one per row) to the flat samples ``out``: the first entries at ``idx``, the others
        in the samples after it along the scan (``nxt``; lost where there is none)."""
        slot, cyc = np.divmod(idx, n_cycles)
        for k in range(parts.shape[1]):
            ok = slot >= 0
            np.add.at(out, slot[ok] * n_cycles + cyc[ok], parts[ok, k].astype(np.float64))  # numpy's fast path
            slot = np.where(ok, nxt[np.maximum(slot, 0)], -1)

    def deposit(self, idx, n_cycles, slot_next, rng, out) -> None:
        """Add the samples of one burst per entry of ``idx`` (flat indices
        ``slot * n_cycles + cycle`` of the samples in which the events
        start) to the flat array ``out``."""
        r = rng.integers(0, self.TABLE, size=(2, idx.size), dtype=np.uint16)
        length = self._length[r[0]]
        nxt = np.asarray(slot_next, dtype=np.int64)
        for n, examples in enumerate(self.bursts):
            sel = np.flatnonzero(length == n)
            if sel.size:
                self._add(examples[(r[1][sel].astype(np.int64) * examples.shape[0]) >> 16], idx[sel], n_cycles, nxt, out)

    def deposit_many(self, idx, n_events, n_cycles, slot_next, rng, out) -> None:
        """As ``deposit``, for samples in which many events start: ``n_events`` in the sample ``idx``. How many of them
        have each length is drawn exactly. The sum of a sample's bursts of one length is a normal draw with their mean
        and covariance, or, where they are fewer than ``FEW``, drawn burst by burst: the sum of a few long bursts is
        far from normal, and a normal draw would leave less than nothing in the samples after."""
        nxt = np.asarray(slot_next, dtype=np.int64)
        for i in range(0, idx.size, self.CHUNK):
            at = idx[i:i + self.CHUNK]
            of_length = rng.multinomial(n_events[i:i + self.CHUNK], self.share)
            for examples, n in zip(self.bursts, of_length.T):
                few = np.flatnonzero((n > 0) & (n < self.FEW))
                if few.size:
                    each = np.repeat(at[few], n[few])
                    self._add(examples[rng.integers(0, examples.shape[0], each.size)], each, n_cycles, nxt, out)
                many = np.flatnonzero(n >= self.FEW)
                if many.size:
                    b = examples.astype(np.float64)
                    w, v = np.linalg.eigh(np.atleast_2d(np.cov(b, rowvar=False, bias=True)))
                    k = n[many][:, None].astype(np.float64)
                    z = rng.standard_normal((many.size, w.size)) @ (v * np.sqrt(np.maximum(w, 0.0))).T
                    self._add(k * b.mean(0) + np.sqrt(k) * z, at[many], n_cycles, nxt, out)


_ONE_SAMPLE_CELLS = 41  # the cells of one-sample bursts come first (GIAnT-Python's burst_cells)


def split_events(mean, free, bursts, one_sample=None,
                 min_free: float = 2e4) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Photon events and background events from the counts of bursts by
    brightness stratum (the layout file's ``photon/strata_*``).

    The rate of each type of burst (cell) per sample is fitted over the
    strata as a constant, a term proportional to the stratum's mean sample
    and, with four or more strata, one proportional to its square (unrelated
    events that touch). The proportional term is the photon events: it does
    not depend on what else the recording holds. The constant is events
    whose rate does not follow brightness. A constant share of photon-like
    events cannot be told from tissue that is brighter everywhere, so the
    constant is taken to be zero at the peak of the one-sample photon
    events, and background is kept only in the cells where it is more than
    twice its standard error (from the counts).

    Parameters
    ----------
    mean, free : array_like
        ``(strata,)`` mean sample of each stratum and its samples in which
        a burst could have started.
    bursts : array_like
        ``(strata, cells)`` bursts counted.
    one_sample : array_like of int, optional
        The cells of one-sample bursts, among which the photon peak is
        looked for (default: the first 41, GIAnT-Python's ``burst_cells``).
    min_free : float
        Strata with fewer samples are not used.

    Returns
    -------
    photon, background : ndarray
        ``(cells,)`` photon events per sample and per raw unit of mean
        sample, and background events per sample; None with fewer than
        three usable strata, or if their means do not differ enough to fit
        a constant and a proportional term.
    """
    mean = np.asarray(mean, dtype=np.float64)
    free = np.asarray(free, dtype=np.float64)
    use = (free >= min_free) & np.isfinite(mean)
    if use.sum() < 3:
        return None
    m, w = mean[use], free[use]
    counts = np.asarray(bursts, dtype=np.float64)[use]
    rate = counts / w[:, None]
    # weighted least squares; the square only where the strata's means can tell it from the other terms
    root = np.sqrt(w)
    for terms in (3, 2) if use.sum() >= 4 else (2,):
        design = np.stack([m**p for p in range(terms)], 1)
        if np.linalg.matrix_rank(design * root[:, None]) == terms:
            break
    else:
        return None  # strata of one brightness: nothing to regress on
    solve = np.linalg.pinv(design * root[:, None]) * root  # (terms, strata)
    coef = solve @ rate
    var = np.maximum(counts, 1.0) / w[:, None] ** 2  # of each rate
    icpt, slope = coef[0], coef[1]
    one = np.arange(_ONE_SAMPLE_CELLS) if one_sample is None else np.unique(np.asarray(one_sample, dtype=np.int64))
    peak = int(np.argmax(slope[one]))
    sel = one[max(peak - 1, 0):peak + 2]  # the peak cell and the ones beside it
    shift = -icpt[sel].sum() / max(slope[sel].sum(), 1e-30)
    back = icpt + shift * slope
    comb = solve[0] + shift * solve[1]  # the background as a combination of the strata's rates
    se = np.sqrt((comb[:, None] ** 2 * var).sum(0))
    back = np.where(back > 2 * se, back, 0.0)
    return np.maximum(slope, 0.0), back


class PhotonModel:
    """Raw samples of Poisson photon events and of a detector background,
    with a recording's measured bursts.

    The acquisition records an event of the detector as a burst of one to a
    few consecutive non-zero samples: one pulse, alone or on the boundary of
    two samples, or pulses that follow each other. GIAnT-Python keeps whole
    bursts from dim stretches of a recording, by length (the layout file's
    ``photon/burst_*``). An event of the model starts in its sample, has a
    length drawn from how often each length occurred, and deposits the
    samples of a burst drawn from the examples of that length into its
    sample and the ones after it along the scan (``slot_next``). Parts that
    would go to a slot that is not there are lost, as at the end of a run of
    samples.

    Two kinds of events are drawn. Photon events occur at the rates the
    caller gives. Background events occur at one rate in every sample,
    whatever its brightness; they are smaller (on 847983: 1 300 per million
    samples, mostly 60-110 raw units, against 145 for a mean photon event)
    and make up a sixth of the events of the dimmest samples. Bursts taken
    from dim samples are a mixture of the two; :meth:`from_layout` separates
    them from how the rate of each type of burst changes with brightness
    (:func:`split_events`). With both, a sample's variance per unit mean
    rises from 125 raw units at the dimmest samples to 133 where photon
    events dominate, as measured.

    How an event is divided between consecutive samples sets the covariance
    of neighbouring samples and so part of a registered pixel's noise (24
    raw units per unit mean for photon events, of which the 5% of events
    that span three samples carry a fifth).

    The acquisition zeroes events below half a photon count (about 50 raw
    units; a count is about 105), which makes dim samples photon counts.
    The events of the model add up, which holds while few samples are
    occupied. Where more than a tenth are, the recordings have more
    variance and covariance than that: at 0.5 events per sample, 3% more
    variance, 17% more covariance with the next sample, and covariance up
    to five samples on. The model does not follow that.

    Parameters
    ----------
    bursts : sequence of ndarray
        ``bursts[n - 1]``: ``(examples, n)`` samples of the photon bursts of
        ``n`` samples, in scan order.
    counts : array_like
        How often each length occurred.
    background : tuple, optional
        ``(rate, bursts, counts)``: background events per sample, and their
        bursts as for the photon events.

    Attributes
    ----------
    share : ndarray
        Probability of each length of a photon event.
    mean_parts : ndarray
        Mean raw units a photon event leaves in its own sample and in each
        one after it.
    moments : ndarray
        ``moments[k, l]``: mean product of what a photon event leaves ``k``
        and ``l`` samples after its own.
    p_split, own, spill : float
        Probability that a photon event is longer than one sample;
        ``mean_parts[0]`` and the sum of the rest (``own + spill`` is the
        mean event).
    var_own, var_spill, cov_next : float
        ``moments[0, 0]``, the sum of the other diagonal terms, and the sum
        of the terms one off the diagonal: with the same rate in all slots
        and no background, a sample's variance is rate x (``var_own +
        var_spill``) and its covariance with the next sample rate x
        ``cov_next``.
    background_rate : float
        Background events per sample (0 without).
    background_mean : float
        Mean raw units per sample that the background adds inside a run.
    reach : int
        How many slots before a slot its samples can hold parts of events
        from: the longest burst of either kind, less one. A draw for a
        window needs that many slots before it along each run
        (``FrameEngine``'s ``upstream``).
    """

    def __init__(self, bursts, counts, background=None):
        self.photon = _Bursts(bursts, counts)
        self.background = None
        self.background_rate = 0.0
        if background is not None and background[0] > 0:
            self.background_rate = float(background[0])
            self.background = _Bursts(background[1], background[2])
        self.bursts = self.photon.bursts
        self.share = self.photon.share
        self.mean_parts = self.photon.mean_parts
        self.moments = self.photon.moments
        self.p_split = float(1 - self.share[0])
        self.own = float(self.mean_parts[0])
        self.spill = float(self.mean_parts[1:].sum())
        self.var_own = float(self.moments[0, 0])
        self.var_spill = float(np.trace(self.moments) - self.moments[0, 0])
        self.cov_next = float(np.trace(self.moments, 1))
        self.background_mean = 0.0
        self.reach = len(self.photon.bursts) - 1
        if self.background is not None:
            self.background_mean = self.background_rate * float(self.background.mean_parts.sum())
            self.reach = max(self.reach, len(self.background.bursts) - 1)

    @classmethod
    def from_histograms(cls, height_single, height_split, split_fraction, split_joint=None,
                        examples: int = 16384) -> "PhotonModel":
        """A model of events of one or two samples from histograms of their
        heights and of the earlier sample's share of a split event (the
        layout file's ``photon/height_single``, ``height_split``,
        ``split_fraction`` and, for height and share together,
        ``split_joint``). Bin ``i`` of a height histogram holds the height
        ``i + 1``; the joint histogram has equal height bins over the same
        range. The examples are evenly spaced quantiles."""
        hs = np.asarray(height_single, dtype=np.float64)
        hp = np.asarray(height_split, dtype=np.float64)
        fr = np.asarray(split_fraction, dtype=np.float64)
        if hs.sum() <= 0:
            raise ValueError("no pulses were measured")
        q = (np.arange(examples) + 0.5) / examples
        single = 1.0 + np.searchsorted(np.cumsum(hs) / hs.sum(), q).clip(0, hs.size - 1)
        joint = None if split_joint is None else np.asarray(split_joint, dtype=np.float64)
        if joint is None or joint.sum() <= 0:
            joint = np.outer(hp, fr)  # height and share independent
        if joint.sum() <= 0:
            return cls([single[:, None]], [1.0])
        n_h, n_f = joint.shape
        width = hp.size / n_h
        cdf = np.concatenate([[0.0], np.cumsum(joint.ravel()) / joint.sum()])
        cell = np.searchsorted(cdf[1:], q).clip(0, joint.size - 1)
        # the place within the cell runs through it as the quantile does
        within = (q - cdf[cell]) / np.maximum(cdf[cell + 1] - cdf[cell], 1e-12)
        height = (cell // n_f) * width + (width + 1) / 2
        share = ((cell % n_f) + within) / n_f
        split = np.stack([height * share, height * (1 - share)], 1)
        return cls([single[:, None], split], [hs.sum(), hp.sum()])

    @classmethod
    def from_layout(cls, layout: dict, channel: int = 0) -> "PhotonModel":
        """The model of one channel of a layout file: photon and background
        events from its burst library and its counts by brightness stratum;
        without counts (or with fewer than three strata), the library as
        photon events; without a library, its histograms."""
        counts = layout.get("photon/burst_counts")
        if counts is None or np.asarray(counts)[channel].sum() <= 0:
            joint = layout.get("photon/split_joint")
            return cls.from_histograms(layout["photon/height_single"][channel],
                                       layout["photon/height_split"][channel],
                                       layout["photon/split_fraction"][channel],
                                       None if joint is None else joint[channel])
        kept = np.asarray(layout["photon/burst_examples"])[channel]
        bursts = [np.asarray(layout[f"photon/burst_{n + 1}"])[channel][: kept[n]] for n in range(kept.size)]
        split = None
        if "photon/strata_bursts" in layout:
            cells = [np.asarray(layout[f"photon/burst_cell_{n + 1}"])[channel][: kept[n]] for n in range(kept.size)]
            if cells[0].size:
                split = split_events(layout["photon/strata_mean"][channel], layout["photon/strata_free"][channel],
                                     layout["photon/strata_bursts"][channel], cells[0])
        if split is None:
            return cls(bursts, np.asarray(counts)[channel][: kept.size])
        parts = []
        for cell_rate in split:
            libs, totals = [], []
            for ex, cell in zip(bursts, cells):
                held = np.bincount(cell, minlength=cell_rate.size)
                weight = cell_rate[cell] / np.maximum(held[cell], 1)  # each example's events per sample
                totals.append(weight.sum())
                if weight.sum() > 0:
                    q = (np.arange(ex.shape[0]) + 0.5) / ex.shape[0]
                    pick = np.searchsorted(np.cumsum(weight) / weight.sum(), q).clip(0, ex.shape[0] - 1)
                    libs.append(ex[pick])
                else:
                    libs.append(ex[:0])
            parts.append((libs, np.asarray(totals)))
        (photon, p_counts), (back, b_counts) = parts
        if p_counts.sum() <= 0:
            return cls(bursts, np.asarray(counts)[channel][: kept.size])
        return cls(photon, p_counts, (float(b_counts.sum()), back, b_counts) if b_counts.sum() > 0 else None)

    def gains(self, mean: np.ndarray) -> dict:
        """The moments of a sample per unit of its mean, for samples of mean
        ``mean`` inside a run of equally bright slots: ``g2`` (variance),
        ``c2`` (covariance with the next sample), ``g3`` (third cumulant),
        ``c3a`` and ``c3b`` (third cross-cumulants with the next sample, the
        sample itself and the next one squared). These are the gains of
        GIAnT-Python's registration statistics, which measures them on a
        recording as curves over brightness; here they follow from the
        events: photon events at the rate that gives the mean, and the
        background, whose share makes dim samples' gains lower. A mean below
        the background's has the background's gains."""
        mean = np.asarray(mean, dtype=np.float64)
        rate = np.maximum(mean - self.background_mean, 0.0) / (self.own + self.spill)

        def per_event(lib):
            """Variance, covariance with the next sample and the three third
            cumulants that one event per sample gives."""
            return np.array([np.trace(lib.moments), np.trace(lib.moments, 1), *lib.third])

        total = rate[..., None] * per_event(self.photon)
        level = rate * (self.own + self.spill)
        if self.background is not None:
            total = total + self.background_rate * per_event(self.background)
            level = level + self.background_mean
        with np.errstate(invalid="ignore", divide="ignore"):
            per_mean = np.where(level[..., None] > 0, total / level[..., None], np.nan)
        return {k: per_mean[..., i] for i, k in enumerate(("g2", "c2", "g3", "c3a", "c3b"))}

    def _background(self, slot_next: np.ndarray) -> np.ndarray:
        """Expected background ``(slots,)``."""
        n = np.asarray(slot_next).size
        if self.background is None:
            return np.zeros(n)
        return self.background.expected(np.full(n, self.background_rate), slot_next)

    def expected(self, rate: np.ndarray, slot_next: np.ndarray, background: bool = True,
                 rows: Optional[np.ndarray] = None) -> np.ndarray:
        """Expected samples for photon event rates ``(slots, ...)`` per
        sample: what each slot's own events leave in it, what the events of
        the slots before it pass on, and the background (``background``
        False: the photon events alone, for a second kind of photons that is
        added to samples which already hold the background). ``rows``: of
        these slots (indices) alone."""
        rate = np.asarray(rate)
        out = self.photon.expected(rate, slot_next, rows)
        if background and self.background is not None:
            back = self._background(slot_next)
            out += (back if rows is None else back[rows]).reshape((-1,) + (1,) * (rate.ndim - 1))
        return out

    def rates(self, mean: np.ndarray, slot_next: np.ndarray) -> np.ndarray:
        """Photon event rates whose expected samples are ``mean`` ``(slots,
        ...)``, solved along each run from its first slot; a negative rate
        is set to 0 (the expectation then exceeds ``mean`` there, as it does
        wherever ``mean`` is below the background)."""
        mean = np.asarray(mean, dtype=np.float64)
        if self.background is not None:
            mean = mean - self._background(slot_next).reshape((-1,) + (1,) * (mean.ndim - 1))
        nxt = np.asarray(slot_next, dtype=np.int64)
        before = self.photon.before(nxt)
        rate = np.zeros_like(mean)
        cur = np.flatnonzero(before[0] < 0) if before else np.arange(nxt.size)
        while cur.size:
            passed = np.zeros_like(mean[cur])
            for k, b in enumerate(before, start=1):
                has = b[cur] >= 0
                passed[has] += self.mean_parts[k] * rate[b[cur][has]]
            rate[cur] = np.maximum(mean[cur] - passed, 0.0) / self.mean_parts[0]
            if not before:
                break
            cur = nxt[cur]
            cur = cur[cur >= 0]
        return rate

    MANY = 32
    """Events that start in one sample from which their bursts are drawn as sums (``_Bursts.deposit_many``)."""
    BLOCK = 1 << 23
    """Events drawn at a time, about; each takes some 50 bytes while it is drawn."""

    def draw(self, rate: np.ndarray, slot_next: np.ndarray, rng: np.random.Generator,
             background: bool = True) -> np.ndarray:
        """Samples ``(slots, cycles)`` float32 of Poisson photon events at
        ``rate`` events per sample, and of the background (``background``
        False: the photon events alone).

        The parts of an event that would go to a slot without a next (-1)
        are lost. This is what the recordings show at the end of a run of
        sharing samples, where the scan jumps or the line ends: with the
        slot before them at zero, the samples of run-end slots average 95.5
        (847983) and 97.1 (780125) raw units, as the own parts of the events
        of slots inside a run do (96.2, 97.1), not the 118.6 and 118.9 of
        events that stayed in one sample. A slot whose next is not simulated
        loses those parts in the same way; give the model the engine's
        ``photon_slots`` and ``photon_next``, which include the slots before
        the window's (``reach`` of them are needed), so that nothing is
        missing on the way in.

        The number of events in a sample is a Poisson draw at any rate. Where
        it reaches ``MANY`` (tissue hundreds of times brighter than a
        dendrite's surroundings), sums of their bursts are drawn, not each
        burst: a bright object has 1e7 to 1e8 events in a trial."""
        rate = np.asarray(rate)
        n_slots, n_cycles = rate.shape
        counts = rng.poisson(rate)
        many = np.flatnonzero(counts >= self.MANY)
        n_many = counts.ravel()[many]
        counts.ravel()[many] = 0
        flat = np.flatnonzero(counts)
        each = counts.ravel()[flat]
        del counts
        out = np.zeros(rate.size)

        ends = np.cumsum(each, dtype=np.int64)
        cuts = np.searchsorted(ends, np.arange(self.BLOCK, ends[-1] if ends.size else 0, self.BLOCK))
        for part, n in zip(np.split(flat, cuts), np.split(each, cuts)):
            self.photon.deposit(np.repeat(part, n), n_cycles, slot_next, rng, out)  # one entry per event
        if background and self.background is not None:
            n_back = rng.poisson(self.background_rate * rate.size)
            self.background.deposit(rng.integers(0, rate.size, n_back), n_cycles, slot_next, rng, out)
        if many.size:
            self.photon.deposit_many(many, n_many, n_cycles, slot_next, rng, out)
        return out.reshape(n_slots, n_cycles).astype(np.float32)
