"""Read trial files written by ``code/matlab/exportF0TrainingData.m``.

Each file holds one trial of one imaging path on the trial's 80 Hz registered
grid, cropped to the box around the valid pixels. Arrays (C order):

    movie       (channel, frame, row, col)  registered movie, NaN where not
                                            imaged or discarded
    activity    (channel, frame, row, col)  GIAnT's fitted activity, same grid
                                            and timing; target = movie - activity
    mean_image  (channel, row, col)
    varfac      (row, col) or (frame, row, col); TrialFile.varfac is relative to its median over valid pixels
    mask/valid, mask/labeled, mask/footprint_support   (row, col) uint8
    mask/activity  (frame, row, col) uint8, optional   samples a source may be active in
                                            (GIAnT-Python ``giant export-f0 --activity-mask``);
                                            attribute activityMaskTauSeconds = the decay constant
                                            its widening used (absent: written before GIAnT-Python#77,
                                            widened by channel 2's tau2, 0.15 s)
    frame/discard, frame/motion_row, ...               (frame,)
    sources/peak_row, sources/peak_col                 (source,)

Attributes on the root group hold QC and provenance (see the export function).
"""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np


SYNC_SHARE, SYNC_TIMES, SYNC_MARGIN = 0.15, 3.0, 2
"""What ``TrialFile.synchronous`` calls many active sources: this share of the footprints' pixels, this many times the
trial's median share; and the frames around such moments that count as well."""


@dataclass
class Patch:
    """A window of a trial; positions outside the trial are NaN (movie) or 0."""

    movie: np.ndarray  # (frame, row, col) float32, NaN = no data
    activity: np.ndarray  # (frame, row, col) float32
    mean_image: np.ndarray  # (row, col) float32, NaN outside the trial
    varfac: np.ndarray  # (row, col) or (frame, row, col) float32
    labeled: np.ndarray  # (row, col) bool
    support: np.ndarray  # (row, col) bool
    origin: tuple[int, int, int]  # (frame, row, col) of the window's corner
    # (frame, row, col) bool, the export's mask/activity when read (TrialFile.read(activity_mask=True)); False
    # outside the trial
    activity_mask: np.ndarray | None = None
    # (frame, 2) float32, subpixel bilinear blur [4*fr*(1-fr), 4*fc*(1-fc)] in [0, 1]; 0 on discarded/outside frames
    subpixel: np.ndarray | None = None


def motion_steps(motion_r: np.ndarray, motion_c: np.ndarray, reach: tuple = (1, 2)) -> np.ndarray:
    """How far the sample moved between frames (px) near each frame, ``(T,)`` float32: the largest step from
    ``reach[0]`` frames after a frame to ``reach[1]`` frames before it (its own step is into it). 0 where a shift is
    not finite."""
    d = np.nan_to_num(np.hypot(np.diff(np.asarray(motion_r, np.float64).ravel()),
                               np.diff(np.asarray(motion_c, np.float64).ravel())))
    d = np.concatenate([[0.0], d])
    out = d.copy()
    for k in range(1, reach[0] + 1):
        out[:-k] = np.maximum(out[:-k], d[k:])
    for k in range(1, reach[1] + 1):
        out[k:] = np.maximum(out[k:], d[:-k])
    return out.astype(np.float32)


def subpixel_blur(motion_r: np.ndarray, motion_c: np.ndarray,
                  discard: np.ndarray | None = None) -> np.ndarray:
    """Frame-level subpixel bilinear blur ``[4*fr*(1-fr), 4*fc*(1-fc)]``:
    ``(T, 2)`` float32 in ``[0, 1]``, 0 at integer shifts and on non-finite or
    discarded frames, 1 at half-pixel shifts where single-voxel shot-noise
    variance drops to 0.25x along both axes."""
    mr = np.asarray(motion_r, np.float64).ravel()
    mc = np.asarray(motion_c, np.float64).ravel()
    ok = np.isfinite(mr) & np.isfinite(mc)
    if discard is not None:
        ok = ok & ~np.asarray(discard, bool).ravel()[: mr.size]
    fr = np.mod(np.where(ok, mr, 0.0), 1.0)
    fc = np.mod(np.where(ok, mc, 0.0), 1.0)
    out = np.stack([4.0 * fr * (1.0 - fr), 4.0 * fc * (1.0 - fc)], axis=-1).astype(np.float32)
    out[~ok] = 0.0
    return out


def read_pages_direct(data, pages) -> np.ndarray | None:
    """Pages of an HDF5 dataset stored one chunk per page, gzip-compressed or
    not and no other filter (GIAnT-Python's registered movies), read chunk by
    chunk with ``read_direct_chunk`` and decompressed here: the same bytes as
    ``data[pages]``, several times faster than h5py's strided selection
    (``data[c::2]``, the activity channel of an interleaved movie). None when
    the dataset is stored otherwise (the caller then reads it through h5py)."""
    import zlib
    shape = tuple(data.shape)
    if data.chunks != (1,) + shape[1:]:
        return None
    plist = data.id.get_create_plist()
    filters = [plist.get_filter(i)[0] for i in range(plist.get_nfilters())]
    if filters not in ([], [h5py.h5z.FILTER_DEFLATE]):
        return None
    out = np.empty((len(pages),) + shape[1:], data.dtype)
    zero = (0,) * (len(shape) - 1)
    size = int(np.prod(shape[1:])) * data.dtype.itemsize + 1
    try:
        for k, i in enumerate(pages):
            mask, raw = data.id.read_direct_chunk((int(i),) + zero)
            if mask:  # a filter was skipped for this chunk
                return None
            buf = zlib.decompress(raw, bufsize=size) if filters else raw
            out[k] = np.frombuffer(buf, data.dtype).reshape(shape[1:])
    except (KeyError, RuntimeError, ValueError, OSError, zlib.error):  # e.g. a chunk never written
        return None
    return out


def _discard_masked_varfac(ds, discard: np.ndarray, n_max: int | None = None,
                           chunk: int = 256) -> np.ndarray:
    """Mean of a 3-D ``varfac`` dataset ``(frame, ...)`` over ``~discard``
    frames in ``chunk``-frame blocks (falls back to all frames if all are
    discarded), avoiding full-movie copies and motion-spike contamination."""
    n = int(ds.shape[0]) if n_max is None else min(int(ds.shape[0]), int(n_max))
    disc = np.asarray(discard, bool).ravel()[:n]
    use_keep = (~disc).any()
    tot = np.zeros(ds.shape[1:], np.float64)
    cnt = np.zeros(ds.shape[1:], np.int64)
    for t0 in range(0, n, chunk):
        t1 = min(t0 + chunk, n)
        keep = ~disc[t0:t1] if use_keep else np.ones(t1 - t0, bool)
        if not keep.any():
            continue
        blk = read_pages_direct(ds, range(t0, t1)) if isinstance(ds, h5py.Dataset) else None
        blk = np.asarray(ds[t0:t1]) if blk is None else blk
        for frame in blk[keep]:
            fin = np.isfinite(frame)
            tot += np.where(fin, frame, 0)
            cnt += fin
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(cnt > 0, tot / cnt, np.nan).astype(np.float32)


def read_mean_image(f: h5py.File, channel: int = 0) -> np.ndarray:
    """A trial's mean image (row, col) for one channel. Exports of
    one-channel recordings store it as (row, col), without the channel axis
    (MATLAB drops the trailing singleton when writing), so indexing it by
    channel would return its first row."""
    ds = f["mean_image"]
    if ds.ndim == 2:
        if channel != 0:
            raise IndexError(f"{f.filename}: one-channel mean image, no channel {channel}")
        return ds[:]
    return ds[channel]


SILO_HZ = 200.0  # SILo's frame rate, in which the exporter widens the activity mask


class TrialFile:
    """Lazy access to one exported trial."""

    def __init__(self, path: str | Path, channel: int = 0):
        self.path = Path(path)
        self.channel = channel
        self._active_share = None  # synchronous()
        self._near_support = None  # support_within(): (px, mask)
        self._f = h5py.File(self.path, "r")
        self.n_channels, self.n_frames, self.n_rows, self.n_cols = self._f["movie"].shape
        self.attrs = {k: _scalar(v) for k, v in self._f.attrs.items()}
        self.valid = self._f["mask/valid"][:].astype(bool)
        self.labeled = self._f["mask/labeled"][:].astype(bool)
        self.support = self._f["mask/footprint_support"][:].astype(bool)
        self.has_activity_mask = "mask/activity" in self._f
        tau = self.attrs.get("activityMaskTauSeconds")
        # None: no mask, or a mask written before GIAnT-Python#77 (widened by tau2 = 0.15 s)
        self.activity_mask_tau_s = float(tau) if tau is not None and self.has_activity_mask else None
        self.discard = self._f["frame/discard"][:].astype(bool)
        self.mean_image = read_mean_image(self._f, channel).astype(np.float32)
        vf_ds = self._f["varfac"]
        self.has_frame_varfac = vf_ds.ndim == 3
        vf = vf_ds[:].astype(np.float32) if vf_ds.ndim == 2 else _discard_masked_varfac(vf_ds, self.discard)
        # relative to its median over the imaged pixels, so the network input
        # does not depend on the window (idempotent: a simulated trial saved
        # from this keeps it)
        ok = self.valid & np.isfinite(vf) & (vf > 0)
        self.varfac_ref = float(np.median(vf[ok])) if ok.any() else 1.0
        self.varfac = vf / np.float32(self.varfac_ref)
        if "frame/motion_row" in self._f and "frame/motion_col" in self._f:
            self.subpixel = subpixel_blur(self._f["frame/motion_row"][:], self._f["frame/motion_col"][:], self.discard)
            self.steps = motion_steps(self._f["frame/motion_row"][:], self._f["frame/motion_col"][:])
        else:
            self.subpixel = np.zeros((self.n_frames, 2), np.float32)
            self.steps = np.zeros(self.n_frames, np.float32)
        good = self.valid & np.isfinite(self.mean_image)
        # one scale per trial, so inputs and outputs are O(1)
        self.scale = float(np.nanmedian(self.mean_image[good])) if good.any() else 1.0

    def close(self) -> None:
        self._f.close()

    def __enter__(self) -> "TrialFile":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def mask_extra_frames(self, widen_tau: float) -> int:
        """Frames to add after every masked frame of ``mask/activity`` so that its forward widening is ``widen_tau``
        decay constants instead of the export's (attributes activityMaskWidenTau, activityMaskTauSeconds); 0 for
        ``widen_tau`` 0 (the mask as exported). A mask cannot be narrowed: ValueError. The exporter widens in SILo's
        200 Hz frames and then takes the nearest 80 Hz frames, so the same widening spans one frame more or less
        depending on when the event ends: this is the upper bound, a mask that holds the one made at ``widen_tau``
        (at most 2 frames longer after an event)."""
        if not widen_tau:
            return 0
        made = self.attrs.get("activityMaskWidenTau")
        if self.activity_mask_tau_s is None or made is None:
            raise ValueError(f"{self.path}: its activity mask does not say how it was widened "
                             "(activityMaskTauSeconds, activityMaskWidenTau); it cannot be widened further")
        if widen_tau < float(made):
            raise ValueError(f"{self.path}: its activity mask is widened by {float(made):g} decay constants, more "
                             f"than the {widen_tau:g} asked for")
        # whole frames that cover the added time at any event phase, plus one SILo frame for its own rounding
        hz = float(self.attrs.get("alignHz", 80.0))
        extra_s = (widen_tau - float(made)) * self.activity_mask_tau_s
        return int(np.ceil((extra_s + 1 / SILO_HZ) * hz - 1e-6)) if extra_s > 0 else 0

    def support_within(self, px: float) -> np.ndarray:
        """The pixels within ``px`` of a footprint's (``footprint_support``), ``(rows, cols)``."""
        if px <= 0:
            return self.support
        if self._near_support is None or self._near_support[0] != px:
            self._near_support = (px, _dilate_disk(self.support, px))
        return self._near_support[1]

    def synchronous(self, widen_tau: float = 0.0) -> np.ndarray:
        """The frames ``(frames,)`` in which many sources are active at once: the share of all footprints' pixels that
        ``mask/activity`` marks is above ``SYNC_SHARE`` and ``SYNC_TIMES`` its median over the trial, or was within
        ``SYNC_MARGIN`` frames (and ``mask_extra_frames`` before). Kept in the shared cache (``diskcache``)."""
        from .diskcache import cache_dir, publish

        if self._active_share is None:
            kept, st = cache_dir(), os.stat(self.path)
            if kept is not None:
                key = hashlib.sha1(f"{self.path.resolve()}|{st.st_size}|{st.st_mtime_ns}|1".encode()).hexdigest()[:20]
                kept = kept / "synchrony" / f"{key}.npy"
                if kept.exists():
                    try:
                        self._active_share = np.load(kept)
                    except (OSError, ValueError, EOFError):  # unreadable: made again
                        pass
            if self._active_share is None:
                at, ds = np.flatnonzero(self.support & self.valid), self._f["mask/activity"]
                share = np.zeros(self.n_frames, np.float32)
                if at.size:
                    for a in range(0, self.n_frames, 256):
                        block = ds[a:a + 256]
                        share[a:a + len(block)] = (block.reshape(len(block), -1)[:, at] > 0).mean(1)
                self._active_share = share
                if kept is not None:
                    publish(kept, lambda f: np.save(f, share))
        share = self._active_share
        on = share > max(SYNC_SHARE, SYNC_TIMES * float(np.median(share)))
        near = np.convolve(on, np.ones(2 * SYNC_MARGIN + 1), "same") > 0
        return _dilate_forward(near[:, None, None], self.mask_extra_frames(widen_tau))[:, 0, 0]

    def read(self, t0: int, nt: int, r0: int, nr: int, c0: int, nc: int, activity_mask: bool = False,
             frame_varfac: bool = False, mask_widen_tau: float = 0.0, mask_widen_px: float = 0.0) -> Patch:
        """Window starting at (t0, r0, c0) of size (nt, nr, nc); may extend past
        the trial on any side, where it is filled with NaN (movie) or 0.
        ``activity_mask`` also reads ``mask/activity`` (KeyError without it),
        its forward widening raised to ``mask_widen_tau`` decay constants
        (``mask_extra_frames``; 0: as exported) and its pixels widened by
        ``mask_widen_px``;
        ``frame_varfac`` returns ``varfac`` as ``(nt, nr, nc)``."""
        if activity_mask and not self.has_activity_mask:
            raise KeyError(f"{self.path}: no mask/activity (export with giant export-f0 --activity-mask)")
        if not (np.isfinite(mask_widen_px) and mask_widen_px >= 0):
            raise ValueError(f"mask_widen_px must be finite and >= 0, not {mask_widen_px}")
        movie = np.full((nt, nr, nc), np.nan, np.float32)
        activity = np.zeros((nt, nr, nc), np.float32)
        am = np.zeros((nt, nr, nc), bool) if activity_mask else None
        sub = np.zeros((nt, 2), np.float32)
        ts, te = max(t0, 0), min(t0 + nt, self.n_frames)
        rs, re = max(r0, 0), min(r0 + nr, self.n_rows)
        cs, ce = max(c0, 0), min(c0 + nc, self.n_cols)
        mean = np.full((nr, nc), np.nan, np.float32)
        vf = np.zeros((nt, nr, nc) if frame_varfac else (nr, nc), np.float32)
        lab = np.zeros((nr, nc), bool)
        sup = np.zeros((nr, nc), bool)
        if ts < te and rs < re and cs < ce:
            dt, dr, dc = slice(ts - t0, te - t0), slice(rs - r0, re - r0), slice(cs - c0, ce - c0)
            ch = self.channel
            movie[dt, dr, dc] = self._f["movie"][ch, ts:te, rs:re, cs:ce]
            activity[dt, dr, dc] = self._f["activity"][ch, ts:te, rs:re, cs:ce]
            if am is not None:
                k = self.mask_extra_frames(mask_widen_tau)
                a = max(0, ts - k)  # the frames before the window reach into it
                e = int(np.ceil(mask_widen_px))  # the pixels beside the window reach into it
                r, c = max(0, rs - e), max(0, cs - e)
                m = self._f["mask/activity"][a:te, r:re + e, c:ce + e] > 0
                am[dt, dr, dc] = _dilate_disk(_dilate_forward(m, k)[ts - a:], mask_widen_px)[:, rs - r:re - r, cs - c:ce - c]
            valid = self.valid[rs:re, cs:ce]
            disc_t = self.discard[ts:te]
            movie[dt, dr, dc][:, ~valid] = np.nan
            movie[dt, dr, dc][disc_t] = np.nan
            mean[dr, dc] = np.where(valid, self.mean_image[rs:re, cs:ce], np.nan)
            sub[dt] = self.subpixel[ts:te]
            if frame_varfac:
                if self.has_frame_varfac:
                    v3 = self._f["varfac"][ts:te, rs:re, cs:ce].astype(np.float32) / np.float32(self.varfac_ref)
                    v3 = np.nan_to_num(v3, nan=0.0, posinf=0.0, neginf=0.0)
                    v3[:, ~valid] = 0.0
                    v3[disc_t] = 0.0
                    vf[dt, dr, dc] = v3
                else:
                    v2 = np.where(valid, np.nan_to_num(self.varfac[rs:re, cs:ce]), 0.0)
                    vf[dt, dr, dc] = np.where(disc_t[:, None, None], 0.0, v2[None])
            else:
                vf[dr, dc] = np.nan_to_num(self.varfac[rs:re, cs:ce])
            lab[dr, dc] = self.labeled[rs:re, cs:ce] & valid
            sup[dr, dc] = self.support[rs:re, cs:ce] & valid
        return Patch(movie, activity, mean, vf, lab, sup, (t0, r0, c0), am, sub)


def _dilate_disk(m: np.ndarray, px: float) -> np.ndarray:
    """(..., row, col) bool: True where any pixel within ``px`` is."""
    if px <= 0:
        return m
    e, (h, w), out = int(np.ceil(px)), m.shape[-2:], m.copy()
    for i in range(-e, e + 1):
        for j in range(-e, e + 1):
            if (i or j) and i * i + j * j <= px * px and abs(i) < h and abs(j) < w:
                out[..., max(i, 0):h + min(i, 0), max(j, 0):w + min(j, 0)] |= \
                    m[..., max(-i, 0):h - max(i, 0), max(-j, 0):w - max(j, 0)]
    return out


def _dilate_forward(m: np.ndarray, k: int) -> np.ndarray:
    """(frame, ...) bool: True where any of the frame itself and the ``k`` before it is."""
    if k <= 0:
        return m
    c = np.cumsum(m, axis=0, dtype=np.int32)
    c[k + 1:] = c[k + 1:] - c[:-k - 1].copy()
    return c > 0


def _scalar(v):
    a = np.asarray(v)
    if a.dtype.kind in "SO":
        return a.astype(str).item() if a.size == 1 else a.astype(str).tolist()
    return a.item() if a.size == 1 else a.tolist()


UNPUBLISHED = ("_staging", "_failed", "_work")
"""Folders of ``gfp_copies``' results (OUT) that hold no published recording: one being built, a failed
attempt's logs, and the default work folder."""


def unpublished(path: str | Path, root: str | Path) -> bool:
    """Whether ``path`` lies, below ``root``, in one of the ``UNPUBLISHED`` folders (a scan of a whole results
    folder, OUT, would reach them; a recording's own folder holds none). Training, statistics and layout discovery
    never read them."""
    try:
        parts = Path(path).relative_to(root).parts[:-1]
    except ValueError:
        parts = Path(path).parts[:-1]
    return any(p in UNPUBLISHED for p in parts)


def list_trials(root: str | Path) -> list[Path]:
    """All exported trial files (trial_<digits>.h5 with a movie) under a folder,
    at any depth, outside unpublished folders (``unpublished``). Other HDF5 files
    that sit next to them, such as GIAnT's trial_table.h5, are skipped."""
    out = []
    for p in sorted(Path(root).rglob("trial_*.h5")):
        if not p.stem[len("trial_"):].isdigit() or unpublished(p, root):
            continue
        try:
            with h5py.File(p, "r") as f:
                if "movie" in f and "activity" in f:
                    out.append(p)
        except OSError:
            continue
    return out


def _path_id(attr, folder: str) -> int | str:
    """An imaging path's number from the exporter's ``path`` attribute or,
    without it, from the folder name (Path2 -> 2), so both name one path."""
    if attr is not None:
        try:
            return int(float(attr))
        except (TypeError, ValueError):
            pass
    m = re.fullmatch(r"(?i)path_?(\d+)", folder)
    return int(m.group(1)) if m else folder


def filter_trials(files: list[Path], min_peak_r: float = 0.3, min_path_trials: int = 4) -> tuple[list[Path], list[str]]:
    """Leave out trials whose activity calibration failed, and imaging paths
    left with too few trials. Returns the kept files, in the order given,
    and one report line per trial or path left out.

    - Calibration: the exporter aligns GIAnT's activity with the movie
      (offset and blur; older exports also scaled it) and
      records how well its peaks match (attribute ``peakR``, a correlation,
      so the scale does not enter). Below
      ``min_peak_r`` the fit does not describe the movie: in the 2025-2026
      exports 34 of 3,026 trials scored 0.03-0.27, with the gain and blur
      pinned at their bounds, against 0.30 or more for the rest (median
      0.43). Their training target (movie - activity) is wrong wherever the
      activity is.
    - Paths: a path with fewer than ``min_path_trials`` trials left after
      the calibration cut is left out whole. This applies only to paths of
      calibrated exports (some trial has ``peakR``); trials of older or
      synthetic files without it are never left out.
    0 turns either rule off.
    """
    info = []
    for f in files:
        with h5py.File(f, "r") as h:
            a = {k: _scalar(h.attrs[k]) for k in ("label", "path", "trial", "peakR") if k in h.attrs}
        digits = f.stem[len("trial_"):]
        trial = int(a["trial"]) if "trial" in a else (int(digits) if digits.isdigit() else 0)
        info.append((str(a.get("label", f.parent.parent.name)), _path_id(a.get("path"), f.parent.name), trial,
                     float(a["peakR"]) if "peakR" in a else float("nan")))
    reasons, report = filter_records(info, min_peak_r, min_path_trials)
    return [f for f, why in zip(files, reasons) if why is None], report


def filter_records(records, min_peak_r: float = 0.3, min_path_trials: int = 4) -> tuple[list[str | None], list[str]]:
    """The rules of ``filter_trials`` on (session label, path, trial, peak r)
    records, e.g. from an export's ``export_summary.json``: why each record
    is left out (None: kept), and the report lines."""
    report, reasons = [], [None] * len(records)
    if min_peak_r > 0:
        for i, (s, p, t, r) in enumerate(records):
            if r < min_peak_r:  # NaN (no attribute) compares False and is kept
                reasons[i] = f"calibration failed (peak r {r:.2f} < {min_peak_r:g})"
                report.append(f"{s} path {p} trial {t}: {reasons[i]}")
    if min_path_trials > 0:
        kept: dict[tuple, int] = {}
        calibrated: set[tuple] = set()
        for i, (s, p, _, r) in enumerate(records):
            kept[(s, p)] = kept.get((s, p), 0) + (reasons[i] is None)
            if r == r:  # has peakR
                calibrated.add((s, p))
        for key in sorted(calibrated, key=str):
            if kept[key] < min_path_trials:
                report.append(f"{key[0]} path {key[1]}: left out whole, {kept[key]} usable trials "
                              f"(< {min_path_trials})")
                for i, (s, p, _, _) in enumerate(records):
                    if (s, p) == key and reasons[i] is None:
                        reasons[i] = f"path left out whole: {kept[key]} usable trials (< {min_path_trials})"
    return reasons, report
