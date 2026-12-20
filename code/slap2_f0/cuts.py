"""Context across the cuts of continuous recordings (S9 plan, 3b).

The trial-table builder cuts a continuous acquisition (one recording per path, in ``-CYCLE-`` chunks: 885233,
WISC_TEST_REC, the GFP sessions of December 2026) into trials, so their ends are artificial: the recording goes on,
but each trial is registered and predicted alone, and its last and first frames lose half their context (the
network then sets the baseline 2-4% high at trial ends, ``docs/plan.md``, "Bias at trial edges"). A recording made
of one file per trial (``-TRIALnnnnnn.dat``) has real trial boundaries, and they keep today's behaviour.

**Which ends are cuts.** In the trial table, trials ``t`` and ``t + 1`` of a path are a cut of one acquisition when
they read the same recording file and the next trial starts where the trial ends (``slap2_info/first_line`` of the
next within a line of ``last_line``; the builder repeats the boundary line).

**Grids.** Each trial is registered alone, and contiguous trials' registered grids lie up to about 1.5 px apart
(WISC_TEST_REC: 0.3-1.4 px). Registration reads the raw raster at ``i - margin + motion`` for the registered pixel
``i``, and the brain does not jump at the cut, so a point that trial ``t``'s last frames show at ``i`` the next
trial's first frames show at ``i + s``, ``s = motion_t(end) - motion_next(start)`` (medians over ``EDGE_FRAMES``
frames on either side). The neighbour's frames are moved onto the trial's grid by ``s`` (bilinear), with their own
motion discards and valid pixels; the trial's whole-trial inputs (mean image, variance, maps) stay its own.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import h5py
import numpy as np

EDGE_FRAMES = 8
"""Frames on either side of a cut whose motion gives the grids' offset."""
LINE_TOL = 1.0
"""How far (lines) the next trial's first line may lie from the trial's last for the two to be one recording."""


@dataclass
class Neighbour:
    """A trial-path's neighbour across a cut: its stem, which side (``before`` or ``after``), the offset
    ``shift`` (row, col) of its grid against the trial's (a point at ``i`` on the trial's grid is at ``i + shift``
    on the neighbour's), its registered movie, and ``limit``: the trial's first frame's recording line (before)
    or its last's (after), which the neighbour's context frames must not reach (``DSframes``; None without)."""

    stem: str
    side: str
    shift: np.ndarray
    movie: Optional[Path] = None
    limit: Optional[float] = None


def _decode(x) -> str:
    return x.decode("utf-8", "replace") if isinstance(x, (bytes, np.bytes_)) else str(x)


def read_table(trial_table, keys) -> dict:
    """Datasets of a trial table (``keys``: HDF5 paths such as ``slap2_info/first_line``) in MATLAB's orientation
    (``giant_python.io.hdf5.load_struct_h5``'s: the 2-D+ datasets of a column-major file transposed, strings
    decoded into object arrays), with h5py alone; None for a missing key."""
    out = {}
    with h5py.File(trial_table, "r") as f:
        row_major = bool(np.asarray(f["row_major"][()]).reshape(-1)[0]) if "row_major" in f else False
        for k in keys:
            if k not in f:
                out[k] = None
                continue
            ds = f[k]
            val = np.asarray(ds[()])
            if ds.dtype.kind in "SOU" or h5py.check_string_dtype(ds.dtype) is not None:
                val = np.vectorize(_decode, otypes=[object])(val) if val.size else val.astype(object)
            if not row_major and val.ndim >= 2:
                val = val.T
            out[k] = val
    return out


def failed_in(trial_table) -> set:
    """The (path, trial) pairs (one-based) a trial table marks as failed to register
    (``motion_correction/registration_failed``); none without the flag."""
    flag = read_table(trial_table, ["motion_correction/registration_failed"])["motion_correction/registration_failed"]
    if flag is None:
        return set()
    a = np.atleast_2d(np.asarray(flag, dtype=float))
    return {(d + 1, t + 1) for d, t in zip(*np.nonzero(np.nan_to_num(a) > 0))}


def table_cuts(trial_table) -> dict:
    """The cuts of a trial table: ``{(path, trial): {"before": trial or None, "after": trial or None}}`` with
    one-based paths and trials (the stems' ``T<trial>DMD<path>``) for the trial-paths that have a contiguous
    neighbour of the same recording."""
    t = read_table(trial_table, ["filename", "slap2_info/first_line", "slap2_info/last_line"])
    if any(v is None for v in t.values()):
        return {}
    names = np.atleast_2d(np.asarray(t["filename"], dtype=object))
    first = np.atleast_2d(np.asarray(t["slap2_info/first_line"], dtype=float)).reshape(names.shape)
    last = np.atleast_2d(np.asarray(t["slap2_info/last_line"], dtype=float)).reshape(names.shape)
    out: dict = {}
    for d in range(names.shape[0]):
        for k in range(names.shape[1] - 1):
            a, b = str(names[d, k]).strip(), str(names[d, k + 1]).strip()
            if a and a == b and abs(first[d, k + 1] - last[d, k]) <= LINE_TOL:
                out.setdefault((d + 1, k + 1), {"before": None, "after": None})["after"] = k + 2
                out.setdefault((d + 1, k + 2), {"before": None, "after": None})["before"] = k + 1
    return out


def _motion(adata) -> Optional[np.ndarray]:
    with h5py.File(adata, "r") as f:
        if "motionDSr" not in f or "motionDSc" not in f:
            return None
        return np.stack([np.asarray(f["motionDSr"], float).ravel(), np.asarray(f["motionDSc"], float).ravel()], 1)


def cut_shift(adata_first, adata_second, n: int = EDGE_FRAMES) -> Optional[np.ndarray]:
    """The offset of the second trial's grid against the first's across their cut, ``motion_first(end) -
    motion_second(start)`` (medians over ``n`` frames with motion on either side); None without motion."""
    a, b = _motion(adata_first), _motion(adata_second)
    if a is None or b is None:
        return None
    a, b = a[np.isfinite(a).all(1)], b[np.isfinite(b).all(1)]
    if not len(a) or not len(b):
        return None
    return np.median(a[-n:], 0) - np.median(b[:n], 0)


def _frame_lines(adata) -> Optional[np.ndarray]:
    """Each frame's recording line (``DSframes``), or None."""
    with h5py.File(adata, "r") as f:
        return np.asarray(f["DSframes"], float).ravel() if "DSframes" in f else None


def movie_of(moco: Path, stem: str) -> Optional[Path]:
    """A trial's registered movie (``.h5`` or ``.tif``, the newer where both are; ``registered.registered_movies``'
    rule), or None."""
    found = [p for p in (Path(moco) / f"{stem}_REGISTERED_DOWNSAMPLED-80Hz.{x}" for x in ("tif", "h5")) if p.exists()]
    return max(found, key=lambda p: p.stat().st_mtime) if found else None


def context_frames(nb: Neighbour, adata, total: int, n: int) -> np.ndarray:
    """The neighbour's frame indices next to the cut: its last ``n`` before the trial or its first ``n`` after
    it, leaving out any frame at or beyond the trial's own edge (``limit``: a frame both trials hold, or one
    acquired within the trial's frames, would put the same time in twice)."""
    idx = np.arange(total)
    lines = _frame_lines(adata) if nb.limit is not None else None
    if lines is not None and lines.size >= total:
        lines = lines[:total]
        idx = idx[lines > nb.limit] if nb.side == "after" else idx[lines < nb.limit]
    return idx[:n] if nb.side == "after" else idx[max(idx.size - n, 0):]


def neighbours(moco: Path, stem: str, trial_table) -> list:
    """The trial-path's neighbours across cuts (``Neighbour``), from the trial table and the alignment files in
    ``moco``; none at real boundaries, and none that the trial table marks as failed to register (a failed
    registration can leave files behind)."""
    import re

    m = re.match(r"^(?P<epoch>.+?)T(?P<trial>\d+)DMD(?P<path>\d+)$", stem)
    if m is None or trial_table is None or not Path(trial_table).exists():
        return []
    cuts = table_cuts(trial_table).get((int(m["path"]), int(m["trial"])))
    if not cuts:
        return []
    out = []
    failed = failed_in(trial_table)
    own = Path(moco) / f"{stem}_ALIGNMENTDATA.h5"
    own_lines = _frame_lines(own)
    for side in ("before", "after"):
        t = cuts[side]
        if t is None or (int(m["path"]), int(t)) in failed:
            continue
        other = f"{m['epoch']}T{t}DMD{m['path']}"
        adata = Path(moco) / f"{other}_ALIGNMENTDATA.h5"
        movie = movie_of(moco, other)
        if not adata.exists() or movie is None:
            continue
        s = cut_shift(own, adata) if side == "after" else cut_shift(adata, own)
        if s is None:
            continue
        limit = None if own_lines is None or not own_lines.size else float(
            own_lines[-1] if side == "after" else own_lines[0])
        # cut_shift gives the later grid against the earlier: on the neighbour's grid, the trial's i lies at i + s
        out.append(Neighbour(other, side, s if side == "after" else -s, movie, limit))
    return out


def moved_frames(frames: np.ndarray, shift: np.ndarray) -> np.ndarray:
    """Frames ``(n, rows, cols)`` of a neighbour on the trial's grid: ``out(i) = frames(i + shift)``, bilinear, NaN
    where any of the four pixels has no data or lies off the grid."""
    from scipy import ndimage

    shift = np.asarray(shift, np.float64)
    out = np.empty(frames.shape, np.float32)
    for k, f in enumerate(frames):
        ok = np.isfinite(f)
        x = ndimage.shift(np.where(ok, f, 0.0), -shift, order=1, mode="constant", cval=0.0)
        w = ndimage.shift(ok.astype(np.float64), -shift, order=1, mode="constant", cval=0.0)
        out[k] = np.where(w > 1 - 1e-6, x, np.nan)
    return out


def edge_frames(moco: Path, nb: Neighbour, n: int, channel: int = 0, rule: str = "focus",
                fast_read: bool = False, discard_initial_s: float = 0.0, **thresholds) -> dict:
    """A neighbour's ``n`` frames next to the cut (its last ones before the trial, its first ones after it;
    ``context_frames``), prepared as ``registered.load_registered`` prepares a trial (its own motion discards,
    with ``discard_initial_s``, as NaN) and moved onto the trial's grid: ``movie`` ``(n', rows, cols)``,
    ``discard`` ``(n',)``, ``subpixel`` ``(n', 2)``. HDF5 and TIFF movies."""
    from .io import subpixel_blur
    from .registered import motion_discards, read_pages_direct

    adata = Path(moco) / f"{nb.stem}_ALIGNMENTDATA.h5"
    movie = nb.movie if nb.movie is not None else movie_of(moco, nb.stem)
    with h5py.File(adata, "r") as f:
        n_ch = int(np.asarray(f["numChannels"]).ravel()[0])
        hz = float(np.asarray(f["alignHz"]).ravel()[0])
        rne = np.asarray(f["recNegErr"]).ravel()
        mr = np.asarray(f["motionDSr"]).ravel() if "motionDSr" in f else None
        mc = np.asarray(f["motionDSc"]).ravel() if "motionDSc" in f else None
    if Path(movie).suffix == ".h5":
        with h5py.File(movie, "r") as f:
            data = f[next(iter(f.keys()))]
            total = data.shape[0] // n_ch
            idx = context_frames(nb, adata, total, int(n))
            pages = read_pages_direct(data, [i * n_ch + channel for i in idx]) if fast_read and idx.size else None
            if pages is None:
                pages = (np.stack([data[i * n_ch + channel] for i in idx]) if idx.size
                         else np.zeros((0,) + data.shape[1:]))
    else:
        import tifffile

        with tifffile.TiffFile(movie) as t:
            total = len(t.pages) // n_ch
            idx = context_frames(nb, adata, total, int(n))
            pages = (t.asarray(key=[int(i) * n_ch + channel for i in idx]).reshape(idx.size, *t.pages[0].shape)
                     if idx.size else np.zeros((0,) + t.pages[0].shape))
    frames = pages.astype(np.float32).transpose(0, 2, 1)
    disc, _ = motion_discards(adata.parent, nb.stem, total, hz, rne, discard_initial_s=discard_initial_s, rule=rule,
                              **thresholds)
    d = np.asarray(disc, bool)[idx]
    frames[d] = np.nan
    sub = (subpixel_blur(mr[:total], mc[:total], disc)[idx] if mr is not None and mc is not None
           else np.zeros((idx.size, 2), np.float32))
    return {"movie": moved_frames(frames, nb.shift), "discard": d, "subpixel": np.asarray(sub, np.float32)}
