"""Registration maps for exported trials.

An exported trial (``io.TrialFile``) is its registered trial cropped to the
box around the valid pixels (``cropOriginRC``: zero-based, on the registered
grid). GIAnT-Python writes summary maps of every registered trial
(``<stem>_REGSTATS-80Hz.h5``), and virtual trials carry the same maps of
their own movie (``trialmaps.MAPS``). This module finds the statistics file
of an exported trial and reads its maps on the grid of the export, so that
real windows carry them too.

An export does not name its statistics file. Its stem is that of the
baseline file (``baselineFile``: ``<stem>_BASELINE-80Hz.h5``) when the
export used a network baseline, or the attribute ``registrationStem``;
without either, the candidates are the statistics files of the trial's
imaging path (``...DMD<path>``). The pairing is then checked on the data:
the export's mean image against the statistics file's mean on the export's
box. The candidate that agrees best is taken if the two correlate by at
least ``min_r`` over the valid pixels. Candidates under a folder that shares
the trial file's session token (``<mouse>_<date>_<time>`` in its path) are
tried first, and the others only if none of those passes: a session's own
statistics win over an equal copy elsewhere, and a session whose own are of
another registration can still be matched. Among the session's own, those in
the folder nearest to the trial file (the most leading folders in common)
are tried first, and farther ones only if none of the nearer passes: a
session can hold several registrations with the same stems, as the copies of
a GFP recording with injected events do (``<session>/<copy>/f0_export`` and
``<session>/<copy>/motion_correction``), and a copy's trial then takes its
own copy's file without the others being read. A trial whose stem is not known
is thereby told apart from the other trials of its path, whose mean images
differ from it by their noise. The default (0.999) also refuses another registration of
the same trial: the maps must be on the export's grid. On GFP 847983 the
mean image of a copy that was registered separately correlates with the
original's by 0.9998 where both registrations chose the same anchor, by 0.99
where they differ by part of a pixel and by 0.91-0.96 where they differ by
a pixel; the other trials of the path reach 0.92-0.98.

``var_ph`` (the photon variance of a frame value) has the units of the
registered movie squared. An export whose movie is scaled against the
registered one (the ratio of the two mean images) gets it in its own units.
"""

from __future__ import annotations

import functools
import os
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np

from .io import TrialFile, _path_id, unpublished
from .othertrials import MODES
from .trialmaps import MAPS, read_maps

SESSION = re.compile(r"\d{6}_\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}")
"""A session token: mouse, date and time of the recording."""
STATS_NAME = re.compile(r"^(?P<stem>.+)_REGSTATS-\d+Hz\.h5$")
BASELINE_NAME = re.compile(r"^(?P<stem>.+)_BASELINE-\d+Hz\.h5$")
MIN_PIXELS = 16
"""Pixels that the comparison of two mean images needs."""


@functools.lru_cache(maxsize=None)
def _real_folder(folder: str) -> tuple:
    """The parts of a folder's real path: absolute, links followed (once per folder)."""
    return Path(os.path.realpath(folder)).parts


def _shared_folders(a: Path, b: Path) -> int:
    """How many leading folders two files' real paths have in common: a trial file given by a relative path and
    a statistics file under an absolute root (or one of them reached through a link) are compared as they lie."""
    n = 0
    for x, y in zip(_real_folder(str(a.parent)), _real_folder(str(b.parent))):
        if x != y:
            break
        n += 1
    return n


def index_statistics(roots: Iterable) -> dict:
    """The statistics files under ``roots`` (folders, searched at any
    depth) by stem."""
    out = defaultdict(list)
    for root in roots:
        for p in sorted(Path(root).rglob("*_REGSTATS-*Hz.h5")):
            if unpublished(p, root):
                continue
            m = STATS_NAME.match(p.name)
            if m:
                out[m["stem"]].append(p)
    return dict(out)


def trial_stem(attrs: dict) -> Optional[str]:
    """The stem of the registered trial that an export names, if any."""
    stem = attrs.get("registrationStem")
    if isinstance(stem, str) and stem:
        return stem
    m = BASELINE_NAME.match(str(attrs.get("baselineFile") or ""))
    return m["stem"] if m else None


def trial_box(tr: TrialFile) -> tuple:
    """``(r0, r1, c0, c1)`` of an exported trial on the registered grid."""
    origin = tr.attrs.get("cropOriginRC")
    if origin is None:
        raise KeyError(f"{tr.path}: no cropOriginRC")
    r0, c0 = (int(round(float(v))) for v in np.atleast_1d(origin))
    return r0, r0 + tr.n_rows, c0, c0 + tr.n_cols


def statistics_channel(tr: TrialFile) -> int:
    """The channel of the statistics file (zero-based) that the trial
    file's channel was exported from (``channels``: one-based)."""
    ch = tr.attrs.get("channels")
    if ch is None:
        return tr.channel
    return int(round(float(np.atleast_1d(ch)[tr.channel]))) - 1


def agreement(tr: TrialFile, stats_file) -> tuple:
    """How well a statistics file matches an exported trial: the correlation
    of the two mean images over the valid pixels, and the scale of the
    export against the registered movie (least squares). NaN where they
    cannot be compared (no box, another grid, too few pixels)."""
    try:
        ref = read_maps(stats_file, ("mean",), statistics_channel(tr), trial_box(tr))["mean"]
    except (OSError, KeyError, IndexError, ValueError):
        return float("nan"), float("nan")
    ok = tr.valid & np.isfinite(tr.mean_image) & np.isfinite(ref)
    if ok.sum() < MIN_PIXELS:
        return float("nan"), float("nan")
    a, b = tr.mean_image[ok].astype(np.float64), ref[ok]
    if a.std() == 0 or b.std() == 0:
        return float("nan"), float("nan")
    return float(np.corrcoef(a, b)[0, 1]), float((a * b).sum() / (b * b).sum())


def find_statistics(files: Sequence, roots: Iterable, min_r: float = 0.999, channel: int = 0,
                    workers: int = 8) -> tuple:
    """The statistics file of each exported trial (module docstring).

    Parameters
    ----------
    files : sequence of path
        Exported trial files.
    roots : iterable of path
        Folders that hold statistics files, at any depth.
    min_r : float
        The correlation of the mean images that a pairing needs.
    channel : int
        The channel of the trial files (``TrialFile``).
    workers : int
        Threads for checking candidate statistics files across trials (1:
        sequential; result order matches ``files``).

    Returns
    -------
    found : dict
        Trial file (``str`` of the entry of ``files``) -> ``{"file",
        "channel", "box", "r", "scale"}``:
        the statistics file, its channel, the export's box on its grid, the
        correlation of the mean images and the scale of the export against
        the registered movie.
    report : list of str
        One line per trial without a statistics file.
    """
    index = index_statistics(roots)
    by_path = defaultdict(list)
    for s, fl in index.items():
        m = re.search(r"DMD(\d+)$", s)
        if m:
            by_path[int(m.group(1))].extend(fl)

    def pair_one(given):
        fn = Path(given)
        with TrialFile(fn, channel) as tr:
            stem = trial_stem(tr.attrs)
            if stem is not None:
                cands = list(index.get(stem, []))
                what = f"stem {stem}"
            else:
                path = _path_id(tr.attrs.get("path"), fn.parent.name)
                cands = list(by_path.get(int(path), [])) if path is not None and str(path).isdigit() else [
                    p for s, fl in index.items() if re.search(rf"DMD{path}$", s) for p in fl]
                what = f"path {path}"
            token = SESSION.search(fn.as_posix())
            near = [p for p in cands if token and token.group(0) in p.as_posix()]
            best = None
            # the session's own candidates first, the nearest folders before the farther ones; the others only if
            # none of those passes
            by_reach = defaultdict(list)
            for p in near:
                by_reach[_shared_folders(fn, p)].append(p)
            parts = [by_reach[k] for k in sorted(by_reach, reverse=True)] + [[p for p in cands if p not in near]]
            for part in parts:
                for p in part:
                    r, scale = agreement(tr, p)
                    if r == r and (best is None or r > best[1]):
                        best = (p, r, scale)
                if best is not None and best[1] >= min_r:
                    break
            if best is not None and best[1] >= min_r:
                return str(given), {"file": str(best[0]), "channel": statistics_channel(tr),
                                    "box": [int(v) for v in trial_box(tr)], "r": best[1], "scale": best[2]}, None
            if not cands:
                return str(given), None, f"{fn}: no statistics file ({what})"
            if best is None:
                return str(given), None, f"{fn}: {len(cands)} statistics files ({what}), none on the export's grid"
            return str(given), None, (f"{fn}: {len(cands)} statistics files ({what}), the best ({best[0].name}) agrees "
                                      f"with the mean image by r = {best[1]:.3f} only (< {min_r:g})")

    items = list(files)
    if workers > 1 and len(items) > 1:
        with ThreadPoolExecutor(max_workers=min(int(workers), len(items))) as pool:
            results = list(pool.map(pair_one, items))
    else:
        results = [pair_one(g) for g in items]
    found, report = {}, []
    for key, rec, msg in results:
        if rec is not None:
            found[key] = rec
        elif msg is not None:
            report.append(msg)
    return found, report


def export_maps(record: dict, names: Sequence[str] = MAPS) -> dict:
    """The maps of a statistics file on the grid of its exported trial
    (``record``: an entry of ``find_statistics``), ``(rows, cols)`` float32,
    NaN where a pixel has none. ``var_ph`` is in the export's units
    squared."""
    maps = read_maps(record["file"], names, record["channel"], record["box"])
    out = {k: v.astype(np.float32) for k, v in maps.items()}
    for k in ("var_ph", "sess_var_ph"):  # photon variances in the export's units squared, means in its units
        if k in out:
            out[k] *= np.float32(record["scale"] ** 2)
    for k in ("sess_mean",) + MODES:
        if k in out:
            out[k] *= np.float32(record["scale"])
    return out
