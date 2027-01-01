"""Training windows from virtual trials (``virtual``, ``rawsim``).

A template is one registered trial and imaging path: its layout file
(``<stem>_F0LAYOUT.h5``: the raster, the frame lines, the registration's
motion and the photon model), registration's statistics of it
(``<stem>_REGSTATS-80Hz.h5``: the mean image, which becomes the tissue, the
valid frames per pixel, and the terms of the photon-noise expectations) and,
for activity, the event statistics of its path. No movie is needed.

A virtual trial is rendered whole at a window's pixels: the maps that the
network sees (``trialmaps``) are those of a trial, as registration computes
them for a recording, not of a window. ``VirtualWindowDataset`` therefore
renders one virtual trial for every ``per_trial`` consecutive items and cuts
each item's frames from it; consecutive items go to one worker, which keeps
the last render.

An item has the fields of ``data.WindowDataset``'s, so that a model can be
trained on both kinds, with these meanings:

``movie``        all photons
``target``       the noise-free baseline (``truth``)
``noisy``        the baseline's photons alone (``quiet``): the noise head then
                 learns the variance of the movie without events, where
                 ``movie - activity`` holds the events' own photon noise
``weight``       1 where the movie has data
``mean_image``, ``var_map``   the virtual trial's own mean and variance
``varfac``       the statistics file's ``var_q`` (the frame formation's
                 variance per unit gain, which ``varFacDS`` measures) over
                 its median on the valid pixels
``gain``         the photon variance per unit mean of a frame value, median
                 over the template's valid pixels
``scale``        the template's (median of its mean image on valid pixels)
``mean_act``, ``support``, ``labeled``   the mean of the noise-free activity,
                 the pixels inside a source's footprint, the field's labeled
                 pixels

and, new, the trial's normalised maps ``slow_rel``, ``fast_rel``,
``fast_skew_rel`` and the photon variance of a frame value ``var_ph``
(``trialmaps.trial_maps``, gains measured on the render's samples).

Orientation: rows and columns of the registered grid, as registration's
statistics and the exports have them.
"""

from __future__ import annotations

import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Iterable, Optional, Sequence

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from . import fieldfit
from .data import Lit, SessionShares, WindowConfig, _dilate_time, drop_others, drops, frame_emphasis
from .depthimage import recording_depth
from .io import _path_id, _scalar, motion_steps, subpixel_blur, unpublished
from .othertrials import MODES, SVD as OTHERS_SVD, is_others, quiet, recording_modes, top_modes
from .rawsim import FrameEngine, PhotonModel, read_layout
from .regmaps import SESSION, STATS_NAME
from .sessionmaps import SQUARED, base_name, is_session
from .sharedchange import SharedField, basis_images, empty_window, flip_window
from .trialmaps import (GEOMETRY, MAPS, SVD_BIN, SVD_MAPS, gain_curves, gains_at, moments, read_maps,
                        shared_modes_from_bins, stored_svd_geometry, svd_geometry_from_engine, trial_maps)
from .virtual import (EventConfig, EventStats, SceneConfig, bright_object, depth_steps, draw_scene, draw_sources, labeled_pixels,
                      labeled_threshold, mode_courses, render, tissue_rate)

FIELD_MAPS = ("fast_skew_rel", "others_fast_skew_rel", "sigma8_ph")
LAYOUT_NAME = re.compile(r"^(?P<stem>.+)_F0LAYOUT\.h5$")


def index_layouts(roots: Iterable) -> dict:
    """The layout files under ``roots`` (folders, searched at any depth) by
    stem."""
    out = defaultdict(list)
    for root in roots:
        for p in sorted(Path(root).rglob("*_F0LAYOUT.h5")):
            if unpublished(p, root):
                continue
            m = LAYOUT_NAME.match(p.name)
            if m:
                out[m["stem"]].append(p)
    return dict(out)


def _same_trial(layout_file: Path, stats_file: Path) -> bool:
    """Whether a layout file and a statistics file can be of one registered
    trial: the same grid, the same number of frames and, where both name
    it, the same alignment file."""
    try:
        with h5py.File(layout_file, "r") as lay, h5py.File(stats_file, "r") as st:
            at = lay.attrs
            grid = (int(at["window_cols"]) + 2 * int(at["margin"]), int(at["window_rows"]) + 2 * int(at["margin"]))
            if tuple(st["maps/mean"].shape[1:]) != grid:  # the statistics file holds (channels, cols, rows)
                return False
            if "n_frames" in st.attrs and int(st.attrs["n_frames"]) != lay["frames/lines"].shape[0]:
                return False
            names = [str(a.attrs["alignment"]) for a in (lay, st) if "alignment" in a.attrs]
            return len(set(names)) <= 1
    except (OSError, KeyError, ValueError):
        return False


def _no_photon_model(layout_file: Path, channel: int) -> Optional[str]:
    """Why a layout file gives no photon model for ``channel``, or None if it gives one. A trial-path in which no
    pulses were measured has neither a burst library nor height histograms: the noise of a virtual trial could
    not be drawn from it. The conditions are those of ``PhotonModel.from_layout``, read from the file's pulse
    counts alone (a burst library with counts and examples, else the height histogram of single pulses): reading
    every layout whole to build its model took 20 minutes for 900 trials on Code Ocean's data mounts."""
    try:
        with h5py.File(layout_file, "r") as f:
            if "photon/burst_counts" in f:
                counts = np.asarray(f["photon/burst_counts"][channel], dtype=np.float64)
                if counts.sum() > 0:  # the library: a burst length that occurred and has examples
                    kept = np.asarray(f["photon/burst_examples"][channel])
                    n = min(counts.size, kept.size)
                    return None if np.any((counts[:n] > 0) & (kept[:n] > 0)) else "no pulses were measured"
            if "photon/height_single" not in f:
                return "no photon/height_single"
            single = np.asarray(f["photon/height_single"][channel], dtype=np.float64)
            return None if single.sum() > 0 else "no pulses were measured"
    except (OSError, KeyError, IndexError, ValueError) as e:
        return str(e) or type(e).__name__


def find_templates(found: dict, roots: Iterable, events: bool = True, workers: int = 8) -> tuple:
    """The templates of exported trials: for each trial with a statistics
    file (``regmaps.find_statistics``) its layout file and, for activity,
    the event statistics of its path.

    The layout file has the statistics file's stem (``<stem>_F0LAYOUT.h5``)
    and must be of the same registered trial (grid, frames, alignment
    file) and hold pulses of the trial's channel (what
    ``PhotonModel.from_layout`` needs: a trial-path without any measured
    pulses is no template). The candidates are the files under ``roots`` and the one beside
    the statistics file, whether it lies under ``roots`` or not. Of several
    the one in the statistics file's folder comes first, then the ones
    under a folder with its session token; a trial with more than one left
    has none. The event statistics are the
    export's ``event_statistics.json`` (two folders above the trial file,
    with ``export_summary.json``) for the trial's path (its ``path``
    attribute, or its folder's name: ``Path2``).

    Parameters
    ----------
    found : dict
        Trial file -> its record of ``find_statistics``.
    roots : iterable of path
        Folders that hold layout files, at any depth.
    events : bool
        Read the event statistics (False: templates without activity).
    workers : int
        Threads for checking layout and pulse models across trials (1:
        sequential; result order matches ``found``).

    Returns
    -------
    templates : dict
        Trial file -> ``(layout file, statistics file, EventStats or None,
        channel)``, an entry of ``VirtualWindowDataset``'s ``templates``.
    report : list of str
        One line per trial without a layout file or without a photon
        model in it, and one per export and path whose event statistics
        could not be read (its templates have no activity).
    """
    index = index_layouts(roots)
    real = {p: p.resolve() for ps in index.values() for p in ps}  # once per file, not once per trial

    def check_one(entry):
        fn, rec = entry
        stats_file = Path(rec["file"])
        m = STATS_NAME.match(stats_file.name)
        pool = {}  # by resolved path: a file reached through two roots, or beside the statistics file, counts once
        if m:
            for p in index.get(m["stem"], []):
                pool.setdefault(real[p], p)
            beside = stats_file.with_name(f"{m['stem']}_F0LAYOUT.h5")
            if beside.exists():
                pool.setdefault(beside.resolve(), beside)
        folder = stats_file.resolve().parent
        token = SESSION.search(stats_file.as_posix()) or SESSION.search(Path(fn).as_posix())
        # The nearest first, and the farther ones only if none of the nearer is of this trial: a stem (E1T1DMD1)
        # is every session's, and each check opens two files (all the sessions' files for every trial took 19
        # minutes for 900 trials of 34 sessions on Code Ocean's data mounts).
        same, cands = {}, []
        for group in ([r for r in pool if r.parent == folder],
                      [r for r, p in pool.items() if token and token.group(0) in p.as_posix()],
                      list(pool)):
            for r in group:
                if r not in same:
                    same[r] = _same_trial(pool[r], stats_file)
            cands = [pool[r] for r in group if same[r]]
            if cands:
                break
        if len(cands) != 1:
            return fn, None, (f"{fn}: {len(cands) or 'no'} layout file{'s' if len(cands) > 1 else ''} for "
                              f"{stats_file.name}"), None
        ch = int(rec["channel"])
        why = _no_photon_model(cands[0], ch)
        if why is not None:
            return fn, None, f"{fn}: no photon model in {cands[0].name}, channel {ch + 1} ({why})", None
        ev_key = None
        ev_file = Path(fn).parent.parent / "event_statistics.json"
        if events and ev_file.exists():
            with h5py.File(fn, "r") as h:
                path = _path_id(_scalar(h.attrs["path"]) if "path" in h.attrs else None, Path(fn).parent.name)
            ev_key = (str(ev_file), path)
        return fn, (str(cands[0]), str(stats_file), ch), None, ev_key

    entries = list(found.items())
    if workers > 1 and len(entries) > 1:
        with ThreadPoolExecutor(max_workers=min(int(workers), len(entries))) as pool:
            checked = list(pool.map(check_one, entries))
    else:
        checked = [check_one(e) for e in entries]

    templates, report, stats_of = {}, [], {}
    for fn, pair, msg, ev_key in checked:
        if msg is not None:
            report.append(msg)
            continue
        ev = None
        if ev_key is not None:
            if ev_key not in stats_of:
                ev_file, path = ev_key
                try:
                    stats_of[ev_key] = EventStats.from_json(Path(ev_file), int(path))
                except (OSError, KeyError, ValueError) as e:
                    stats_of[ev_key] = None
                    report.append(f"{ev_file} path {path}: no event statistics ({e})")
            ev = stats_of[ev_key]
        templates[fn] = (pair[0], pair[1], ev, pair[2])
    return templates, report


def attach_event_stats(raw: dict, events: bool = True) -> tuple:
    """Re-attach ``EventStats`` to cached ``{trial_file: [layout_file, stats_file, channel]}`` entries."""
    templates, report, stats_of = {}, [], {}
    for fn, (lay, st, ch) in raw.items():
        ev = None
        ev_file = Path(fn).parent.parent / "event_statistics.json"
        if events and ev_file.exists():
            with h5py.File(fn, "r") as h:
                path = _path_id(_scalar(h.attrs["path"]) if "path" in h.attrs else None, Path(fn).parent.name)
            key = (str(ev_file), path)
            if key not in stats_of:
                try:
                    stats_of[key] = EventStats.from_json(ev_file, int(path))
                except (OSError, KeyError, ValueError) as e:
                    stats_of[key] = None
                    report.append(f"{ev_file} path {path}: no event statistics ({e})")
            ev = stats_of[key]
        templates[fn] = (str(lay), str(st), ev, int(ch))
    return templates, report


def fill_missing(image: np.ndarray) -> np.ndarray:
    """``image`` with its NaN pixels filled from their valid neighbours,
    outwards (0 if nothing is valid)."""
    wide = image.shape[1] + 2
    flat = np.pad(image.astype(np.float64), 1, constant_values=np.nan).reshape(-1)  # row by row
    out = flat.reshape(-1, wide)
    around = np.array([dr * wide + dc for dr in (-1, 0, 1) for dc in (-1, 0, 1)])
    inside = np.zeros(out.shape, bool)
    inside[1:-1, 1:-1] = True
    empty = (inside & ~np.isfinite(out)).reshape(-1)
    new = np.flatnonzero((inside & np.isfinite(out)).reshape(-1))
    for _ in range(max(image.shape)):  # the empty pixels beside those that were filled last
        at = np.unique(new[:, None] + around)
        new = at[empty[at]]
        if not new.size:
            break
        near = flat[around[:, None] + new]
        ok = np.isfinite(near)
        flat[new] = np.where(ok, near, 0).sum(0) / np.maximum(ok.sum(0), 1)
        empty[new] = False
    return np.nan_to_num(out[1:-1, 1:-1])


def _crop(a: np.ndarray, box: Sequence[int], fill=np.nan) -> np.ndarray:
    """``a[r0:r1, c0:c1]`` of a box that may reach beyond the array (``fill``
    there)."""
    r0, r1, c0, c1 = box
    out = np.full((r1 - r0, c1 - c0), fill, dtype=a.dtype if a.dtype != bool else bool)
    rs, re, cs, ce = max(r0, 0), min(r1, a.shape[0]), max(c0, 0), min(c1, a.shape[1])
    if rs < re and cs < ce:
        out[rs - r0:re - r0, cs - c0:ce - c0] = a[rs:re, cs:ce]
    return out


@dataclass
class VirtualTemplate:
    """What virtual trials of one registered trial and path are made from.

    layout : the layout file's contents.
    model : its photon model.
    mean : ``(rows, cols)`` the recording's mean image on the registered grid
        (raw units; NaN where not imaged).
    tissue : the same as photon events per sample, without NaN (``tissue_rate``
        of the mean, missing pixels filled from their neighbours).
    valid : pixels with data in more than ``1 - nan_thresh`` of the frames.
    labeled : the field's labeled pixels (``labeled_threshold`` of the mean).
    geometry : registration's geometry terms (``trialmaps.GEOMETRY``).
    varfac : ``var_q`` over its median on the valid pixels.
    scale, gain : the trial's scale and photon gain (module docstring).
    frame_hz, line_period_s : the frame rate and the seconds per line.
    events : the event statistics of the path (None: no activity).
    name : for messages.
    """

    layout: dict
    model: PhotonModel
    mean: np.ndarray
    tissue: np.ndarray
    valid: np.ndarray
    labeled: np.ndarray
    geometry: dict
    varfac: np.ndarray
    scale: float
    gain: float
    frame_hz: float
    line_period_s: float
    events: Optional[EventStats] = None
    name: str = ""
    n_frames: int = field(default=0)
    svd_geometry: dict = field(default_factory=dict)
    varfac_ref: float = 1.0
    frame_varfac_ref: float = 0.0
    labeled_limit: float = float("nan")  # the brightness (raw units) above which ``labeled`` starts
    stats_file: str = ""  # the trial's statistics file and channel, for what its recording's trials share
    channel: int = 0
    shared: dict = field(default_factory=dict)

    def field_maps(self) -> dict:
        """The recording's maps ``FIELD_MAPS`` (read once and kept): which pixels are quiet, for the fit of the
        changes that the field shares, and ``sigma8_ph``, the photon SD of an 8-frame mean."""
        if "maps" not in self.shared:
            self.shared["maps"] = read_maps(self.stats_file, FIELD_MAPS, self.channel)
        return self.shared["maps"]

    def depth(self) -> Optional[dict]:
        """The recording's own changes with depth (``depthimage.recording_depth``), None without a stack: ``rel`` and
        ``stack``, limited to ``MODE_LIMIT`` and 0 where they are not known."""
        if "depth" not in self.shared:
            found = recording_depth(self.stats_file, self.channel)
            if found is not None:
                found = {**found, **{k: np.clip(np.nan_to_num(found[k]), -MODE_LIMIT, MODE_LIMIT).astype(np.float32)
                                     for k in ("rel", "stack")}, "known": np.isfinite(found["rel"])}
            self.shared["depth"] = found
        return self.shared["depth"]

    def modes(self) -> Optional[tuple]:
        """The changes that the recording's pixels share (``othertrials.recording_modes``) as fractions of the
        brightness ``(modes, rows, cols)``, smoothed over about a pixel (a mode of nine trials holds a few percent of
        photon noise in dim pixels), and their courses; None for a recording of fewer than two trials."""
        if "modes" not in self.shared:
            found = recording_modes(self.stats_file, self.channel)
            if found is not None:
                from scipy import ndimage

                ok = self.valid & np.isfinite(found["modes"]).all(0) & (np.nan_to_num(self.mean) > 0)
                smooth = lambda a: ndimage.gaussian_filter(np.where(ok, a, 0.0), 1.0)  # noqa: E731
                level = np.maximum(smooth(self.mean), 1e-6)
                rel = np.stack([np.where(ok, smooth(m) / level, 0.0) for m in found["modes"]])
                found = (np.clip(rel, -MODE_LIMIT, MODE_LIMIT).astype(np.float32), found["courses"])
            self.shared["modes"] = found
        return self.shared["modes"]

    def ensure_frame_varfac_ref(self, eng: Optional[FrameEngine] = None) -> float:
        """Median over ``valid`` of the retained-frame mean reciprocal summed weight ``1 / D_t`` (computed once and
        kept), from ``eng``, the template's frame engine of the whole grid (default: made here)."""
        if self.frame_varfac_ref > 0:
            return self.frame_varfac_ref
        box = (0, self.mean.shape[0], 0, self.mean.shape[1])
        if eng is None or tuple(eng.box) != box:
            eng = FrameEngine(self.layout, box, upstream=self.model.reach)
        self.frame_varfac_ref = 1.0
        if eng.slots.size and eng.moved.any():
            v = eng.mean_varfac(self.valid)[self.valid]
            v = v[np.isfinite(v) & (v > 0)]
            if v.size:
                self.frame_varfac_ref = float(np.median(v))
        return self.frame_varfac_ref

    @classmethod
    def load(cls, layout_file, stats_file, channel: int = 0, events: Optional[EventStats] = None,
             nan_thresh: float = 0.33) -> "VirtualTemplate":
        """From a trial's layout file and statistics file."""
        layout = read_layout(layout_file)
        at = layout["attrs"]
        model = PhotonModel.from_layout(layout, channel)
        maps = read_maps(stats_file, ("mean", "n_valid") + GEOMETRY, channel)
        svd_geo = stored_svd_geometry(stats_file, channel)  # the noise scale of the file's own shared-mode maps
        mean = maps["mean"]
        n_frames = int(np.asarray(layout["frames/lines"]).size)
        valid = np.isfinite(mean) & (np.nan_to_num(maps["n_valid"]) > (1 - nan_thresh) * n_frames)
        if not valid.any():
            raise ValueError(f"{stats_file}: no pixel has data in {1 - nan_thresh:.0%} of the frames")
        geometry = {k: maps[k] for k in GEOMETRY}
        limit = labeled_threshold(np.where(valid, mean, np.nan))
        g = model.gains(np.nan_to_num(mean))
        with np.errstate(invalid="ignore"):
            per_mean = g["g2"] * geometry["var_q"] + 2 * g["c2"] * geometry["var_qa"]
            # the variance factor's reference: every valid pixel that has one, whatever its brightness (a
            # pixel without photons has no gain, but its frames are formed like the others')
            formed = valid & np.isfinite(geometry["var_q"]) & (geometry["var_q"] > 0)
            ok = formed & np.isfinite(per_mean)
        ref = float(np.median(geometry["var_q"][formed])) if formed.any() else 1.0
        gain = float(np.median(per_mean[ok])) if ok.any() else float("nan")
        return cls(layout=layout, model=model, mean=mean, tissue=tissue_rate(fill_missing(mean), model), valid=valid,
                   labeled=labeled_pixels(np.where(valid, mean, np.nan), threshold=limit), geometry=geometry,
                   varfac=(geometry["var_q"] / ref).astype(np.float32), scale=float(np.median(mean[valid])), gain=gain,
                   frame_hz=float(at.get("align_hz", 80.0)), line_period_s=float(at["line_period_s"]), events=events,
                   name=Path(str(layout_file)).name, n_frames=n_frames, svd_geometry=svd_geo, varfac_ref=ref,
                   labeled_limit=float(limit), stats_file=str(stats_file), channel=int(channel))


def virtual_trials(tp: VirtualTemplate, boxes: Sequence[Sequence[int]], scene: SceneConfig, events: EventConfig,
                   rng: np.random.Generator, map_names: Sequence[str] = MAPS,
                   frame_varfac: bool = False, added: Optional[np.ndarray] = None, shared: bool = False,
                   shared_images: str = "modes") -> list:
    """One virtual trial at the pixels of each of ``boxes`` (rows ``r0:r1``
    and columns ``c0:c1`` of the registered grid; they may reach beyond the
    grid): one scene, drawn and turned into photons once. Several boxes need
    what is rendered over the whole field (``shared``, modes or diffuse
    activity).
    ``added``: photon events per sample on the registered grid to add to the
    template's tissue (``bright_object``). It counts as labeled where the sum
    is as bright as labeled pixels are; the sources sit where they would
    without it, and those inside it have events of the same dF/F.
    ``shared``: also ``shared``, the fit of the changes that the field shares
    (``sharedchange``: its ``SharedField`` with the images ``shared_images``
    and the sums of every frame).

    Returns
    -------
    list of dict
        ``movie``, ``quiet``, ``truth``, ``activity``: ``(frames, rows,
        cols)`` float32 in raw units, NaN where the registered movie has no
        data, at pixels that are not valid (as an exported trial shows only
        its valid pixels) and beyond the grid; ``maps``: the trial's maps
        (``map_names``, default ``trialmaps.MAPS``, plus ``mean`` and ``var``)
        on the box; ``support``, ``labeled``,
        ``valid`` ``(rows, cols)`` bool; ``varfac`` and ``mean_act`` ``(rows,
        cols)``: the variance factor and the mean of the activity over the
        frames with data; ``sources``: how many sources were drawn. A box
        beyond the grid, or one that holds no raster pixel (an unimaged
        margin), gives NaN movies and maps.
    """
    shape = tp.mean.shape
    boxes = [tuple(int(v) for v in b) for b in boxes]
    map_tuple = tuple(map_names)
    svd_needed = any(k in SVD_MAPS for k in map_tuple)
    from_others = tuple(k for k in map_tuple if is_others(k))
    # modes are a property of the whole field: from a part of it the network would see other ones than in prediction;
    # diffuse activity reaches the window from sources anywhere in the field
    whole = (svd_needed or shared or any(k in MODES or k in OTHERS_SVD for k in from_others)
             or (tp.events is not None and events.diffuse is not None))
    if len(boxes) > 1 and not whole:
        raise ValueError("several boxes of a virtual trial need what is rendered over the whole field")
    outs, inners = [], []
    for box in boxes:
        size = (box[1] - box[0], box[3] - box[2])
        inners.append((max(box[0], 0), min(box[1], shape[0]), max(box[2], 0), min(box[3], shape[1])))
        outs.append({"sources": 0, "labeled": _crop(tp.labeled, box, False), "valid": _crop(tp.valid, box, False),
                     "varfac": _crop(tp.varfac, box), "support": np.zeros(size, dtype=bool),
                     "subpixel": np.zeros((tp.n_frames, 2), dtype=np.float32)})

    def nothing(k):
        """The result of a box without data."""
        out, size = outs[k], outs[k]["support"].shape
        blank = np.full((tp.n_frames,) + size, np.nan, dtype=np.float32)
        out.update({n: blank.copy() for n in ("movie", "quiet", "truth", "activity")})
        if frame_varfac:
            out["frame_varfac"] = np.zeros((tp.n_frames,) + size, dtype=np.float32)
        out["maps"] = {n: np.full(size, np.nan) for n in map_tuple + ("mean", "var")}
        out["mean_act"] = np.full(size, np.nan)
        out["shared"] = None

    shown = [k for k, b in enumerate(inners) if b[0] < b[1] and b[2] < b[3]]
    if shown:
        render_box = (0, shape[0], 0, shape[1]) if whole else inners[0]
        eng = FrameEngine(tp.layout, render_box, upstream=tp.model.reach)
        # on the grid, but no raster pixel shows there: no data
        shown = [k for k in shown if (eng.slots_of(inners[k]).any() if whole else eng.slots.size)]
    for k in set(range(len(boxes))) - set(shown):
        nothing(k)
    if not shown:
        return outs
    field = tp.tissue
    if added is not None:
        field = tp.tissue + added
        lit = tp.valid & (added > 0) & (np.nan_to_num(tp.mean) + added * (tp.model.own + tp.model.spill)
                                        > tp.labeled_limit)
        for k in shown:
            outs[k]["labeled"] = _crop(tp.labeled | lit, boxes[k], False)
    area = eng.tissue_area()
    pad = max(0, -area[0], -area[2], area[1] - shape[0], area[3] - shape[1])

    def on_area(image):
        """The image on the tissue's area: motion can show tissue just beyond the grid, its edge, held."""
        return np.pad(image, pad, mode="edge")[area[0] + pad:area[1] + pad, area[2] + pad:area[3] + pad]

    tissue = on_area(field)
    origin = (area[0], area[2])
    # leaves the other draws as they are
    own = rng.spawn(1)[0] if shared or from_others or scene.mode_prob > 0 or scene.depth_prob > 0 else None
    modes = None
    if scene.mode_prob > 0 and own.random() < scene.mode_prob and tp.modes() is not None:
        rel, courses = tp.modes()
        modes = (np.stack([on_area(m) for m in rel]), mode_courses(courses, eng._all_lines.size, tp.frame_hz, scene, own))
    depth = None
    if scene.depth_prob > 0 and own.random() < scene.depth_prob and tp.depth() is not None:
        z = mode_courses([c[:, None] for c in tp.depth()["courses"]], eng._all_lines.size, tp.frame_hz,
                         replace(scene, mode_size=(1.0, 1.0)), own)[0]
        depth = (on_area(tp.depth()["rel"]), z * np.exp(own.uniform(*np.log(scene.depth_size))))
    made = draw_scene(eng, tissue, scene, tp.frame_hz, rng, modes, depth, on_area(tp.valid))
    sources, diffuse = [], None
    if tp.events is not None:
        act = draw_sources(eng, tissue, origin, tp.events, events, tp.line_period_s, rng,
                           labeled=_crop(tp.labeled, area, False),
                           place_by=None if added is None else on_area(tp.tissue))
        sources = act["sources"]
        diffuse = act.get("diffuse")
        if depth is not None and act["shared"].size and own.random() < scene.depth_with_events:
            # onsets count from the first line of the samples' cycles, frames from theirs
            first = (float(eng._all_lines[0]) - (eng.cycle0 * eng.p + 1)) * tp.line_period_s
            z = depth_steps(act["shared"], float(np.std(depth[1])), eng._all_lines.size, tp.frame_hz, first, scene, own)
            made["images"] = np.concatenate([made["images"], (tissue * depth[0])[None].astype(np.float32)])
            made["courses"] = list(made["courses"]) + [eng.line_course(z[None])[0].astype(np.float32)]
            made["drift"] = np.vstack([made["drift"], z[None]])
        support = np.zeros(shape, dtype=bool)
        for src in sources:  # the pixels inside a footprint: above a tenth of its peak
            peak = float(src.footprint.max())
            if peak <= 0:
                continue
            rows, cols = np.nonzero(src.footprint > 0.1 * peak)
            rows, cols = rows + src.origin[0], cols + src.origin[1]
            ok = (rows >= 0) & (rows < shape[0]) & (cols >= 0) & (cols < shape[1])
            support[rows[ok], cols[ok]] = True
        for k in shown:
            outs[k].update(support=_crop(support, boxes[k], False), sources=len(sources))
    subpixel = subpixel_blur(eng.motion[:, 0], eng.motion[:, 1], ~eng.moved)
    drawn = render(eng, tp.model, made["images"], origin, made["courses"], sources, made["residual"], rng,
                   keep_samples=True, sub_box=[inners[k] for k in shown], return_movie_sums=whole, diffuse=diffuse)
    movie_sums = drawn.pop("movie_sums", None)
    curves = gain_curves(drawn.pop("samples"), eng.photon_next)
    found = None
    if shared or from_others:
        found = _shared_changes(tp, made, added, area, curves, own, sources if shared else None, shared_images,
                                scene.depth_image_error)
        if shared:
            sf = found["field"]
            fitted = (sf,) + sf.sums_of_pixels(((part, v) for part, v, _ in eng._at_pixels(sf.px, movie_sums)), tp.n_frames)
            for k in shown:
                outs[k]["shared"] = fitted
    if svd_needed:
        hidden_full = ~_crop(tp.valid, render_box, False)
        mu_full, bins_full, cnt_full = eng.register_8bins(movie_sums, hidden_full)
        if not tp.svd_geometry:
            tp.svd_geometry = svd_geometry_from_engine(eng, tp.valid)
        svd_geo = {k: (_crop(v, render_box) if isinstance(v, np.ndarray) else v)
                   for k, v in tp.svd_geometry.items()}
        g_full = gains_at(curves, np.nan_to_num(mu_full))
        full_geo = {k: _crop(v, render_box) for k in ("var_q", "var_qa") for v in (tp.geometry[k],)}
        svd_maps = shared_modes_from_bins(bins_full, cnt_full, mu_full, g_full, full_geo, svd_geo)
        del mu_full, bins_full, cnt_full
    del movie_sums
    for at, k in enumerate(shown):
        out, box, inner = outs[k], boxes[k], inners[k]
        out["subpixel"] = subpixel
        got = {n: drawn[n][at] for n in ("movie", "quiet", "truth", "activity")}
        for n in got:
            drawn[n][at] = None
        _at_box(tp, eng, render_box, out, box, inner, got, curves, map_tuple, found, own, svd_maps if svd_needed else None,
                frame_varfac)
    return outs


def virtual_trial(tp: VirtualTemplate, box: Sequence[int], *args, **kwargs) -> dict:
    """``virtual_trials`` at one box."""
    return virtual_trials(tp, [box], *args, **kwargs)[0]


def _at_box(tp: VirtualTemplate, eng: FrameEngine, render_box: Sequence[int], out: dict, box: Sequence[int], inner: Sequence[int],
            got: dict, curves: dict, map_tuple: tuple, found: Optional[dict], own: Optional[np.random.Generator],
            svd_maps: Optional[dict], frame_varfac: bool) -> None:
    """What ``virtual_trials`` gives of one box, into ``out``: ``got`` its movies on ``inner``, the part of the box on
    the grid, ``found`` what the recording's other trials say, ``svd_maps`` the shared modes of ``render_box``."""
    size = (box[1] - box[0], box[3] - box[2])
    from_others = tuple(k for k in map_tuple if is_others(k))
    # as in an exported trial (mask/valid), a pixel without data in most of the frames shows none at all
    hidden_inner = ~_crop(tp.valid, inner, False)
    if hidden_inner.any():
        for k in ("movie", "quiet", "truth", "activity"):
            got[k][:, hidden_inner] = np.nan
    if frame_varfac:
        ref_fvf = tp.ensure_frame_varfac_ref(eng)
        fvf_in = eng.register_varfac(sub_box=inner) / np.float32(max(ref_fvf, 1e-6))
        if hidden_inner.any():
            fvf_in[:, hidden_inner] = 0.0
        fvf_in[~np.isfinite(got["movie"])] = 0.0
    non_svd = tuple(k for k in map_tuple if k not in SVD_MAPS and not is_others(k))
    crop_geometry = {k: _crop(v, inner) for k, v in tp.geometry.items()}
    maps = trial_maps(got["movie"], crop_geometry, curves, None, names=non_svd)
    if from_others:
        maps.update({k: _crop(v, inner) for k, v in found["maps"].items() if k in from_others})
        if "others_slow_rel" in from_others:
            # over the other trials of the recording: the change itself, without the photon noise of this trial's
            # blocks, but with that of theirs, and not the same size as here
            still = moments(got["truth"] + got["activity"])["slow_var"] / np.maximum(maps["slow_var_ph"], 1e-12)
            noise = np.sqrt(2 / np.maximum(maps["n_blocks"] * found["n"], 1))
            maps["others_slow_rel"] = np.where(np.isfinite(maps["slow_rel"]), still * np.exp(own.normal(0, 0.25))
                                               + noise * own.standard_normal(noise.shape), np.nan)
    if svd_maps is not None:
        sl2 = (slice(inner[0] - render_box[0], inner[1] - render_box[0]),
               slice(inner[2] - render_box[2], inner[3] - render_box[2]))
        for k in SVD_MAPS:
            if k in map_tuple:
                maps[k] = svd_maps[k][sl2].copy()
    has = np.isfinite(got["movie"])  # the mean of the activity over the frames with data, once per trial
    count = has.sum(0)
    mean_act = np.where(has, got["activity"], 0).sum(0, dtype=np.float64) / np.maximum(count, 1)
    maps["mean_act"] = np.where(count > 0, mean_act, np.nan)
    keys = map_tuple + ("mean", "var", "mean_act")
    if tuple(inner) == tuple(int(v) for v in box):  # the box lies inside the grid: got and maps are on inner
        out.update({k: got[k] for k in ("movie", "quiet", "truth", "activity")})
        if frame_varfac:
            out["frame_varfac"] = fvf_in
        out["maps"] = {k: maps[k] for k in keys}
    else:
        place = (slice(None), slice(inner[0] - box[0], inner[1] - box[0]), slice(inner[2] - box[2], inner[3] - box[2]))
        for k in ("movie", "quiet", "truth", "activity"):
            full = np.full((tp.n_frames,) + size, np.nan, dtype=np.float32)
            full[place] = got[k]
            out[k] = full
        if frame_varfac:
            full_vf = np.zeros((tp.n_frames,) + size, dtype=np.float32)
            full_vf[place] = fvf_in
            out["frame_varfac"] = full_vf
        out["maps"] = {}
        for k in keys:
            full = np.full(size, np.nan)
            full[place[1:]] = maps[k]
            out["maps"][k] = full
    out["mean_act"] = out["maps"].pop("mean_act")


MODE_LIMIT = 0.5
"""The largest change of a pixel's brightness, as a fraction, that a mode of unit course gives it."""
MISSED_SOURCES = 0.1
"""The share of the sources that the fit of the shared changes does not leave out (as activity that is not seen)."""
OTHER_TRIALS = (1, 12)
"""How many other trials of its recording a virtual trial has, uniform (what their number does: the modes' noise)."""


def _shared_changes(tp: VirtualTemplate, made: dict, added: Optional[np.ndarray], area: Sequence[int], curves: dict,
                    rng: np.random.Generator, sources: Optional[list], images_of: str = "modes",
                    image_error: float = 1.0) -> dict:
    """What the other trials of its recording would say about a virtual trial (``othertrials``), on the registered
    grid: ``maps`` with the modes that its scene's shared changes have (drift, the fields, the recording's modes and
    the residual motion, each as large in the other trials as here up to a random factor), measured in ``n`` trials,
    so with the photon noise of as many; and, with ``sources``, ``field``: the images and weights of the fit of the
    field's shared changes (``sharedchange.SharedField``), without most of the sources and without the pixels that
    are active in the recording. With ``images_of`` "depth" its image is the recording's response to depth, somewhere
    between the one that the scene was made with and the stack's: their difference is how far such an image is off
    (``image_error``, the largest share of it: ``SceneConfig.depth_image_error``).
    "fit": with the same image, the fit that is made before the network (``fieldfit.FieldFit``)."""
    shape = tp.mean.shape
    rec = tp.field_maps()
    per = tp.model.own + tp.model.spill  # raw units per photon event of the tissue
    mean = np.where(tp.valid, tp.mean if added is None else tp.mean + added * per, np.nan)
    on_grid = lambda a: _crop(a, (-area[0], shape[0] - area[0], -area[2], shape[1] - area[2]), 0.0)  # noqa: E731
    images = np.stack([on_grid(np.asarray(a, np.float64)) * per for a in made["images"]])
    drift = np.asarray(made["drift"], np.float64)
    course = [drift]
    if made["residual"] is not None:
        images = np.concatenate([images, basis_images(mean, None)[-3:-1]])
        course.append(np.asarray(made["residual"], np.float64).T)
    course = np.concatenate(course)
    nb = course.shape[1] // SVD_BIN
    sd = course[:, :nb * SVD_BIN].reshape(len(course), nb, SVD_BIN).mean(2).std(1)
    stack = (images * (sd * np.exp(rng.normal(0, 0.4, len(sd))))[:, None, None]).reshape(len(sd), -1)
    n = int(rng.integers(OTHER_TRIALS[0], OTHER_TRIALS[1] + 1))
    with np.errstate(invalid="ignore", divide="ignore"):
        more = np.sqrt(np.where(tp.mean > 0, mean / tp.mean, 1.0))  # an added object has its own photon noise
        sigma8 = np.where(tp.valid, rec["sigma8_ph"] * more, np.nan)
    ok = np.isfinite(mean) & np.isfinite(sigma8) & (np.nan_to_num(sigma8) > 0)
    known = np.zeros(shape, bool)
    for src in sources or ():
        if rng.random() < MISSED_SOURCES or not float(src.footprint.max()) > 0:
            continue
        r, c = np.nonzero(src.footprint > 0.1 * float(src.footprint.max()))
        r, c = r + src.origin[0], c + src.origin[1]
        at = (r >= 0) & (r < shape[0]) & (c >= 0) & (c < shape[1])
        known[r[at], c[at]] = True
    use = quiet((rec["fast_skew_rel"], rec["others_fast_skew_rel"]), ok) & ~known
    modes = top_modes(stack, np.where(ok, sigma8, np.nan).reshape(-1), use.reshape(-1)).reshape((-1,) + shape)
    modes += np.nan_to_num(sigma8) / np.sqrt(max(n * nb, 1)) * rng.standard_normal(modes.shape)
    modes = np.where(ok, modes, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        w = modes / sigma8
    maps = {**dict(zip(MODES, modes)), "others_svd_var_share": (w * w).sum(0),
            **{f"others_svd_w{k + 1}": w[k] for k in range(3)}, "others_n": np.where(ok, float(n), 0.0)}
    out = {"maps": maps, "n": n}
    if sources is not None:
        g = gains_at(curves, np.nan_to_num(mean))
        var = mean * (g["g2"] * tp.geometry["var_q"] + 2 * g["c2"] * tp.geometry["var_qa"])
        if images_of in ("depth", "fit"):
            d, share = tp.depth(), image_error * rng.random()
            maps["depth_rel"] = np.full(shape, np.nan) if d is None else np.where(
                d["known"], d["rel"] + share * (d["stack"] - d["rel"]), np.nan)
            maps["depth_n"] = np.where(np.isfinite(maps["depth_rel"]), 1.0 + n, 0.0)
            maps["sync_rel"] = np.full(shape, np.nan)  # (synchrony): not simulated, the fit does without
        maps = {**maps, "var_ph": var, "fast_skew_rel": rec["fast_skew_rel"],
                "others_fast_skew_rel": rec["others_fast_skew_rel"]}
        out["field"] = (fieldfit.FieldFit(maps, mean, known) if images_of == "fit"
                        else SharedField(maps, mean, tp.scale, known, kind=images_of))
    return out


def session_plane(maps: dict, name: str) -> np.ndarray:
    """A map of a virtual trial by name: its own, or for ``sess_<map>`` its session's, which is itself (a session
    of one trial; the shared-mode weights sign-free, as ``sessionmaps`` pools them)."""
    if not is_session(name):
        return maps[name]
    base = base_name(name)
    return np.abs(maps[base]) if base in SQUARED else maps[base]


class VirtualWindowDataset(Dataset):
    """Each item is a window of a virtual trial; ``per_trial`` consecutive
    items share one virtual trial (module docstring).

    Parameters
    ----------
    templates : sequence
        ``(layout file, statistics file)``, ``(layout file, statistics
        file, EventStats)`` or ``(layout file, statistics file, EventStats
        or None, channel)`` per trial and path (``find_templates``); without
        its own channel a template has ``channel``.
    cfg : data.WindowConfig
        The window's size and reach, ``min_valid_fraction``,
        ``sim_event_weight``, ``event_margin``, ``edge_frac`` and
        ``edge_frames``.
    length, seed : int
        Items, and the seed of their draws (an item depends on ``seed`` and
        its index only).
    scene, events : SceneConfig, EventConfig
        How the baseline and the activity are drawn.
    per_trial : int
        Items cut from one virtual trial.
    places : int
        The places of its field that a virtual trial's items are cut from, in turn: most of a trial's time goes into
        its whole field where ``virtual_trials`` renders that, which several need.
    flip : str
        "rows" (default), "both" or "none", as ``data.WindowDataset``.
    max_open : int
        Templates a worker keeps loaded (a few tens of MB each).
    groups, group_weights : dict, optional
        Session -> the indices of its templates, and the sessions' shares
        (default: alike): a virtual trial's session is drawn first, then
        one of its templates, so that each session has a fixed share of the
        virtual trials (``data.SessionShares``). Without ``groups`` every
        template is as likely as any other.
    """

    def __init__(self, templates, cfg: WindowConfig, length: int = 10000, seed: int = 0,
                 scene: Optional[SceneConfig] = None, events: Optional[EventConfig] = None, per_trial: int = 3,
                 flip: str = "rows", max_open: int = 8, channel: int = 0, groups: Optional[dict] = None,
                 group_weights: Optional[dict] = None, map_names: Sequence[str] = MAPS, places: int = 1):
        self.templates = [tuple(t) for t in templates]
        if not self.templates:
            raise ValueError("no templates")
        if flip not in ("rows", "both", "none"):
            raise ValueError(f"flip must be rows, both or none, not {flip!r}")
        self.cfg, self.length, self.seed = cfg, int(length), int(seed)
        self.scene = scene or SceneConfig()
        self.events = events or EventConfig()
        self.per_trial, self.flip, self.max_open, self.channel = max(int(per_trial), 1), flip, int(max_open), channel
        self.places = max(int(places), 1)
        self.map_names = tuple(map_names)
        # the trial's own maps that are rendered: the requested ones and the bases of the session's (a virtual trial
        # is a session of one trial: its session maps are its own, ``session_plane``)
        self._trial_names = tuple(dict.fromkeys(
            [base_name(k) for k in self.map_names if base_name(k) != "mean"]
            + (["slow_rel", "n_blocks"] if "others_slow_rel" in self.map_names else [])))
        self._shares = None
        if groups is not None:
            self._shares = SessionShares({g: [int(i) for i in m] for g, m in groups.items()}, group_weights)
            if sorted(i for m in self._shares.members for i in m) != list(range(len(self.templates))):
                raise ValueError("groups must hold every template's index once")
        self._loaded: dict = {}
        self._last: tuple = (None, None)

    def __len__(self) -> int:
        return self.length

    def _template(self, i: int) -> VirtualTemplate:
        if i not in self._loaded:
            t = self.templates[i]
            try:
                self._loaded[i] = VirtualTemplate.load(t[0], t[1], int(t[3]) if len(t) > 3 else self.channel,
                                                       t[2] if len(t) > 2 else None)
            except (OSError, KeyError, IndexError, ValueError) as e:  # name the file: the error surfaces in a worker
                raise ValueError(f"template {t[0]}: {e}") from e
            while self.max_open > 0 and len(self._loaded) > self.max_open:
                self._loaded.pop(next(iter(self._loaded)))
        return self._loaded[i]

    def _trial(self, group: int):
        """The virtual trial that the items of ``group`` share: its template, and the trial at each place."""
        if self._last[0] == group:
            return self._last[1]
        self._last = (None, None)  # its memory first
        rng = np.random.default_rng((self.seed, group, 0))
        c = self.cfg
        ns = c.out_px + 2 * c.s_reach
        tp = self._template(int(rng.integers(len(self.templates))) if self._shares is None
                            else self._shares.draw(rng))
        rows, cols = np.nonzero(tp.valid)  # centred on a valid pixel, where the data are
        k = int(rng.integers(rows.size))
        at = [k] + [int(v) for v in np.random.default_rng((self.seed, group, 3)).integers(rows.size, size=self.places - 1)]
        boxes = [(r, r + ns, q, q + ns) for r, q in ((int(rows[v]) - ns // 2, int(cols[v]) - ns // 2) for v in at)]
        r0, _, c0, _ = boxes[0]
        added = self._bright(tp, group, (r0 + c.s_reach, r0 + c.s_reach + c.out_px,
                                         c0 + c.s_reach, c0 + c.s_reach + c.out_px))
        trials = virtual_trials(tp, boxes, self.scene, self.events, rng, map_names=self._trial_names,
                                frame_varfac=c.frame_varfac, added=added, shared=c.shared_change or c.field_fit,
                                shared_images="fit" if c.field_fit else c.shared_images)
        fits = next((t["shared"] for t in trials if t["shared"] is not None), None) if c.field_fit else None
        fits = None if fits is None else fieldfit.Fits(*fits)  # one of the field, for all its places
        for trial, box in zip(trials, boxes):
            if trial.get("shared") is not None and fits is not None:
                trial["shared"] = fits
            trial.update({k: Lit(trial[k]) for k in ("movie", "quiet", "truth", "activity")})
            trial["box"] = box
            trial["bright"] = added is not None and bool((_crop(added, box, 0.0) > 0).any())
        self._last = (group, (tp, trials))
        return self._last[1]

    def _bright(self, tp: VirtualTemplate, group: int, core: Sequence[int]) -> Optional[np.ndarray]:
        """The very bright object of the virtual trial ``group`` (``SceneConfig.bright_prob``), or None: at a valid
        pixel of the box ``core``, where the loss is. Its draws are its own, so the other trials stay as they are
        without the option, and a trial with an object keeps its template, window and motion."""
        rng = np.random.default_rng((self.seed, group, 2))
        if not rng.random() < self.scene.bright_prob:
            return None
        rows, cols = np.nonzero(_crop(tp.valid, core, False))
        level = tp.scale / (tp.model.own + tp.model.spill)  # it is added: the detector's background stays out of it
        if rows.size == 0 or level <= 0:
            return None
        k = int(rng.integers(rows.size))
        return bright_object(tp.mean.shape, (core[0] + int(rows[k]), core[2] + int(cols[k])), level, self.scene, rng)

    def __getitem__(self, idx: int) -> dict:
        c = self.cfg
        tp, trials = self._trial(idx // self.per_trial)
        trial = trials[idx % self.per_trial % self.places]
        rng = np.random.default_rng((self.seed, idx, 1))
        nt = c.out_frames + 2 * c.t_reach
        n = tp.n_frames
        sl = (slice(c.t_reach, c.t_reach + c.out_frames), slice(c.s_reach, c.s_reach + c.out_px),
              slice(c.s_reach, c.s_reach + c.out_px))
        maps = trial["maps"]
        mean_image = maps["mean"].astype(np.float32)
        sd = np.sqrt(np.maximum(tp.gain * np.nan_to_num(mean_image), 1e-6))  # a frame's photon noise
        for _ in range(20):
            if c.edge_frac > 0 and rng.random() < c.edge_frac:
                e = int(rng.integers(-c.edge_frames, c.edge_frames + 1))
                t0 = e if rng.random() < 0.5 else n - c.out_frames + e
            else:
                t0 = int(rng.integers(-c.out_frames // 2, n - c.out_frames // 2))
            t0 -= c.t_reach
            ts, te = max(t0, 0), min(t0 + nt, n)
            cut = {}
            for k in ("movie", "quiet", "truth", "activity"):
                a = np.full((nt,) + trial[k].shape[1:], np.nan, dtype=np.float32)
                if ts < te:
                    a[ts - t0:te - t0] = trial[k][ts:te]
                cut[k] = a
            if c.frame_varfac:
                vf_cut = np.zeros((nt,) + trial["movie"].shape[1:], dtype=np.float32)
                if ts < te:
                    vf_cut[ts - t0:te - t0] = trial["frame_varfac"][ts:te]
                cut["frame_varfac"] = vf_cut
            subpixel = np.zeros((nt, 2), dtype=np.float32)
            if ts < te:
                subpixel[ts - t0:te - t0] = trial["subpixel"][ts:te]
            weight = np.isfinite(cut["movie"]).astype(np.float32)
            if c.sim_event_weight != 1:  # before the cut is accepted: events may leave it without loss
                ev = _dilate_time(np.nan_to_num(cut["activity"]) > 0.5 * sd[None], c.event_margin)
                weight *= np.where(ev, np.float32(c.sim_event_weight), np.float32(1.0))
            if weight[sl].mean() >= c.min_valid_fraction:
                break
        if c.step_weight > 0:
            mot = np.asarray(tp.layout["frames/motion"], np.float64)
            weight *= frame_emphasis(motion_steps(mot[:, 0], mot[:, 1])[:n], t0, nt, c.step_weight)[:, None, None]
        if trial["bright"]:  # a relative error costs no more on the object than at bright_loss_cap x the scale. For
            # training alone: validation counts frames by their weight, and its scenes have no such object
            weight *= np.minimum(1.0, np.float32(self.scene.bright_loss_cap * tp.scale)
                                 / np.maximum(np.nan_to_num(mean_image), 1e-6))[None]
        mean_act = np.where(np.isfinite(mean_image), trial["mean_act"], np.nan)
        planes = {"mean_image": mean_image, "var_map": maps["var"], "mean_act": mean_act,
                  "support": trial["support"], "labeled": trial["labeled"] & trial["valid"]}
        if not c.frame_varfac:
            planes["varfac"] = trial["varfac"]
        planes.update({k: session_plane(maps, k) for k in self.map_names})
        others = [k for k in self.map_names if is_others(k)]
        fields = {}  # of the changes that the field shares: not planes alone
        if c.shared_change:
            if trial["shared"] is None:
                fields = empty_window(c.out_px + 2 * c.s_reach, c.out_px + 2 * c.s_reach, nt)
            else:
                sf, *sums = trial["shared"]
                fields = sf.window(trial["box"], *sums, t0, nt, alone=sf.slow_of(*sums, depth=False))
        if c.field_fit:
            ns = c.out_px + 2 * c.s_reach
            fields = (fieldfit.empty_window(ns, ns, nt, np.float16) if trial["shared"] is None else
                      trial["shared"].get(not drops(c.others_drop, (self.seed, idx))).window(trial["box"], t0, nt, np.float16))
        fields = drop_others({**fields, **{k: planes[k] for k in others}}, c.others_drop, (self.seed, idx))
        planes.update({k: fields.pop(k) for k in others})
        if self.flip != "none":
            axes = [ax for ax in ((1, 2) if self.flip == "both" else (1,)) if rng.random() < 0.5]
            if axes:
                cut = {k: np.ascontiguousarray(np.flip(v, axes)) for k, v in cut.items()}
                weight = np.ascontiguousarray(np.flip(weight, axes))
                planes = {k: np.ascontiguousarray(np.flip(v, [ax - 1 for ax in axes])) for k, v in planes.items()}
                fields = flip_window(fields, axes)
        s = np.float32(tp.scale)
        target, noisy = cut["truth"], cut["quiet"]
        vf_out = cut["frame_varfac"] if c.frame_varfac else planes.pop("varfac")
        item = {
            "movie": torch.from_numpy(cut["movie"]),
            "varfac": torch.from_numpy(np.asarray(vf_out, dtype=np.float32)),
            "scale": torch.tensor(s),
            "gain": torch.tensor(np.float32(tp.gain)),
            "target": torch.from_numpy(np.nan_to_num(target / s).astype(np.float32)),
            "noisy": torch.from_numpy(np.nan_to_num(noisy / s).astype(np.float32)),
            "weight": torch.from_numpy((weight * np.isfinite(target) * np.isfinite(noisy)).astype(np.float32)),
            "support": torch.from_numpy(planes["support"].astype(np.uint8)),
            "labeled": torch.from_numpy(planes["labeled"].astype(np.uint8)),
        }
        if c.subpixel_features:
            item["subpixel"] = torch.from_numpy(subpixel)
        for k in ("mean_image", "var_map", "mean_act") + self.map_names:
            item[k] = torch.from_numpy(np.asarray(planes[k], dtype=np.float32))
        item.update({k: torch.from_numpy(v) for k, v in fields.items()})
        return item
