"""Injection invariance: what a network's baseline and noise do when known events are added to a recording
(docs/plan.md, "Indirect tests on held-out mice", test 1; for a GFP control also the ground-truth scores).

Two registrations of one recording: the original, and a copy with injected events of known place and time
(GIAnT-Python's injection tool, with `injection compare` run, so that injection_truth.h5 holds every source's
position on both registered grids). A baseline that is right does not move when events are added, and a noise
estimate that is the variance without events does not either. Neither statement needs the true baseline, so the
test runs on any recording: a sensor session of a held-out mouse as well as a GFP control.

The copy's registration need not coincide with the original's (it re-anchors by up to about a pixel). For every
injected source the movie, the baseline and the predicted noise variance are averaged over a Gaussian window
(--sigma, default the injected footprint's) centred on the source's position on each registration's OWN grid;
no image is resampled. With a window that wide the two averages are of the same patch of tissue to well below
the injected signal; windows displaced from the sources (controls, where nothing is injected) measure what is
left. A control keeps the injected footprint's radius plus the window's reach from every source, so that it holds
no injected signal whatever the two widths.

  injected     mean of (copy - original) in a source's window: the injected activity, in % of the original
  leak         sum over sources of the baseline's change / sum of the injected activity: the share of the
               injected mean activity that appears in the baseline (0 = none); also over the sources in
               thirds by their injected activity, and in fixed classes of it (SIZE_BINS, % of the original,
               with the number of sources in each), which compare across recordings; with --size_by peak the
               classes are of the source's mean event peak instead (PEAK_BINS, % of the original: the injected
               activity over the mean, on the same frames, of the source's truth events with unit peaks, each
               weighted by its truth size over the mean size of the events that reach those frames, with the truth
               file's tau_s and rise_s; windows that no event reaches are left out), which compare across
               indicators (a 153 ms event adds about 6 times the mean activity of a 24 ms
               event of the same peak)
  following    within-source slope of the baseline's change on the injected activity, 8-frame means (--smooth_frames;
               about 3 tau of iGluSnFR4f, so a slower indicator may want more): the share
               of an event's time course that the baseline follows
  noise        the predicted variance of the copy over the original's, in the frames with events and in the
               quiet frames (files with an `sd` dataset: predict-registered --sd). 1 = the noise estimate does
               not see the events; "photons" is what a variance that grows with the events' photons would give
  controls     injected and baseline change at the displaced windows, in % of the original: both 0 up to the
               difference of the two registrations and the photon noise
  bias         with --truth (a recording without activity, where the original movie is the truth): the
               original's and the copy's baseline against it, at the sources and at the controls; positive =
               baseline below the truth

The truth file gives the sources' positions on the copy's grid and on the grid of the registration of the
original that the injection was planned on. ORIG may be another registration of the original recording (one made
with the copy's settings, say). Both registrations move the same raster, so the copy's grid lies against the
original's by the difference of their frames' shifts, and the sources' positions on the original's grid are the
copy's less that shift. For the registration the injection was planned on this is the file's own shift; where it
differs from the file's (by more than GRID_TOL), the trial's line says that ORIG is another registration.
Alignment files without the motion leave only the file's positions. Windows placed by the file's positions on a
registration they do not belong to sit a fraction of a pixel off the sources, which on a recording with fine
structure moves a window's mean by several per cent: more than the injected activity.

Sets of GIAnT source-extraction QC (`code/run --mode qc_inject`) are read as they are: DIR is the asset's folder
(OUT), COPY a set and ORIG its original, which the set's recipe.json names when --orig is not given. The original
there is the registration the injection was planned on, so the truth file's positions are its own. The movie is
read in the channel the events were injected into (the truth file's settings; WISC_TEST_REC's set is injected
into channel 2), which must be the channel the baselines were predicted in. The stems of a trial's two
registrations are those the truth file records for it (``alignment``, ``copy_alignment``), so a copy whose trials
are numbered otherwise than the original's is read right; --epoch is used only for files without them. Frames
are discarded by the rule the baseline files record (--motion_discards auto): baselines predicted before the
focal-shift rule (17 December 2026) were predicted with recNegErr's. Baseline files that record different rules
or thresholds are refused: give the rule.

Intervals are 95% bootstrap intervals over sources (a source in a trial is one unit). The first and last 2 s of
a trial and frames discarded for motion in either registration are left out; a frame counts for a window only
where every pixel of the window is observed in both movies and both baselines, and a window only if that holds
in most kept frames.

usage: python tools/injection_invariance.py NAME=BASELINE_ROOT [...] --inj DIR --copy COPY [--orig ORIG]
           [--trials 4,5] [--epoch E1] [--channel C] [--sigma PX] [--truth] [--cache DIR] [--out FILE.json]
           [--smooth_frames 8] [--size_by mean|peak] [--size_bins 0,0.5,1,...]

DIR holds the folders COPY and ORIG, each with motion_correction/<stem>_ALIGNMENTDATA.h5 and
<stem>_REGISTERED_DOWNSAMPLED-80Hz.h5 (stem = <epoch>T<trial>DMD<path>); COPY also holds injection_truth.h5.
Each BASELINE_ROOT holds `slap2-f0 predict-registered` outputs for both: BASELINE_ROOT/COPY/<stem>_BASELINE-80Hz.h5
and the same under ORIG (a `predict_registered` run on a qc_inject asset writes them so: OUT/<set>, OUT/<original>).
--cache keeps the movies at the windows' pixels (reading them takes a minute a trial).
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import h5py
import numpy as np

from slap2_f0.registered import motion_discards

EDGE_S, SMOOTH = 2.0, 8
CONTROL_GAP = 2.0
"""A control window lies this much further from its source than it must (px; along the rows and along the
columns, either side)."""
MIN_FRAMES = 0.8
"""Share of the kept frames in which a window must be observed whole."""
GRID_TOL = 0.01
"""The difference (px, along the rows or the columns) between the copy's grid shift in the truth file and the
one the two registrations' motion shows above which the original is taken to be another registration than the
one the file's positions are on (for that one the two agree to 0.001 px)."""
SIZE_BINS = (0.0, 0.5, 1.0, 2.0, 4.0, 8.0, np.inf)
"""Edges of the classes of a source's injected activity (% of the original) for the leak by size."""
PEAK_BINS = (0.0, 5.0, 10.0, 20.0, 40.0, 80.0, 160.0, np.inf)
"""Edges of the classes of a source's mean event peak (% of the original in its window) for the leak by size with
``size_by`` peak (--size_bins sets others)."""
MIN_BIN = 3
"""Sources that a class needs to be reported."""
MOTION_FRAMES = 20
"""Frames with motion in both registrations that the measured shift needs."""


def stem_of(alignment_file) -> str | None:
    """The stem of a registration's alignment file as the truth file records it (a path from the machine that
    made it, Windows or POSIX): ``<stem>_ALIGNMENTDATA.h5`` -> ``<stem>``; None where there is none."""
    name = str(alignment_file or "").replace("\\", "/").rsplit("/", 1)[-1]
    return name[: -len("_ALIGNMENTDATA.h5")] if name.endswith("_ALIGNMENTDATA.h5") else None


def _by_source(values: np.ndarray, source: np.ndarray, n: int) -> list:
    """One trial's event values split by source (``n`` sources), each source's in their order in the file."""
    order = np.argsort(source, kind="stable")
    cuts = np.searchsorted(source[order], np.arange(n + 1))
    v = values[order]
    return [v[cuts[j]:cuts[j + 1]] for j in range(n)]


def read_truth(copy_dir: Path, dmd: int, epoch: str = "E1", events: bool = False, trials=None) -> dict:
    """The injected sources of one path: its trials, each trial's source positions on the original's and on
    the copy's registered grid (zero-based row, col), the stems of the trial's two registrations (those the
    file records, else <epoch>T<trial>DMD<path> for both), the injected footprint's width and the radius at
    which it ends (px), and the channel the events were injected into (zero-based). With ``events`` also each
    trial's event onsets and sizes by source (``onsets``, ``sizes``), of the ``trials`` given only (default
    all); without it they are not read (empty)."""
    with h5py.File(Path(copy_dir) / "injection_truth.h5", "r") as f:
        g = f[f"path{dmd}"]
        all_trials = [int(t) for t in g["trials"][:]]
        settings = json.loads(f.attrs["settings"]) if "settings" in f.attrs else {}
        sigma = float(settings.get("sigma_px", 1.33))
        radius = float(settings.get("radius_sigmas", 4.0)) * sigma
        ev = g["events"] if events and "events" in g else None
        if ev is not None:
            ev_trial = np.asarray(ev["trial"][:])
            ev_source = np.asarray(ev["source"][:], np.int64)
            ev_onset = np.asarray(ev["onset_s"][:], np.float64) if "onset_s" in ev else None  # s from first line
            ev_line = np.asarray(ev["onset_line"][:], np.float64) if "onset_line" in ev else None
            ev_size = np.asarray(ev["size"][:], np.float64) if "size" in ev else None
        wanted = set(all_trials if trials is None else trials)
        pos, stems, onsets, sizes, timing = {}, {}, {}, {}, {}
        for n in all_trials:
            d = g[f"trials_detail/T{n}"]
            pos[n] = (np.asarray(d["positions_rc"][:], float), np.asarray(d["positions_copy_rc"][:], float),
                      np.asarray(d["copy_shift_rc"][:], float))
            if events and n in wanted:
                onsets[n] = sizes[n] = None
                if "first_line" in d.attrs and "line_period_s" in d.attrs:
                    timing[n] = (float(d.attrs["first_line"]), float(d.attrs["line_period_s"]))
                if ev is not None:
                    sel = np.flatnonzero(ev_trial == n)
                    t = ev_onset[sel] if ev_onset is not None else None
                    if t is None and ev_line is not None and "first_line" in d.attrs and "line_period_s" in d.attrs:
                        t = (ev_line[sel] - float(d.attrs["first_line"])) * float(d.attrs["line_period_s"])
                    if t is not None:
                        k = len(pos[n][0])
                        onsets[n] = _by_source(t, ev_source[sel], k)
                        sizes[n] = None if ev_size is None else _by_source(ev_size[sel], ev_source[sel], k)
            fallback = f"{epoch}T{n}DMD{dmd}"
            stems[n] = (stem_of(d.attrs.get("alignment")) or fallback,
                        stem_of(d.attrs.get("copy_alignment")) or fallback)
    return {"trials": all_trials, "positions": pos, "stems": stems, "sigma": sigma, "radius": radius,
            "channel": int(settings.get("channel", 0) or 0), "onsets": onsets, "sizes": sizes, "timing": timing,
            "tau_s": float(settings.get("tau_s", 0.024)), "rise_s": float(settings.get("rise_s", 0.0))}


def frame_clock(copy_dir: Path, stem: str, T: int, hz: float, timing) -> tuple:
    """When the copy's registered frames were formed, in the truth onsets' time base (s from the trial's first
    line), and how: GIAnT-Python forms the frame at line ``L = DSframes[k]`` (alignment file) from the samples within
    ``max(3 dtk, P)`` lines of it, weighted by ``exp(-|L - l| / dtk)`` with ``dtk = ceil(line rate / alignHz)``
    (``registration.frames.FrameFormer``); P, the lines per cycle, is not in the files (3 dtk is used),
    nor are the lines each pixel was sampled at: every line counts, an approximation, which the note says. Returns
    ``(frame times, kernel or None, note)``; without DSframes or the truth file's ``first_line`` and
    ``line_period_s`` the frames are taken at k / hz with no kernel, and the note says so."""
    t = np.arange(T) / float(hz)
    try:
        with h5py.File(Path(copy_dir) / "motion_correction" / f"{stem}_ALIGNMENTDATA.h5", "r") as f:
            ds = np.asarray(f["DSframes"], np.float64).ravel() if "DSframes" in f else None
    except OSError:
        ds = None
    if ds is None or timing is None or ds.size < T:
        why = "no DSframes in the copy's alignment file" if ds is None or ds.size < T else \
            "no first_line and line_period_s in the truth file"
        return t, None, f"frames at k / alignHz, no kernel ({why})"
    first, period = timing
    dtk = int(np.ceil((1.0 / period) / float(hz)))
    kernel = {"dtk": dtk, "line_s": period}
    return (ds[:T] - first) * period, kernel, (f"DSframes with the registration's kernel over every line (dtk {dtk}); "
                                               "an approximation: a pixel is sampled at some of them")


def event_courses(onsets: list, sources, T: int, hz: float, tau_s: float, rise_s: float = 0.0, frame_t=None,
                  kernel=None) -> list:
    """For each window's source, its truth events with peak 1 (the injection tool's time course, cut where the
    renderer stops: ``gfpinject.render_extent_s``) at the trial's frames: a list of ``(first frame, values)`` per
    event, the frames it reaches only (an event lasts a fraction of a trial: no full-trial array per event); a
    full-trial array would hold zeros elsewhere. The frames are at k / hz s after the trial's first line, or at
    ``frame_t`` (``frame_clock``), each the registration's ``kernel``-weighted mean of the course around it."""
    from slap2_f0.gfpinject import render_extent_s, time_course

    hz = float(hz)
    extent = render_extent_s(tau_s, rise_s)

    def course(u):
        return np.where(u <= extent, time_course(u, tau_s, rise_s), 0.0)

    out = []
    if frame_t is None:
        t = np.arange(T) / hz
        for j in sources:
            evs = []
            for t0 in onsets[int(j)]:
                i0 = min(max(int(np.floor(t0 * hz)) - 1, 0), T)  # a frame of margin either side: the values decide
                i1 = min(max(int(np.ceil((t0 + extent) * hz)) + 2, 0), T)
                evs.append((i0, course(t[i0:i1] - t0)))
            out.append(evs)
        return out
    frame_t = np.asarray(frame_t, np.float64)[:T]
    reach = 0.0
    if kernel:  # the kernel at every line within its reach of the frame's
        k = np.arange(-3 * kernel["dtk"], 3 * kernel["dtk"] + 1)
        g, w = k * kernel["line_s"], np.exp(-np.abs(k) / kernel["dtk"])
        w, reach = w / w.sum(), g[-1]
    for j in sources:
        evs = []
        for t0 in onsets[int(j)]:
            i0 = int(np.searchsorted(frame_t, t0 - reach, "left"))
            i1 = int(np.searchsorted(frame_t, t0 + extent + reach, "right"))
            u = frame_t[i0:i1] - t0
            vals = course(u)
            if kernel:  # 64 frames at a time: a long decay reaches many frames, each of 6 dtk lines
                vals = np.concatenate([course(u[b:b + 64, None] + g[None, :]) @ w for b in range(0, u.size, 64)]
                                      or [np.zeros(0)])
            evs.append((i0, vals))
        out.append(evs)
    return out


def _slices(ev) -> list:
    """A window's events as ``(first frame, values)`` pairs (``event_courses``); a dense ``(events, frames)``
    array is taken as events from frame 0."""
    if isinstance(ev, np.ndarray):
        return [(0, row) for row in np.atleast_2d(ev)] if ev.size else []
    return list(ev)


def unit_courses(onsets: list, sources, T: int, hz: float, tau_s: float, rise_s: float = 0.0, frame_t=None,
                 kernel=None) -> np.ndarray:
    """(frames, windows): the sum of each window's ``event_courses`` (every event weighted alike)."""
    courses = event_courses(onsets, sources, T, hz, tau_s, rise_s, frame_t, kernel)
    out = np.zeros((T, len(courses)))
    for i, evs in enumerate(courses):
        for i0, vals in evs:
            out[i0:i0 + vals.size, i] += vals
    return out


def size_weighted_unit(courses: list, sizes: list, J: np.ndarray) -> np.ndarray:
    """Per window: the mean over its frames ``J`` (frames, windows) of its unit-peak events (``event_courses``),
    each weighted by its truth size over the arithmetic mean size of the events that reach those frames. The
    injected mean over this is then the events' mean peak, however their tails fall on the kept frames."""
    out = np.zeros(len(courses))
    for i, (ev, sz) in enumerate(zip(courses, sizes)):
        evs = _slices(ev)
        n = int(J[:, i].sum())
        if not evs or n == 0:
            continue
        m = np.array([vals[J[i0:i0 + vals.size, i]].sum() / n for i0, vals in evs])
        reach = m > 0
        if reach.any():
            out[i] = float((np.asarray(sz, np.float64)[reach] / np.mean(np.asarray(sz, np.float64)[reach])
                            * m[reach]).sum())
    return out


def check_bins(bins) -> tuple:
    """Class edges for the leak by size: at least two, strictly increasing, finite but for an open last edge
    (inf); ValueError otherwise."""
    b = tuple(float(v) for v in bins)
    if len(b) < 2 or not all(np.isfinite(v) for v in b[:-1]) or np.isnan(b[-1]) or b[-1] == -np.inf \
            or any(hi <= lo for lo, hi in zip(b[:-1], b[1:])):
        raise ValueError(f"size bins must be at least two strictly increasing edges (the last may be inf), not {b}")
    return b


def original_of(copy_dir: Path) -> str | None:
    """The original a qc_inject set was injected into (its recipe.json), or None."""
    f = Path(copy_dir) / "recipe.json"
    if not f.is_file():
        return None
    return json.loads(f.read_text()).get("original") or None


def baseline_rule(files: list) -> tuple:
    """The discard rule the baseline files record, if they all record the same: (rule, keyword arguments of
    registered.motion_discards). A file without a rule was predicted before the focal-shift rule, with
    recNegErr's (threshold 2). (None, {}) where the files disagree (``run`` then refuses)."""
    rules = set()
    for fn in files:
        with h5py.File(fn, "r") as f:
            a = f.attrs
            rule = str(a.get("motion_discards", "recnegerr"))
            if rule == "recnegerr":
                rules.add((rule, (("motion_thresh", float(a.get("motion_thresh", 2.0))),)))
            else:
                rules.add((rule, (("focus_loss_thresh", float(a.get("focus_loss_thresh", 0.1))),
                                  ("focus_z_thresh", float(a.get("focus_z_thresh", 4.0))))))
    if len(rules) != 1:
        return None, {}
    rule, kw = rules.pop()
    return rule, dict(kw)


def measured_shift(orig_dir: Path, copy_dir: Path, stem: str, copy_stem: str | None = None):
    """The copy's registered grid against the original's, from the two registrations' motion: (row, col) px,
    the median over the frames that both found motion for, of the original's shift less the copy's. Both
    register the same raster, so a frame's content lies on the copy's grid where it lies on the original's plus
    this. None where it cannot be told: an alignment file without the motion (older files), registered pages of
    different shapes, or too few frames with motion in both. ``copy_stem``: the copy's stem, where it is not
    ``stem``."""
    mot, shapes = [], []
    for folder, s in ((orig_dir, stem), (copy_dir, copy_stem or stem)):
        moco = Path(folder) / "motion_correction"
        with h5py.File(moco / f"{s}_ALIGNMENTDATA.h5", "r") as f:
            if "motionDSr" not in f or "motionDSc" not in f:
                return None
            mot.append(np.stack([np.asarray(f["motionDSr"], float).ravel(),
                                 np.asarray(f["motionDSc"], float).ravel()], 1))
        with h5py.File(moco / f"{s}_REGISTERED_DOWNSAMPLED-80Hz.h5", "r") as f:
            shapes.append(tuple(f["data"].shape[1:]))
    if shapes[0] != shapes[1]:
        return None
    n = min(len(mot[0]), len(mot[1]))
    d = mot[0][:n] - mot[1][:n]
    ok = np.isfinite(d).all(1)
    if ok.sum() < MOTION_FRAMES:
        return None
    return np.median(d[ok], 0)


def clearance(radius: float, sigma: float) -> float:
    """How far the centre of a control window must be from every source to hold no injected signal: the
    footprint's radius plus the window's reach (3 sigma, rounded up as ``window`` does, and half a pixel for
    its rounded centre)."""
    return float(radius + np.ceil(3 * sigma) + 0.5)


NEIGHBOUR_SHARE = 0.05
"""A source whose neighbours add more than this share of its own window's injected activity gets no event peak."""


def on_frames_of(inj: np.ndarray, courses: list, sizes, J: np.ndarray) -> np.ndarray:
    """(windows, windows): the mean injected activity of window j's source on the frames ``J`` (frames, windows) of
    window i: its measured mean ``inj`` on its own frames times the ratio of its truth events' mean (``courses``:
    ``event_courses``, weighted by ``sizes`` where given) on the two sets of frames. 0 where its events do not reach
    window i's frames; NaN where they do but it was not measured, or not on frames its events reach."""
    C = np.zeros(J.shape)
    for j, evs in enumerate(courses):
        for k, (i0, vals) in enumerate(_slices(evs)):
            C[i0:i0 + vals.size, j] += vals * (1.0 if sizes is None else float(sizes[j][k]))
    m = (J.T.astype(np.float64) @ C) / np.maximum(J.sum(0), 1)[:, None]
    own = np.diag(m)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(m <= 1e-12, 0.0, np.where(own > 1e-12, m * inj / own, np.nan))


def crowded(pos_rc: np.ndarray, srcs: np.ndarray, inj: np.ndarray, footprint: float, sigma: float,
            clear: float, on: np.ndarray | None = None) -> np.ndarray:
    """Per window (of the sources ``srcs`` of all ``pos_rc``) whether other sources add more than NEIGHBOUR_SHARE to
    its injected activity ``inj``. ``on`` (``on_frames_of``): the sources' activity on each window's frames (default:
    ``inj``, the frames being the same). A Gaussian window of width ``sigma`` d px from a source with a footprint of
    width ``footprint`` sees ``exp(-d^2 / (2 (sigma^2 + footprint^2)))`` of what the source's own window sees. A
    source within ``clear`` (``clearance``) whose activity on the window's frames is not known counts as too much."""
    d2 = ((pos_rc[srcs][:, None] - pos_rc[None]) ** 2).sum(-1)
    share = np.exp(-d2 / (2 * (sigma ** 2 + footprint ** 2)))
    share[np.arange(len(srcs)), srcs] = 0.0
    seen = np.full(share.shape, np.nan)
    seen[:, srcs] = inj if on is None else on
    known = np.isfinite(seen)
    near = d2 < clear ** 2
    near[np.arange(len(srcs)), srcs] = False
    added = (share * np.where(known, np.maximum(seen, 0.0), 0.0)).sum(1)
    return (near & ~known).any(1) | (added > NEIGHBOUR_SHARE * np.maximum(np.nan_to_num(inj), 0.0))


def window(pos_rc, sigma: float, shape: tuple):
    """A Gaussian window centred on a (fractional) position: the flat page indices of its pixels and their
    weights (summing to 1), or None where the window does not lie wholly on the grid. shape = (cols, rows) of a
    stored page; the flat index of pixel (row, col) is col * rows + row."""
    A, B = shape
    radius = int(np.ceil(3 * sigma))
    r0, c0 = int(np.round(pos_rc[0])), int(np.round(pos_rc[1]))
    if r0 - radius < 0 or c0 - radius < 0 or r0 + radius >= B or c0 + radius >= A:
        return None
    rr, cc = np.mgrid[r0 - radius:r0 + radius + 1, c0 - radius:c0 + radius + 1]
    w = np.exp(-((rr - pos_rc[0]) ** 2 + (cc - pos_rc[1]) ** 2) / (2 * sigma ** 2))
    keep = w >= 1e-3 * w.max()
    return (cc[keep] * B + rr[keep]).astype(np.int64), (w[keep] / w[keep].sum())


def controls(pos_rc: np.ndarray, clear: float) -> np.ndarray:
    """Positions displaced from the sources by ``clear`` + CONTROL_GAP along the rows and the columns, either
    side, that keep ``clear`` (``clearance``) from every source: (n, 2), and the index of each one's source."""
    out, of = [], []
    step = clear + CONTROL_GAP
    for k, p in enumerate(pos_rc):
        for d in ((0.0, -step), (0.0, step), (-step, 0.0), (step, 0.0)):
            q = p + np.array(d)
            if np.hypot(*(pos_rc - q).T).min() >= clear:
                out.append(q)
                of.append(k)
    return np.array(out).reshape(-1, 2), np.array(of, int)


def pages_at(path: Path, name: str, idx: np.ndarray, n_ch: int = 1, chunk: int = 128, channel: int = 0) -> np.ndarray:
    """A dataset of pages (frames x channels interleaved, cols, rows) at flat page indices, in one channel
    (zero-based): (frames, len(idx)) float32."""
    if not 0 <= channel < n_ch:
        raise ValueError(f"{path} has {n_ch} channel(s), not a channel {channel + 1}")
    with h5py.File(path, "r") as f:
        d = f[name]
        n = d.shape[0] // n_ch
        out = np.empty((n, len(idx)), np.float32)
        for i0 in range(0, n, chunk):
            i1 = min(n, i0 + chunk)
            out[i0:i1] = d[i0 * n_ch:i1 * n_ch][channel::n_ch].reshape(i1 - i0, -1)[:, idx]
    return out


def movie_at(folder: Path, stem: str, idx: np.ndarray, cache: Path | None = None, rule: str = "focus",
             channel: int = 0, **thresholds):
    """The registered movie in one channel (zero-based) at flat page indices, the frames discarded for motion
    (SILo's, by ``rule`` and its ``thresholds``: registered.motion_discards), and the frame rate; the movie
    cached by movie, channel and pixel set."""
    moco = Path(folder) / "motion_correction"
    with h5py.File(moco / f"{stem}_ALIGNMENTDATA.h5", "r") as f:
        n_ch = int(np.asarray(f["numChannels"]).ravel()[0])
        hz = float(np.asarray(f["alignHz"]).ravel()[0])
        rne = np.asarray(f["recNegErr"]).ravel()
    disc, _ = motion_discards(moco, stem, rne.size, hz, rne, rule=rule, **thresholds)
    movie = moco / f"{stem}_REGISTERED_DOWNSAMPLED-80Hz.h5"
    cf = None
    if cache is not None:
        tag = hashlib.sha1((str(movie.resolve()) + str(movie.stat().st_size) + str(movie.stat().st_mtime_ns)
                            + (f"/ch{channel}" if channel else "")).encode() + idx.tobytes()).hexdigest()[:12]
        cf = Path(cache) / f"{stem}_{len(idx)}_{tag}.npy"
        if cf.exists():
            return np.load(cf), disc, hz
    out = pages_at(movie, "data", idx, n_ch, channel=channel)
    if cf is not None:
        cf.parent.mkdir(parents=True, exist_ok=True)
        tmp = cf.with_name(f"{cf.stem}.{os.getpid()}.tmp.npy")  # another process may read or write the same movie
        np.save(tmp, out)
        try:
            tmp.replace(cf)
        except PermissionError:  # Windows: another process has it open, so it is there
            tmp.unlink()
    return out, disc, hz


def grid_shape(baseline_file: Path) -> tuple:
    """(frames, cols, rows) of a baseline file."""
    with h5py.File(baseline_file, "r") as f:
        return tuple(f["baseline"].shape)


def has_sd(baseline_file: Path) -> bool:
    with h5py.File(baseline_file, "r") as f:
        return "sd" in f


def series(values: np.ndarray, cols: list, weights: list):
    """The window averages of (frames, pixels) values: (frames, windows), NaN in the frames where a pixel of
    the window is missing. cols[k] indexes the pixels of window k, weights[k] their weights."""
    out = np.full((values.shape[0], len(cols)), np.nan)
    for k, (c, w) in enumerate(zip(cols, weights)):
        sub = values[:, c].astype(np.float64)
        ok = np.isfinite(sub).all(1)
        out[ok, k] = sub[ok] @ w
    return out


def smooth(x: np.ndarray, ok: np.ndarray, n: int = SMOOTH) -> np.ndarray:
    """Centred running mean over n frames along axis 0 of the samples where ok, NaN with fewer than n / 2 of
    them or where the centre frame is not ok."""
    T = x.shape[0]
    zero = np.zeros((1,) + x.shape[1:])
    num = np.concatenate([zero, np.cumsum(np.where(ok, x, 0.0), 0, dtype=np.float64)])
    den = np.concatenate([zero, np.cumsum(ok, 0, dtype=np.float64)])
    t = np.arange(T)  # frames t - n / 2 .. t + n / 2 - 1 for an even n, as np.convolve(..., "same") centres them
    lo, hi = np.clip(t - (n - 1 - (n - 1) // 2), 0, T), np.clip(t + (n - 1) // 2 + 1, 0, T)
    s, c = num[hi] - num[lo], den[hi] - den[lo]
    return np.where((c >= n / 2) & ok, s / np.maximum(c, 1), np.nan)


def window_sets(pos_o: np.ndarray, pos_c: np.ndarray, sigma: float, shape_o: tuple, shape_c: tuple,
                clear: float) -> dict:
    """The windows of the sources and of their controls on both grids. Returns for each grid ("orig", "copy")
    the sorted flat indices of all pixels used and, per kind ("src", "ctl"), the windows as (columns into that
    index, weights), plus the index of each kept source and of each control's source. A window off either grid
    drops its source (or control) on both."""
    shift = pos_c - pos_o  # the same for every source: the copy's grid against the original's
    ctl_o, ctl_of = controls(pos_o, clear)
    ctl_c = ctl_o + shift[ctl_of] if len(ctl_o) else ctl_o
    sets = {"src": (pos_o, pos_c, np.arange(len(pos_o))), "ctl": (ctl_o, ctl_c, ctl_of)}
    raw = {}
    for kind, (po, pc, of) in sets.items():
        keep = []
        for k in range(len(po)):
            wo, wc = window(po[k], sigma, shape_o), window(pc[k], sigma, shape_c)
            if wo is not None and wc is not None:
                keep.append((int(of[k]), wo, wc))
        raw[kind] = keep
    out = {"source": {kind: np.array([k for k, _, _ in raw[kind]], int) for kind in raw}}
    for j, grid in ((1, "orig"), (2, "copy")):
        allpx = [w[j][0] for kind in raw for w in raw[kind]]
        idx = np.unique(np.concatenate(allpx)) if allpx else np.zeros(0, np.int64)
        out[grid] = {"idx": idx}
        for kind in raw:
            out[grid][kind] = ([np.searchsorted(idx, w[j][0]) for w in raw[kind]], [w[j][1] for w in raw[kind]])
    return out


def trial_sums(mo, mc, bo, bc, keep, vo=None, vc=None, n_smooth: int = SMOOTH, unit=None, unit_sizes=None) -> dict:
    """Per-window sums of one trial and path from the window averages (frames, windows) of the original's and
    the copy's movie (mo, mc), baseline (bo, bc) and, optionally, predicted variance (vo, vc); keep: the frames
    kept. Windows observed whole in fewer than MIN_FRAMES of the kept frames are left out (``used``).
    ``n_smooth``: the frames of the running means of the following and the event frames. ``unit`` (frames,
    windows): the sources' truth events with unit peaks (``unit_courses``), averaged over the same frames as the
    movies (``unit``); with ``unit_sizes`` (per window, the events' truth sizes) ``unit`` is per window the
    events' courses (``event_courses``), weighted by size over the mean size of those reaching the frames
    (``size_weighted_unit``). With ``unit`` the result also has ``frames``: the frames each window's sums are over."""
    J = keep[:, None] & np.isfinite(mo) & np.isfinite(mc) & np.isfinite(bo) & np.isfinite(bc)
    if vo is not None:
        J &= np.isfinite(vo) & np.isfinite(vc)
    n = J.sum(0)
    used = n >= MIN_FRAMES * max(int(keep.sum()), 1)
    mean = lambda a: np.where(J, a, 0.0).sum(0) / np.maximum(n, 1)  # noqa: E731
    x, y = mc - mo, bc - bo
    out = {"used": used, "n": n, "inj": mean(x), "mo": mean(mo), "db": mean(y), "bo": mean(bo), "bc": mean(bc)}
    if unit is not None:
        out["unit"] = mean(unit) if unit_sizes is None else size_weighted_unit(unit, unit_sizes, J)
        out["frames"] = J
    xs, ys = smooth(x, J, n_smooth), smooth(y, J, n_smooth)
    g = np.isfinite(xs) & np.isfinite(ys)
    ng = np.maximum(g.sum(0), 1)
    xm, ym = np.where(g, xs, 0.0).sum(0) / ng, np.where(g, ys, 0.0).sum(0) / ng
    out["sxy"] = np.where(g, (xs - xm) * (ys - ym), 0.0).sum(0)
    out["sxx"] = np.where(g, (xs - xm) ** 2, 0.0).sum(0)
    if vo is not None:  # frames with events and quiet frames, by the injected signal itself (8-frame means)
        top = np.nanmax(np.where(g, xs, np.nan), 0, initial=0.0)
        ev = g & (xs > 0.25 * top) & (top > 0)
        qu = g & (np.abs(xs) < 0.05 * top) & (top > 0)
        for name, sel in (("ev", ev), ("qu", qu)):
            out[f"vc_{name}"] = np.where(sel, vc, 0.0).sum(0)
            out[f"vo_{name}"] = np.where(sel, vo, 0.0).sum(0)
            out[f"mo_{name}"] = np.where(sel, mo, 0.0).sum(0)
            out[f"mc_{name}"] = np.where(sel, mc, 0.0).sum(0)
    return {k: (v if k in ("used", "frames") else np.where(used, v, np.nan)) for k, v in out.items()}


def ratio(num, den) -> float:
    d = np.nansum(den)
    return float(np.nansum(num) / d) if d != 0 else float("nan")


def scores(src: dict, ctl: dict, truth: bool, size_by: str = "mean", bins=None) -> dict:
    """The scores from the pooled per-window sums of the sources and the controls (dicts of arrays). The leak by
    size in classes (``bins``, default SIZE_BINS or PEAK_BINS) of the injected activity (``size_by`` mean) or of
    the mean event peak (``peak``: needs the sums' ``peak_per_mean``, the peak over the mean activity of a
    source's events), both in % of the original."""
    out = {"sources": int(np.isfinite(src["inj"]).sum()), "controls": int(np.isfinite(ctl["inj"]).sum()),
           "injected %": 100 * ratio(src["inj"], src["mo"]),
           "leak": ratio(src["db"], src["inj"]),
           "following": ratio(src["sxy"], src["sxx"]),
           "control injected %": 100 * ratio(ctl["inj"], ctl["mo"]),
           "control baseline change %": 100 * ratio(ctl["db"], ctl["mo"])}
    rel = src["inj"] / src["mo"]
    ok = np.isfinite(rel)
    if ok.sum() >= 3:
        order = np.flatnonzero(ok)[np.argsort(rel[ok])]
        for name, part in zip(("leak, least active third", "leak, middle third", "leak, most active third"),
                              np.array_split(order, 3)):
            out[name] = ratio(src["db"][part], src["inj"][part])
    if size_by == "peak":
        out["sources without a peak, close neighbours"] = int((ok & src["crowded"]).sum()) if "crowded" in src else 0
        size, what = rel * src["peak_per_mean"], "peak"
        ok_s = ok & np.isfinite(size)
        bins = PEAK_BINS if bins is None else bins
    else:
        size, what, ok_s = rel, "injected", ok
        bins = SIZE_BINS if bins is None else bins
    for lo, hi in zip(bins[:-1], bins[1:]):
        v = 100 * np.where(ok_s, size, 0.0)
        part = np.flatnonzero(ok_s & (v >= lo) & (v < hi))
        if len(part) >= MIN_BIN:
            label = f"{what} {lo:g}-{hi:g}%" if np.isfinite(hi) else f"{what} > {lo:g}%"
            out[f"leak, {label}"] = ratio(src["db"][part], src["inj"][part])
            out[f"sources, {label}"] = len(part)
    if "vc_ev" in src:
        out["noise, event frames"] = ratio(src["vc_ev"], src["vo_ev"])
        out["noise, event frames, photons"] = ratio(src["mc_ev"], src["mo_ev"])
        out["noise, quiet frames"] = ratio(src["vc_qu"], src["vo_qu"])
    if truth:
        out["bias at sources, original %"] = 100 * ratio(src["mo"] - src["bo"], src["mo"])
        out["bias at sources, copy %"] = 100 * ratio(src["mo"] - src["bc"], src["mo"])
        out["bias at controls, original %"] = 100 * ratio(ctl["mo"] - ctl["bo"], ctl["mo"])
        out["bias at controls, copy %"] = 100 * ratio(ctl["mo"] - ctl["bc"], ctl["mo"])
    return out


def bootstrap(src: dict, n: int = 1000, seed: int = 0) -> dict:
    """95% intervals of the leak and the following over sources."""
    ok = np.flatnonzero(np.isfinite(src["inj"]))
    if len(ok) < 5:
        return {}
    rng = np.random.default_rng(seed)
    draws = ok[rng.integers(len(ok), size=(n, len(ok)))]
    with np.errstate(invalid="ignore", divide="ignore"):  # nothing injected: NaN, not a warning
        leak = src["db"][draws].sum(1) / src["inj"][draws].sum(1)
        foll = src["sxy"][draws].sum(1) / src["sxx"][draws].sum(1)
    return {"leak": [float(v) for v in np.quantile(leak, (0.025, 0.975))],
            "following": [float(v) for v in np.quantile(foll, (0.025, 0.975))]}


def pool(parts: list) -> dict:
    """The per-window sums of several trial-paths, one after the other. Only the sums that every part has: a
    model whose files hold the noise SD for some trials only is pooled without the noise sums."""
    keys = [k for k in parts[0] if k != "used" and all(k in p for p in parts)]
    return {k: np.concatenate([p[k] for p in parts]) for k in keys}


def run(models: list, inj: Path, copy: str, orig: str | None = None, trials=None, epoch: str = "E1",
        sigma: float | None = None, truth: bool = False, cache: Path | None = None, dmds=(1, 2), log=print,
        rule: str = "auto", channel: int | None = None, keep_sums: bool = False, smooth_frames: int = SMOOTH,
        size_by: str = "mean", size_bins=None) -> dict:
    """The scores of every model (name, baseline root): pooled, and per path and trial, all on the same windows
    and frames (those that every model's files have). ``orig``: the folder
    of the original (default: the one the copy's recipe.json names, as a qc_inject set's does). ``rule``: the
    frames' discard rule, 'focus', 'recnegerr' or 'auto' (the rule the baseline files record). ``channel``:
    the movie's channel (one-based; default: the one the events were injected into). ``keep_sums``: also each
    model's pooled per-window sums (``sums``: "src" and "ctl", with ``id`` "<stem>:<source>" per window), to
    pair the windows of two copies of the same sources (``tools/inject_parity.py``). ``smooth_frames``: the
    running means of the following (default 8 frames). ``size_by``, ``size_bins``: the classes of the leak by size
    (``scores``); with ``peak`` the sums also hold each window's ``peak_per_mean``: 1 over the mean, on the frames
    its movies are averaged over, of its source's truth events with unit peaks (the truth file's onsets, decay and
    rise), NaN where no event reaches those frames or other sources add to the window (``crowded``)."""
    if size_by not in ("mean", "peak"):
        raise ValueError(f"size_by must be mean or peak, not {size_by!r}")
    if int(smooth_frames) != smooth_frames or smooth_frames < 1:
        raise ValueError(f"smooth_frames must be a positive number of frames, not {smooth_frames}")
    if size_bins is not None:
        size_bins = check_bins(size_bins)
    if orig is None:
        orig = original_of(inj / copy)
        if orig is None:
            raise ValueError(f"no original given, and {inj / copy} has no recipe.json that names one")
    res = {name: {"parts": {}, "src": [], "ctl": []} for name, _ in models}
    shifts, placed, rules, chans, clocks = {}, {}, {}, {}, {}
    for dmd in dmds:
        tr = read_truth(inj / copy, dmd, epoch, events=size_by == "peak", trials=trials)
        s = sigma or tr["sigma"]
        ch = tr["channel"] if channel is None else int(channel) - 1
        for n in (tr["trials"] if trials is None else [t for t in trials if t in tr["trials"]]):
            stem, cstem = tr["stems"][n]
            pos_o, pos_c, cs = tr["positions"][n]
            files = {(name, ds): Path(root) / ds / f"{stem if ds == orig else cstem}_BASELINE-80Hz.h5"
                     for name, root in models for ds in (copy, orig)}
            missing = [str(f) for f in files.values() if not f.exists()]
            if missing:
                log(f"{stem}: left out, no baseline file {missing[0]}")
                continue
            if rule == "auto":
                use, kw = baseline_rule(list(files.values()))
                if use is None:  # no rule is right for every model: the scores would count frames otherwise
                    raise ValueError(f"{stem}: the baseline files record different discard rules or thresholds; "
                                     "give the rule (--motion_discards focus or recnegerr)")
            else:
                use, kw = rule, {}
            rules[stem], chans[stem] = {"rule": use, **kw}, ch + 1
            seen = measured_shift(inj / orig, inj / copy, stem, cstem)
            placed[stem], note = "file", ""
            if seen is not None:  # the two registrations' own motion places the original's windows
                if np.abs(seen - cs).max() > GRID_TOL:
                    note = (f"; the truth file's positions are on another registration of the original (it gives "
                            f"the copy's grid as shifted by ({cs[0]:+.2f}, {cs[1]:+.2f}) px)")
                pos_o, cs, placed[stem] = pos_c - seen, seen, "motion"
            shifts[stem] = [float(v) for v in cs]
            so, sc = grid_shape(files[models[0][0], orig]), grid_shape(files[models[0][0], copy])
            shortest = min(grid_shape(f)[0] for f in files.values())
            ws = window_sets(pos_o, pos_c, s, so[1:], sc[1:], clearance(tr["radius"], s))
            mo, do, hz = movie_at(inj / orig, stem, ws["orig"]["idx"], cache, use, ch, **kw)
            mc, dc, _ = movie_at(inj / copy, cstem, ws["copy"]["idx"], cache, use, ch, **kw)
            T = min(len(mo), len(mc), shortest)
            keep = ~(do[:T] | dc[:T])
            e = int(round(EDGE_S * hz))
            keep[:e] = False
            keep[T - e:] = False
            win = {kind: (series(mo[:T], *ws["orig"][kind]), series(mc[:T], *ws["copy"][kind]))
                   for kind in ("src", "ctl")}
            units = unit_sizes = None
            if size_by == "peak":
                if tr["onsets"][n] is None:
                    raise ValueError(f"{stem}: --size_by peak needs the truth file's event onsets (onset_s, or "
                                     "onset_line with the trial's first_line and line_period_s)")
                srcs = ws["source"]["src"]
                frame_t, kern, clocks[stem] = frame_clock(inj / copy, cstem, T, hz, tr["timing"].get(n))
                kin = (tr["tau_s"], tr["rise_s"], frame_t, kern)
                courses = event_courses(tr["onsets"][n], srcs, T, hz, *kin)
                if tr["sizes"][n] is not None:  # each event weighted by its size (over the contributing mean)
                    units = courses
                    unit_sizes = [tr["sizes"][n][int(j)] for j in srcs]
                else:
                    units, unit_sizes = unit_courses(tr["onsets"][n], srcs, T, hz, *kin), None
            preds = {}  # each model's window averages: (baseline, variance) on (the original, the copy), per kind
            for name, _ in models:
                fo, fc = files[name, orig], files[name, copy]
                bo = pages_at(fo, "baseline", ws["orig"]["idx"], chunk=256)[:T]
                bc = pages_at(fc, "baseline", ws["copy"]["idx"], chunk=256)[:T]
                var = has_sd(fo) and has_sd(fc)
                vo = pages_at(fo, "sd", ws["orig"]["idx"], chunk=256)[:T].astype(np.float64) ** 2 if var else None
                vc = pages_at(fc, "sd", ws["copy"]["idx"], chunk=256)[:T].astype(np.float64) ** 2 if var else None
                preds[name] = {kind: (series(bo, *ws["orig"][kind]), series(bc, *ws["copy"][kind]),
                                      None if vo is None else series(vo, *ws["orig"][kind]),
                                      None if vc is None else series(vc, *ws["copy"][kind])) for kind in ("src", "ctl")}
                del bo, bc, vo, vc
            for kind in ("src", "ctl"):  # every model is scored on the windows' frames that all of them have
                ok = np.logical_and.reduce([np.isfinite(v) for p in preds.values() for v in p[kind] if v is not None])
                win[kind] = tuple(np.where(ok, w, np.nan) for w in win[kind])
            for name, _ in models:
                part = {}
                for kind in ("src", "ctl"):
                    unit = units if kind == "src" else None
                    part[kind] = trial_sums(*win[kind], *preds[name][kind][:2], keep, *preds[name][kind][2:],
                                            n_smooth=smooth_frames, unit=unit,
                                            unit_sizes=unit_sizes if kind == "src" else None)
                    if unit is not None:  # mean activity = peak x the unit-peak events' mean on the same frames
                        u, J = part[kind].pop("unit"), part[kind].pop("frames")
                        with np.errstate(divide="ignore", invalid="ignore"):
                            part[kind]["peak_per_mean"] = np.where(np.isfinite(part[kind]["inj"]) & (u > 1e-12),
                                                                   1.0 / u, np.nan)
                        part[kind]["crowded"] = crowded(pos_o, ws["source"][kind], part[kind]["inj"], tr["sigma"],
                                                        s, clearance(tr["radius"], s),
                                                        on_frames_of(part[kind]["inj"], courses, unit_sizes, J))
                        part[kind]["peak_per_mean"][part[kind]["crowded"]] = np.nan
                    if keep_sums:
                        part[kind]["id"] = np.array([f"{stem}:{j}" for j in ws["source"][kind]], dtype=object)
                    res[name][kind].append(part[kind])
                res[name]["parts"][stem] = scores(part["src"], part["ctl"], truth, size_by, size_bins)
            log(f"{stem}" + (f" (copy {cstem})" if cstem != stem else "")
                + f": {len(ws['source']['src'])} of {len(pos_o)} sources and {len(ws['source']['ctl'])} controls "
                f"on both grids, {int(keep.sum())} of {T} frames kept ({use} discards, channel {ch + 1}), the "
                f"copy's grid shifted by ({cs[0]:+.2f}, {cs[1]:+.2f}) px{note}"
                + (f"; peak reference: {clocks[stem]}" if stem in clocks else ""))
    out = {"copy": copy, "orig": orig, "copy_shift_rc": shifts, "positions": placed, "discards": rules,
           "channel": chans, "models": {}}
    if size_by == "peak":  # how the reference events were sampled at the copy's frames, per trial-path
        out["peak_reference"] = clocks
    for name, _ in models:
        if not res[name]["src"]:
            continue
        src, ctl = pool(res[name]["src"]), pool(res[name]["ctl"])
        out["models"][name] = {"pooled": scores(src, ctl, truth, size_by, size_bins), "interval": bootstrap(src),
                               "trials": res[name]["parts"]}
        if keep_sums:
            out["models"][name]["sums"] = {"src": src, "ctl": ctl}
    return out


def report(out: dict, log=print) -> None:
    names = list(out["models"])
    if not names:
        log("nothing scored")
        return
    # every score that some model has, in the order of first appearance (a model without the noise SD has no
    # noise rows of its own)
    keys = list(dict.fromkeys(k for n in names for k in out["models"][n]["pooled"]))
    log(f"\n{out['copy']} against {out['orig']}, pooled over {len(out['models'][names[0]]['trials'])} trial-paths")
    log(f"{'':34s}" + "".join(f"{n:>26s}" for n in names))
    for k in keys:
        cells = []
        for n in names:
            v = out["models"][n]["pooled"].get(k, float("nan"))
            ci = out["models"][n]["interval"].get(k)
            count = k == "controls" or k.startswith("sources")
            cell = "-" if v != v else (f"{v:.0f}" if count else f"{v:+.3f}")
            cells.append((cell + (f" [{ci[0]:+.3f}, {ci[1]:+.3f}]" if ci else "")).rjust(26))
        log(f"{k:34s}" + "".join(cells))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("models", nargs="+", metavar="NAME=BASELINE_ROOT")
    p.add_argument("--inj", type=Path, required=True, help="folder holding the copy and the original")
    p.add_argument("--copy", required=True, help="folder of the copy with injected events")
    p.add_argument("--orig", default=None,
                   help="folder of the original (default: the one the copy's recipe.json names, as in a qc_inject "
                        "asset)")
    p.add_argument("--trials", default="", help="comma-separated trials (default: every injected trial)")
    p.add_argument("--epoch", default="E1",
                   help="prefix of the files' stems before T<trial>, for truth files that do not record the "
                        "registrations' files (default E1)")
    p.add_argument("--channel", type=int, default=0,
                   help="the movie's channel, one-based (default: the channel the events were injected into)")
    p.add_argument("--sigma", type=float, default=0.0, help="window width in px (default: the injected footprint's)")
    p.add_argument("--truth", action="store_true",
                   help="the original has no activity: also score both baselines against the original movie")
    p.add_argument("--cache", type=Path, default=None, help="folder for the movies at the windows' pixels")
    p.add_argument("--out", type=Path, default=None, help="write the scores to this JSON file")
    p.add_argument("--motion_discards", default="auto", choices=["auto", "focus", "recnegerr"],
                   help="frames left out as SILo discards them: auto (the rule the baseline files record, with "
                        "its thresholds; recnegerr for files made before the focal-shift rule; files that disagree "
                        "are refused), focus (the loss "
                        "of in-focus structure, SILo's default since December 2026) or recnegerr (recNegErr's "
                        "rule)")
    p.add_argument("--smooth_frames", type=int, default=SMOOTH,
                   help=f"frames of the running means of the following and the event frames (default {SMOOTH}, about "
                        "3 tau of iGluSnFR4f)")
    p.add_argument("--size_by", choices=["mean", "peak"], default="mean",
                   help="the leak by size in classes of the injected mean activity (mean, % of the original) or of the "
                        "sources' mean event peak (peak, % of the original; comparable across indicators; the peak is "
                        "worked out from the truth events at the registered frames, as if every line sampled the "
                        "source, and sources whose neighbours add more than 5%% are left out of its classes)")
    p.add_argument("--size_bins", default="",
                   help="comma-separated class edges in % (default SIZE_BINS for mean, PEAK_BINS for peak; 'inf' for "
                        "an open last class)")
    a = p.parse_args()
    models = [tuple(m.split("=", 1)) for m in a.models]
    trials = [int(t) for t in a.trials.split(",") if t] or None
    if a.smooth_frames < 1:
        p.error(f"--smooth_frames must be a positive number of frames, not {a.smooth_frames}")
    try:
        bins = check_bins(float(v) for v in a.size_bins.split(",") if v.strip()) if a.size_bins.strip() else None
    except ValueError as e:
        p.error(f"--size_bins: {e}")
    out = run(models, a.inj, a.copy, a.orig, trials, a.epoch, a.sigma or None, a.truth, a.cache,
              rule=a.motion_discards, channel=a.channel or None, smooth_frames=a.smooth_frames, size_by=a.size_by,
              size_bins=bins)
    report(out)
    if a.out is not None:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
