"""How each pixel of a trial changes with depth: maps ``depth_rel`` and ``depth_n``.

When the brain moves along the optical axis, every pixel gets brighter or dimmer by an amount of its own. The session's
reference stack says by how much, but it was taken at another time, with its own noise. The recording's other trials
say it too: each trial's statistics file holds the three time courses that its pixels share and every pixel's weight in
them, and the part of these that looks like the stack's image is a change of depth. ``depth_rel`` is that response:

1. **the stack's image**: the relative change of the stack's brightness per micrometre at the trial's place in it, from
   the three images of the stack that GIAnT-Python's registration saves with the frames' depths (``stackDepth/planes`` of
   the alignment file, or of the sidecar that ``giant stack-depth`` adds to older registrations), or made beforehand
   (``<stem>_DEPTHIMAGE-80Hz.h5``, ``code/depth_images.py``, ``write_image``);
2. **learned from the other trials**: each trial's shared modes are fitted over the field's quiet pixels with the mean
   image (brightness), the stack's image (depth), and the mean image's gradients and Laplacian (shift, focus). This
   gives each mode's share of a depth and of a brightness change, so the regression of every pixel on the two follows
   from the stored weights, without the movies;
3. the learned response is **drawn to the stack's image** by its photon noise: the differences between the two beyond
   that noise say how far the stack's image is off (``_drawn``).

Synchronous activity looks like brightness and like its own sources, not like the stack's change with depth, so it
hardly enters: on two held-out sensor recordings the fitted depth change reads 0.2 and 1.2% of the level at the sources
where activity adds 12 and 4% (the second really moves), and the modes of ``othertrials`` read 9 and 2.5%. On GFP it
explains 84% of what these modes explain beyond brightness, shift and focus; the stack's image alone 31% (docs/plan.md,
"Depth in place of the modes").

``depth_rel`` is a fraction of the brightness per unit of depth (about a micrometre; the fit of a frame's depth takes
any scale), NaN without a stack; ``depth_n`` is 1 plus the number of other trials it was learned from, 0 without a
stack. ``trialmaps.read_maps`` serves both."""

from __future__ import annotations

import hashlib
import os
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path
from typing import Optional, Sequence

import h5py
import numpy as np

from .diskcache import publish

NAMES = ("depth_rel", "depth_n")
SUFFIX = "_DEPTHIMAGE-80Hz.h5"
ENV = "SLAP2_F0_DEPTH"
"""Folders (separated by ``os.pathsep``) that hold ``<session>/<stem>_DEPTHIMAGE-80Hz.h5`` of trials whose statistics
files have none beside them."""
PLANES = "stackDepth/planes"
SAVED = ("_ALIGNMENTDATA.h5", "_STACKDEPTH-80Hz.h5")
"""Where registration saves the stack's images, and under which endings of a trial's files: the first that has them."""
MIN_CORR = 0.3
"""Least correlation of a trial's mean image with the stack (the recordings of the f0v4 exports have 0.6 to 0.97)."""
FLOOR = 0.05
"""Added to the stack's planes before their ratio is taken, as a share of their median: dark pixels have no response."""
LIMIT = 1.0
"""Largest ``depth_rel``: a change by the whole brightness per micrometre."""
VERSION = 3
"""Of what is kept on disk: raise it when it changes."""
CACHE_SIZE, CACHE_MAPS = 4, 8
_CACHE: "OrderedDict[tuple, Learned]" = OrderedDict()
_MAPS: "OrderedDict[tuple, dict]" = OrderedDict()


def slope_of_planes(above: np.ndarray, at: np.ndarray, below: np.ndarray) -> np.ndarray:
    """The relative change per micrometre of the stack's brightness from its images 1 um above, at and 1 um below a
    depth (NaN: outside the stack)."""
    ok = np.isfinite(at) & np.isfinite(above) & np.isfinite(below)
    floor = max(FLOOR * float(np.median(at[ok])), 1e-6) if ok.any() else 1.0
    with np.errstate(invalid="ignore"):
        ratio = lambda a: np.clip((a + floor) / np.maximum(at + floor, floor), 0.2, 5.0)  # noqa: E731
        return np.where(ok, (ratio(above) - ratio(below)) / 2, np.nan).astype(np.float32)


def write_image(path, slope: np.ndarray, **attrs) -> Path:
    """Save ``slope`` ``(channels, rows, cols)`` of a trial, as statistics files hold their maps; ``attrs``: where the
    trial lies in the stack."""
    def save(f):
        with h5py.File(f, "w") as h:
            h.create_dataset("slope", data=np.swapaxes(slope, 1, 2).astype(np.float32), compression="gzip", shuffle=True,
                             chunks=(1,) + slope.shape[:0:-1])
            h.attrs.update(version=1, **attrs)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.partial")
    save(tmp)
    os.replace(tmp, path)
    return path


def session_name(folder) -> str:
    """The name under which ``ENV``'s folders hold the images of the registered recording in ``folder`` (the one with
    ``motion_correction``): the last session that its path names, else the folder's own name. ``image_file`` finds it."""
    from .regmaps import SESSION

    p = Path(folder)
    return ((SESSION.findall(p.resolve().as_posix()) or SESSION.findall(p.as_posix())) or [p.name])[-1]


def _image_folders(stats_file) -> list:
    """Where the image of ``stats_file``'s trial may lie, the first first: beside it, then under each of ``ENV``'s
    folders in a folder with the name of its session or, where its path names none (the injected test sets), of its
    recording's folder."""
    from .regmaps import SESSION

    p = Path(stats_file)
    token = SESSION.findall(p.resolve().as_posix()) or SESSION.findall(p.as_posix())
    names = list(dict.fromkeys(reversed(token))) or [q.name for q in list(p.parents)[:2]
                                                     if q.name not in ("", "motion_correction")]
    return [p.parent] + [q for root in filter(None, os.environ.get(ENV, "").split(os.pathsep)) for s in names
                         for q in (Path(root) / s, Path(root) / s / "motion_correction")]


@lru_cache(maxsize=4096)
def _saved_planes(path: str, _time: int) -> bool:
    """Whether a file of registration has the stack's images of a trial that lies well in it."""
    try:
        with h5py.File(path, "r") as f:
            return PLANES in f and float(np.ravel(f["stackDepth/placementCorr"][()])[0]) >= MIN_CORR
    except (OSError, KeyError):
        return False


def image_file(stats_file) -> Optional[Path]:
    """The file with the stack's image of the trial of ``stats_file``: one made beforehand (``_image_folders``), else
    what registration saved beside the statistics file (``SAVED``); None without one."""
    from .regmaps import STATS_NAME

    m = STATS_NAME.match(Path(stats_file).name)
    if m is None:
        return None
    made = next((d / (m["stem"] + SUFFIX) for d in _image_folders(stats_file) if (d / (m["stem"] + SUFFIX)).exists()), None)
    if made is not None:
        return made
    for name in SAVED:
        p = Path(stats_file).with_name(m["stem"] + name)
        try:
            if _saved_planes(str(p), p.stat().st_mtime_ns):
                return p
        except OSError:
            continue
    return None


@lru_cache(maxsize=256)
def _candidates(files: tuple, _folders: tuple) -> tuple:
    """Every file that may hold an image of ``files`` (``image_file``) and exists; ``_folders``: ``_folder_times``."""
    from .regmaps import STATS_NAME

    stems = [(f, m["stem"]) for f in files for m in [STATS_NAME.match(Path(f).name)] if m is not None]
    found = [d / (stem + SUFFIX) for f, stem in stems for d in _image_folders(f)]
    return tuple(str(p) for p in found + [Path(f).with_name(stem + n) for f, stem in stems for n in SAVED] if p.exists())


def _folder_times(files) -> tuple:
    """The folders that may hold the images of ``files`` and when each last changed: another value once a file is added,
    replaced (``write_image``) or removed."""
    folders = {}
    for f in {Path(f).parent: f for f in files}.values():
        for d in _image_folders(f):
            folders[str(d)] = _time(d)
    return tuple(sorted(folders.items(), key=lambda v: v[0]))


def _time(path) -> Optional[int]:
    """When ``path`` last changed; None: it is not there."""
    try:
        return os.stat(path).st_mtime_ns
    except OSError:
        return None


def _state(path) -> Optional[tuple]:
    """When ``path`` last changed and its size: two writes within one tick of the clock leave the same time."""
    try:
        s = os.stat(path)
        return s.st_mtime_ns, s.st_size
    except OSError:
        return None


def images_state(files) -> tuple:
    """Another value once an image of ``files`` is added, replaced, removed or written in place: for keys in memory."""
    folders = _folder_times(files)
    return folders, tuple(map(_state, _candidates(tuple(map(str, files)), folders)))


def coverage(stats_files) -> str:
    """How many of the trials of ``stats_files`` have an image (``image_file``), and which of their sessions have none in
    any trial. SystemExit where no trial has one: a run that asks for the images would train without them."""
    from .regmaps import SESSION

    got = {}
    for f in {str(f) for f in stats_files}:
        token = SESSION.findall(Path(f).as_posix())
        got.setdefault(str(token[-1]) if token else str(Path(f).parent), []).append(image_file(f) is not None)
    have, total = sum(map(sum, got.values())), sum(map(len, got.values()))
    if not have:
        raise SystemExit(f"depth images: none of the {total} trials has one (--depth_images, code/depth_images.py, or "
                         "giant stack-depth)")
    none = sorted(k for k, v in got.items() if not any(v))
    return f"depth images: {have} of {total} trials" + (f"; none in {', '.join(none)}" if none else "")


def read_image(path, channel: int = 0) -> np.ndarray:
    """The stack's image ``(rows, cols)`` of one channel from an ``image_file`` (the first channel's where the stack lacks
    it)."""
    with h5py.File(path, "r") as f:
        if PLANES in f:
            p = np.asarray(f[PLANES][()], np.float64).T  # (below, at, above; channels, rows, cols), 1 um apart
            have = [int(c) for c in np.ravel(f["stackDepth/channels"][()])]
            k = have.index(channel + 1) if channel + 1 in have else 0
            return slope_of_planes(p[2, k], p[1, k], p[0, k])
        d = f["slope"]
        return np.asarray(d[min(channel, d.shape[0] - 1)], np.float64).T


class Learned:
    """What each trial of a session and path says about its pixels' response to depth, at the pixels ``px`` of the
    ``sessionmaps`` canvas: ``slope`` ``(trials, pixels)`` the stack's image (NaN: none), ``mean`` ``(pixels,)`` the
    session's mean image, ``noise`` ``(trials, pixels)`` the photon SD of an 8-frame mean (0: no data), ``sums``
    ``(trials, 2, pixels)`` and ``gram`` ``(trials, 2, 2)``: the regression of each pixel on the trial's depth and
    brightness; ``courses`` ``(bins,)``, ``starts``: the trials' depth in 8-frame bins, one trial after the other (none of a
    trial without an image or with too few quiet pixels under it)."""

    ARRAYS = ("px", "slope", "mean", "noise", "sums", "gram", "courses", "starts")

    def __init__(self, session: dict, arrays: dict):
        self.files = [str(f) for f in session["files"]]
        self.shifts, self.shape, self.pad = session["shifts"], tuple(session["shape"]), int(session["pad"])
        for k in self.ARRAYS:
            setattr(self, k, arrays[k])

    @classmethod
    def read(cls, files: Sequence, channel: int) -> "Learned":
        from .sessionmaps import _session

        images = [image_file(f) for f in files]
        e = _session(files, channel)
        key = (tuple(e["files"]), int(channel), tuple(os.stat(f).st_mtime_ns for f in e["files"]),
               tuple(None if i is None else (str(i), i.stat().st_mtime_ns) for i in images))
        if key in _CACHE:
            _CACHE.move_to_end(key)
            return _CACHE[key]
        # the images' sizes and times, not their folders: runs that share a cache may see them elsewhere
        seen = [None if i is None else (i.name, i.stat().st_size, i.stat().st_mtime_ns) for i in images]
        kept = None if e.get("kept") is None else (
            Path(e["kept"]) / f"depth_v{VERSION}_{hashlib.sha1(repr(seen).encode()).hexdigest()[:16]}.npz")
        arrays = None
        if kept is not None and kept.exists():
            try:
                with np.load(kept) as f:
                    arrays = {k: f[k] for k in cls.ARRAYS}
            except (OSError, ValueError, KeyError, EOFError):  # unreadable: made again
                arrays = None
        if arrays is None:
            arrays = _learn(e, dict(zip(map(str, e["files"]), images)), channel)
            if kept is not None:
                publish(kept, lambda f: np.savez(f, **arrays))
        out = _CACHE[key] = cls(e, arrays)
        while len(_CACHE) > CACHE_SIZE:
            _CACHE.popitem(last=False)
        return out


def _learn(e: dict, images: dict, channel: int) -> dict:
    """``Learned``'s arrays of the session ``e`` (``sessionmaps._session``) with the trials' ``images``."""
    from .othertrials import N_STORED, quiet
    from .sessionmaps import SUPPORT, _on_canvas, _read, moved
    from .sharedchange import MODEL_ERROR, basis_images

    canvas = lambda a, s, w=None: moved(_on_canvas(a, e["shape"]), s, *(() if w is None else (w,)))  # noqa: E731

    def ratio(a, b):
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(b > SUPPORT, a / np.maximum(b, SUPPORT), np.nan)

    trials, total = [], None
    for f in e["files"]:
        maps, s = _read(f, ("mean", "n_valid", "fast_skew_rel", "sigma8_ph"), channel), e["shifts"][f]
        with h5py.File(f, "r") as h:
            g = h.get("svd")
            w = None if g is None or "weight" not in g else np.swapaxes(np.asarray(g["weight"][channel]), -1, -2)
            u = None if g is None or "time_courses" not in g else np.nan_to_num(np.asarray(g["time_courses"][channel], np.float64))
        wv = np.nan_to_num(_on_canvas(maps["n_valid"], e["shape"]))
        pooled = np.stack([v for k in ("mean", "fast_skew_rel") for v in canvas(maps[k], s, wv)])
        total = pooled if total is None else total + pooled
        modes = known = None
        if w is not None and u is not None and np.isfinite(w).any():
            got = [canvas(a.astype(np.float64), s) for a in w[:N_STORED]]
            known = np.all([n > 0.5 for _, n in got], 0)  # a pixel without weights did not stay the same: not measured
            modes = np.stack([np.where(known, x / np.maximum(n, SUPPORT), 0.0) for x, n in got])
        slope = None if images[str(f)] is None else ratio(*canvas(_fit_to(read_image(images[str(f)], channel),
                                                                          maps["mean"].shape), s))
        trials.append((ratio(*canvas(maps["sigma8_ph"], s)), modes, None if u is None else u[:N_STORED], slope, known))
    mean, skew = ratio(total[0], total[1]), ratio(total[2], total[3])
    px = np.flatnonzero(np.isfinite(mean) & (np.nan_to_num(mean) > 0))
    n = len(trials)
    out = {"px": px, "slope": np.full((n, px.size), np.nan, np.float32), "mean": mean.reshape(-1)[px].astype(np.float32),
           "noise": np.zeros((n, px.size), np.float32), "sums": np.zeros((n, 2, px.size), np.float32),
           "gram": np.zeros((n, 2, 2)), "starts": np.zeros(n + 1, np.int64)}
    courses = []
    for i, (sigma, modes, u, slope, known) in enumerate(trials):
        if slope is not None:
            out["slope"][i] = np.clip(slope.reshape(-1)[px], -LIMIT, LIMIT)
        if modes is not None and slope is not None and px.size:
            ok = known & np.isfinite(mean) & (np.nan_to_num(mean) > 0) & np.isfinite(sigma) & (np.nan_to_num(sigma) > 0)
            ok &= np.isfinite(slope)
            use = quiet((skew,), ok)
            m = np.where(ok, mean, np.nan)
            b = basis_images(m, None)
            x = np.stack([b[0], *b[-3:], np.where(ok, np.nan_to_num(m * np.clip(slope, -LIMIT, LIMIT)), 0.0)])[:, use]
            w = 1.0 / (8 * sigma[use] ** 2 + (MODEL_ERROR * mean[use]) ** 2)
            size = np.sqrt((x * x * w).sum(1))
            if use.sum() > 100 and size[0] > 0:
                size[size <= 0] = 1.0  # an image that is zero everywhere (no change with depth) gets no share
                x /= size[:, None]
                part = np.linalg.solve((x * w) @ x.T + 1e-6 * np.eye(len(x)), (x * w) @ modes[:, use].T) / size[:, None]
                q = np.stack([part[4], part[0]])  # each mode's depth and brightness (2, modes)
                out["gram"][i], out["sums"][i] = q @ q.T, (q @ modes.reshape(len(modes), -1)[:, px])
                out["noise"][i] = np.where(ok, sigma, 0.0).reshape(-1)[px]
                courses.append((q[0] @ u[:q.shape[1]]).astype(np.float32))
        out["starts"][i + 1] = sum(map(len, courses))
    out["courses"] = np.concatenate(courses) if courses else np.zeros(0, np.float32)
    return out


def _fit_to(a: np.ndarray, shape: tuple) -> np.ndarray:
    from .sessionmaps import _fit

    return a if a.shape == tuple(shape) else _fit(a, shape)


def _drawn(learned: np.ndarray, stack: np.ndarray, var: np.ndarray, use: np.ndarray) -> np.ndarray:
    """The best guess of each pixel's response from what the other trials say, ``learned``, with the photon noise
    ``var``, and the stack's image, whose error is taken as alike everywhere: the variance ``t2`` with which the
    differences of the two at the pixels ``use`` add up to what they are (weighted least squares, to convergence)."""
    use = use & (var > 0) & np.isfinite(learned) & np.isfinite(stack)
    if not use.any():
        return stack
    d2, v = (learned - stack)[use] ** 2, var[use]
    t2 = max(float(np.median(d2)), 1e-9)
    for _ in range(100):
        w = (t2 + v) ** -2.0
        new = max(float((w * (d2 - v)).sum() / w.sum()), 1e-9)
        if abs(new - t2) <= 1e-4 * t2:
            break
        t2 = new
    with np.errstate(invalid="ignore"):
        return np.where((var > 0) & np.isfinite(learned), stack + t2 / (t2 + var) * (learned - stack), stack)


def _learned(c: Learned, rest: np.ndarray) -> tuple:
    """Each pixel's response as the trials ``rest`` have it (NaN: not known), its variance by their photon noise, and from
    how many trials: the regression of the pixel's part of each trial's modes on their courses of depth and
    brightness."""
    seen = c.noise[rest] > 0
    g = np.einsum("tp,tab->abp", seen.astype(np.float64), c.gram[rest])
    det = g[0, 0] * g[1, 1] - g[0, 1] ** 2
    ok = (det > 1e-9 * g[0, 0] * g[1, 1]) & (g[0, 0] > 0) & (g[1, 1] > 0)
    det = np.where(ok, det, 1.0)
    x = c.sums[rest].astype(np.float64)
    x = np.where(seen[:, None], x, 0.0).sum(0)
    mean = c.mean.astype(np.float64)
    learned = np.where(ok, (g[1, 1] * x[0] - g[0, 1] * x[1]) / det, np.nan) / mean
    s = np.einsum("tp,tab->abp", np.where(seen, c.noise[rest].astype(np.float64) ** 2, 0.0), c.gram[rest])  # each trial's
    # noise in its own share of the sums
    var = np.where(ok, (g[1, 1] ** 2 * s[0, 0] - 2 * g[1, 1] * g[0, 1] * s[0, 1] + g[0, 1] ** 2 * s[1, 1]) / det ** 2, 0.0)
    return learned, var / mean ** 2, np.where(ok, seen.sum(0), 0)


def _response(c: Learned, i: int, rest: np.ndarray) -> tuple:
    """The response of trial ``i``'s pixels (canvas pixels ``c.px``) from its stack's image and the trials ``rest``, the
    stack's image alone, and from how many trials it was learned."""
    stack = c.slope[i].astype(np.float64)
    learned, var, n = _learned(c, rest)
    return np.clip(_drawn(learned, stack, var, c.mean > np.median(c.mean)), -LIMIT, LIMIT), stack, n


def _files(stats_file, files: Optional[Sequence]) -> tuple:
    from .sessionmaps import siblings

    own = Path(stats_file).resolve()
    files = [Path(f).resolve() for f in (siblings(stats_file) if files is None else files)]
    return own, files if own in files else files + [own]


def _on_grid(c: Learned, own: Path, channel: int, *values) -> list:
    """Values at the canvas pixels on the grid of the trial ``own``."""
    from .sessionmaps import SUPPORT, _fit, _read, moved

    shape, s, canvas = _read(own, ("mean",), channel)["mean"].shape, c.shifts[str(own)], tuple(v + 2 * c.pad for v in c.shape)
    out = []
    for v in values:
        a = np.full(canvas[0] * canvas[1], np.nan)
        a[c.px] = v
        x, n = moved(a.reshape(canvas), -s)
        with np.errstate(invalid="ignore", divide="ignore"):
            out.append(_fit(np.where(n > SUPPORT, x / np.maximum(n, SUPPORT), np.nan)[c.pad:, c.pad:], shape))
    return out


def depth_maps(stats_file, names: Sequence[str] = NAMES, channel: int = 0, files: Optional[Sequence] = None) -> dict:
    """The maps ``names`` (module docstring) of the trial of ``stats_file``, ``(rows, cols)`` float64 on its own grid
    (``files``: the session's statistics files, default ``sessionmaps.siblings``)."""
    from .sessionmaps import _read

    bad = [k for k in names if k not in NAMES]
    if bad:
        raise KeyError(f"no such maps of the depth response: {', '.join(bad)}")
    own, files = _files(stats_file, files)
    image = image_file(own)
    if image is None:
        shape = _read(own, ("mean",), channel)["mean"].shape
        found = {"depth_rel": np.full(shape, np.nan), "depth_n": np.zeros(shape)}
        return {k: found[k] for k in names}
    key = (str(own), int(channel), tuple(map(str, files)), tuple(f.stat().st_mtime_ns for f in files),
           str(image), images_state(files))
    if key not in _MAPS:
        c = Learned.read(files, channel)
        i = c.files.index(str(own))
        rel, _, n = _response(c, i, np.arange(len(c.files)) != i)
        rel, n = _on_grid(c, own, channel, rel, n)
        _MAPS[key] = {"depth_rel": rel, "depth_n": np.where(np.isfinite(rel), 1.0 + np.nan_to_num(n), 0.0)}
        while len(_MAPS) > CACHE_MAPS:
            _MAPS.popitem(last=False)
    _MAPS.move_to_end(key)
    return {k: _MAPS[key][k].copy() for k in names}


def recording_depth(stats_file, channel: int = 0, files: Optional[Sequence] = None) -> Optional[dict]:
    """A recording's own changes with depth, for simulating them (``virtualdata``): ``rel`` ``(rows, cols)`` the response
    learned from all its trials, on the grid of ``stats_file``'s trial, ``stack`` the stack's image alone (both NaN: no
    data), and ``courses``, the depth of each trial with an image in 8-frame bins. None without a stack or a course."""
    own, files = _files(stats_file, files)
    if image_file(own) is None:
        return None
    c = Learned.read(files, channel)
    courses = [z for z in (c.courses[a:b] for a, b in zip(c.starts[:-1], c.starts[1:]) if b - a >= 8) if z.any()]
    if not courses:
        return None
    rel, stack, _ = _response(c, c.files.index(str(own)), np.ones(len(c.files), bool))
    rel, stack = _on_grid(c, own, channel, rel, stack)
    return {"rel": rel, "stack": stack, "courses": courses}
