"""Session-level registration-statistics maps (S9 plan, 3a).

A trial's maps (``trialmaps``) tell dim active pixels from quiet ones with one trial's photons. A 20-minute session
has tens of times as many, which is the information S6 found missing for the leak. The session maps of a trial are
the frame-weighted means, over the trials of its session and path, of the trials' maps (``<stem>_REGSTATS-80Hz.h5``
beside each other), on the trial's own registered grid. They are named ``sess_<map>`` and served by
``trialmaps.read_maps`` like the trial's own, so exports, stored copies, the loader's fields and
``predict-registered`` read them the same way. Like the trial maps they contain the output frame with weight 1 /
(the session's frames): a negligible temporal leak.

**Grids.** A path's trials are registered one by one, and their registered frames lie up to about 1.7 px apart
(847983: 0-1.7 px; 780125: 0-1 px). Each trial's maps are moved onto the first trial's grid by the shift that aligns
the two mean images (the normalised cross-correlation of the high-passed images, refined to a fraction of a
pixel, ``shift_of``;
bilinear interpolation of the maps and of their weights), pooled there, and moved onto the trial's grid by its own
shift. They are pooled on a canvas ``PAD`` px wider than the first trial's grid on every side, so the pixels a
trial's shift moves off that grid are kept. Grids of other shapes are cropped or padded at the far edges.

**How each map pools** (``POOL``):

* the normalised maps, ``var_ph``, ``svd_var_share`` and ``mean``: weighted by each pixel's valid frames
  (``n_valid``), the frame-weighted mean;
* the counts (``n_fast``, ``n_blocks``, ``n_valid``): summed, the session's count (what the session maps rest on);
* the shared-mode weights ``svd_w1..3``: each trial's modes are its own (their sign and order), so a mean of the
  weights has no meaning; the root of the frame-weighted mean of their squares (a sign-free size).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import OrderedDict
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from .diskcache import cache_dir, publish

PREFIX = "sess_"
STATS = re.compile(r"^(?P<epoch>.+?)T(?P<trial>\d+)DMD(?P<path>\d+)_REGSTATS-(?P<hz>\d+)Hz\.h5$")
SUMMED = ("n_fast", "n_blocks", "n_valid")
SQUARED = ("svd_w1", "svd_w2", "svd_w3")
MAX_SHIFT = 4.0
"""Largest shift between two trials' grids that ``shift_of`` looks for (px)."""
HIGHPASS = 4.0
"""Sigma (px) of the blur taken off the mean images before they are aligned."""
KEPT_VERSION = 1
"""Of the pooled maps kept on disk: raise it when pooling or alignment changes."""
_CACHE: "OrderedDict[tuple, dict]" = OrderedDict()
CACHE_SIZE = 16
"""Sessions and paths whose pooled maps a process keeps."""


def is_session(name: str) -> bool:
    return name.startswith(PREFIX)


def base_name(name: str) -> str:
    return name[len(PREFIX):] if is_session(name) else name


_FAILED: dict = {}


def failed_of(folder) -> set:
    """The (path, trial) pairs that the session's trial table (``trial_table.h5`` in ``folder`` or the folder above
    it) marks as failed to register (``gfpinject.failed_registrations``); none without a table."""
    folder = Path(folder)
    table = next((t for t in (folder / "trial_table.h5", folder.parent / "trial_table.h5") if t.exists()), None)
    if table is None:
        return set()
    key = (str(table), table.stat().st_mtime_ns)
    if key not in _FAILED:
        from .gfpinject import failed_registrations

        _FAILED[key] = failed_registrations(table)
    return _FAILED[key]


def siblings(stats_file) -> list:
    """The statistics files of the trials of ``stats_file``'s session and path: the files beside it with the same
    epoch, path and rate, in trial order, without the trials the session's trial table marks as failed to register
    (a failed registration can leave files behind: S9 plan, 0)."""
    p = Path(stats_file)
    m = STATS.match(p.name)
    if m is None:
        return [p]
    failed = failed_of(p.parent)
    out = []
    for q in p.parent.glob(f"{m['epoch']}T*DMD{m['path']}_REGSTATS-{m['hz']}Hz.h5"):
        n = STATS.match(q.name)
        if n and n["epoch"] == m["epoch"] and n["path"] == m["path"] \
                and (int(n["path"]), int(n["trial"])) not in failed:
            out.append((int(n["trial"]), q))
    if not out and (int(m["path"]), int(m["trial"])) in failed:
        raise ValueError(f"{p}: no trial of this session and path registered (the trial table marks them all "
                         "failed): no session maps")
    return [q for _, q in sorted(out)] or [p]


def _highpass(img: np.ndarray) -> np.ndarray:
    from scipy import ndimage

    ok = np.isfinite(img)
    x = np.where(ok, img, 0.0)
    w = ndimage.gaussian_filter(ok.astype(np.float64), HIGHPASS)
    blur = ndimage.gaussian_filter(x, HIGHPASS) / np.maximum(w, 1e-6)
    return np.where(ok, x - blur, 0.0)


def _fit(a: np.ndarray, shape: tuple) -> np.ndarray:
    """``a`` cropped or NaN-padded at the far edges to ``shape``."""
    out = np.full(shape, np.nan)
    r, c = min(shape[0], a.shape[0]), min(shape[1], a.shape[1])
    out[:r, :c] = a[:r, :c]
    return out


SUPPORT = 1e-6
"""Least bilinear support (sum of the weights of pixels with data) at which a moved map has a value: any."""
PAD = int(np.ceil(MAX_SHIFT)) + 1
"""Margin (px) of the canvas the session maps are pooled on, around the first trial's grid: a trial's pixels that
its shift moves off that grid are kept, and come back onto the trial's own grid."""


def _on_canvas(a: np.ndarray, shape: tuple) -> np.ndarray:
    """``a`` (a grid of origin the reference's) on the canvas of the reference grid ``shape`` with ``PAD`` px
    around it (canvas index = grid index + PAD), NaN where it has no data."""
    out = np.full((shape[0] + 2 * PAD, shape[1] + 2 * PAD), np.nan)
    r, c = min(shape[0] + PAD, a.shape[0]), min(shape[1] + PAD, a.shape[1])
    out[PAD:PAD + r, PAD:PAD + c] = a[:r, :c]
    return out


def _ncc(a: np.ndarray, b: np.ndarray, ok_a: np.ndarray, ok_b: np.ndarray, dr: int, dc: int) -> float:
    """Normalised cross-correlation of a(p) and b(p + d) over the pixels where both have data."""
    H, W = a.shape
    ra, rb = slice(max(0, -dr), min(H, H - dr)), slice(max(0, dr), min(H, H + dr))
    ca, cb = slice(max(0, -dc), min(W, W - dc)), slice(max(0, dc), min(W, W + dc))
    x, y = a[ra, ca], b[rb, cb]
    m = ok_a[ra, ca] & ok_b[rb, cb]
    if m.sum() < 16:
        return -np.inf
    x, y = x[m] - x[m].mean(), y[m] - y[m].mean()
    den = np.sqrt((x * x).sum() * (y * y).sum())
    return float((x * y).sum() / den) if den > 0 else -np.inf


def shift_of(ref: np.ndarray, img: np.ndarray, max_shift: float = MAX_SHIFT) -> np.ndarray:
    """The shift ``s`` (row, col) with ``img(p + s) = ref(p)``: the integer shift within ``max_shift`` that
    maximises the normalised cross-correlation of the high-passed images (NaN as no data), refined by a parabola
    per axis and then by Gauss-Newton steps on the bilinearly interpolated image. Images without structure or
    overlap to align give 0 (the registrations' grids as they are)."""
    from scipy import ndimage

    img = _fit(img, ref.shape)
    ok_a, ok_b = np.isfinite(ref), np.isfinite(img)
    a, b = _highpass(ref), _highpass(img)
    lim = int(np.ceil(max_shift))
    score = np.full((2 * lim + 1, 2 * lim + 1), -np.inf)
    for i, dr in enumerate(range(-lim, lim + 1)):
        for j, dc in enumerate(range(-lim, lim + 1)):
            score[i, j] = _ncc(a, b, ok_a, ok_b, dr, dc)
    if not np.isfinite(score).any():  # featureless or no overlap: the registrations' grids as they are
        return np.zeros(2)
    i, j = np.unravel_index(int(np.argmax(score)), score.shape)
    out = np.array([i - lim, j - lim], np.float64)
    for ax, (k, line) in enumerate(((i, score[:, j]), (j, score[i, :]))):
        if 0 < k < line.size - 1 and np.isfinite(line[k - 1:k + 2]).all():
            den = line[k - 1] - 2 * line[k] + line[k + 1]
            if den < 0:
                out[ax] += float(np.clip(0.5 * (line[k - 1] - line[k + 1]) / den, -0.5, 0.5))
    # Gauss-Newton on sum (b(p + s) - a(p))^2 over the pixels with data, b and its gradient interpolated
    rr, cc = np.mgrid[0:a.shape[0], 0:a.shape[1]].astype(np.float64)
    gr, gc = np.gradient(b)
    for _ in range(5):
        coords = [rr + out[0], cc + out[1]]
        bs = ndimage.map_coordinates(b, coords, order=1, mode="constant", cval=np.nan)
        ok = ok_a & np.isfinite(bs) & (ndimage.map_coordinates(ok_b.astype(np.float64), coords, order=1,
                                                                 mode="constant", cval=0.0) > 0.999)
        if ok.sum() < 16:
            break
        jr = ndimage.map_coordinates(gr, coords, order=1)[ok]
        jc = ndimage.map_coordinates(gc, coords, order=1)[ok]
        res = (bs - a)[ok]
        jtj = np.array([[jr @ jr, jr @ jc], [jr @ jc, jc @ jc]])
        if np.linalg.cond(jtj) > 1e8:
            break
        step = -np.linalg.solve(jtj, np.array([jr @ res, jc @ res]))
        out += np.clip(step, -0.5, 0.5)
        if np.abs(step).max() < 1e-3:
            break
    return out


def moved(img: np.ndarray, s: np.ndarray, weight: Optional[np.ndarray] = None) -> tuple:
    """``img`` and its weight moved by ``s``: ``out(p) = img(p + s)`` (bilinear; NaN as no data): (values x
    weights, weights)."""
    from scipy import ndimage

    w = np.isfinite(img).astype(np.float64) if weight is None else np.where(np.isfinite(img), weight, 0.0)
    x = np.where(np.isfinite(img), img, 0.0) * w
    return (ndimage.shift(x, -np.asarray(s), order=1, mode="constant", cval=0.0),
            ndimage.shift(w, -np.asarray(s), order=1, mode="constant", cval=0.0))


def _read(path, names: Sequence[str], channel: int) -> dict:
    from .trialmaps import read_maps

    return read_maps(path, tuple(names), channel)


def _session(files: Sequence, channel: int) -> dict:
    """A session's (``files``, ``channel``) grids, cached apart from the maps asked for: each file's shift from the
    first file's grid (``shift_of`` of the mean images, the expensive part), the canvas, and the pooled ``mean``.
    The maps pooled so far are kept in it (``maps``, and their weight sums ``den``), so asking for other maps of
    the same session neither aligns the trials again nor pools a map twice."""
    files = [Path(f).resolve() for f in files]  # as the key names them: another process may run in another folder
    key = (tuple(str(f) for f in files), int(channel),
           tuple((st.st_mtime_ns, st.st_size) for st in map(Path.stat, files)))
    if key in _CACHE:
        _CACHE.move_to_end(key)
        return _CACHE[key]
    kept = _kept_dir(key)
    e = _read_session(kept)
    if e is not None:
        return _keep(key, e)
    ref, shifts, read = None, {}, {}
    for f in files:
        maps = _read(f, ("mean", "n_valid"), channel)
        if ref is None:
            ref = maps["mean"]
            s = np.zeros(2)
        else:
            s = shift_of(ref, maps["mean"])
        shifts[str(f)] = s
        read[str(f)] = maps
    e = {"files": [str(f) for f in files], "channel": int(channel), "shifts": shifts, "shape": ref.shape,
         "pad": PAD, "trials": len(files), "maps": {}, "den": {}, "kept": kept}
    _pool(e, ("mean",), read)
    if kept is not None:  # last, with the pooled mean beside it: a session is on disk when this file is
        publish(kept / "session.json", lambda f: f.write(json.dumps(
            {"files": e["files"], "channel": e["channel"], "shape": [int(v) for v in ref.shape],
             "shifts": {k: [float(x) for x in v] for k, v in shifts.items()}}).encode()))
    return _keep(key, e)


def _keep(key: tuple, e: dict) -> dict:
    _CACHE[key] = e
    while len(_CACHE) > CACHE_SIZE:
        _CACHE.popitem(last=False)
    return e


def _kept_dir(key: tuple) -> Optional[Path]:
    """The folder that keeps this session's grids and pooled maps for other processes and later epochs
    (``diskcache``; the files' paths and times are in ``key``); None without a cache."""
    d = cache_dir()
    if d is None:
        return None
    return d / ("session_" + hashlib.sha1(f"v{KEPT_VERSION}|{key}|{MAX_SHIFT}|{HIGHPASS}".encode()).hexdigest()[:20])


def _read_session(kept: Optional[Path]) -> Optional[dict]:
    if kept is None or not (kept / "session.json").exists():
        return None
    try:
        d = json.loads((kept / "session.json").read_text())
        return {"files": d["files"], "channel": d["channel"], "shape": tuple(d["shape"]), "pad": PAD,
                "shifts": {k: np.array(v) for k, v in d["shifts"].items()}, "trials": len(d["files"]),
                "maps": {}, "den": {}, "kept": kept}
    except (OSError, ValueError, KeyError):  # unreadable: made again
        return None


def _read_map(e: dict, name: str) -> bool:
    """The pooled map ``name`` of session ``e`` read from disk into it, where it is kept there."""
    f = None if e.get("kept") is None else e["kept"] / f"{name}.npy"
    if f is None or not f.exists():
        return False
    try:
        both = np.load(f)
    except (OSError, ValueError, EOFError):
        return False
    e["maps"][name], e["den"][name] = both
    return True


def _pool(e: dict, names: Sequence[str], read: Optional[dict] = None) -> None:
    """Pools the maps ``names`` of session ``e`` (``_session``) into it (``POOL`` in the module docstring):
    ``maps[k]`` on the canvas and ``den[k]``, the sum of the trials' moved weights (for the normalised maps and
    the shared-mode weights the frames pooled at each canvas pixel: a trial whose map has no value there adds
    none). Maps kept on disk are read, new ones are kept there."""
    names = [k for k in names if not _read_map(e, k)]
    if not names:
        return
    want = tuple(dict.fromkeys(tuple(names) + ("n_valid",)))
    num = {k: None for k in names}
    den = {k: None for k in names}
    for f in e["files"]:
        maps = read[f] if read is not None else _read(f, want, e["channel"])
        s = e["shifts"][f]
        wv = np.nan_to_num(_on_canvas(maps["n_valid"], e["shape"]))
        for k in names:
            m = _on_canvas(maps[k], e["shape"])
            if k in SUMMED:  # the trial's count where it has any support (interpolated, not cut by the support)
                a, b = moved(m, s)
                with np.errstate(invalid="ignore", divide="ignore"):
                    a = np.where(b > SUPPORT, a / np.maximum(b, SUPPORT), 0.0)
                b = (b > SUPPORT).astype(np.float64)
            elif k in SQUARED:
                a, b = moved(m * m, s, wv)
            else:
                a, b = moved(m, s, wv)
            num[k] = a if num[k] is None else num[k] + a
            den[k] = b if den[k] is None else den[k] + b
    with np.errstate(invalid="ignore", divide="ignore"):
        for k in names:
            if k in SUMMED:  # the sum over the trials of their moved counts, where any trial has some
                e["maps"][k] = np.where(den[k] > 0, num[k], np.nan)
            elif k in SQUARED:
                e["maps"][k] = np.where(den[k] > SUPPORT, np.sqrt(np.maximum(num[k] / den[k], 0.0)), np.nan)
            else:
                e["maps"][k] = np.where(den[k] > SUPPORT, num[k] / den[k], np.nan)
            e["den"][k] = den[k]
            if e.get("kept") is not None:
                both = np.stack([e["maps"][k], den[k]])
                publish(e["kept"] / f"{k}.npy", lambda f, a=both: np.save(f, a))


def pooled(files: Sequence, names: Sequence[str], channel: int = 0) -> dict:
    """The session maps of ``names`` (base names) on the canvas of the first file's grid (``PAD`` px around it,
    so no trial's pixels are lost to its shift; ``POOL`` in the module docstring), their weight sums (``den``),
    and each file's shift from that grid (``shifts``: file -> (row, col)). The alignment is cached per session
    and channel, and each map once pooled is kept (``_session``)."""
    e = _session(files, channel)
    _pool(e, [k for k in dict.fromkeys(names) if k not in e["maps"]])
    return {"maps": {k: e["maps"][k] for k in names}, "den": {k: e["den"][k] for k in names},
            "shifts": e["shifts"], "shape": e["shape"], "pad": e["pad"], "trials": e["trials"]}


def session_maps(stats_file, names: Sequence[str], channel: int = 0, files: Optional[Sequence] = None,
                 weights: bool = False) -> dict:
    """The session maps ``names`` (``sess_<map>`` or base names) of the trial of ``stats_file``, on its own grid,
    ``(rows, cols)`` float64, NaN where no trial has data (``files``: the session's statistics files; default
    ``siblings``). ``weights``: their weight sums instead (``pooled``'s ``den``: for the normalised maps and the
    shared-mode weights the frames pooled into the map at each pixel), on the trial's grid the same way."""
    files = list(files) if files is not None else siblings(stats_file)
    bases = tuple(dict.fromkeys(base_name(n) for n in names))
    pool = pooled(files, bases + ("mean",), channel)
    target = str(Path(stats_file))
    key = next((k for k in pool["shifts"] if Path(k).resolve() == Path(target).resolve()), None)
    if key is not None:
        s = pool["shifts"][key]
    else:  # a trial outside the pooled files: aligned by its own mean image to the session's
        P, (R0, C0) = pool["pad"], pool["shape"]
        s = shift_of(pool["maps"]["mean"][P:P + R0, P:P + C0], _read(stats_file, ("mean",), channel)["mean"])
    own_shape = _read(stats_file, ("mean",), channel)["mean"].shape
    out = {}
    for n in names:
        m = pool["den" if weights else "maps"][base_name(n)]
        a, b = moved(m, -s)  # onto the trial's grid: out(q) = pooled(q - s), on the canvas
        P = pool["pad"]
        with np.errstate(invalid="ignore", divide="ignore"):
            out[n] = _fit(np.where(b > SUPPORT, a / b, np.nan)[P:, P:], own_shape)
    return out
