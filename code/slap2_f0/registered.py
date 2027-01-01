"""Network baselines for GIAnT's registered 80 Hz movies (the localization input).

``slap2-f0 predict-registered MOCO_DIR --ckpt PATH --out DIR`` reads each
registered movie, ``*_REGISTERED_DOWNSAMPLED-80Hz.tif`` or ``.h5`` (channels
interleaved by frame), and its ``*_ALIGNMENTDATA.h5`` in GIAnT's
motion-correction folder, prepares the trial
the way SiLo's ``loadAndProcessTrialAsync`` and ``localizeSources_vIM`` do
(motion-discarded frames, pixels imaged in at least 1 - nanThresh of the
frames), runs the network over it (``predict.predict_trial``)
and writes DIR/<stem>_BASELINE-80Hz.h5:

    baseline   (frame, A, B) float16, counts; MATLAB's h5read gives B x A x
               frame, the orientation of SiLo's movie. NaN outside the valid
               pixels.
    sd         the same for the network's noise SD (unless --no-sd)
    components the parts of the baseline that the whole field shares, for a
               network that fits them first (``fieldfit.read_components``)
    attrs      checkpoint, step, gain, scale, n_discarded, motion_discards,
               focus_loss_thresh, focus_z_thresh, seconds, ...; the
               checkpoint's indicator, decay time constant (s), blind window
               (frames on each side) and frame rate: f0_indicator, f0_tau_s,
               f0_gap, f0_frame_hz (``checkpoints.baseline_attrs``; checkpoints
               without an indicator record give iGluSnFR4f, 0.024, their gap,
               80), which GIAnT-Python checks against the recording;
               unmix_alpha, the other channel's share taken out of the
               movie (0: read as recorded)

Frames are discarded as SILo discards them (``--motion_discards``): by the
loss of in-focus structure, the trial's paths pooled (``focus``, SILo's
default since GIAnT-Python#151, December 2026; see ``focus.py``), or by
recNegErr (``recnegerr``, MATLAB's rule and GIAnT-Python's before then).

``--unmix_alpha``: a two-colour recording's activity channel is read without
the other channel's bleed-through (``redfree``), for an extraction that unmixes
the channels.

The network sees the trial in the orientation of the training exports
(MATLAB's rows and columns), so the movie's pages are transposed: TIFF pages,
and the ``/data`` pages of an HDF5 movie (MATLAB ``[rows cols pages]``), read
as (MATLAB col, row). GIAnT-Python writes HDF5 movies by default, MATLAB
TIFF. Without GIAnT's
activity, the gain (variance/mean in counts) comes from the movie alone
(``predict.movie_gain``). The movie, mean image and variance factor are as in
the exporter (``code/matlab/exportF0TrainingData.m``) except that the exporter
also discards frames where most of the 200 Hz samples were discarded.
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import h5py
import numpy as np
import torch

from .fieldfit import GROUP as COMPONENTS
from .fieldfit import IMAGES as FIT_IMAGES
from .fieldfit import ValidMovie, trial_fit
from .checkpoints import RELEASED, baseline_attrs, describe_indicator
from .io import _discard_masked_varfac, read_pages_direct, subpixel_blur
from .predict import host_memory_gb, load_checkpoint, movie_gain, predict_trial, prepare, tile_frames, valid_index
from .redfree import clean, deflation
from .trialmaps import read_maps

LOW_RAM_GB = 20.0


def _medfilt1_truncate(x: np.ndarray, n: int) -> np.ndarray:
    """MATLAB medfilt1(x, n, 'truncate'): for even n, the median of
    x(k - n/2 : k + n/2 - 1), the window cut to the samples that exist near
    the ends (medfilt1's default zero padding pulled the median toward zero
    within n/2 samples of either end). A window holding a NaN gives NaN."""
    x = np.asarray(x, np.float64)
    size = x.size
    lo = n // 2 if n % 2 == 0 else (n - 1) // 2
    hi = n - 1 - lo
    out = np.empty(size)
    if size >= n:
        out[lo:size - hi] = np.median(np.lib.stride_tricks.sliding_window_view(x, n), axis=1)
        edges = np.r_[0:lo, size - hi:size]
    else:
        edges = np.arange(size)
    for k in edges:
        out[k] = np.median(x[max(0, k - lo):min(size, k + hi + 1)])
    return out


def _dilate(b: np.ndarray, w: int) -> np.ndarray:
    h = w // 2
    p = np.concatenate([np.zeros(h, bool), b, np.zeros(h, bool)])
    return np.lib.stride_tricks.sliding_window_view(p, w).any(1)


def _erode(b: np.ndarray, w: int) -> np.ndarray:
    h = w // 2
    p = np.concatenate([np.ones(h, bool), b, np.ones(h, bool)])
    return np.lib.stride_tricks.sliding_window_view(p, w).all(1)


def _close(b: np.ndarray, w: int) -> np.ndarray:
    """MATLAB imclose(b, ones(w, 1)): zero padding, dilation, erosion, crop."""
    h = w // 2
    p = np.concatenate([np.zeros(h, bool), b, np.zeros(h, bool)])
    return _erode(_dilate(p, w), w)[h:-h] if h else b.copy()


def motion_discards(moco_dir: Path, stem: str, n_frames: int, align_hz: float, rec_neg_err: np.ndarray,
                    motion_thresh: float = 2.0, discard_initial_s: float = 0.0, rule: str = "focus",
                    focus_loss_thresh: float = 0.1, focus_z_thresh: float = 4.0) -> tuple[np.ndarray, dict]:
    """A trial-path's motion-discarded frames by SILo's rule (GIAnT-Python's
    ``extraction.raster.discards.motion_discards``) and where the loss of
    in-focus structure came from ({stem: 'alignment' | 'sidecar' | 'movie'};
    empty for recNegErr's rule). ``rule``: 'focus' (the loss of in-focus
    structure, the trial's paths pooled; ``focus.trial_focus_discards``) or
    'recnegerr' (``discard_frames``)."""
    if rule == "recnegerr":
        rne = np.asarray(rec_neg_err, np.float64).ravel()[: int(n_frames)]
        return discard_frames(rne, align_hz, motion_thresh, discard_initial_s), {}
    if rule != "focus":
        raise ValueError(f"motion_discards must be one of focus, recnegerr, not {rule!r}")
    from .focus import FocusRule, trial_focus_discards

    return trial_focus_discards(moco_dir, stem, n_frames, FocusRule(float(focus_loss_thresh), float(focus_z_thresh)),
                                discard_initial_s)


def discard_frames(rec_neg_err: np.ndarray, align_hz: float = 80.0, motion_thresh: float = 2.0,
                   discard_initial_s: float = 0.0) -> np.ndarray:
    """SiLo's motion-discarded frames (loadAndProcessTrialAsync, GIAnT-Python
    extraction.raster.trial.discard_frames), with the 4 s median truncated at
    the trial ends as in both since December 2026."""
    x = np.asarray(rec_neg_err, np.float64).ravel()
    tmp = x - _medfilt1_truncate(x, round(4 * align_hz))
    tmp = -tmp / min(-0.005, float(np.percentile(tmp, 5, method="hazen")))  # MATLAB prctile
    w = 2 * int(np.ceil(0.025 * align_hz)) + 1
    d = _dilate(tmp > motion_thresh, w) & (tmp > motion_thresh / 2)
    d = _close(d, w)
    d[: int(np.ceil(discard_initial_s * align_hz))] = True
    return d


class ArrayTrial:
    """A trial held in memory with the attributes ``predict_trial`` reads
    (as ``io.TrialFile``): movie (frame, row, col) in counts, NaN where not imaged."""

    def __init__(self, movie: np.ndarray, valid: np.ndarray, discard: np.ndarray, varfac: np.ndarray,
                 valid_only: bool = False, subpixel: np.ndarray | None = None,
                 frame_varfac: np.ndarray | None = None):
        self.n_frames, self.n_rows, self.n_cols = movie.shape
        self.channel = 0
        self._f = {"movie": movie[None]}
        self.valid, self.discard = valid, discard
        ok = ~discard
        with np.errstate(invalid="ignore", divide="ignore"):
            if valid_only:  # the same sums over the valid pixels only (the rest is NaN anyway)
                self.mean_image = np.full(valid.shape, np.nan, np.float32)
                self.mean_image[valid] = np.nanmean(movie[:, valid][ok], 0)
            else:
                self.mean_image = np.where(valid, np.nanmean(movie[ok], 0), np.nan).astype(np.float32)
        good = valid & np.isfinite(self.mean_image)
        self.scale = float(np.nanmedian(self.mean_image[good])) if good.any() else 1.0
        vf = np.nan_to_num(varfac.astype(np.float32))
        okv = valid & (vf > 0)
        self.varfac_ref = float(np.median(vf[okv])) if okv.any() else 1.0
        self.varfac = vf / np.float32(self.varfac_ref)
        self.subpixel = (np.zeros((self.n_frames, 2), np.float32)
                         if subpixel is None else np.asarray(subpixel, np.float32))
        self.has_frame_varfac = frame_varfac is not None
        self.frame_varfac_ready = False
        if frame_varfac is not None:
            self._f["varfac"] = np.asarray(frame_varfac, np.float32)
            # TrialFile._f["varfac"] is unnormalized (divided by varfac_ref when read)


def movie_stats(movie: np.ndarray, valid: np.ndarray, discard: np.ndarray, block: int = 32,
                valid_only: bool = False) -> dict:
    """Per-pixel mean and variance over the kept frames (the network's variance
    map input) and the movie-only gain. ``valid_only``: the same sums at the
    valid pixels only (the others are NaN in the result either way), in
    blocks of ``block`` x 1024 pixels: identical values, a fraction of the work
    on sparse fields."""
    T, R, C = movie.shape
    mean = np.full((R, C), np.nan, np.float32)
    var = np.full((R, C), np.nan, np.float32)
    keep = np.nonzero(~discard)[0]
    if valid_only:
        rr, cc = np.nonzero(valid)
        step = block * 1024
        for k0 in range(0, len(rr), step):
            m = movie[:, rr[k0:k0 + step], cc[k0:k0 + step]][keep].astype(np.float64)
            with np.errstate(invalid="ignore", divide="ignore"):
                mean[rr[k0:k0 + step], cc[k0:k0 + step]] = np.nanmean(m, 0)
                var[rr[k0:k0 + step], cc[k0:k0 + step]] = np.nanvar(m, 0)
        st = {"mean_movie": mean, "var_movie": var, "gain": 1.0}
        st["gain"] = movie_gain(st, valid)
        return st
    for r0 in range(0, R, block):
        m = movie[keep, r0:r0 + block].astype(np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean[r0:r0 + block] = np.nanmean(m, 0)
            var[r0:r0 + block] = np.nanvar(m, 0)
    mean[~valid] = np.nan
    var[~valid] = np.nan
    st = {"mean_movie": mean, "var_movie": var, "gain": 1.0}
    st["gain"] = movie_gain(st, valid)
    return st


def _read_channel(path: Path, n_ch: int, channel: int, fast: bool = False) -> np.ndarray:
    """One channel's pages of a registered TIFF or HDF5 movie, as stored:
    (frame, MATLAB col, MATLAB row). ``fast``: HDF5 pages read chunk by chunk
    (``read_pages_direct``; identical values)."""
    if path.suffix == ".h5":
        with h5py.File(path, "r") as f:
            data = f[next(iter(f.keys()))]  # /data: pages x MATLAB col x row
            n = data.shape[0] // n_ch
            out = read_pages_direct(data, range(channel, n * n_ch, n_ch)) if fast else None
            if out is None:
                out = data[channel:n * n_ch:n_ch]
            return out.astype(np.float32, copy=False)
    import tifffile

    with tifffile.TiffFile(path) as t:
        n = len(t.pages) // n_ch
        return t.asarray(key=range(channel, n * n_ch, n_ch)).astype(np.float32, copy=False)


def registered_movies(moco: Path) -> list[Path]:
    """The registered movies of a motion-correction folder, one per trial:
    ``.tif`` or ``.h5``, the newer file where a trial has both."""
    by_stem: dict[str, Path] = {}
    for path in sorted(moco.glob("*_REGISTERED_DOWNSAMPLED-80Hz.tif")) + sorted(
            moco.glob("*_REGISTERED_DOWNSAMPLED-80Hz.h5")):
        stem = path.name[: path.name.index("_REGISTERED")]
        old = by_stem.get(stem)
        if old is None or path.stat().st_mtime > old.stat().st_mtime:
            by_stem[stem] = path
    return [by_stem[k] for k in sorted(by_stem)]


def load_registered(movie_path: Path, adata: Path, channel: int = 0, nan_thresh: float = 0.33,
                    motion_thresh: float = 2.0, discard_initial_s: float = 0.0, fast_read: bool = False,
                    rule: str = "focus", focus_loss_thresh: float = 0.1, focus_z_thresh: float = 4.0,
                    info: dict | None = None, unmix_alpha: float = 0.0):
    """The activity channel of a registered movie (TIFF or HDF5) in training
    orientation (frame, MATLAB row, MATLAB col), with SiLo's discards
    (``motion_discards`` by ``rule``) and valid pixels. ``fast_read``: HDF5
    pages read chunk by chunk (identical). ``info``, if given, receives
    ``focus_sources`` (where each path's loss of in-focus structure came from).
    ``unmix_alpha``: the other channel's transients, times this, are taken out
    of the movie (``redfree.clean``), and ``info`` receives ``added_var``, the
    noise variance that this adds to each pixel.

    Raises
    ------
    ValueError
        For ``unmix_alpha`` with a movie that does not have two channels.
    """
    with h5py.File(adata, "r") as f:
        n_ch = int(np.asarray(f["numChannels"]).ravel()[0])
        align_hz = float(np.asarray(f["alignHz"]).ravel()[0])
        rne = np.asarray(f["recNegErr"]).ravel()
    if unmix_alpha and n_ch != 2:
        raise ValueError(f"unmix_alpha needs a movie with two channels, {Path(movie_path).name} has {n_ch}")
    movie = _read_channel(Path(movie_path), n_ch, channel, fast=fast_read)
    n = movie.shape[0]
    movie = np.ascontiguousarray(movie.transpose(0, 2, 1))  # pages are (MATLAB col, row)
    adata = Path(adata)
    discard, sources = motion_discards(adata.parent, adata.name.removesuffix("_ALIGNMENTDATA.h5"), n, align_hz,
                                       rne, motion_thresh, discard_initial_s, rule, focus_loss_thresh,
                                       focus_z_thresh)
    if info is not None:
        info["focus_sources"] = sources
    if unmix_alpha:
        other = _read_channel(Path(movie_path), n_ch, 1 - channel, fast=fast_read).transpose(0, 2, 1)
        added = clean(movie, other, float(unmix_alpha), discard, align_hz)
        del other
        if info is not None:
            info["added_var"] = added
    with h5py.File(adata, "r") as f:
        vf = _discard_masked_varfac(f["slap2/varFacDS"], discard, n_max=n) if "slap2/varFacDS" in f else None
    movie[discard] = np.nan
    valid = np.isnan(movie).mean(0) < nan_thresh
    movie[:, ~valid] = np.nan
    varfac = vf.T if vf is not None else np.ones(valid.shape, np.float32)
    return movie, valid, discard, varfac, align_hz


def _peak_rss_gb() -> float | None:
    """Peak resident memory of this process so far (Linux), or None."""
    try:
        import resource
    except ImportError:  # Windows
        return None
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20


def _report(path: str, entry: dict) -> None:
    """Append one JSON line to the --report file."""
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")


def prepare_unit(movie_path: Path, adata: Path, channel: int = 0, nan_thresh: float = 0.33,
                 motion_thresh: float = 2.0, discard_initial_s: float = 0.0, valid_only: bool = False,
                 fast_read: bool = False, frame_varfac: bool = False, rule: str = "focus",
                 focus_loss_thresh: float = 0.1, focus_z_thresh: float = 4.0, cuts: tuple | None = None,
                 unmix_alpha: float = 0.0, fit: tuple | None = None) -> dict:
    """Load and prepare one trial-path (``load_registered``, ``ArrayTrial``,
    ``movie_stats``) with the seconds of each step. Picklable, so that a worker
    process can prepare the next trial-paths while the GPU works (--prefetch).
    ``cuts`` (``--through_cuts``): ``(trial table, frames)``: the movie runs on
    into the neighbouring trials of a continuous recording, ``frames`` of each
    (``extend_through_cuts``); ``own`` is then the trial's own frames.
    ``unmix_alpha``: as in ``load_registered``; ``added_var`` is then the noise
    it adds.
    ``fit`` ``(names of maps, threads)``, for models that fit the field's changes
    first (``fieldfit``): reads the trial's maps (``maps``) and makes the fit
    (``change``) here as well, and hands on the movie's valid pixels only (a
    ``ValidMovie``), a tenth of the movie."""
    if cuts is not None and unmix_alpha:
        raise ValueError("the neighbours' frames are read as recorded: not with unmix_alpha")
    t0 = time.time()
    info: dict = {}
    movie, valid, discard, varfac, hz = load_registered(movie_path, adata, channel, nan_thresh, motion_thresh,
                                                        discard_initial_s, fast_read, rule, focus_loss_thresh,
                                                        focus_z_thresh, info, unmix_alpha)
    n, R, C = movie.shape
    sub = None
    with h5py.File(adata, "r") as f:
        if "motionDSr" in f and "motionDSc" in f:
            mr = np.asarray(f["motionDSr"]).ravel()[:n]
            mc = np.asarray(f["motionDSc"]).ravel()[:n]
            sub = subpixel_blur(mr, mc, discard)
        t1 = time.time()
        tr = ArrayTrial(movie, valid, discard, varfac, valid_only=valid_only, subpixel=sub)
        t2 = time.time()
        if frame_varfac and "slap2/varFacDS" in f and f["slap2/varFacDS"].ndim == 3:
            ds = f["slap2/varFacDS"]
            m = min(n, int(ds.shape[0]))
            fvf = np.empty((n, R, C), np.float16)
            ref = np.float32(tr.varfac_ref)
            inv = ~valid
            for a in range(0, m, 256):
                b = min(a + 256, m)
                slab = ds[a:b].transpose(0, 2, 1).astype(np.float32) / ref
                np.nan_to_num(slab, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
                slab[:, inv] = 0.0
                slab[discard[a:b]] = 0.0
                np.clip(slab, 0.0, 65504.0, out=slab)
                fvf[a:b] = slab.astype(np.float16)
            if m < n:
                fvf[m:] = 0
            tr._f["varfac"] = fvf
            tr.has_frame_varfac = True
            tr.frame_varfac_ready = True
    t3 = time.time()
    st = movie_stats(movie, valid, discard, valid_only=valid_only)
    out = {"tr": tr, "st": st, "hz": hz, "load_s": (t1 - t0) + (t3 - t2), "stats_s": (t2 - t1) + (time.time() - t3),
           "focus_sources": info.get("focus_sources", {}), "own": None, "cuts": [], "added_var": info.get("added_var")}
    if cuts is not None:
        t4 = time.time()
        thresholds = (dict(focus_loss_thresh=focus_loss_thresh, focus_z_thresh=focus_z_thresh) if rule == "focus"
                      else dict(motion_thresh=motion_thresh))
        out["own"], out["cuts"] = extend_through_cuts(
            tr, Path(adata).parent, Path(adata).name[: -len("_ALIGNMENTDATA.h5")], cuts[0], int(cuts[1]), channel,
            rule, fast_read, discard_initial_s=discard_initial_s, **thresholds)
        out["load_s"] += time.time() - t4
    if fit is not None:
        t5, (names, threads) = time.time(), fit
        found = read_maps(Path(adata).with_name(Path(adata).name[: -len("_ALIGNMENTDATA.h5")] + "_REGSTATS-80Hz.h5"), names, channel)
        out["maps"] = {k: v.astype(np.float32) for k, v in found.items()}
        out["maps_s"] = time.time() - t5
        movie = ValidMovie(tr._f["movie"][0], tr.valid, threads=threads)  # NaN on discarded frames already
        out["change"] = trial_fit(tr, out["maps"], movie, threads=threads).light()
        tr._f["movie"] = [movie]
        out["fit_s"] = time.time() - t5 - out["maps_s"]
    return out


def extend_through_cuts(tr: "ArrayTrial", moco: Path, stem: str, trial_table, frames: int, channel: int = 0,
                        rule: str = "focus", fast_read: bool = False, discard_initial_s: float = 0.0,
                        **thresholds) -> tuple:
    """The trial's movie run on into its neighbours across cuts of a continuous recording (``cuts``): ``frames``
    of each neighbour's frames next to the cut, moved onto the trial's grid, with their own discards and sub-pixel
    features, before and after the trial's own frames; the trial's whole-trial inputs (mean image, variance,
    variance factor, scale) stay its own. Returns the trial's own frames ``(first, last + 1)`` in the extended
    movie and the sides extended; at real trial boundaries nothing changes."""
    from .cuts import edge_frames, neighbours

    nbs = neighbours(moco, stem, trial_table)
    if not nbs or frames <= 0:
        return None, []
    T = tr.n_frames
    movie = tr._f["movie"][0]
    parts = {"before": None, "after": None}
    for nb in nbs:
        parts[nb.side] = edge_frames(moco, nb, frames, channel, rule, fast_read, discard_initial_s, **thresholds)
        parts[nb.side]["movie"][:, ~tr.valid] = np.nan  # the trial's valid pixels
    b, a = parts["before"], parts["after"]
    nb_, na = (len(b["movie"]) if b else 0), (len(a["movie"]) if a else 0)
    tr._f["movie"] = np.concatenate([x for x in (b and b["movie"], movie, a and a["movie"]) if x is not None])[None]
    tr.discard = np.concatenate([x for x in (b and b["discard"], tr.discard, a and a["discard"]) if x is not None])
    tr.subpixel = np.concatenate([x for x in (b and b["subpixel"], tr.subpixel, a and a["subpixel"]) if x is not None])
    if tr.has_frame_varfac and "varfac" in tr._f:  # the neighbours' frames: the trial's mean factor
        fv = tr._f["varfac"]
        # in the buffer's own units: prepare_unit's is normalised already (ready), an ArrayTrial's is not
        mean = (tr.varfac if tr.frame_varfac_ready else tr.varfac * np.float32(tr.varfac_ref)).astype(fv.dtype)

        def side(part):  # 0 where the neighbour has no data (its discards, the trial's invalid pixels), as in its own
            return None if part is None else np.where(np.isfinite(part["movie"]), mean, 0).astype(fv.dtype)

        tr._f["varfac"] = np.concatenate([x for x in (side(b), fv, side(a)) if x is not None])
    tr.n_frames = nb_ + T + na
    return (nb_, nb_ + T), [nb.side for nb in nbs]


def write_baseline(dest: Path, mu: np.ndarray, sd: np.ndarray | None, rows: np.ndarray, cols: np.ndarray,
                   shape: tuple, attrs: dict, parts: dict | None = None) -> float:
    """Write <stem>_BASELINE-80Hz.h5 from the values at the valid pixels (float16,
    frame x N) through a .part file; returns the seconds taken (a worker
    process runs it with --async_write). ``parts``: the arrays of the fit made
    before the network (``fieldfit.Change.arrays``)."""
    t0 = time.time()
    T, R, C = shape
    slab_t = min(256, max(1, T))
    buf = np.empty((slab_t, R, C), np.float16)
    tmp = Path(dest).with_suffix(".h5.part")
    kw = (dict(compression="gzip", compression_opts=1, shuffle=True,
               chunks=(min(256, T), min(64, C), min(64, R)))
          if T > 0 and R > 0 and C > 0 else {})
    with h5py.File(tmp, "w") as f:
        ds_b = f.create_dataset("baseline", shape=(T, C, R), dtype=np.float16, **kw)
        for a in range(0, T, slab_t):
            b = min(a + slab_t, T)
            s = buf[:b - a]
            s.fill(np.nan)
            s[:, rows, cols] = mu[a:b]
            ds_b[a:b] = s.transpose(0, 2, 1)
        if sd is not None:
            ds_s = f.create_dataset("sd", shape=(T, C, R), dtype=np.float16, **kw)
            for a in range(0, T, slab_t):
                b = min(a + slab_t, T)
                s = buf[:b - a]
                s.fill(np.nan)
                s[:, rows, cols] = sd[a:b]
                ds_s[a:b] = s.transpose(0, 2, 1)
        for k, v in (parts or {}).items():
            f.create_dataset(f"{COMPONENTS}/{k}", data=v, **(dict(compression="gzip", compression_opts=1, shuffle=True)
                                                             if v.ndim and v.size else {}))
        if parts:
            f[COMPONENTS].attrs["images"] = list(FIT_IMAGES)
        f.attrs.update(attrs)
    tmp.replace(dest)
    return time.time() - t0


def _pool(n: int):
    """A pool of n spawned worker processes (no CUDA context, no forked BLAS
    threads), or None for n = 0."""
    if n <= 0:
        return None
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    return ProcessPoolExecutor(n, mp_context=mp.get_context("spawn"))


class _Loaders:
    """``n`` worker processes that prepare the next trial-paths. Each keeps to one imaging path as far as there are
    enough of them: what a path's maps take from its other trials is worked out once per process."""

    def __init__(self, n: int, groups: list):
        names = sorted(set(groups))
        self.pools = [_pool(1) for _ in range(n)]
        self.mine = {g: [w for w in range(n) if w % len(names) == i % n] for i, g in enumerate(names)}
        self.sent = dict.fromkeys(names, 0)

    def submit(self, group, fn, *args):
        """``fn(*args)`` in the next of the group's processes: its future."""
        mine = self.mine[group]
        self.sent[group] += 1
        return self.pools[mine[(self.sent[group] - 1) % len(mine)]].submit(fn, *args)

    def shutdown(self, **kw) -> None:
        """As an executor's."""
        for pool in self.pools:
            pool.shutdown(**kw)


class _Done:
    """A finished write, for the synchronous path (the future's interface)."""

    def __init__(self, value):
        self.value = value

    def done(self) -> bool:
        """Always finished."""
        return True

    def result(self):
        """The write's seconds."""
        return self.value


def discard_attrs(args: argparse.Namespace) -> dict:
    """The discard rule a baseline file records (its attributes): the rule,
    and its thresholds (motion_thresh for recNegErr's, the focus thresholds
    for the focal-shift rule)."""
    rule, loss_t, z_t = discard_rule(args)
    if rule == "recnegerr":
        return {"motion_discards": "recnegerr", "motion_thresh": float(args.motion_thresh)}
    return {"motion_discards": "focus", "focus_loss_thresh": loss_t, "focus_z_thresh": z_t}


def discard_rule(args: argparse.Namespace) -> tuple[str, float, float]:
    """The rule and focus thresholds of the arguments (defaults where a
    namespace made elsewhere has none).

    Raises
    ------
    SystemExit
        For an unknown rule or a threshold that is not positive.
    """
    rule = getattr(args, "motion_discards", "focus")
    loss_t = float(getattr(args, "focus_loss_thresh", 0.1))
    z_t = float(getattr(args, "focus_z_thresh", 4.0))
    if rule not in ("focus", "recnegerr"):
        raise SystemExit(f"--motion_discards must be focus or recnegerr, not {rule!r}")
    if not (loss_t > 0 and z_t > 0):
        raise SystemExit(f"--focus_loss_thresh and --focus_z_thresh must be positive, not {loss_t} and {z_t}")
    return rule, loss_t, z_t


def unmix_alpha_of(args: argparse.Namespace) -> float:
    """``--unmix_alpha`` (0 where a namespace made elsewhere has none).

    Raises
    ------
    SystemExit
        For a value that is not finite, or with ``--through_cuts``.
    """
    alpha = float(getattr(args, "unmix_alpha", 0.0) or 0.0)
    if not np.isfinite(alpha):
        raise SystemExit(f"--unmix_alpha must be finite, not {alpha}")
    if alpha and getattr(args, "through_cuts", False):
        raise SystemExit("--unmix_alpha: not with --through_cuts (the neighbours' frames are read as recorded)")
    return alpha


def check_speed_args(args: argparse.Namespace) -> None:
    """Refuse speed options that would silently do nothing (a batch of 0 tiles
    leaves every value NaN) or fail later."""
    for name, least in (("batch", 1), ("stream_frames", 1), ("prefetch", 0), ("stream_px", 0), ("out_frames", 0)):
        if getattr(args, name, least) < least:
            raise SystemExit(f"--{name} must be at least {least}, not {getattr(args, name)}")
    if getattr(args, "sparse", None) and not args.fast and args.engine != "stream":
        raise SystemExit("--sparse needs --engine stream (or --fast)")


def elementwise_steps(args: argparse.Namespace, device: torch.device) -> tuple[bool, bool]:
    """Whether the stream engine's elementwise steps are fused and compiled: (fused, compiled).

    ``--fused_ops`` and ``--compile_ops`` (or their ``--no-`` forms) decide where they are given. Else
    ``--fast`` fuses them, and compiles them where torch.compile can (:func:`stream.can_compile`). Only the
    channels-last layout has such steps: with ``--stream_layout ncdhw`` ``--fast`` leaves them out.

    Raises
    ------
    SystemExit
        For ``--compile_ops`` with ``--no-fused_ops`` (compiled steps are fused ones), and for either option
        with ``--stream_layout ncdhw``.
    """
    from .stream import can_compile

    fused, compiled = getattr(args, "fused_ops", None), getattr(args, "compile_ops", None)
    if compiled and fused is False:
        raise SystemExit("--compile_ops needs the fused steps: not with --no-fused_ops")
    fast = bool(getattr(args, "fast", False))
    if getattr(args, "stream_layout", "cl") != "cl":
        if fused or compiled:
            raise SystemExit("--fused_ops and --compile_ops need --stream_layout cl")
        return False, False
    if compiled is None:
        compiled = fast and fused is not False and can_compile(device)
    return bool(compiled or (fast if fused is None else fused)), bool(compiled)


def sparse_branches(args: argparse.Namespace, cfg) -> bool:
    """Whether the stream engine computes its branches only at the pixels that carry data (``sparse``).

    ``--sparse`` or ``--no-sparse`` decides where it is given. Else ``--fast`` does it for checkpoints that
    allow it (:func:`sparse.supported`: s8_ft does, s7_ft and s6_ft do not) with ``--stream_layout cl``.

    Raises
    ------
    SystemExit
        For ``--sparse`` with a checkpoint or layout that does not allow it.
    """
    from .sparse import supported

    given, cl = getattr(args, "sparse", None), getattr(args, "stream_layout", "cl") == "cl"
    if given:
        if not cl:
            raise SystemExit("--sparse needs --stream_layout cl")
        if not supported(cfg):
            raise SystemExit("--sparse needs a checkpoint whose branches read nothing at pixels that are not valid "
                             "(mask_branch_inputs without pool_to_arms, such as s8_ft)")
        return True
    return given is None and bool(getattr(args, "fast", False)) and cl and supported(cfg)


def run(args: argparse.Namespace) -> None:
    check_speed_args(args)
    discard_rule(args)
    alpha = unmix_alpha_of(args)
    total_ram_gb, _ = host_memory_gb()
    low_ram = total_ram_gb is not None and total_ram_gb <= LOW_RAM_GB
    if args.fast:
        args.engine = "stream"
        args.valid_stats = args.fast_read = True  # not --cudnn_benchmark: slower on some GPUs
        if not low_ram:
            prefetch = args.prefetch
            args.prefetch = prefetch or 1
            args.async_write = True
    if low_ram and (args.fast or args.prefetch > 0 or args.async_write):
        args.prefetch = 0
        args.async_write = False
        print(f"low host RAM ({total_ram_gb:.1f} GB <= {LOW_RAM_GB:.0f} GB): disabling prefetch and async_write",
              flush=True)
    moco, out = Path(args.moco_dir), Path(args.out)
    movies = registered_movies(moco)
    if args.files:
        keys = [k.strip() for k in args.files.split(",") if k.strip()]
        movies = [m for m in movies if any(k in m.name for k in keys)]
    if not movies:
        raise SystemExit(f"no *_REGISTERED_DOWNSAMPLED-80Hz.tif or .h5 in {moco}")
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda" and device.index is not None:
        torch.cuda.set_device(device)  # tile sizing and the report query the current device
    if device.type == "cuda" and args.cudnn_benchmark:
        torch.backends.cudnn.benchmark = True  # cuDNN times its algorithms once per shape
    model, wcfg, ck = load_checkpoint(args.ckpt, device)
    amp_dtype = prepare(model, device, args.precision)
    dtype = str(next(model.parameters()).dtype)
    if args.compile:
        cfg = model.cfg
        model = torch.compile(model)
        model.cfg = cfg
    fused, compiled = elementwise_steps(args, device) if args.engine == "stream" else (False, False)
    sparse = args.engine == "stream" and sparse_branches(args, model.cfg)
    fits = sparse and model.cfg.field_fit  # then the fit is made where a trial is prepared, which takes longer than the network:
    if fits and args.fast and not low_ram and not prefetch:
        args.prefetch = 2  # a worker for each imaging path
    print(f"{args.ckpt}: {describe_indicator(ck)}", flush=True)
    print(f"{args.ckpt} (step {ck.get('step')}, box radius {model.cfg.box_radius}, varfac {model.cfg.varfac_norm}) "
          f"on {device}, {dtype}; engine {args.engine}, prefetch {args.prefetch}, async write "
          f"{bool(args.async_write)}, cuDNN benchmark {bool(args.cudnn_benchmark)}, compile {bool(args.compile)}"
          + (f", elementwise steps {'compiled' if compiled else 'fused' if fused else 'as the model'}, branches at "
             f"{'the pixels that carry data' if sparse else 'every pixel of the rectangles'}"
             if args.engine == "stream" else ""), flush=True)
    if model.cfg.reads_maps:  # the statistics encoder reads each trial's maps
        missing = [m.name for m in movies
                   if not (moco / f"{m.name[: m.name.index('_REGISTERED')]}_REGSTATS-80Hz.h5").exists()]
        if missing:
            raise SystemExit(f"this checkpoint has a statistics encoder, and {len(missing)} of {len(movies)} "
                             f"registered movies have no <stem>_REGSTATS-80Hz.h5 beside them (e.g. {missing[0]}): "
                             "register with the statistics (giant reg-stats)")
    if args.engine == "stream":
        from .stream import check_supported
        try:
            check_supported(model.cfg, wcfg)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
    out.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    units = []
    for movie_path in movies:
        stem = movie_path.name[: movie_path.name.index("_REGISTERED")]
        dest = out / f"{stem}_BASELINE-80Hz.h5"
        if dest.exists() and not args.overwrite:
            print(f"{dest.name} exists, skipped", flush=True)
            _report(args.report, {"stem": stem, "movie": movie_path.name, "skipped": True})
            continue
        units.append((movie_path, stem, dest))

    table = None
    if getattr(args, "through_cuts", False):
        table = Path(args.trial_table) if getattr(args, "trial_table", "") else moco.parent / "trial_table.h5"
        if not table.exists():
            raise SystemExit(f"--through_cuts: no trial table {table} (--trial_table): it says which trial ends are "
                             "cuts of one recording")

    # the fit made before the network, and the maps it needs, where the trial is prepared: the GPU does not wait for them
    from .stream import fit_threads
    fit = (model.cfg.input_maps(), fit_threads(args.prefetch + 2)) if fits else None

    def prep_args(movie_path, stem):
        return (movie_path, moco / f"{stem}_ALIGNMENTDATA.h5", args.channel - 1, args.nan_thresh,
                args.motion_thresh, args.discard_initial_s, bool(args.valid_stats), bool(args.fast_read),
                bool(getattr(model.cfg, "frame_varfac", False)), *discard_rule(args),
                None if table is None else (str(table), wcfg.t_reach), alpha, fit)

    path_of = [stem[stem.rfind("DMD"):] for _, stem, _ in units]
    loaders = _Loaders(args.prefetch, path_of) if args.prefetch > 0 and units else None
    writers = (2 if fits and args.prefetch > 1 else 1) if args.async_write else 0  # there a write takes longer than the network
    writer = _pool(writers)
    prepared = {}

    def ahead(i):  # start preparing unit i in a worker
        if loaders is not None and i < len(units) and i not in prepared:
            prepared[i] = loaders.submit(path_of[i], prepare_unit, *prep_args(*units[i][:2]))

    writes = []  # (future of the write's seconds, report entry, message), in unit order

    def finish(left: int):  # the finished writes, and those before them, until at most ``left`` are under way
        while writes and (len(writes) > left or writes[0][0].done()):
            fut, entry, msg = writes.pop(0)
            entry["write_s"] = fut.result()
            print(f"{msg}, write {entry['write_s']:.0f} s", flush=True)
            _report(args.report, entry)

    sp = None
    if args.engine == "stream":
        from .stream import StreamPredictor, set_compiled, set_fused
        set_fused(fused)
        set_compiled(compiled)
        sp = StreamPredictor(model, wcfg, device, amp_dtype, chunk=args.stream_frames, max_px=args.stream_px,
                             layout=args.stream_layout, sparse=sparse)
    try:
        for i in range(args.prefetch):
            ahead(i)
        for i, (movie_path, stem, dest) in enumerate(units):
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            tw = time.time()
            prep = prepared.pop(i).result() if loaders is not None else prepare_unit(*prep_args(movie_path, stem))
            wait_s = time.time() - tw  # with --prefetch: the time the GPU waited for this unit
            ahead(i + args.prefetch)
            tr, st, hz = prep["tr"], prep["st"], prep["hz"]
            movie = tr._f["movie"][0]
            valid, discard = tr.valid, tr.discard
            t2 = time.time()
            rows, cols = valid_index(tr)
            maps = prep.get("maps")
            if model.cfg.reads_maps and maps is None:  # on the registered grid, which is the trial's own here
                found = read_maps(moco / f"{stem}_REGSTATS-80Hz.h5", model.cfg.input_maps(), args.channel - 1)
                maps = {k: v.astype(np.float32) for k, v in found.items()}
            own, kept = prep.get("own"), {}
            if sp is not None:
                mu, var = sp.predict(tr, st, rows, cols, movie=movie, masked=True, maps=maps, change=prep.get("change"))
                tile = sp.chunk
            else:
                # the tile size predict_trial would choose, made explicit for the report
                tile = args.out_frames if args.out_frames > 0 else tile_frames(
                    model, wcfg, movie.shape[0], device, amp_dtype, wcfg.out_px)
                mu, var = predict_trial(model, wcfg, tr, st, device, amp_dtype, tile, None, args.batch, rows, cols,
                                        maps, keep=kept)
            t3 = time.time()
            change = kept.get("change") if sp is None else sp.change
            if own is not None:  # the trial's own frames of a movie that ran on through the cuts
                mu, var = mu[own[0]:own[1]], var[own[0]:own[1]]
                discard = discard[own[0]:own[1]]
                change = None if change is None else change.part(*own)
            if prep["added_var"] is not None and args.sd:  # the other channel's noise: SILo adds it itself
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)  # pixels without a value
                    var *= deflation(np.nanmean(np.maximum(var, 0), axis=0, dtype=np.float64),
                                     prep["added_var"][rows, cols]) ** 2
            T, R, C = shape = (len(mu),) + tuple(movie.shape[1:])
            del movie
            attrs = {"checkpoint": str(args.ckpt), "step": int(ck.get("step") or 0), **baseline_attrs(ck),
                     "box_radius": int(model.cfg.box_radius), "gain": float(st["gain"]), "scale": tr.scale,
                     "align_hz": hz, "n_frames": T, "n_valid": int(valid.sum()), "n_discarded": int(discard.sum()),
                     **discard_attrs(args), "source": movie_path.name, "precision": dtype, "unmix_alpha": alpha,
                     "seconds_load": prep["load_s"], "seconds_stats": prep["stats_s"], "seconds_network": t3 - t2}
            made = {k: prep[k] for k in ("maps_s", "fit_s") if k in prep}
            if table is not None:  # asked for, whether or not this trial ends at a cut
                attrs["cut_context"] = True
            if prep.get("cuts"):  # the sides read through cuts of a continuous recording
                attrs["through_cuts"] = ",".join(prep["cuts"])
            computed = sorted(s for s, src in prep["focus_sources"].items() if src == "movie")
            if prep["focus_sources"]:  # the trial's paths whose loss the discards pooled, and where it came from
                attrs["focus_paths"] = json.dumps(prep["focus_sources"], sort_keys=True)
            del prep, tr, st, maps
            mu16 = mu.astype(np.float16)
            del mu
            sd16 = np.sqrt(np.maximum(var, 0)).astype(np.float16) if args.sd else None
            del var
            job = (dest, mu16, sd16, rows, cols, shape, attrs, None if change is None else change.arrays())
            del mu16, sd16
            msg = (f"{stem}: {T} frames, {R}x{C}, {int(valid.sum())} valid px, {int(discard.sum())} discarded; "
                   f"load {attrs['seconds_load']:.0f} s, stats {attrs['seconds_stats']:.0f} s, "
                   + (f"maps {made['maps_s']:.0f} s, fit {made['fit_s']:.0f} s, " if made else "")
                   + (f"waited {wait_s:.0f} s, " if loaders is not None else "") + f"network {t3 - t2:.0f} s"
                   + (f"; loss of in-focus structure computed from the movies of {', '.join(computed)} "
                      "(giant focus-stats saves it)" if computed else ""))
            cuda = device.type == "cuda"
            entry = {
                "stem": stem, "movie": movie_path.name, "baseline": dest.name, "frames": T, "rows": R, "cols": C,
                "valid_px": int(valid.sum()), "discarded": int(discard.sum()), **discard_attrs(args), "unmix_alpha": alpha,
                "focus_computed": computed, "out_frames": int(tile),
                "batch": args.batch,
                "load_s": attrs["seconds_load"], "stats_s": attrs["seconds_stats"], **made, "network_s": t3 - t2,
                "wait_s": wait_s, "engine": args.engine, "prefetch": args.prefetch,
                "async_write": bool(args.async_write), "cudnn_benchmark": bool(args.cudnn_benchmark),
                "valid_stats": bool(args.valid_stats), "fast_read": bool(args.fast_read),
                "fused_ops": fused, "compile_ops": compiled, "sparse": sparse,
                "peak_gpu_gb": torch.cuda.max_memory_allocated(device) / 2**30 if cuda else None,
                "peak_gpu_reserved_gb": torch.cuda.max_memory_reserved(device) / 2**30 if cuda else None,
                "peak_rss_gb_so_far": _peak_rss_gb(), "device": str(device)}
            if sp is not None:
                entry["stream"] = {k: v for k, v in sp.timings.items() if k != "rect_px"}
                entry["stream"]["rect_px"] = sp.timings.get("rect_px")
            finish(max(writers, 1) - 1)  # the earlier writes (they overlapped this unit's prediction): one pending per writer at most
            writes.append((writer.submit(write_baseline, *job) if writer is not None else _Done(write_baseline(*job)),
                           entry, msg))
        finish(0)
    finally:
        if sp is not None:  # module-wide switches: later predictions of this process choose their own
            set_compiled(False)
            set_fused(False)
        for pool in (loaders, writer):
            if pool is not None:
                pool.shutdown(wait=True, cancel_futures=True)
    print(f"done in {time.time() - t_all:.0f} s", flush=True)


def add_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("moco_dir", help="GIAnT motion_correction folder")
    p.add_argument("--ckpt", required=True,
                   help="checkpoint file, or a released checkpoint by name, the one for the recording's indicator "
                        f"({', '.join(RELEASED)}: downloaded once, checked)")
    p.add_argument("--out", required=True)
    p.add_argument("--files", default="", help="comma-separated substrings of the movie names to include")
    p.add_argument("--channel", type=int, default=1, help="activity channel, 1-based (SiLo's activityChannel)")
    p.add_argument("--nan_thresh", type=float, default=0.33)
    p.add_argument("--motion_discards", default="focus", choices=["focus", "recnegerr"],
                   help="how frames are discarded, as in SILo (GIAnT-Python's motion_discards): focus, by the loss "
                        "of in-focus structure with the trial's paths pooled (SILo's default since December 2026); "
                        "recnegerr, by recNegErr above --motion_thresh (MATLAB's rule)")
    p.add_argument("--motion_thresh", type=float, default=2.0, help="--motion_discards recnegerr: the threshold")
    p.add_argument("--focus_loss_thresh", type=float, default=0.1,
                   help="--motion_discards focus: least share of the in-focus structure a discarded frame has lost")
    p.add_argument("--focus_z_thresh", type=float, default=4.0,
                   help="--motion_discards focus: least loss, in robust SDs of the frame-to-frame noise, of a frame "
                        "that starts a discarded run")
    p.add_argument("--discard_initial_s", type=float, default=0.0)
    p.add_argument("--unmix_alpha", type=float, default=0.0,
                   help="two-channel movies: take the other channel's transients, times this bleed-through, out of "
                        "the activity channel before the network reads it, and their noise out of /sd: for an "
                        "extraction that unmixes the channels (SILo's unmixing_matrix; giant silo gives it). 0: read "
                        "the channel as recorded")
    p.add_argument("--out_frames", type=int, default=0)
    p.add_argument("--precision", default="auto", choices=["auto", "fp16", "bf16", "amp", "fp32"])
    p.add_argument("--sd", action=argparse.BooleanOptionalAction, default=True,
                   help="also write the network's noise SD (/sd; the default, which GIAnT-Python's SILo reads for "
                        "the network's noise-law penalty); --no-sd writes the baseline alone")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--through_cuts", action="store_true",
                   help="read on through the cuts of continuous recordings (S9 plan 3b; cuts.py): where the trial "
                        "table shows that a trial and its neighbour are one recording cut in two, the neighbour's "
                        "frames next to the cut (the network's temporal reach), moved onto the trial's grid, are its "
                        "context; real trial boundaries keep today's behaviour (off by default)")
    p.add_argument("--trial_table", default="",
                   help="--through_cuts: the session's trial table (default: trial_table.h5 beside the "
                        "motion-correction folder)")
    p.add_argument("--device", default="auto")
    p.add_argument("--report", default="", help="append one JSON line per movie to this file: times per step "
                                                "(load, stats, network, write), tile size, peak GPU and host memory")
    # speed (slap2-F0-network#33); all off by default
    p.add_argument("--engine", default="tiles", choices=["tiles", "stream"],
                   help="tiles: the network on each tile's window (predict.predict_trial); stream: each branch once "
                        "over the trial in chunks, the same baselines to float16 rounding (stream.py)")
    p.add_argument("--batch", type=int, default=1,
                   help="--engine tiles: tiles per forward pass (split again when the GPU runs out of memory)")
    p.add_argument("--stream_frames", type=int, default=256, help="--engine stream: frames per chunk (at most 32 with --sparse)")
    p.add_argument("--compile_ops", action=argparse.BooleanOptionalAction, default=None,
                   help="--engine stream: GELU joined to the residual add and to the concatenation by torch.compile "
                        "(Linux with Triton; implies --fused_ops; a step that does not compile runs as a fused one). "
                        "Default: with --fast, on a CUDA device where Triton is installed")
    p.add_argument("--fused_ops", action=argparse.BooleanOptionalAction, default=None,
                   help="--engine stream: fused elementwise steps (GELU in place, one-pass residuals and "
                        "modulation; the same baselines to float16 rounding); only with --stream_layout cl. Default: "
                        "with --fast; --no-fused_ops leaves the compiled steps out too")
    p.add_argument("--sparse", action=argparse.BooleanOptionalAction, default=None,
                   help="--engine stream: compute the branches only at the pixels that carry data, instead of on whole "
                        "rectangles around them (the same baselines to float16 rounding); for checkpoints whose inputs "
                        "are zero at pixels that are not valid (s8_ft), only with --stream_layout cl. Default: with "
                        "--fast, where the checkpoint allows it")
    p.add_argument("--stream_layout", default="cl", choices=["cl", "ncdhw"],
                   help="--engine stream: channels-last frames with 2-D convolutions (cl), or the model's 3-D layers")
    p.add_argument("--stream_px", type=int, default=0,
                   help="--engine stream: most pixels per rectangle (0: no limit; parts are split into row bands)")
    p.add_argument("--prefetch", type=int, default=0,
                   help="prepare this many next trial-paths in worker processes while the GPU works (0: in turn)")
    p.add_argument("--async_write", action="store_true", help="write the baseline files in a worker process")
    p.add_argument("--valid_stats", action="store_true",
                   help="mean image and variance from the valid pixels only (identical values, less work)")
    p.add_argument("--fast_read", action="store_true",
                   help="read HDF5 movies chunk by chunk (identical values; h5py's strided read of a channel is slow)")
    p.add_argument("--cudnn_benchmark", action="store_true", help="let cuDNN time its algorithms once per shape")
    p.add_argument("--fast", action="store_true",
                   help="the speed options that keep the baselines (to float16 rounding): --engine stream, --prefetch "
                        "1 (2 for a checkpoint that fits the field's changes first; unless given), --async_write, --valid_stats, --fast_read, --fused_ops, --sparse where the "
                        "checkpoint allows it, and --compile_ops where Triton is installed (--cudnn_benchmark separately: slower on an 8 GB display GPU)")
    p.add_argument("--compile", action="store_true", help="torch.compile the model (needs Triton; --engine tiles)")
