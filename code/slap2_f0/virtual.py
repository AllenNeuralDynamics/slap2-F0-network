"""Virtual trials from raw samples.

A virtual trial takes a real trial's geometry, its raster, frame lines and
registration motion (a layout file, ``rawsim``), and replaces the photons.
The scene is described on the registered grid, in photon events per sample:

* a **baseline** that is a sum of images, each with its own course in time
  (the tissue's brightness times its drift: bleaching, a global fluctuation,
  smooth regional ones);
* **sources**, each a small footprint with a course of its own (the sum of
  its events' kinetics);
* a **residual motion** of the scene beyond the registration's.

Every raw sample sees the scene at its own line: at the tissue position its
raw pixel shows at that line's motion, and at that line's time. Fast events
and motion within a frame are therefore sampled as SLAP2 samples them, and
the frames are formed from the samples as the recording's were.

The photons of the baseline and of the sources are drawn separately
(``PhotonModel``), and the same linear map from samples to registered frames
gives four movies of the virtual trial:

``movie``     all photons: the network's input
``quiet``     the baseline's photons alone, with the detector's background:
              the movie as it would be without events, which is the target
              of the network's noise estimate
``truth``     the expected baseline samples: the noise-free baseline
``activity``  the expected samples of the sources: the noise-free activity

Units: the movies are in the recording's raw units, as registered movies
are. Lines are those of the samples' cycles, ``cycles x lines per cycle`` of
them, as ``FrameEngine.line_motion`` and ``line_course`` number them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from .rawsim import FrameEngine, PhotonModel
from .simulate import _field, _ou


@dataclass
class Source:
    """A source of activity on the registered grid.

    footprint : ``(rows, cols)`` photon events per sample at an activity of
        1, zero beyond the array.
    origin : registered-grid position ``(row, col)`` of ``footprint[0, 0]``.
    course : ``(cycles x P,)`` the source's activity at every line of the
        samples' cycles (``event_course``).
    """

    footprint: np.ndarray
    origin: tuple
    course: np.ndarray


def event_course(n_lines: int, line_period_s: float, onsets_s, sizes, rise_s: float = 0.002,
                 decay_s: float = 0.024) -> np.ndarray:
    """A source's activity at every line: the sum of its events.

    An event of size ``a`` that starts at ``t0`` is ``a x k(t - t0)`` with
    ``k(t) = (exp(-t / decay) - exp(-t / rise)) / peak`` for ``t >= 0``, so
    that ``a`` is the event's peak. The defaults are iGluSnFR4f's (24 ms
    decay).

    Parameters
    ----------
    n_lines : int
        Lines of the samples' cycles (``cycles x lines per cycle``).
    line_period_s : float
        Seconds per line.
    onsets_s, sizes : array_like
        Each event's start, in seconds from the first line, and its peak.
        Events that start before the first line contribute their tails.
    rise_s, decay_s : float
        Time constants of the kernel (``rise_s`` 0: an instant rise).

    Returns
    -------
    ndarray of float32
        ``(n_lines,)``.
    """
    onsets = np.atleast_1d(np.asarray(onsets_s, dtype=np.float64))
    sizes = np.atleast_1d(np.asarray(sizes, dtype=np.float64))
    if onsets.shape != sizes.shape:
        raise ValueError(f"{onsets.size} onsets and {sizes.size} sizes")
    if not 0 <= rise_s < decay_s:
        raise ValueError("the rise must be shorter than the decay")
    if rise_s > 0:
        t_peak = np.log(decay_s / rise_s) * decay_s * rise_s / (decay_s - rise_s)
        peak = np.exp(-t_peak / decay_s) - np.exp(-t_peak / rise_s)
    else:
        peak = 1.0
    span = int(np.ceil(10 * decay_s / line_period_s))  # the kernel is below 5e-5 of its peak beyond it
    out = np.zeros(n_lines, dtype=np.float64)
    for t0, a in zip(onsets, sizes):
        first = int(np.ceil(t0 / line_period_s))
        lo, hi = max(first, 0), min(first + span, n_lines)
        if lo >= hi:
            continue
        t = np.arange(lo, hi) * line_period_s - t0
        k = np.exp(-t / decay_s)
        if rise_s > 0:
            k = k - np.exp(-t / rise_s)
        out[lo:hi] += (a / peak) * k
    return out.astype(np.float32)


def tissue_rate(image: np.ndarray, model: PhotonModel) -> np.ndarray:
    """Photon events per sample of a tissue whose samples have the mean
    ``image`` (raw units): the mean less the detector's background, over the
    mean photon event, not below 0. Events are shared with the next sample
    on the line, so the samples drawn at these rates have a mean that is
    smoothed along the scan by about a third of a pixel more than
    ``image``."""
    image = np.asarray(image, dtype=np.float64)
    return np.maximum(image - model.background_mean, 0.0) / (model.own + model.spill)


def render(engine: FrameEngine, model: PhotonModel, images: np.ndarray, origin: Sequence[int], courses=None,
           sources: Sequence[Source] = (), residual: Optional[np.ndarray] = None,
           rng: Optional[np.random.Generator] = None) -> dict:
    """The movies of one virtual trial.

    Parameters
    ----------
    engine : FrameEngine
        The window's map from samples to frames. Its ``upstream`` should be
        at least ``model.reach``.
    model : PhotonModel
        The recording's photon events and background.
    images : ndarray
        ``(n, rows, cols)`` the baseline's images on the registered grid, in
        photon events per sample, covering ``engine.tissue_area()``.
    origin : (row, col)
        The registered-grid position of ``images[:, 0, 0]``.
    courses : sequence, optional
        Per image, its course at every line (``(cycles x P,)``) or None for
        an image that does not change. The baseline is the sum of the
        images times their courses, not below 0.
    sources : sequence of Source
        The activity.
    residual : ndarray, optional
        ``(frames of the trial, 2)`` motion of the scene (rows, columns, in
        pixels) that registration did not remove: it is added to the
        registration's motion where the samples look, while the frames are
        formed with the registration's motion alone.
    rng : numpy.random.Generator, optional

    Returns
    -------
    dict
        ``movie``, ``quiet``, ``truth``, ``activity``: ``(frames, rows,
        cols)`` float32 in raw units (module docstring), NaN where the
        registered movie has no data; ``moved``: ``(frames,)`` bool, the
        frames with data; ``events_per_sample``: the baseline's and the
        sources' mean photon events per sample.
    """
    rng = np.random.default_rng() if rng is None else rng
    motion = engine.line_motion(residual)
    nxt = engine.photon_next
    rate = np.maximum(engine.tissue_series(images, origin, courses, motion), 0.0)
    out = {"moved": engine.moved.copy()}
    out["truth"] = engine.frames(model.expected(rate, nxt).astype(np.float32))
    samples = model.draw(rate, nxt, rng)
    out["quiet"] = engine.frames(samples)
    per_sample = [float(rate.mean()), 0.0]
    if len(sources):
        rate = np.zeros_like(rate)
        for src in sources:
            engine.add_source(rate, src.footprint, src.origin, src.course, motion)
        np.maximum(rate, 0.0, out=rate)
        per_sample[1] = float(rate.mean())
        out["activity"] = engine.frames(model.expected(rate, nxt, background=False).astype(np.float32))
        samples += model.draw(rate, nxt, rng, background=False)
        out["movie"] = engine.frames(samples)
    else:
        out["movie"] = out["quiet"].copy()
        out["activity"] = np.where(np.isfinite(out["quiet"]), np.float32(0), np.float32(np.nan))
    out["events_per_sample"] = tuple(per_sample)
    return out


@dataclass
class SceneConfig:
    """How a virtual trial's baseline drifts and moves.

    The drift is a factor on the tissue's brightness, ``1 + bleaching +
    global(t) + sum_k field_k(x) x p_k(t)``: an exponential loss over the
    trial, a global fluctuation and a few smooth spatial fields that each
    fluctuate (Ornstein-Uhlenbeck processes at the frame rate). Sizes are
    drawn per trial, uniform up to the values given here; they are those of
    ``simulate.SimConfig``, measured on real trials.
    """

    bleach: float = 0.05  # largest fractional loss over the trial
    bleach_tau_s: tuple = (10.0, 60.0)
    global_sd: float = 0.02  # largest SD of the global fluctuation
    global_tau_s: tuple = (1.0, 8.0)
    n_fields: int = 2
    field_sd: float = 0.02
    field_px: tuple = (15.0, 40.0)  # spatial scale of the fields
    field_tau_s: tuple = (0.5, 5.0)
    # residual motion: per axis an OU process at the frame rate with SD uniform
    # in motion_sd_px (pixels) and time constant log-uniform in motion_tau_s
    motion_sd_px: tuple = (0.0, 0.0)
    motion_tau_s: tuple = (0.02, 0.25)


def draw_scene(engine: FrameEngine, tissue: np.ndarray, cfg: SceneConfig, frame_hz: float,
               rng: np.random.Generator) -> dict:
    """The baseline of one virtual trial: the arguments of ``render``.

    Parameters
    ----------
    engine : FrameEngine
    tissue : ndarray
        ``(rows, cols)`` photon events per sample on the registered grid,
        covering ``engine.tissue_area()`` (``tissue_rate``).
    cfg : SceneConfig
    frame_hz : float
        The trial's frame rate (the layout file's ``align_hz``).
    rng : numpy.random.Generator

    Returns
    -------
    dict
        ``images`` ``(1 + n_fields, rows, cols)``, ``courses`` (one per
        image, at every line) and ``residual`` (``(frames of the trial,
        2)``, or None without residual motion); ``drift`` ``(1 + n_fields,
        frames of the trial)``: the global factor less 1 and each field's
        process, at the frames.
    """
    tissue = np.asarray(tissue, dtype=np.float32)
    n = engine._all_lines.size
    t = np.arange(n) / frame_hz
    tau_b = rng.uniform(*cfg.bleach_tau_s)
    bleach = -rng.uniform(0, cfg.bleach) * (1 - np.exp(-t / tau_b)) / (1 - np.exp(-t[-1] / tau_b) + 1e-9)
    k = int(cfg.n_fields)
    taus = np.concatenate([[rng.uniform(*cfg.global_tau_s)], rng.uniform(*cfg.field_tau_s, k)]) * frame_hz
    sds = np.concatenate([[rng.uniform(0, cfg.global_sd)], rng.uniform(0, cfg.field_sd, k)])
    ou = _ou(n, taus, sds, rng)
    drift = np.vstack([bleach + ou[0], ou[1:]])
    images = [tissue]
    for _ in range(k):
        images.append(tissue * _field(tissue.shape[0], tissue.shape[1], rng.uniform(*cfg.field_px), rng))
    lines = engine.line_course(drift)
    courses = [(1.0 + lines[0]).astype(np.float32)] + [lines[i].astype(np.float32) for i in range(1, k + 1)]
    residual = None
    if cfg.motion_sd_px[1] > 0:
        taus_m = np.exp(rng.uniform(*np.log(cfg.motion_tau_s), 2)) * frame_hz
        residual = _ou(n, taus_m, rng.uniform(*cfg.motion_sd_px, 2), rng).T
    return {"images": np.stack(images), "courses": courses, "residual": residual, "drift": drift}
