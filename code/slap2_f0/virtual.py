"""Virtual trials from raw samples.

A virtual trial takes a real trial's geometry, its raster, frame lines and
registration motion (a layout file, ``rawsim``), and replaces the photons.
The scene is described on the registered grid, in photon events per sample:

* a **baseline** that is a sum of images, each with its own course in time
  (the tissue's brightness times its drift: bleaching, a global fluctuation,
  smooth regional ones);
* **sources**, each a small footprint with a course of its own (the sum of
  its events' kinetics); ``draw_sources`` places them on labeled tissue and
  takes their widths, rates and event sizes from a recording's event
  statistics (``EventStats``), with shared onsets in synchronous trials;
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
           rng: Optional[np.random.Generator] = None, keep_samples: bool = False,
           sub_box: "tuple[int, int, int, int] | list | None" = None,
           return_movie_sums: bool = False, diffuse: "Optional[Diffuse]" = None) -> dict:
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
    diffuse : Diffuse, optional
        Activity beyond the sources, a share of the baseline's light (``diffuse_part``).
    rng : numpy.random.Generator, optional
    sub_box : tuple or list of tuples, optional
        The part of the engine's box, ``(r0, r1, c0, c1)`` on the registered grid, that the movies show; of a list of
        them each movie is a list, one per box.
    keep_samples : bool
        Also return the raw samples of all photons, which the trial's
        summary maps need (``trialmaps.gain_curves``).

    Returns
    -------
    dict
        ``movie``, ``quiet``, ``truth``, ``activity``: ``(frames, rows,
        cols)`` float32 in raw units (module docstring), NaN where the
        registered movie has no data; ``moved``: ``(frames,)`` bool, the
        frames with data; ``events_per_sample``: the baseline's and the
        sources' mean photon events per sample; with ``keep_samples``,
        ``samples``: ``(photon slots, cycles)`` float32, the movie's raw
        samples (``engine.photon_next`` pairs them).
    """
    rng = np.random.default_rng() if rng is None else rng
    motion = engine.line_motion(residual)
    nxt = engine.photon_next
    rate = np.maximum(engine.tissue_series(images, origin, courses, motion), 0.0)
    out = {"moved": engine.moved.copy()}
    boxes = list(sub_box) if isinstance(sub_box, list) else [sub_box]
    slots = None if sub_box is None else np.any([engine.slots_of(b) for b in boxes], 0)  # the ones their frames need
    form = lambda sums: [engine.register(sums, sub_box=b) for b in boxes]  # noqa: E731

    def expected_frames(rate, background):
        """The frames of ``sub_box`` without photon noise."""
        if slots is None:
            mean = model.expected(rate, nxt, background).astype(np.float32)
        else:
            rows = np.flatnonzero(slots)
            mean = np.zeros(rate.shape, dtype=np.float32)
            mean[rows] = model.expected(rate, nxt, background, rows)
        return form(engine.pixel_sums(mean, slots))

    active = len(sources) > 0 or diffuse is not None
    out["truth"] = expected_frames(rate, True)
    samples = model.draw(rate, nxt, rng)
    quiet_sums = engine.pixel_sums(samples, slots if active or not return_movie_sums else None)
    out["quiet"] = form(quiet_sums)
    per_sample = [float(rate.mean()), 0.0]
    if active:
        del quiet_sums
        rate = np.zeros_like(rate) if diffuse is None else diffuse.of(engine, rate, motion)
        for src in sources:
            engine.add_source(rate, src.footprint, src.origin, src.course, motion)
        np.maximum(rate, 0.0, out=rate)
        per_sample[1] = float(rate.mean())
        out["activity"] = expected_frames(rate, False)
        samples += model.draw(rate, nxt, rng, background=False)
        movie_sums = engine.pixel_sums(samples, None if return_movie_sums else slots)
        out["movie"] = form(movie_sums)
    else:
        movie_sums = quiet_sums
        out["movie"] = [a.copy() for a in out["quiet"]]
        out["activity"] = [np.where(np.isfinite(a), np.float32(0), np.float32(np.nan)) for a in out["quiet"]]
    if not isinstance(sub_box, list):
        out.update({k: out[k][0] for k in ("movie", "quiet", "truth", "activity")})
    out["events_per_sample"] = tuple(per_sample)
    if return_movie_sums:
        out["movie_sums"] = movie_sums
    if keep_samples:
        out["samples"] = samples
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
    # in motion_sd_px (pixels) and time constant log-uniform in motion_tau_s,
    # plus a slow one (slow_motion_sd_px, slow_motion_tau_s). What registration
    # leaves is slow: on GFP 847983 (ten trials, tools/virtual_match.py) 0.08-0.16
    # px over 1-10 s gives the recording's slow_rel at every brightness (+0.12
    # at 15-150 raw units, where drift alone gives +0.01 to +0.04) and leaves
    # the fast statistics as they are, while 0.1-0.25 px of fast motion adds
    # fast variance and frame-to-frame correlation that the recording does not
    # have. The viewer trials of five sensor sessions gave 0.07-0.22 px of slow
    # local motion (simulate.SimConfig.local_sd_px)
    motion_sd_px: tuple = (0.0, 0.0)
    motion_tau_s: tuple = (0.02, 0.25)
    slow_motion_sd_px: tuple = (0.08, 0.16)
    slow_motion_tau_s: tuple = (1.0, 10.0)
    # fast brightness changes that neighbouring pixels share, on top of the slow drift: a global one and
    # n_fast_fields smooth spatial ones, with SDs uniform up to the values given and time constants log-uniform in
    # fast_tau_s. Recordings have them, GFP too, mostly at 2-10 Hz (their cause is not established): a window's labeled
    # pixels fluctuate together by 1-2% of their brightness beyond the photon noise. The sizes match recordings
    # (docs/plan.md, "Do the virtual trials match real recordings"); 0 = none, as in the trials that S8 and S9
    # trained on
    fast_global_sd: float = 0.03
    fast_field_sd: float = 0.05
    n_fast_fields: int = 3
    fast_field_px: tuple = (15.0, 100.0)
    fast_tau_s: tuple = (0.02, 0.25)
    # a very bright object (``bright_object``), like the strip that many recordings scan across the cell body: 100 to
    # 500 times as bright as the trial's median pixel, where dendrites are at 5-30 times. bright_prob: the share of the
    # trials with one more than the recording has; its peak over the trial's scale and its half-axis (px), both
    # log-uniform. Without them few training windows hold such pixels, and F0 there changed by up to 30% between
    # checkpoints (docs/plan.md, "Extremely bright objects")
    bright_prob: float = 0.0
    bright_peak: tuple = (30.0, 1000.0)
    bright_px: tuple = (6.0, 30.0)
    # the loss weighs squared errors by 1 / photon noise, so a relative error costs in proportion to the brightness;
    # in trials with such an object the weight of brighter pixels is held at that of this many times the scale
    bright_loss_cap: float = 30.0
    # the changes that a recording's own pixels share (``othertrials.recording_modes``: up and down, in and out of
    # focus, brighter and dimmer) instead of the smooth fast fields and the fast global change above, in mode_prob of
    # the trials whose recording has them: its modes with the time courses of one of its trials, all sizes times a
    # factor uniform in mode_size. The courses are known for 8-frame means; mode_fast is the size of a faster part
    # (uniform, relative to the course; time constant log-uniform in mode_fast_tau_s), which they average out
    mode_prob: float = 0.0
    mode_size: tuple = (0.6, 1.4)
    mode_fast: tuple = (0.3, 1.0)
    mode_fast_tau_s: tuple = (0.02, 0.06)
    # in those trials the drift and the residual motion above are this many times as large: the recording's modes hold
    # part of its own. With these sizes the changes that a field shares are as large as in recordings (docs/plan.md,
    # "Shared changes as an input")
    mode_rest: float = 0.5
    # changes with depth (``depthimage.recording_depth``: the recording's own response and the course of one of its
    # trials) in depth_prob of the trials whose recording has them, with sizes times a factor log-uniform in
    # depth_size. In depth_with_events of those that are synchronous, the tissue also moves at the shared onsets (an
    # animal that moves when many of its synapses are active): by depth_step times the SD of the course, at each one.
    # The fast changes above stay, depth_fast times as large: part of what they stand for is change of depth
    depth_prob: float = 0.0
    depth_size: tuple = (0.4, 2.0)
    depth_with_events: float = 0.5
    depth_step: tuple = (1.0, 4.0)
    depth_fast: float = 0.5
    # the depth image that the network is given lies between the response that the scene was made with (0) and the
    # stack's (1): uniform up to this share of the way. Its error takes the square of that from the motion's size: at 1
    # a third of the image's variance and more is wrong, in GFP recordings about 11% at bright pixels (docs/plan.md)
    depth_image_error: float = 1.0
    # activity-free changes of brightness over fractions of a second to seconds, with sources and all: the laser's
    # power (both paths of GFP recordings share 0.4 to 0.5% per octave between 0.3 and 10 s; laser_sd is the largest
    # SD); blood, in blood_prob of the trials one to three steps by blood_size of the brightness over blood_s, blotchy
    # over blood_px to a varying degree (an external recording: 5 to 8% within 10 s); and the laser's
    # line through its Powell lens, in rows_prob of the trials: a band of rows with a Gaussian profile (SD rows_px)
    # that slowly changes by up to rows_size (one path of the same recording: 30%)
    laser_sd: float = 0.0
    laser_tau_s: tuple = (0.3, 10.0)
    blood_prob: float = 0.0
    blood_size: tuple = (0.02, 0.2)
    blood_s: tuple = (1.0, 10.0)
    blood_px: tuple = (30.0, 100.0)
    rows_prob: float = 0.0
    rows_size: tuple = (0.03, 0.2)
    rows_px: tuple = (10.0, 30.0)
    rows_tau_s: tuple = (3.0, 30.0)
    # single small structures that change by themselves, as spines that grow or shrink (``growing_spots``), in
    # growth_prob of the trials: how many where the recording has data, how much of their brightness (log-uniform; a third
    # of them lose it), how long a change takes, and their width (the SD of a Gaussian, px)
    growth_prob: float = 0.0
    growth_n: tuple = (20, 120)
    growth_size: tuple = (0.05, 0.5)
    growth_s: tuple = (1.0, 8.0)
    growth_px: tuple = (0.8, 1.8)


def brightness_changes(shape: Sequence[int], n: int, frame_hz: float, cfg: SceneConfig, rng: np.random.Generator) -> list:
    """The laser's, the blood's and the laser line's changes (``SceneConfig``) as ``(image, course)`` pairs: fractions of
    the brightness ``(rows, cols)`` (None: 1 everywhere) times ``(n,)`` values at the frames."""
    t, out = np.arange(n) / frame_hz, []
    if cfg.laser_sd > 0:
        tau = np.exp(rng.uniform(*np.log(cfg.laser_tau_s), 2)) * frame_hz
        out.append((None, _ou(n, tau, rng.uniform(0, cfg.laser_sd, 2), rng).sum(0)))
    if rng.random() < cfg.blood_prob:
        course = np.zeros(n)
        for _ in range(int(rng.integers(1, 4))):
            size, dur = np.exp(rng.uniform(*np.log(cfg.blood_size))), np.exp(rng.uniform(*np.log(cfg.blood_s)))
            course += rng.choice([-1.0, 1.0]) * size / (1 + np.exp(-np.clip((t - rng.uniform(0, t[-1])) / (dur / 6), -50, 50)))
        blotchy = _field(shape[0], shape[1], rng.uniform(*cfg.blood_px), rng)
        out.append((np.clip(1.0 + rng.uniform(0, 1) * blotchy, -1.0, 3.0), course - course.mean()))
    if rng.random() < cfg.rows_prob:
        y = np.arange(shape[0]) - rng.uniform(0, shape[0])
        band = np.exp(-0.5 * (y / rng.uniform(*cfg.rows_px)) ** 2)
        tau = np.exp(rng.uniform(*np.log(cfg.rows_tau_s))) * frame_hz
        size = np.exp(rng.uniform(*np.log(cfg.rows_size)))
        out.append((np.broadcast_to(band[:, None], tuple(shape)), _ou(n, np.array([tau]), np.array([size]), rng)[0]))
    return out


def growing_spots(tissue: np.ndarray, n: int, frame_hz: float, cfg: SceneConfig, rng: np.random.Generator,
                  seen: Optional[np.ndarray] = None) -> list:
    """Small structures that grow or shrink, each for good (``SceneConfig.growth_n`` ...), as ``(image, course)`` pairs
    like ``brightness_changes``: at the brighter pixels of the tissue, in up to four groups of one time course each.
    ``seen`` (bool, as ``tissue``): the pixels that the recording images, some 5% of the grid of one with many small
    regions; the tissue beyond them is only filled in."""
    seen = np.ones(tissue.shape, bool) if seen is None or not np.any(seen) else np.asarray(seen, bool)
    bright = np.flatnonzero(seen & (tissue >= np.percentile(tissue[seen], 60)))
    k, t = int(rng.integers(cfg.growth_n[0], cfg.growth_n[1] + 1)), np.arange(n) / frame_hz
    group, out = rng.integers(0, 4, k), []
    rows, cols = np.unravel_index(rng.choice(bright, k), tissue.shape)
    size = np.exp(rng.uniform(*np.log(cfg.growth_size), k)) * np.where(rng.random(k) < 1 / 3, -1.0, 1.0)
    width = rng.uniform(*cfg.growth_px, k)
    for g in np.unique(group):
        image = np.zeros(tissue.shape, np.float32)
        for i in np.flatnonzero(group == g):
            w = int(np.ceil(4 * width[i]))
            r = np.arange(max(rows[i] - w, 0), min(rows[i] + w + 1, tissue.shape[0]))
            c = np.arange(max(cols[i] - w, 0), min(cols[i] + w + 1, tissue.shape[1]))
            image[r[:, None], c] += size[i] * np.exp(-((r[:, None] - rows[i]) ** 2 + (c - cols[i]) ** 2) / (2 * width[i] ** 2))
        dur = np.exp(rng.uniform(*np.log(cfg.growth_s)))
        course = 1 / (1 + np.exp(-np.clip((t - rng.uniform(0, t[-1])) / (dur / 6), -50, 50)))
        out.append((np.clip(image, -0.7, 1.0), course - course.mean()))
    return out


def depth_steps(onsets_s: np.ndarray, sd: float, n: int, frame_hz: float, first_s: float, cfg: SceneConfig,
                rng: np.random.Generator) -> np.ndarray:
    """The tissue's change of depth at shared onsets (``SceneConfig.depth_step``) at the ``n`` frames, whose first is
    at ``first_s``: at each onset, mostly to the same side, a move that takes 0.05 to 0.2 s and goes back over 0.2 to
    1 s."""
    t, out, side = first_s + np.arange(n) / frame_hz, np.zeros(n), rng.choice([-1.0, 1.0])
    up, down = np.exp(rng.uniform(*np.log((0.05, 0.2)))), np.exp(rng.uniform(*np.log((0.2, 1.0))))
    for on in np.asarray(onsets_s, np.float64) + rng.uniform(-0.05, 0.1):
        x = np.maximum(t - on, 0.0)
        out += (1 if rng.random() < 0.8 else -1) * rng.uniform(*cfg.depth_step) * (1 - np.exp(-x / up)) * np.exp(-x / down)
    return side * sd * out


def bright_object(shape: Sequence[int], at: Sequence[float], level: float, cfg: SceneConfig,
                  rng: np.random.Generator) -> np.ndarray:
    """A very bright object in the plane of the tissue, like a cell body: an ellipse with a bright rim (the membrane)
    around a dimmer inside, blurred by 1.5 px or more, with some texture.

    Parameters
    ----------
    shape : (rows, cols)
        The registered grid.
    at : (row, col)
        A point inside the object or on its rim; where it lies in it is random.
    level : float
        Photon events per sample of a pixel at the trial's scale: ``cfg.bright_peak`` is in units of it.
    cfg : SceneConfig
    rng : numpy.random.Generator

    Returns
    -------
    ndarray of float32
        ``(rows, cols)`` photon events per sample, to add to the tissue; 0 where it is below 1e-4 of its peak.
    """
    peak = level * np.exp(rng.uniform(*np.log(cfg.bright_peak)))
    a = float(np.exp(rng.uniform(*np.log(cfg.bright_px))))
    b, turn = a * rng.uniform(0.6, 1.0), rng.uniform(0, np.pi)
    rim, inside = rng.uniform(1.5, 5.0), rng.uniform(0.1, 1.0)
    radius, angle = np.sqrt(rng.uniform()), rng.uniform(0, 2 * np.pi)
    u0, v0 = a * radius * np.cos(angle), b * radius * np.sin(angle)
    y, x = np.arange(shape[0])[:, None] - at[0], np.arange(shape[1])[None, :] - at[1]
    u, v = x * np.cos(turn) + y * np.sin(turn) + u0, y * np.cos(turn) - x * np.sin(turn) + v0
    beyond = (np.hypot(u / a, v / b) - 1.0) * np.sqrt(a * b)  # px outside the rim, about
    image = np.maximum(np.exp(-0.5 * (beyond / rim) ** 2), inside * (beyond < 0))
    image = image * np.exp(0.15 * _field(shape[0], shape[1], rng.uniform(3.0, 10.0), rng))
    image /= image.max()
    return np.where(image > 1e-4, peak * image, 0.0).astype(np.float32)


def mode_courses(courses: Sequence[np.ndarray], n: int, frame_hz: float, cfg: SceneConfig,
                 rng: np.random.Generator) -> np.ndarray:
    """Time courses ``(modes, n)`` at the frames of a trial, from those of one of a recording's trials (8-frame bins,
    ``recording_modes``), as measured or run backwards, with a faster part (``SceneConfig.mode_fast``)."""
    z = np.asarray(courses[int(rng.integers(len(courses)))], np.float64)
    if rng.random() < 0.5:
        z = z[::-1]
    t = np.arange(n)
    out = np.stack([np.interp(t, 8 * np.arange(len(z)) + 3.5, c) for c in z.T])
    k = len(out)
    fast = _ou(n, np.exp(rng.uniform(*np.log(cfg.mode_fast_tau_s), k)) * frame_hz,
               out.std(1) * rng.uniform(*cfg.mode_fast, k), rng)
    return rng.uniform(*cfg.mode_size) * (out + fast)


def draw_scene(engine: FrameEngine, tissue: np.ndarray, cfg: SceneConfig, frame_hz: float,
               rng: np.random.Generator, modes: Optional[tuple] = None, depth: Optional[tuple] = None,
               seen: Optional[np.ndarray] = None) -> dict:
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
    modes : tuple, optional
        A recording's own shared changes, in place of the fast brightness changes: images ``(modes, rows, cols)`` as
        fractions of the tissue's brightness, on its area, and their courses at the frames (``mode_courses``).
    depth : tuple, optional
        A recording's change with depth, beside smaller fast brightness changes (``SceneConfig.depth_fast``): the
        image ``(rows, cols)`` as a fraction of the brightness per unit of depth, on the tissue's area, and the
        depth at the frames ``(frames of the trial,)``.
    seen : ndarray of bool, optional
        The pixels of ``tissue`` that the recording images (``growing_spots``).

    Returns
    -------
    dict
        ``images`` ``(1 + n_fields, rows, cols)`` (with fast brightness changes also ``n_fast_fields`` more, last),
        ``courses`` (one per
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
    rest = 1.0 if modes is None and depth is None else float(cfg.mode_rest)
    drift = np.vstack([bleach + rest * ou[0], rest * ou[1:]])
    images = [tissue]
    for _ in range(k):
        images.append(tissue * _field(tissue.shape[0], tissue.shape[1], rng.uniform(*cfg.field_px), rng))
    lines = engine.line_course(drift)
    courses = [(1.0 + lines[0]).astype(np.float32)] + [lines[i].astype(np.float32) for i in range(1, k + 1)]
    if modes is not None:
        lines = engine.line_course(modes[1])
        images += [tissue * m for m in modes[0].astype(np.float32)]
        courses += [c.astype(np.float32) for c in lines]
        drift = np.vstack([drift, modes[1]])
    elif cfg.fast_global_sd > 0 or (cfg.fast_field_sd > 0 and cfg.n_fast_fields > 0):
        own = rng.spawn(1)[0]  # leaves rng where it was: the slow drift, motion and sources stay (not the photons)
        kf = int(cfg.n_fast_fields) if cfg.fast_field_sd > 0 else 0
        sds = np.concatenate([[own.uniform(0, cfg.fast_global_sd)], own.uniform(0, cfg.fast_field_sd, kf)])
        fast = _ou(n, np.exp(own.uniform(*np.log(cfg.fast_tau_s), 1 + kf)) * frame_hz, sds, own)
        fast *= 1.0 if depth is None else float(cfg.depth_fast)
        lines = engine.line_course(fast)
        courses[0] = (courses[0] + lines[0]).astype(np.float32)
        for i in range(kf):
            px = float(np.exp(own.uniform(*np.log(cfg.fast_field_px))))
            images.append(tissue * _field(tissue.shape[0], tissue.shape[1], px, own))
            courses.append(lines[1 + i].astype(np.float32))
        drift = np.vstack([drift[:1] + fast[:1], drift[1:], fast[1:]])
    added = [] if depth is None else [(np.asarray(depth[0], np.float32), np.asarray(depth[1], np.float64))]
    if cfg.laser_sd > 0 or cfg.blood_prob > 0 or cfg.rows_prob > 0:
        added += brightness_changes(tissue.shape, n, frame_hz, cfg, rng.spawn(1)[0])  # leaves rng where it was
    if cfg.growth_prob > 0:
        own = rng.spawn(1)[0]
        if own.random() < cfg.growth_prob:
            added += growing_spots(tissue, n, frame_hz, cfg, own, seen)
    for image, course in added:
        line = engine.line_course(course[None])[0].astype(np.float32)
        if image is None:
            courses[0], drift[0] = courses[0] + line, drift[0] + course
        else:
            images.append(tissue * image.astype(np.float32))
            courses.append(line)
            drift = np.vstack([drift, course[None]])
    residual = None
    for sd, tau in ((cfg.motion_sd_px, cfg.motion_tau_s), (cfg.slow_motion_sd_px, cfg.slow_motion_tau_s)):
        if sd[1] > 0:
            taus_m = np.exp(rng.uniform(*np.log(tau), 2)) * frame_hz
            part = (1.0 if modes is None else rest) * _ou(n, taus_m, rng.uniform(*sd, 2), rng).T  # depth holds none of it
            residual = part if residual is None else residual + part
    return {"images": np.stack(images), "courses": courses, "residual": residual, "drift": drift}


QUANTILES = (0.1, 0.25, 0.5, 0.75, 0.9)
"""The quantiles of event sizes that GIAnT-Python's event statistics hold."""


@dataclass
class EventStats:
    """What the sources of a recording do: one path of GIAnT-Python's
    ``event_statistics.json`` (``giant export-f0 --event-stats``).

    The statistics describe events above SILo's detection limit (6 noise
    SDs); smaller events are not counted there and are not drawn here.

    width : ``(sources,)`` footprint width in pixels (the SD of a Gaussian).
    rate_hz : ``(sources,)`` events per second of kept time.
    size_q : ``(sources, 5)`` the ``QUANTILES`` of each source's event sizes
        as dF/F (NaN for a source without events).
    decay_s : SILo's decay time constant.
    density : sources per labeled pixel (NaN if not known).
    sync : share of events with another source's onset within two 200 Hz
        frames, observed and as expected for independent sources.
    """

    width: np.ndarray
    rate_hz: np.ndarray
    size_q: np.ndarray
    decay_s: float = 0.024
    density: float = float("nan")
    sync: tuple = (float("nan"), float("nan"))

    @classmethod
    def from_record(cls, record: dict, labeled_pixels: Optional[float] = None) -> "EventStats":
        """From one path's record; sources without a rate (listed as
        unavailable) are left out. ``labeled_pixels``: the path's valid
        labeled pixels, for the density."""
        rows = [s for s in record.get("sources", []) if s.get("ratePerMin") is not None]
        sizes = np.full((len(rows), len(QUANTILES)), np.nan)
        for i, s in enumerate(rows):
            q = s.get("sizeDff")
            if q:
                sizes[i] = [q[f"q{int(round(100 * v))}"] for v in QUANTILES]
        decay = float(record.get("tau_s") or 0.024)
        sync = record.get("synchrony") or {}
        return cls(
            width=np.array([s["width"] for s in rows], dtype=np.float64),
            rate_hz=np.array([s["ratePerMin"] for s in rows], dtype=np.float64) / 60.0,
            size_q=sizes,
            decay_s=decay if np.isfinite(decay) and decay > 0 else 0.024,
            density=len(rows) / labeled_pixels if labeled_pixels else float("nan"),
            sync=(float(sync.get("observed", np.nan)), float(sync.get("expected", np.nan))),
        )

    @classmethod
    def from_json(cls, stats_file, path: int = 1, summary_file=None) -> "EventStats":
        """One path (one-based) of an ``event_statistics.json``. The density
        needs the export's ``export_summary.json`` (default: next to the
        statistics file), whose trial records count the labeled pixels."""
        import json
        from pathlib import Path

        stats_file = Path(stats_file)
        with open(stats_file) as f:
            records = [p for p in json.load(f)["paths"] if int(p.get("path", 0)) == path]
        if not records:
            raise ValueError(f"{stats_file} has no path {path}")
        summary_file = stats_file.with_name("export_summary.json") if summary_file is None else Path(summary_file)
        labeled = None
        if summary_file.exists():
            with open(summary_file) as f:
                counts = [t.get("labeledPixels") for t in json.load(f).get("trials", [])
                          if int(t.get("path", 0)) == path and t.get("labeledPixels")]
            labeled = float(np.median(counts)) if counts else None
        return cls.from_record(records[0], labeled)

    def sizes(self, source: int, n: int, rng: np.random.Generator) -> np.ndarray:
        """``n`` event sizes (dF/F) of one source: its quantiles
        interpolated in the logarithm, the tails continued with the slope of
        the outermost pair of quantiles (down to a tenth of the lowest and
        up to ten times the highest)."""
        q = self.size_q[source]
        if not np.isfinite(q).all() or (q <= 0).any():
            return np.zeros(n)
        p = np.asarray(QUANTILES)
        lq = np.log(q)
        lo = lq[0] - (lq[1] - lq[0]) / (p[1] - p[0]) * p[0]
        hi = lq[-1] + (lq[-1] - lq[-2]) / (p[-1] - p[-2]) * (1 - p[-1])
        lo, hi = max(lo, lq[0] - np.log(10)), min(hi, lq[-1] + np.log(10))
        return np.exp(np.interp(rng.random(n), np.concatenate([[0.0], p, [1.0]]), np.concatenate([[lo], lq, [hi]])))


@dataclass
class DiffuseConfig:
    """The activity that sources spread around them and over the field: glutamate that spills over, dim synapses that no
    source stands for, and light from out of focus. When many sources of a sensor recording are active at once, the
    tissue 5 to 8 px from them brightens by 5 to 11% as much as they do, at 8 to 12 px by 2 to 6%, and far from all
    of them by 2 to 5% of its brightness (docs/plan.md, "Synchronous activity"). It is activity, not baseline."""

    near: tuple = (0.0, 0.3)  # of a source's dF/F, that of the tissue beside it (per trial, uniform)
    near_px: tuple = (3.0, 6.0)  # it falls off exponentially with the distance (per trial, uniform)
    far: tuple = (0.0, 0.2)  # of the mean dF/F of all sources, that of the whole field (per trial, uniform)
    limit: float = 4.0  # largest dF/F of a source that counts


@dataclass
class Diffuse:
    """The diffuse activity of a trial (``diffuse_part``): what it adds to each sample is a share of the tissue's light
    there, the sum of ``near`` times each source's course, falling off with the distance to it, and of ``far`` times the
    sources' mean course."""

    centres: np.ndarray  # (sources, 2) on the registered grid
    courses: np.ndarray  # (sources, lines) dF/F
    near: float
    px: float
    far: np.ndarray  # (rows, cols): uneven over the field
    origin: tuple  # the registered-grid position of far[0, 0]

    def _shape(self, d: np.ndarray) -> np.ndarray:
        """The share of a source's dF/F at the distance ``d``: exponential, 0 from 2.5 of its lengths on."""
        end = np.exp(-np.ceil(2.5 * self.px) / self.px)
        return (self.near * np.maximum(np.exp(-d / self.px) - end, 0.0) / (1 - end)).astype(np.float32)

    def of(self, engine: FrameEngine, shown: np.ndarray, motion: np.ndarray) -> np.ndarray:
        """``shown`` ``(photon slots, cycles)``, what the samples show of the tissue at rest, turned in place into what
        they show of the diffuse activity. The distances to the sources are those at the mean position of the cycles
        in which a sample looks the same whole pixels away; the tissue and ``far`` are where the sample really is."""
        row = (engine.photon_row + engine.margin).astype(np.float64)
        col = (engine.photon_col + engine.margin).astype(np.float64)
        (h, w), r0, c0 = self.far.shape, (engine.photon_row + engine.margin).astype(np.int64) - self.origin[0], \
            (engine.photon_col + engine.margin).astype(np.int64) - self.origin[1]
        mean = self.courses.mean(0, dtype=np.float64).astype(np.float32)
        for members, lines, groups, weight in engine._looks(motion):
            share = np.empty((len(members), lines.size), np.float32)
            for dy, dx, cycles in groups:
                far = np.stack([self.far[np.clip(r0[members] + dy + i, 0, h - 1), np.clip(c0[members] + dx + j, 0, w - 1)]
                                for i, j in ((0, 0), (0, 1), (1, 0), (1, 1))], 1)
                share[:, cycles] = (far @ weight[:, cycles]) * mean[lines[cycles]]
            if self.near > 0:
                course = self.courses[:, lines]
                fy, fx = weight[2] + weight[3], weight[1] + weight[3]
                for dy, dx, cycles in groups:
                    d = np.hypot(row[members][:, None] + dy + fy[cycles].mean() - self.centres[:, 0],
                                 col[members][:, None] + dx + fx[cycles].mean() - self.centres[:, 1])
                    k = self._shape(d)
                    on = np.flatnonzero(k.any(0))
                    if on.size:
                        share[:, cycles] += k[:, on] @ course[np.ix_(on, cycles)]
            shown[members] *= share
        return shown


def diffuse_part(shape: Sequence[int], origin: Sequence[int], centres: np.ndarray, dff: np.ndarray, cfg: DiffuseConfig,
                 rng: np.random.Generator) -> Optional[Diffuse]:
    """The diffuse activity of a trial's sources (None: there are none).

    Parameters
    ----------
    shape : (rows, cols)
        The size of the tissue.
    origin : (row, col)
        The registered-grid position of the tissue's first pixel.
    centres : ndarray
        ``(sources, 2)`` the sources' centres on the registered grid.
    dff : ndarray
        ``(sources, lines)`` their activity as a fraction of the brightness at their centres."""
    near, px, far = rng.uniform(*cfg.near), rng.uniform(*cfg.near_px), rng.uniform(*cfg.far)
    uneven = 1.0 + 0.3 * np.clip(_field(shape[0], shape[1], rng.uniform(20.0, 80.0), rng), -3, 3)
    if not len(dff):
        return None
    return Diffuse(np.asarray(centres, np.float64), np.minimum(np.asarray(dff, np.float32), np.float32(cfg.limit)),
                   float(near), float(px), (far * uneven).astype(np.float32), (int(origin[0]), int(origin[1])))


@dataclass
class EventConfig:
    """How the activity of a virtual trial is drawn from a recording's
    event statistics.

    Each source takes the width, rate and sizes of one of the recording's
    sources, picked at random. Its events are a Poisson process at that
    rate, with the kinetics of ``event_course``. A size is a dF/F: an event
    of size ``d`` adds, at its peak, ``d`` times the tissue's brightness at
    the source's centre, with the source's footprint as its shape. Where
    the sources sit is weighted by the 3 x 3 mean of the tissue; the
    brightness that scales a source's events is the tissue's at its centre.

    In a synchronous trial (probability ``sync_prob``) there are also
    shared onsets, a Poisson process of its own; at each, a share of the
    sources has an event, within ``sync_jitter_s`` of it. Sensor recordings
    have such activity (a stimulus, or bursts across a dendrite), and it is
    what a baseline estimate from neighbouring pixels of the same frame
    cannot tell from a change of the baseline.
    """

    density: float = 0.007  # sources per labeled pixel where the statistics do not say (847983 with injected events)
    density_factor: tuple = (0.5, 1.5)  # per trial, uniform
    rate_factor: tuple = (0.5, 2.0)  # per trial, log-uniform
    size_factor: tuple = (0.5, 1.5)  # per trial, uniform
    rise_s: float = 0.002
    # the events' decay time constant (s): None takes the recording's (EventStats.decay_s: SILo's tau_s in
    # event_statistics.json, else 0.024); a value overrides it, so that 4f templates make events of a slower
    # indicator (train --virtual_tau_s 0.153 for iGluSnFR4s)
    decay_s: Optional[float] = None
    max_width: float = 3.0  # footprint widths are limited to this (pixels)
    # the sources' widths (px), uniform, in place of the recording's footprints', which extraction limits to 5 x 5 px
    width_px: Optional[tuple] = None
    decay_range: Optional[tuple] = None  # each trial's own decay (s), uniform, in place of decay_s
    sync_prob: float = 0.0
    sync_rate_hz: tuple = (0.2, 2.0)  # shared onsets, log-uniform per trial
    sync_share: tuple = (0.3, 1.0)  # share of the sources at each shared onset, uniform per trial
    sync_jitter_s: float = 0.002  # SD of a source's delay at a shared onset
    # the same drawn per trial, log-uniform (None: sync_jitter_s in all of them)
    sync_spread_s: Optional[tuple] = None
    # in this share of the synchronous trials the shared activity comes as up-states, as in slow-wave sleep, instead of
    # single onsets: upstate_hz of them per second, upstate_s long, in which each source that joins (sync_share) has
    # upstate_rate_hz events per second (all log-uniform: the length per up-state, the others per trial)
    upstate_prob: float = 0.0
    upstate_hz: tuple = (0.3, 1.5)
    upstate_s: tuple = (0.1, 0.5)
    upstate_rate_hz: tuple = (5.0, 25.0)
    # the activity beyond the sources (``diffuse_part``)
    diffuse: "Optional[DiffuseConfig]" = None
    # sub-threshold events below SILo's 6-SD detection limit (absent from event_statistics.json):
    # rate as a uniform multiple of each source's detected rate (0,0 = off), sizes log-uniform relative to q10
    sub_rate_factor: tuple = (0.0, 0.0)
    sub_size_scale: tuple = (0.1, 0.5)
    # labeled: above this times the 25th percentile of the smoothed tissue. Used only where draw_sources is
    # not given the recording's labeled pixels (see there: the percentile belongs to the whole field)
    labeled_factor: float = 3.0
    # where on the labeled tissue the sources sit: with a probability proportional to the brightness to this
    # power (0: anywhere on it alike). The statistics give how many sources there are per labeled pixel, not
    # where; detected sources need signal, so brighter tissue is the default guess
    brightness_power: float = 1.0


def _median3(image: np.ndarray) -> np.ndarray:
    """3 x 3 median of an image (edges repeated; NaN pixels are left out of
    the median, and a pixel whose nine are all NaN stays NaN)."""
    image = np.asarray(image, dtype=np.float64)
    p = np.pad(image, 1, mode="edge")
    stack = np.stack([p[a:a + image.shape[0], b:b + image.shape[1]] for a in range(3) for b in range(3)])
    if np.isfinite(stack).all():
        return np.median(stack, 0)
    out = np.full(image.shape, np.nan)
    some = np.isfinite(stack).any(0)
    out[some] = np.nanmedian(stack[:, some], 0)
    return out


def labeled_threshold(image: np.ndarray, factor: float = 3.0) -> float:
    """The brightness above which a pixel counts as labeled, as the exporter
    sets it: ``factor`` times the 25th percentile of the 3 x 3
    median-filtered image, over the pixels that have a value. It is a
    property of the whole field of view: take it from the recording's whole
    image (NaN where not imaged), not from a window of it. NaN for an image
    without a value (nothing is labeled then)."""
    smooth = _median3(image)
    values = smooth[np.isfinite(smooth)]
    return float(factor * np.percentile(values, 25)) if values.size else float("nan")


def labeled_pixels(tissue: np.ndarray, factor: float = 3.0, threshold: Optional[float] = None) -> np.ndarray:
    """The labeled pixels of a tissue image: its 3 x 3 median above
    ``threshold`` (default: ``labeled_threshold`` of this image, which is
    right only for a whole field of view). A pixel without a value is not
    labeled, whatever its neighbours are."""
    tissue = np.asarray(tissue, dtype=np.float64)
    smooth = _median3(tissue)
    limit = labeled_threshold(tissue, factor) if threshold is None else threshold
    with np.errstate(invalid="ignore"):
        return (smooth > limit) & np.isfinite(tissue)


def _at(image: np.ndarray, y: float, x: float) -> float:
    """The image at a position between pixels (bilinear; held at the
    border)."""
    h, w = image.shape
    y, x = min(max(y, 0.0), h - 1.0), min(max(x, 0.0), w - 1.0)
    y0, x0 = min(int(y), max(h - 2, 0)), min(int(x), max(w - 2, 0))
    y1, x1 = min(y0 + 1, h - 1), min(x0 + 1, w - 1)
    fy, fx = y - y0, x - x0
    top = image[y0, x0] * (1 - fx) + image[y0, x1] * fx
    bottom = image[y1, x0] * (1 - fx) + image[y1, x1] * fx
    return float(top * (1 - fy) + bottom * fy)


def draw_sources(engine: FrameEngine, tissue: np.ndarray, origin: Sequence[int], stats: EventStats, cfg: EventConfig,
                 line_period_s: float, rng: np.random.Generator, labeled: Optional[np.ndarray] = None,
                 place_by: Optional[np.ndarray] = None) -> dict:
    """The activity of one virtual trial.

    Parameters
    ----------
    engine : FrameEngine
    tissue : ndarray
        ``(rows, cols)`` photon events per sample on the registered grid,
        covering ``engine.tissue_area()``.
    origin : (row, col)
        The registered-grid position of ``tissue[0, 0]``.
    stats : EventStats
    cfg : EventConfig
    line_period_s : float
        Seconds per line (the layout file's ``line_period_s``).
    rng : numpy.random.Generator
    labeled : ndarray of bool, optional
        ``(rows, cols)`` the recording's labeled pixels on the tissue's
        grid: ``labeled_pixels(tissue, threshold=...)`` with the whole
        field's ``labeled_threshold``. The default takes the threshold from
        ``tissue`` itself, which is right only if it is the whole field: a
        window inside bright tissue has no pixel above three times its own
        25th percentile, and would get no sources.
    place_by : ndarray, optional
        ``(rows, cols)`` the brightness that decides where the sources sit
        (``cfg.brightness_power``), default ``tissue``: with a very bright
        object added to the tissue, the one without it, or every source
        would sit on the object. The events are sized by ``tissue``.

    Returns
    -------
    dict
        ``sources``: list of ``Source`` for ``render``; ``position``
        ``(sources, 2)`` each source's centre on the registered grid;
        ``width`` and ``brightness`` ``(sources,)``: its footprint's width
        and the tissue's photon events per sample at its centre
        (interpolated between pixels);
        ``events``: ``(events, 3)`` source, onset (seconds from the first
        line of the samples' cycles) and size (dF/F) of every event;
        ``shared``: the shared onsets (empty unless the trial is
        synchronous; of up-states, their starts); with ``cfg.diffuse``,
        ``diffuse``: ``diffuse_part``.
    """
    tissue = np.asarray(tissue, dtype=np.float64)
    n_lines = engine.n_cycles * engine.p
    seconds = n_lines * line_period_s
    decay_s = stats.decay_s if cfg.decay_s is None else float(cfg.decay_s)
    if cfg.decay_range is not None:
        decay_s = float(rng.uniform(*cfg.decay_range))
    if not (np.isfinite(decay_s) and decay_s > 0 and np.isfinite(cfg.rise_s) and 0 <= cfg.rise_s < decay_s):
        raise ValueError(f"the events' kinetics need a finite decay > 0 and 0 <= rise < decay, not decay {decay_s} "
                         f"and rise {cfg.rise_s}")
    lead = 10 * decay_s  # events from before the first line leave their tails
    out = {"sources": [], "position": np.zeros((0, 2)), "width": np.zeros(0), "brightness": np.zeros(0),
           "events": np.zeros((0, 3)), "shared": np.zeros(0)}
    if stats.width.size == 0:
        return out
    if labeled is None:
        labeled = labeled_pixels(tissue, cfg.labeled_factor)
    labeled = np.asarray(labeled, dtype=bool)
    if labeled.shape != tissue.shape:
        raise ValueError(f"the labeled mask is {labeled.shape}, the tissue {tissue.shape}")
    rows, cols = np.nonzero(labeled)
    density = stats.density if np.isfinite(stats.density) else cfg.density
    n = int(rng.poisson(density * rng.uniform(*cfg.density_factor) * rows.size))
    if n == 0:
        return out
    smooth = _box3(tissue if place_by is None else np.asarray(place_by, dtype=np.float64))
    weight = np.maximum(smooth[rows, cols], 0.0) ** cfg.brightness_power
    if not np.isfinite(weight).all() or weight.sum() <= 0:
        weight = np.ones(rows.size)
    pick = rng.choice(rows.size, n, p=weight / weight.sum())
    centre = np.stack([rows[pick], cols[pick]], 1) + rng.uniform(-0.5, 0.5, (n, 2))
    like = rng.integers(0, stats.width.size, n)  # the recording's source each one takes after
    width = np.clip(stats.width[like], 0.5, cfg.max_width) if cfg.width_px is None else rng.uniform(*cfg.width_px, n)
    rate = stats.rate_hz[like] * np.exp(rng.uniform(*np.log(cfg.rate_factor)))
    size_factor = rng.uniform(*cfg.size_factor)
    sub_mult = rng.uniform(*cfg.sub_rate_factor) if cfg.sub_rate_factor[1] > 0 else 0.0
    shared = np.zeros(0)
    share = 0.0
    lasting, jitter = None, cfg.sync_jitter_s
    if rng.random() < cfg.sync_prob:
        if cfg.upstate_prob > 0 and rng.random() < cfg.upstate_prob:
            hz = np.exp(rng.uniform(*np.log(cfg.upstate_hz)))
            in_state = np.exp(rng.uniform(*np.log(cfg.upstate_rate_hz)))
        else:
            hz, in_state = np.exp(rng.uniform(*np.log(cfg.sync_rate_hz))), 0.0
            if cfg.sync_spread_s is not None:
                jitter = np.exp(rng.uniform(*np.log(cfg.sync_spread_s)))
        shared = np.sort(rng.uniform(-lead, seconds, rng.poisson(hz * (seconds + lead))))
        share = rng.uniform(*cfg.sync_share)
        if in_state > 0:
            lasting = np.exp(rng.uniform(*np.log(cfg.upstate_s), shared.size))
    out["shared"] = shared
    sources, events, bright = [], [], np.zeros(n)
    for i in range(n):
        onsets = rng.uniform(-lead, seconds, rng.poisson(rate[i] * (seconds + lead)))
        if shared.size:
            joined = rng.random(shared.size) < share
            joins = shared[joined]
            if lasting is not None:
                k = rng.poisson(in_state * lasting[joined])
                onsets = np.concatenate([onsets, np.repeat(joins, k) + np.repeat(lasting[joined], k) * rng.random(k.sum())])
            else:
                onsets = np.concatenate([onsets, joins + rng.normal(0, jitter, joins.size)])
        sizes = stats.sizes(int(like[i]), onsets.size, rng) * size_factor
        if sub_mult > 0 and rate[i] > 0:
            q10 = float(stats.size_q[int(like[i]), 0])
            if np.isfinite(q10) and q10 > 0:
                n_sub = int(rng.poisson(sub_mult * rate[i] * (seconds + lead)))
                if n_sub > 0:
                    sub_on = rng.uniform(-lead, seconds, n_sub)
                    sub_sz = q10 * size_factor * np.exp(rng.uniform(*np.log(cfg.sub_size_scale), n_sub))
                    onsets = np.concatenate([onsets, sub_on])
                    sizes = np.concatenate([sizes, sub_sz])
        onsets, sizes = onsets[sizes > 0], sizes[sizes > 0]
        half = int(np.ceil(3 * width[i]))
        r_int, c_int = int(np.round(centre[i, 0])), int(np.round(centre[i, 1]))
        yy, xx = np.mgrid[-half:half + 1, -half:half + 1]
        shape = np.exp(-((yy - (centre[i, 0] - r_int)) ** 2 + (xx - (centre[i, 1] - c_int)) ** 2) / (2 * width[i] ** 2))
        bright[i] = max(_at(tissue, centre[i, 0], centre[i, 1]), 0.0)  # as the samples see the tissue there
        course = event_course(n_lines, line_period_s, onsets, sizes, cfg.rise_s, decay_s)
        sources.append(Source((shape * bright[i]).astype(np.float32),
                              (origin[0] + r_int - half, origin[1] + c_int - half), course))
        events.append(np.stack([np.full(onsets.size, i, dtype=np.float64), onsets, sizes], 1))
    if cfg.diffuse is not None:
        out["diffuse"] = diffuse_part(tissue.shape, origin, centre + np.asarray(origin, np.float64)[None, :],
                                      [s.course for s in sources], cfg.diffuse, rng)
    out.update(sources=sources, position=centre + np.asarray(origin, dtype=np.float64)[None, :], width=width,
               brightness=bright, events=np.concatenate(events) if events else np.zeros((0, 3)))
    return out


def _box3(image: np.ndarray) -> np.ndarray:
    """3 x 3 mean of an image (edges repeated)."""
    p = np.pad(image, 1, mode="edge")
    return sum(p[a:a + image.shape[0], b:b + image.shape[1]] for a in range(3) for b in range(3)) / 9.0
