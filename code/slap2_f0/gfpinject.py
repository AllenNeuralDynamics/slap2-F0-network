"""Events injected by the loader into GFP recordings (kind ``gfpinj``; S9 plan, 1b).

A GFP recording has no activity, so its registered movie is the true baseline under the recording's own noise,
motion and sampling. Frames are an exact linear map of the raw samples (``rawsim``), so a copy of the recording
with known events injected into its raw samples is, on the original's registration, the original registered movie
plus the frame engine's render of the events' photons. The loader makes such copies on the fly, from the
original's registration alone (the registered movie, its alignment file, its statistics file and its raster
layout): unlimited event mixes, no storage, and the original and the injected window have the same noise, which a
paired loss needs (``train --pair_w_mu``).

What it leaves out, against a copy injected into the raw data and registered again (``gfp_copies``,
``qc_inject``): the copy's own registration (its motion is re-estimated with the events in it; on 847983 it
re-anchors by up to about a pixel), the raw samples that the recording marks invalid (a few per cent at most; the
engine takes every sample as valid) and the detector's nonlinearity at high rates (saturation). ``tools/
inject_parity.py`` measures what that leaves against the nine stored 847983 copies.

**Events** are those of GIAnT-Python's injection tool (``giant_python.simulation.injection``): sources fixed on
the original's registered grid with Gaussian footprints (peak 1, ``sigma_px``, zero beyond ``radius_sigmas``
sigmas), placed on labeled pixels (SILo's rule, ``label_factor`` x the 25th percentile of the 3 x 3 median)
``edge_px`` from the field's edge and ``min_separation_px`` apart; each source's onsets a renewal process at
``rate_hz`` with a dead time ``min_interval_s``, ``edge_s`` from the trial's ends, with ``sync_share`` of the rate
common to all sources of the path; sizes drawn from the size classes. A sample of a source at registered position
``p`` on line ``l`` gains ``photon_scale x f(p - p_j) x a_j(l)`` raw counts in expectation, where ``a_j`` is the
sum of the source's events' sizes over their frame-peak share (``keep``: the injection tool calibrates each
source's share of an event's peak that SILo's 200 Hz frames keep; the loader takes ``keep`` alike for every
source, or a truth file's own) times the indicator's time course. ``photons``:

* ``tool``: as the injection tool draws them: a Poisson number of photons of the expectation over the raw units
  per photon ``g`` (the recording's, ``raw_per_photon``), each adding ``g`` raw counts;
* ``model``: photon events of the recording's pulse-height model, shared with the next sample on the line
  (``rawsim.PhotonModel``, as virtual trials draw them).

The events are given by a truth file (``truth_events``: the parity tool renders a stored copy's events) or drawn
from one of the designs (``DESIGNS``: the nine copies of ``gfp_copies``, alike or by weights) per rendered trial.

**Maps.** The trial's registration-statistics maps describe the movie with its events. ``maps``:

* ``recompute``: the maps of the injected movie at the window's pixels, over the whole trial, by registration's
  definitions (``trialmaps.trial_maps``) with the recording's own geometry terms and gain curves (its statistics
  file); the shared-mode maps by regressing each pixel's 8-frame means on the recording's own shared time courses
  (``svd/time_courses``: the modes of a trial with sparse independent events are the recording's), over the
  photon SD of an 8-frame mean at the pixel's new mean;
* ``cumulant``: the events' moments added to the statistics file's (cumulants of independent processes add: the
  mean, the variance, the slow and fast variances and the fast third moment), the shared-mode weights likewise
  (the regression is linear), the photon-noise expectations at the new mean. It needs the events' render only,
  not the original movie of the whole trial.

The shared-mode maps (``svd``): registration estimates a trial's shared modes on the whole field, and in a copy
with events they take up the events (the stored 847983 copies' ``svd_var_share`` rises 10-30 times more at the
sources than with the original's modes kept). ``full`` (default) renders the events over the whole field and
estimates the modes again on the whole injected movie (``full_svd_maps``), which restores parity with the stored
copies; it costs a whole-field render and read per rendered trial (in blocks of
``FIELD_BLOCK`` frames: a worker peaks at 2-4 GB, not at several copies of the field). ``fixed`` keeps the original's modes (the
regression above), at a fraction of the cost.

The original window's maps are the statistics file's, as the network reads them at inference.

**Session maps** (``sess_<map>``, ``sessionmaps``; models with ``session_maps``) depend on every trial's events.
``session``:

* ``fixed`` (default): a session's sources are fixed (``placements`` placements per session and design, one drawn
  per rendered trial, placed on the session's reference grid and moved onto each trial's) and every trial has its
  own events, as synapses are fixed and active through a session; every trial's maps then change alike in
  expectation, so the session maps take the rendered trial's whole change (the original's session maps plus the
  change of the trial's maps);
* ``cumulant``: only the rendered trial has events, so the session maps take its share of the change (its valid
  frames over the frames pooled into each map at each pixel: a trial whose map has no value there is not pooled).

Without session maps the sources are the rendered trial's own, whatever ``session`` says.

Counts do not change; the shared-mode weights' session sizes (a root of a mean of squares) take the change of the
squares.

**Items** (``GFPInjectDataset``) have the fields of ``data.WindowDataset``'s gfp_injected items: ``movie`` the
injected window, ``target`` and ``noisy`` the original (the recording without events, the exact target, noise
included), ``weight`` 1 at every valid sample (the trial's ends included, ``edge_frac``), ``mean_image``,
``var_map`` and the maps of the injected trial, ``mean_act`` the mean injected activity, ``support`` the injected
footprints (within their radius plus sqrt(2) px), ``labeled``, ``varfac`` (and ``subpixel``) of the original's
registration, ``scale`` and ``gain`` of the original. With ``pairs`` also the original window as the network sees
it: ``pair`` (1), ``pair_movie``, ``pair_mean_image``, ``pair_var_map`` and ``pair_<map>``.

**Cuts** (``through_cuts``; S9 plan 3b, ``cuts``): where the session's trial table says that a trial's end is a
cut of one continuous recording, a window that runs past it reads on into the neighbouring trial's original frames
(moved onto the trial's grid by the offset the two registrations' motion shows, with the neighbour's own discards),
without events and with the neighbour's recording as their exact target; at real trial boundaries the window runs
into missing frames as before.

The movie is prepared as ``slap2-f0 predict-registered`` prepares it for SILo (``registered.load_registered``):
frames discarded by SILo's rule, pixels imaged in fewer than ``1 - nan_thresh`` of the frames left out. The
whole-trial quantities of a field (discards, valid pixels, mean image, variance, variance factor, gain) are
computed once per field and cached (``cache``).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import uuid
import zlib
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Iterable, Optional, Sequence

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from . import fieldfit
from .data import Lit, SessionShares, WindowConfig, drop_others, drops, frame_emphasis
from .io import _discard_masked_varfac, motion_steps, read_pages_direct, subpixel_blur, unpublished
from .rawsim import FrameEngine, PhotonModel, read_layout
from .othertrials import SVD as OTHERS_SVD, is_others
from .regmaps import SESSION
from .sharedchange import SharedField, flip_window, maps_of
from .virtual import DiffuseConfig, diffuse_part
from .trialmaps import (COUNT_MAPS, GEOMETRY, MAPS, SVD_BIN, SVD_BIN_VALID, SVD_MAPS, _regression_weights,
                        _svd_from_weight_ph, gains_at, moments, read_maps, trial_maps)

SIZES = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
"""The injection tool's size classes (event peaks in SILo's 200 Hz frames, in units of ``photon_scale`` raw
counts)."""

DESIGNS = {
    "base": {"rate_hz": 1.0, "sizes": SIZES, "n_sources": 60, "min_separation_px": 6.0},
    "sparse": {"rate_hz": 0.3, "sizes": SIZES, "n_sources": 60, "min_separation_px": 6.0},
    "busy": {"rate_hz": 3.0, "sizes": SIZES, "n_sources": 60, "min_separation_px": 6.0},
    "small": {"rate_hz": 1.0, "sizes": (0.25, 0.5, 1.0), "n_sources": 60, "min_separation_px": 6.0},
    "large": {"rate_hz": 1.0, "sizes": (2.0, 4.0, 8.0, 16.0), "n_sources": 60, "min_separation_px": 6.0},
    "dense": {"rate_hz": 1.0, "sizes": SIZES, "n_sources": 150, "min_separation_px": 3.0},
    "dense_busy": {"rate_hz": 3.0, "sizes": SIZES, "n_sources": 150, "min_separation_px": 3.0},
    "small_busy": {"rate_hz": 3.0, "sizes": (0.25, 0.5, 1.0), "n_sources": 60, "min_separation_px": 6.0},
    "sync": {"rate_hz": 1.0, "sizes": SIZES, "n_sources": 60, "min_separation_px": 6.0, "sync_share": 0.5},
}
"""The designs a rendered trial's events are drawn from: the nine copies of ``code/gfp_copies.py`` (events per
second of a source, size classes drawn alike, sources per path, their smallest distance, the share of the rate
common to every source of the path)."""

SYNCHRONOUS = {
    "bursts": {"rate_hz": 1.0, "sizes": SIZES, "n_sources": 150, "min_separation_px": 3.0, "sync_share": 0.7,
               "sync_join": 0.7, "sync_spread_s": 0.015},
    "upstates": {"rate_hz": 0.5, "sizes": SIZES, "n_sources": 150, "min_separation_px": 3.0, "state_hz": 0.8,
                 "state_s": (0.1, 0.5), "state_rate_hz": 15.0, "sync_join": 0.7},
    "slow_bursts": {"rate_hz": 1.0, "sizes": SIZES, "n_sources": 150, "min_separation_px": 3.0, "sync_share": 0.7,
                    "sync_join": 0.5, "sync_spread_s": (0.01, 0.15)},
}
"""Designs of synchronous activity, by name (``--gfpinj_designs``), not among those drawn by default: shared onsets with
a spread that a share ``sync_join`` of the sources joins (``slow_bursts``: a spread drawn per trial, log-uniform, as
iGluSnFR4s recordings have it), and up-states (``virtual.EventConfig.upstate_prob``):
``state_hz`` per second, ``state_s`` long, with ``state_rate_hz`` events per second in each source that joins."""

FIELD_BLOCK = 128
"""Frames of a whole field held at once (a multiple of ``SVD_BIN``): a whole field of a long trial is 5-7 GB, and
every loader worker renders its own."""

DESIGN_KEYS = {"rate_hz", "sizes", "class_weights", "n_sources", "min_separation_px", "sync_share", "tau_s", "rise_s",
               "min_interval_s", "edge_s", "sync_join", "sync_spread_s", "state_hz", "state_s", "state_rate_hz"}
"""What a design may set. The kinetics (``tau_s``, ``rise_s``: the indicator's decay and rise; ``min_interval_s``: a
source's dead time between onsets; ``edge_s``: no onsets this close to the trial's ends) default to the
``InjectConfig``'s (``--gfpinj_tau_s`` and the like); a truth file's own ``tau_s`` and ``rise_s`` take precedence over
both."""

STEM = re.compile(r"^(?P<epoch>.+?)T(?P<trial>\d+)DMD(?P<path>\d+)$")
MOVIE_SUFFIX = "_REGISTERED_DOWNSAMPLED-80Hz.h5"
SUMMARY_VERSION = 1
"""Bump when a field's cached summary changes."""
MAX_FIELD_TRIES = 50
"""Fields drawn for a rendered trial before giving up when none has valid pixels."""


@dataclass
class InjectConfig:
    """How the loader injects events (module docstring)."""

    designs: dict = field(default_factory=lambda: {k: dict(v) for k, v in DESIGNS.items()})
    design_weights: Optional[dict] = None  # design -> weight (default: alike)
    sigma_px: float = 1.33
    radius_sigmas: float = 4.0
    tau_s: float = 0.024
    rise_s: float = 0.0
    min_interval_s: float = 0.1
    edge_s: float = 0.25
    photon_scale: float = 25.0
    keep: float = 0.59  # share of an event's peak that SILo's 200 Hz frames keep (injection tool; 847983 copies 0.55-0.64)
    edge_px: float = 5.0
    label_factor: float = 3.0
    photons: str = "tool"  # tool | model
    maps: str = "recompute"  # recompute | cumulant
    session: str = "fixed"  # how the session maps take the events (module docstring): fixed | cumulant
    placements: int = 4  # with session fixed: the source placements a session has per design
    svd: str = "full"  # the shared-mode maps: modes estimated again on the whole injected field (full) | kept (fixed)
    # the activity beyond the sources (``virtual.diffuse_part``), drawn for each trial (None: none)
    diffuse: Optional[DiffuseConfig] = None
    sigma_range: Optional[tuple] = None  # each source's own width, uniform (None: sigma_px for all of them)
    tau_range: Optional[tuple] = None  # each trial's own decay, uniform, where the design has none (None: tau_s)

    def __post_init__(self):
        for name in ("sigma_range", "tau_range"):
            v = getattr(self, name)
            if v is not None and not (len(v) == 2 and all(math.isfinite(x) for x in v) and 0 < v[0] <= v[1]):
                raise ValueError(f"{name} must be two finite numbers, 0 < lo <= hi, not {v}")
        if self.tau_range is not None and not self.rise_s < self.tau_range[0]:
            raise ValueError(f"rise_s must be below tau_range, not {self.rise_s} and {self.tau_range}")
        if self.photons not in ("tool", "model"):
            raise ValueError(f"photons must be tool or model, not {self.photons!r}")
        if self.maps not in ("recompute", "cumulant"):
            raise ValueError(f"maps must be recompute or cumulant, not {self.maps!r}")
        if self.session not in ("fixed", "cumulant"):
            raise ValueError(f"session must be fixed or cumulant, not {self.session!r}")
        if self.svd not in ("full", "fixed"):
            raise ValueError(f"svd must be full or fixed, not {self.svd!r}")
        if not self.designs:
            raise ValueError("no designs")
        for name, d in self.designs.items():
            bad = set(d) - DESIGN_KEYS
            if bad:
                raise ValueError(f"design {name}: unknown settings {sorted(bad)} (known: {sorted(DESIGN_KEYS)})")
            if not d.get("sizes") or float(d.get("rate_hz", 0)) < 0 or int(d.get("n_sources", 0)) < 0:
                raise ValueError(f"design {name}: needs sizes, a rate >= 0 and a number of sources >= 0")
        if not (self.keep > 0 and self.sigma_px > 0 and self.radius_sigmas > 0 and self.photon_scale > 0):
            raise ValueError("keep, sigma_px, radius_sigmas and photon_scale must be positive")
        for where, k in [("", vars(self))] + [(f"design {n}: ", d) for n, d in self.designs.items()]:
            tau = float(k.get("tau_s", self.tau_s))
            rise = float(k.get("rise_s", self.rise_s))
            if not (math.isfinite(tau) and math.isfinite(rise) and tau > 0 and 0 <= rise < tau):
                raise ValueError(f"{where}tau_s must be finite and positive and rise_s in [0, tau_s), not {tau} and "
                                 f"{rise}")
            gaps = (float(k.get("min_interval_s", self.min_interval_s)), float(k.get("edge_s", self.edge_s)))
            if not all(math.isfinite(v) and v >= 0 for v in gaps):
                raise ValueError(f"{where}min_interval_s and edge_s must be finite and >= 0, not {gaps}")

    @property
    def radius(self) -> float:
        """The largest footprint's radius (px)."""
        return self.radius_sigmas * (self.sigma_px if self.sigma_range is None else self.sigma_range[1])


def read_designs(spec: str) -> dict:
    """Designs from ``--gfpinj_designs``: empty (all of ``DESIGNS``), comma-separated names of ``DESIGNS``, or a
    JSON file ``{name: settings}`` (``DESIGN_KEYS``), as ``gfp_copies --spec``."""
    spec = (spec or "").strip()
    if not spec:
        return {k: dict(v) for k, v in DESIGNS.items()}
    if spec.endswith(".json") or Path(spec).is_file():
        out = json.loads(Path(spec).read_text())
        if not isinstance(out, dict) or not out:
            raise ValueError(f"{spec}: expected a non-empty object of designs")
        return {str(k): dict(v) for k, v in out.items()}
    names = [s.strip() for s in spec.split(",") if s.strip()]
    known = {**DESIGNS, **SYNCHRONOUS}
    unknown = [n for n in names if n not in known]
    if unknown:
        raise ValueError(f"unknown designs {unknown} (known: {', '.join(known)})")
    return {n: dict(known[n]) for n in names}


# ------------------------------------------------------------------ events


@dataclass
class Injection:
    """The sources and events of one trial-path.

    positions : ``(n, 2)`` registered-grid (row, col) of the original's registration of the trial.
    scale : ``(n,)`` tissue amplitude per unit of size (1 / the source's frame-peak share).
    source, onset_line, size : the events: source index, one-based onset line (the recording's lines, as the
        layout's), size.
    sigma_px, radius_px : the footprints (Gaussian, zero beyond the radius): one number, or one per source.
    raw_per_photon : raw units per photon (None: unknown).
    tau_s, rise_s, photon_scale : the events' decay and rise and the raw counts of a size unit (a truth file's,
        or the kinetics of the design drawn; None: the ``InjectConfig``'s).
    """

    positions: np.ndarray
    scale: np.ndarray
    source: np.ndarray
    onset_line: np.ndarray
    size: np.ndarray
    sigma_px: "float | np.ndarray" = 1.33
    radius_px: "float | np.ndarray" = 5.32
    raw_per_photon: Optional[float] = None
    design: str = ""
    tau_s: Optional[float] = None  # the events' kinetics and size unit where they differ from the config's
    rise_s: Optional[float] = None
    photon_scale: Optional[float] = None

    def __len__(self) -> int:
        return int(self.positions.shape[0])

    def select(self, keep: np.ndarray) -> "Injection":
        """The sources ``keep`` (indices or mask) and their events, renumbered."""
        idx = np.flatnonzero(keep) if np.asarray(keep).dtype == bool else np.asarray(keep, np.int64)
        new = np.full(len(self), -1, np.int64)
        new[idx] = np.arange(idx.size)
        ev = new[self.source] >= 0 if self.source.size else np.zeros(0, bool)
        sigma, radius = (v[idx] if np.ndim(v) else v for v in (self.sigma_px, self.radius_px))
        return replace(self, positions=self.positions[idx], scale=self.scale[idx], source=new[self.source[ev]],
                       onset_line=self.onset_line[ev], size=self.size[ev], sigma_px=sigma, radius_px=radius)


def truth_events(truth_file, dmd: int, trial: int) -> Injection:
    """A stored copy's sources and events of one trial-path (GIAnT-Python's ``injection_truth.h5``), with the
    positions on the trial's registered grid of the original's registration that the injection was planned on."""
    with h5py.File(truth_file, "r") as f:
        settings = json.loads(f.attrs["settings"]) if "settings" in f.attrs else {}
        g = f[f"path{dmd}"]
        d = g[f"trials_detail/T{trial}"]
        pos = np.asarray(d["positions_rc"][:], np.float64)
        peak = np.asarray(g["frame_peak"][:], np.float64) if "frame_peak" in g else np.ones(pos.shape[0])
        ev = g["events"]
        sel = np.asarray(ev["trial"][:]) == trial
        out = Injection(positions=pos, scale=np.where(peak > 0, 1.0 / np.where(peak > 0, peak, 1.0), 0.0),
                        source=np.asarray(ev["source"][:], np.int64)[sel],
                        onset_line=np.asarray(ev["onset_line"][:], np.float64)[sel],
                        size=np.asarray(ev["size"][:], np.float64)[sel],
                        sigma_px=float(settings.get("sigma_px", 1.33)),
                        radius_px=float(settings.get("radius_sigmas", 4.0)) * float(settings.get("sigma_px", 1.33)),
                        raw_per_photon=float(g.attrs["raw_per_photon"]) if "raw_per_photon" in g.attrs else None,
                        design=Path(str(truth_file)).parent.name,
                        tau_s=float(settings["tau_s"]) if "tau_s" in settings else None,
                        rise_s=float(settings["rise_s"]) if "rise_s" in settings else None,
                        photon_scale=float(settings["photon_scale"]) if "photon_scale" in settings else None)
    if settings.get("size_reference", "frames") != "frames":
        out.scale = np.ones_like(out.scale)  # sizes are the tissue amplitudes themselves
    return out


def labeled(mean: np.ndarray, factor: float = 3.0) -> np.ndarray:
    """SILo's labeled pixels of a mean image (GIAnT-Python ``injection.labeled_pixels``): the 3 x 3 median
    (pixels without data read as 0) above ``factor`` times its 25th percentile over the pixels with data."""
    from scipy import ndimage

    m = np.asarray(mean, np.float64)
    data = np.isfinite(m)
    if not data.any():
        return np.zeros(m.shape, bool)
    med = ndimage.median_filter(np.where(data, m, 0.0), 3, mode="constant")
    return data & (med > factor * np.percentile(med[data], 25))


def candidates(mean: np.ndarray, valid: np.ndarray, cfg: InjectConfig) -> np.ndarray:
    """Where sources may go (``(k, 2)`` integer row, col): labeled valid pixels ``edge_px`` from the field's
    edge (the injection tool's ``place_sources``)."""
    from scipy import ndimage

    v = np.asarray(valid, bool)
    edge = ndimage.distance_transform_edt(np.pad(v, 1))[1:-1, 1:-1]
    return np.argwhere(labeled(np.where(v, mean, np.nan), cfg.label_factor) & v & (edge >= cfg.edge_px))


def place(cands: np.ndarray, n: int, min_sep: float, rng: np.random.Generator) -> np.ndarray:
    """``n`` (or fewer) of the candidates, in random order, each ``min_sep`` px from those placed before."""
    chosen: list = []
    for i in rng.permutation(cands.shape[0]):
        if len(chosen) >= n:
            break
        p = cands[i].astype(np.float64)
        if chosen and np.min(np.hypot(*(np.asarray(chosen) - p).T)) < min_sep:
            continue
        chosen.append(p)
    return np.asarray(chosen, np.float64).reshape(-1, 2)


def draw_events(n_sources: int, first_line: float, last_line: float, line_period_s: float, design: dict,
                cfg: InjectConfig, rng: np.random.Generator) -> tuple:
    """Each source's onsets and sizes in one trial (the injection tool's ``draw_events``): (source, onset_line,
    size)."""
    edge = float(design.get("edge_s", cfg.edge_s)) / line_period_s  # a design's own kinetics, else the config's
    lo, hi = float(first_line) + edge, float(last_line) - edge
    rate, states = float(design.get("rate_hz", 1.0)), float(design.get("state_hz", 0.0)) > 0
    empty = (np.zeros(0, np.int64), np.zeros(0), np.zeros(0))
    if (rate <= 0 and not states) or n_sources == 0 or hi <= lo:
        return empty
    mean_gap = 1.0 / rate / line_period_s if rate > 0 else math.inf  # without a rate: events in up-states only
    dead = float(design.get("min_interval_s", cfg.min_interval_s)) / line_period_s

    def train(mean: float) -> np.ndarray:
        if not math.isfinite(mean):
            return np.zeros(0)
        n = int((hi - lo) / (mean + dead) * 1.5) + 20
        while True:
            gaps = rng.exponential(mean, n) + dead
            gaps[0] -= dead
            t = lo + np.cumsum(gaps)
            if t[-1] > hi:
                return t[t <= hi]
            n *= 2

    share = float(design.get("sync_share", 0.0))
    common = train(mean_gap / share) if share > 0 else np.zeros(0)
    join, spread = float(design.get("sync_join", 1.0)), design.get("sync_spread_s", 0.0)
    if np.ndim(spread):  # lo, hi: the trial's own, log-uniform
        spread = np.exp(rng.uniform(*np.log(spread)))
    spread = float(spread) / line_period_s
    starts = lengths = np.zeros(0)
    if states:  # up-states: a source's events in them keep no dead time
        starts = np.sort(rng.uniform(lo, hi, rng.poisson(float(design["state_hz"]) * (hi - lo) * line_period_s)))
        lengths = np.exp(rng.uniform(*np.log(design["state_s"]), starts.size)) / line_period_s
        in_state = float(design["state_rate_hz"]) * line_period_s
    sizes = np.asarray(design["sizes"], np.float64)
    w = design.get("class_weights")
    p = None if w is None else np.asarray(w, np.float64) / np.sum(w)
    src, on, sz = [], [], []
    for j in range(n_sources):
        t = train(mean_gap / (1.0 - share)) if share < 1 else np.zeros(0)
        shared = common
        if common.size and join < 1:
            shared = shared[rng.random(shared.size) < join]
        if common.size and spread > 0:
            shared = np.sort(np.clip(shared + rng.normal(0, spread, shared.size), lo, hi))
        if shared.size:
            if t.size:  # an own onset within the dead time of a common one gives way
                k = np.searchsorted(shared, t)
                after = np.abs(shared[np.minimum(k, shared.size - 1)] - t)
                before = np.abs(t - shared[np.maximum(k - 1, 0)])
                t = t[np.minimum(after, before) >= dead]
            t = np.sort(np.concatenate([t, shared]))
        if starts.size:
            joined = rng.random(starts.size) < join
            k = rng.poisson(in_state * lengths[joined])
            more = np.repeat(starts[joined], k) + np.repeat(lengths[joined], k) * rng.random(k.sum())
            t = np.sort(np.concatenate([t, more[more <= hi]]))
        src.append(np.full(t.size, j, np.int64))
        on.append(t)
        sz.append(sizes[rng.choice(sizes.size, t.size, p=p)])
    return np.concatenate(src), np.concatenate(on), np.concatenate(sz)


def time_course(t_s: np.ndarray, tau_s: float, rise_s: float = 0.0) -> np.ndarray:
    """The indicator's response to an event at time 0, peak 1 (the injection tool's ``time_course``)."""
    t = np.asarray(t_s, np.float64)
    out = np.zeros_like(t)
    on = t >= 0
    if rise_s <= 0:
        out[on] = np.exp(-t[on] / tau_s)
        return out
    tp = tau_s * rise_s / (tau_s - rise_s) * math.log(tau_s / rise_s)
    norm = math.exp(-tp / tau_s) - math.exp(-tp / rise_s)
    out[on] = (np.exp(-t[on] / tau_s) - np.exp(-t[on] / rise_s)) / norm
    return out


def render_extent_s(tau_s: float, rise_s: float = 0.0) -> float:
    """How long after its onset an event is rendered (s): to 6 decades of the decay past the peak."""
    return (tau_s * 6 * math.log(10)
            + (0 if rise_s <= 0 else tau_s * rise_s / (tau_s - rise_s) * math.log(tau_s / rise_s)))


def traces(inj: Injection, engine: FrameEngine, line_period_s: float, cfg: InjectConfig) -> np.ndarray:
    """Each source's amplitude (size units x its scale) at every line of the engine's cycles, ``(sources,
    cycles x P)``: course index k is the recording's line ``cycle0 x P + 1 + k``."""
    n_lines = engine.n_cycles * engine.p
    first = engine.cycle0 * engine.p + 1
    out = np.zeros((len(inj), n_lines))
    tau = cfg.tau_s if inj.tau_s is None else inj.tau_s  # a truth file's kinetics where it has them
    rise = cfg.rise_s if inj.rise_s is None else inj.rise_s
    extent = render_extent_s(tau, rise) / line_period_s
    for j, t0, a in zip(inj.source, inj.onset_line, inj.size):
        l0 = max(first, math.ceil(t0))
        l1 = min(first + n_lines - 1, math.floor(t0 + extent))
        if l1 < l0:
            continue
        u = (np.arange(l0, l1 + 1) - t0) * line_period_s
        out[j, l0 - first:l1 - first + 1] += a * inj.scale[j] * time_course(u, tau, rise)
    return out


def expected_counts(engine: FrameEngine, inj: Injection, courses: np.ndarray, photon_scale: float,
                    motion: Optional[np.ndarray] = None) -> np.ndarray:
    """The expected extra raw counts of every photon slot and cycle, ``(photon slots, cycles)`` float32:
    ``photon_scale x sum_j f_j(p - p_j) x courses[j]`` with each sample's registered position ``p`` at its line
    (``FrameEngine._where`` with the registration's motion), Gaussian footprints evaluated where the samples are
    (not interpolated from a pixel grid)."""
    motion = engine.line_motion() if motion is None else np.asarray(motion, np.float64)
    out = np.zeros((engine.photon_slots.size, engine.n_cycles), np.float32)
    if not len(inj):
        return out
    lo, hi = motion.min(0), motion.max(0)
    y0 = engine.photon_row + engine.margin  # registered position at zero motion
    x0 = engine.photon_col + engine.margin
    radii, sigmas = (np.broadcast_to(np.asarray(v, np.float64), (len(inj),)) for v in (inj.radius_px, inj.sigma_px))
    active = np.flatnonzero(np.any(courses != 0, axis=1))
    for j in active:
        pr, pc = inj.positions[j]
        rad, s2 = float(radii[j]), 2.0 * float(sigmas[j]) ** 2
        # a slot's samples lie at y0 - motion, in [y0 - hi, y0 - lo] over the trial: every slot whose range
        # overlaps the footprint's (the distance test below drops the samples outside it)
        rows = np.flatnonzero((y0 - lo[0] >= pr - rad - 1) & (y0 - hi[0] <= pr + rad + 1)
                              & (x0 - lo[1] >= pc - rad - 1) & (x0 - hi[1] <= pc + rad + 1))
        if rows.size == 0:
            continue
        y, x, lines = engine._where(rows, (0, 0), motion)
        d2 = (y - pr) ** 2 + (x - pc) ** 2
        r, c = np.nonzero(d2 <= rad * rad)  # few of the samples lie in the footprint
        out[rows[r], c] += (photon_scale * np.exp(-d2[r, c] / s2) * courses[j][lines[r, c]]).astype(np.float32)
    return out


def draw_photons(expected: np.ndarray, how: str, rng: np.random.Generator, raw_per_photon: float,
                 model: Optional[PhotonModel] = None, slot_next: Optional[np.ndarray] = None) -> np.ndarray:
    """Raw samples of the events, ``(photon slots, cycles)`` float32: ``tool``, a Poisson number of photons of
    ``expected / g`` each adding ``g`` raw counts (the injection tool's draw, whose ``floor(N g + U)`` has the
    same mean); ``model``, photon events of the recording's pulse-height model at ``expected / (own + spill)``
    events per sample, shared with the next sample (``PhotonModel.draw`` without the background)."""
    if how == "tool":
        g = float(raw_per_photon)
        out = np.zeros_like(expected, dtype=np.float32)
        nz = expected > 0
        out[nz] = rng.poisson(expected[nz] / g).astype(np.float32) * np.float32(g)
        return out
    return model.draw(model_rate(expected, model), slot_next, rng, background=False)


def model_rate(expected: np.ndarray, model: PhotonModel) -> np.ndarray:
    """Photon events per sample of the pulse model whose own and spilled parts add up to ``expected`` raw counts
    per sample where nothing changes (``virtual.tissue_rate`` without the background)."""
    return np.maximum(expected, 0.0) / (model.own + model.spill)


def raw_per_photon_of(stats_file, channel: int = 0) -> float:
    """Raw units per photon of a recording (the injection tool's ``measure_raw_per_photon``: variance over mean
    of the raw samples): from its statistics file's gain curve, the slot-weighted mean of ``g2`` over the
    brightness groups (second differences over successive cycles, which drift does not inflate)."""
    with h5py.File(stats_file, "r") as f:
        g2 = np.asarray(f["gain/g2"][channel], np.float64)
        n = np.asarray(f["gain/n_slots"][channel], np.float64) if "gain/n_slots" in f else np.ones_like(g2)
    ok = np.isfinite(g2) & (g2 > 0) & (n > 0)
    if not ok.any():
        raise ValueError(f"{stats_file}: no gain curve")
    return float((g2[ok] * n[ok]).sum() / n[ok].sum())


# ------------------------------------------------------------------ fields


def gain_curves_of(stats_file, channel: int = 0) -> dict:
    """The gain curves of a statistics file (``trialmaps.gain_curves``' fields) for one channel."""
    out = {}
    with h5py.File(stats_file, "r") as f:
        for k in ("mu", "g2", "g3", "mu_pair", "c2", "c3a", "c3b"):
            v = np.asarray(f["gain"][k][channel], np.float64) if k in f["gain"] else np.zeros(0)
            out[k] = v
    ok = np.isfinite(out["mu"]) & (out["mu"] > 0)
    for k in ("mu", "g2", "g3"):
        out[k] = out[k][ok] if out[k].size == ok.size else out[k]
    okp = np.isfinite(out["mu_pair"]) & (out["mu_pair"] > 0)
    for k in ("mu_pair", "c2", "c3a", "c3b"):
        out[k] = out[k][okp] if out[k].size == okp.size else out[k]
    return out


@dataclass
class Field:
    """One trial-path of an original GFP registration: its registered movie, alignment, statistics and layout
    files, the session, the trial and the path."""

    movie: str
    adata: str
    stats: str
    layout: str
    session: str = ""
    trial: int = 0
    path: int = 0
    channel: int = 0
    table: str = ""  # the session's trial table, where it says which trial ends are cuts (``cuts``)

    @property
    def stem(self) -> str:
        return Path(self.movie).name[: -len(MOVIE_SUFFIX)]


def _session_of(p: Path) -> str:
    for part in reversed(p.parts):
        m = SESSION.search(part)
        if m:
            return m.group(0)
    return p.parent.parent.name if p.parent.name == "motion_correction" else p.parent.name


def failed_registrations(table) -> set:
    """The (path, trial) pairs (one-based) that a trial table marks as failed to register
    (``motion_correction/registration_failed``); none without the flag."""
    try:
        from giant_python.io.hdf5 import load_struct_h5
    except ImportError:  # without GIAnT-Python: read the flag with h5py where it is a plain dataset
        load_struct_h5 = None
    try:
        if load_struct_h5 is not None:
            flag = load_struct_h5(table).get("motion_correction", {}).get("registration_failed")
        else:
            with h5py.File(table, "r") as f:
                flag = f["motion_correction/registration_failed"][()] if "motion_correction/registration_failed" in f \
                    else None
    except (OSError, KeyError, ValueError):
        return set()
    if flag is None:
        return set()
    a = np.atleast_2d(np.asarray(flag, dtype=float))
    return {(d + 1, t + 1) for d, t in zip(*np.nonzero(np.nan_to_num(a) > 0))}


def find_fields(roots: Iterable, layout_roots: Iterable = (), channel: int = 0) -> list:
    """Original registrations under ``roots``: every ``<stem>_REGISTERED_DOWNSAMPLED-80Hz.h5`` with its
    ``_ALIGNMENTDATA.h5`` and ``_REGSTATS-80Hz.h5`` beside it and its ``_F0LAYOUT.h5`` beside it or under one of
    ``layout_roots`` in a folder of the same session (``giant export-f0-layout`` writes them apart from the
    registration asset). Registrations of copies (a folder with ``injection_truth.h5``) are left out, and so are
    the trial-paths the session's trial table marks as failed to register (S9 plan, 0: a failed registration can
    leave files behind)."""
    layouts: dict = {}
    for root in [Path(r) for r in layout_roots if str(r)]:
        for f in root.rglob("*_F0LAYOUT.h5"):
            if unpublished(f, root):
                continue
            layouts.setdefault((_session_of(f), f.name[: -len("_F0LAYOUT.h5")]), f)
    out, failed = [], {}
    for root in [Path(r) for r in roots if str(r)]:
        for mv in sorted(root.rglob("*" + MOVIE_SUFFIX)):
            if unpublished(mv, root):  # a publication in progress or a failed attempt: not a field
                continue
            folder, stem = mv.parent, mv.name[: -len(MOVIE_SUFFIX)]
            if (folder / "injection_truth.h5").exists() or (folder.parent / "injection_truth.h5").exists():
                continue
            adata, stats = folder / f"{stem}_ALIGNMENTDATA.h5", folder / f"{stem}_REGSTATS-80Hz.h5"
            lay = folder / f"{stem}_F0LAYOUT.h5"
            session = _session_of(mv)
            if not lay.exists():
                lay = layouts.get((session, stem))
            if not (adata.exists() and stats.exists() and lay is not None):
                continue
            m = STEM.match(stem)
            table = next((t for t in (folder / "trial_table.h5", folder.parent / "trial_table.h5") if t.exists()), None)
            if m and table is not None:
                if str(table) not in failed:
                    failed[str(table)] = failed_registrations(table)
                if (int(m.group("path")), int(m.group("trial"))) in failed[str(table)]:
                    continue
            table = "" if table is None else str(table)
            out.append(Field(str(mv), str(adata), str(stats), str(lay), session,
                             int(m.group("trial")) if m else 0, int(m.group("path")) if m else 0, channel, table))
    return out


def parse_holdout(spec: str) -> dict:
    """``--gfpinj_holdout``: trials held out of every session (``4,5``) or per session prefix
    (``847983=4,5;890919_2026-12-15=``): prefix -> set of trials ('' for every session)."""
    spec = (spec or "").strip()
    if not spec:
        return {}
    if "=" not in spec:
        return {"": {int(t) for t in spec.split(",") if t.strip()}}
    out = {}
    for part in spec.split(";"):
        if part.strip():
            prefix, _, trials = part.partition("=")
            out[prefix.strip()] = {int(t) for t in trials.split(",") if t.strip()}
    return out


def parse_spots(spec: str) -> dict:
    """``--gfpinj_spots``: places to emphasize, per session prefix and path, on the grid of the session's first trial
    (``895958_2026-12-16:1=281/259,404/480;895958_2026-12-16:2=...``): (prefix, path) -> (n, 2) rows and columns."""
    out = {}
    for part in (spec or "").split(";"):
        if part.strip():
            where, _, places = part.partition("=")
            prefix, _, path = where.strip().rpartition(":")
            try:
                pos = np.array([[float(v) for v in p.split("/")] for p in places.split(",") if p.strip()])
                key = (prefix, int(path))
            except ValueError:
                raise ValueError(f"--gfpinj_spots {part!r}: SESSION:PATH=ROW/COL,ROW/COL,...") from None
            if not prefix or pos.ndim != 2 or pos.shape[1] != 2:
                raise ValueError(f"--gfpinj_spots {part!r}: SESSION:PATH=ROW/COL,ROW/COL,...")
            out[key] = pos
    return out


def held_out(f: Field, holdout: dict) -> bool:
    return any(f.session.startswith(p) and f.trial in t for p, t in holdout.items())


def _read_box(path: Path, n_ch: int, channel: int, box: Sequence[int], shape: tuple,
              frames: Optional[tuple] = None) -> np.ndarray:
    """One channel of a registered HDF5 movie at the registered-grid box ``(r0, r1, c0, c1)`` (rows, cols of
    the grid; NaN beyond it), all frames or ``frames`` ``(first, last + 1)``: ``(frames, rows, cols)`` float32."""
    r0, r1, c0, c1 = (int(v) for v in box)
    R, C = shape
    a0, a1, b0, b1 = max(r0, 0), min(r1, R), max(c0, 0), min(c1, C)
    with h5py.File(path, "r") as f:
        data = f[next(iter(f.keys()))]  # pages (MATLAB col, row), channels interleaved
        total = data.shape[0] // n_ch
        lo, hi = (0, total) if frames is None else (max(int(frames[0]), 0), min(int(frames[1]), total))
        n = max(hi - lo, 0)
        out = np.full((n, r1 - r0, c1 - c0), np.nan, np.float32)
        if a0 >= a1 or b0 >= b1 or not n:
            return out
        step = 256
        for j0 in range(0, n, step):
            i0, i1 = lo + j0, lo + min(n, j0 + step)
            pages = read_pages_direct(data, range(i0 * n_ch + channel, i1 * n_ch, n_ch))
            if pages is None:
                pages = data[i0 * n_ch + channel:i1 * n_ch:n_ch, b0:b1, a0:a1]
            else:
                pages = pages[:, b0:b1, a0:a1]
            out[i0 - lo:i1 - lo, a0 - r0:a1 - r0, b0 - c0:b1 - c0] = pages.transpose(0, 2, 1)
    return out


def _key(paths: Sequence, extra: str) -> str:
    h = hashlib.sha1(extra.encode())
    for p in paths:
        st = Path(p).stat()
        h.update(f"{Path(p).resolve()}|{st.st_size}|{st.st_mtime_ns}".encode())  # a rewrite within a second too
    return h.hexdigest()[:16]


def summary_files(fl: Field, rule: str = "focus") -> list:
    """The files a field's summary depends on: its movie, alignment and statistics files and, with the focal-shift
    rule, which pools the trial's paths, every path's alignment, focus and registered-movie files of the same trial
    (the loss comes from the movie ``focus.registered_movie`` picks, a TIFF before an HDF5 file at any rate, or its
    sidecar: every candidate, so one added or changed gives a new summary)."""
    files = [str(fl.movie), str(fl.adata), str(fl.stats)]
    m = STEM.match(fl.stem)
    if rule == "focus" and m:
        moco = Path(fl.adata).parent
        files += sorted({str(p) for pat in ("ALIGNMENTDATA.h5", "FOCUS-*.h5", "REGISTERED_DOWNSAMPLED-*.h5",
                                            "REGISTERED_DOWNSAMPLED-*.tif")
                         for p in moco.glob(f"{m['epoch']}T{m['trial']}DMD*_{pat}")} - set(files))
    return files


def field_summary(fl: Field, nan_thresh: float = 0.33, rule: str = "focus", cache: Optional[Path] = None) -> dict:
    """The whole-trial quantities of a field, as ``predict-registered`` prepares the trial: ``discard``
    (frames), ``valid`` (pixels), ``mean_image`` and ``var_map`` over the kept frames at the valid pixels,
    ``varfac`` (the trial's mean ``varFacDS`` over the kept frames, not normalised) and its median on the valid
    pixels ``varfac_ref``, ``scale`` (the mean image's median on the valid pixels), ``gain`` (the movie's),
    ``subpixel`` ``(frames, 2)``, ``hz``, ``n_ch``, ``shape``, and the statistics file's mean image
    ``stats_mean`` (sources are placed on its labeled pixels). Cached in ``cache`` by the files' identity."""
    from .predict import movie_gain  # here: predict imports train, which imports this module
    from .registered import motion_discards

    keyfile = None
    if cache is not None:
        keyfile = Path(cache) / (f"{fl.stem}_{_key(summary_files(fl, rule), f'v{SUMMARY_VERSION}|{nan_thresh}|'
                                                                          f'{rule}|{fl.channel}')}.npz")
        if keyfile.exists():
            with np.load(keyfile) as d:
                return {k: (d[k] if d[k].ndim else d[k].item()) for k in d.files}
    adata = Path(fl.adata)
    with h5py.File(adata, "r") as f:
        n_ch = int(np.asarray(f["numChannels"]).ravel()[0])
        hz = float(np.asarray(f["alignHz"]).ravel()[0])
        rne = np.asarray(f["recNegErr"]).ravel()
    with h5py.File(fl.movie, "r") as f:
        data = f[next(iter(f.keys()))]
        n, C, R = data.shape[0] // n_ch, data.shape[1], data.shape[2]
    discard, _ = motion_discards(adata.parent, fl.stem, n, hz, rne, rule=rule)
    keep = ~discard
    cnt, s1, s2 = (np.zeros((C, R), np.float64) for _ in range(3))
    with h5py.File(fl.movie, "r") as f:
        data = f[next(iter(f.keys()))]
        for i0 in range(0, n, FIELD_BLOCK):
            i1 = min(n, i0 + FIELD_BLOCK)
            pages = read_pages_direct(data, range(i0 * n_ch + fl.channel, i1 * n_ch, n_ch))
            if pages is None:
                pages = data[i0 * n_ch + fl.channel:i1 * n_ch:n_ch]
            for page in pages[keep[i0:i1]]:  # page by page, in the file's order (col, row)
                fin = np.isfinite(page)
                x0 = np.where(fin, page, 0).astype(np.float64)
                cnt += fin
                s1 += x0
                s2 += x0 * x0
    cnt, s1, s2 = cnt.T, s1.T, s2.T
    valid = (1.0 - cnt / max(n, 1)) < nan_thresh  # discarded frames count as missing (load_registered)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(valid & (cnt > 0), s1 / np.maximum(cnt, 1), np.nan)
        var = np.where(valid & (cnt > 0), s2 / np.maximum(cnt, 1) - mean ** 2, np.nan)
    good = valid & np.isfinite(mean)
    with h5py.File(adata, "r") as f:
        vf = _discard_masked_varfac(f["slap2/varFacDS"], discard, n_max=n, chunk=FIELD_BLOCK) if "slap2/varFacDS" in f else None
        sub = (subpixel_blur(np.asarray(f["motionDSr"]).ravel()[:n], np.asarray(f["motionDSc"]).ravel()[:n], discard)
               if "motionDSr" in f and "motionDSc" in f else np.zeros((n, 2), np.float32))
    varfac = np.nan_to_num(vf.T.astype(np.float32)) if vf is not None else np.ones((R, C), np.float32)
    okv = valid & (varfac > 0)
    # gain NaN without a valid pixel to measure it on: the field gives no window (GFPInjectDataset._trial)
    st = {"mean_movie": mean.astype(np.float32), "var_movie": var.astype(np.float32), "gain": np.nan}
    out = {"discard": discard, "valid": valid, "mean_image": mean.astype(np.float32),
           "var_map": var.astype(np.float32), "varfac": varfac,
           "varfac_ref": float(np.median(varfac[okv])) if okv.any() else 1.0,
           "scale": float(np.nanmedian(mean[good])) if good.any() else 1.0, "gain": float(movie_gain(st, valid)),
           "subpixel": np.asarray(sub, np.float32), "hz": hz, "n_ch": n_ch, "shape": np.array([R, C])}
    out["stats_mean"] = read_maps(fl.stats, ("mean",), fl.channel)["mean"].astype(np.float32)
    if keyfile is not None:  # workers may make the same summary at once: each writes its own file, then publishes
        keyfile.parent.mkdir(parents=True, exist_ok=True)
        tmp = keyfile.with_name(f"{keyfile.stem}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp.npz")
        np.savez(tmp, **out)
        os.replace(tmp, keyfile)
    return out


# ------------------------------------------------------------------ maps


def _bins8(movie: np.ndarray) -> np.ndarray:
    """8-frame means ``(n_bins, rows * cols)`` with at least ``SVD_BIN_VALID`` valid frames (registration's)."""
    n_t, h, w = movie.shape
    nb = n_t // SVD_BIN
    part = movie[: nb * SVD_BIN].reshape(nb, SVD_BIN, h * w)
    valid = np.isfinite(part)
    cnt = valid.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(cnt >= SVD_BIN_VALID, np.where(valid, part, 0.0).astype(np.float64).sum(1)
                        / np.maximum(cnt, 1), np.nan)


def _sigma8(stats_file, channel: int, box, mean_new: np.ndarray, curves: dict) -> np.ndarray:
    """The photon SD of an 8-frame mean at the new mean: ``sqrt(mu (g2 v8_q + 2 c2 v8_qa))`` with the file's
    8-frame geometry (``maps/v8_q``, ``v8_qa``), or, for files without it, the file's ``sigma8_ph`` scaled to the
    new mean and gains (``v8_qa = (var_qa / var_q) v8_q``, as ``trialmaps.shared_modes_from_bins`` takes it)."""
    with h5py.File(stats_file, "r") as f:
        has = "v8_q" in f["maps"] and "v8_qa" in f["maps"]
    g_new = gains_at(curves, np.nan_to_num(mean_new))
    if has:
        m = read_maps(stats_file, ("v8_q", "v8_qa"), channel, box)
        v = mean_new * (g_new["g2"] * m["v8_q"] + 2 * g_new["c2"] * m["v8_qa"])
    else:
        m = read_maps(stats_file, ("sigma8_ph", "mean", "var_q", "var_qa"), channel, box)
        g_old = gains_at(curves, np.nan_to_num(m["mean"]))
        with np.errstate(invalid="ignore", divide="ignore"):
            r = np.where(m["var_q"] > 0, m["var_qa"] / m["var_q"], 0.0)
            v8 = m["sigma8_ph"] ** 2 / (m["mean"] * (g_old["g2"] + 2 * g_old["c2"] * r))
            v = mean_new * v8 * (g_new["g2"] + 2 * g_new["c2"] * r)
    with np.errstate(invalid="ignore"):
        return np.sqrt(np.where(v > 0, v, np.nan))


def _svd_time_courses(stats_file, channel: int) -> tuple:
    with h5py.File(stats_file, "r") as f:
        u = np.asarray(f["svd/time_courses"][channel], np.float64).T  # (n_bins, k)
        n_bins = int(np.asarray(f["svd/n_bins"][()]))
    return u[:, np.isfinite(u).all(0)], n_bins


def injected_maps(stats_file, channel: int, box, names: Sequence[str], curves: dict, raw_orig: Optional[np.ndarray],
                  raw_events: np.ndarray, how: str = "recompute") -> dict:
    """The maps ``names`` (``trialmaps.ALL_MAPS``) of the injected movie at ``box`` (module docstring).
    ``raw_orig``: the original's registered movie at the box over the whole trial (``recompute``; None for
    ``cumulant``); ``raw_events``: the events' frames there (0 where nothing was injected, NaN where the movie
    has no data). Also ``mean`` (the injected movie's) and, with shared-mode maps, ``svd_weight``,
    ``svd_weight_ph`` ``(3, rows, cols)`` and ``sigma8_ph`` (as a statistics file stores them)."""
    names = tuple(names)
    plain = tuple(k for k in names if k not in SVD_MAPS)
    geometry = read_maps(stats_file, GEOMETRY, channel, box)
    ev = np.nan_to_num(raw_events)
    if how == "recompute":
        movie = raw_orig + ev  # NaN where the original has no data
        out = trial_maps(movie, geometry, curves, None, names=plain)
        mean = out["mean"]
        for k in COUNT_MAPS:  # registration's maps hold no count where a pixel has no data
            out[k] = np.where(out["n_valid"] > 0, out[k], np.nan)
    else:
        stored = read_maps(stats_file, ("mean", "var", "slow_var", "fast_var", "fast_m3", "n_fast", "n_blocks",
                                        "n_valid"), channel, box)
        em = moments(raw_events)  # over the frames with data, as the original's
        mean = stored["mean"] + em["mean"]
        mom = {"mean": mean, "var": stored["var"] + em["var"], "slow_var": stored["slow_var"] + em["slow_var"],
               "fast_var": stored["fast_var"] + em["fast_var"], "fast_m3": stored["fast_m3"] + em["fast_m3"]}
        g = gains_at(curves, np.nan_to_num(mean))
        out = {"mean": mean, "n_fast": stored["n_fast"], "n_blocks": stored["n_blocks"]}
        with np.errstate(invalid="ignore", divide="ignore"):
            for name, key in (("var", "var"), ("slow", "slow_var"), ("fast", "fast_var")):
                ph = mean * (g["g2"] * geometry[f"{name}_q"] + 2 * g["c2"] * geometry[f"{name}_qa"])
                out[f"{key}_ph"] = ph
                out[f"{name}_rel"] = np.where(ph > 0, mom[key] / ph, np.nan) - 1
            ph3 = mean * (g["g3"] * geometry["fast_q3"]
                          + 3 * (g["c3a"] * geometry["fast_q3a"] + g["c3b"] * geometry["fast_q3b"]))
            ph2 = out["fast_var_ph"]
            out["fast_skew_rel"] = np.where(ph2 > 0, (mom["fast_m3"] - ph3) / ph2 ** 1.5, np.nan)
        # the moments and expectations themselves, as trial_maps gives them (a statistics file stores them)
        out.update({k: v for k, v in mom.items() if k != "mean"}, n_valid=stored["n_valid"], fast_m3_ph=ph3,
                   **{f"gain_{k}": np.where(np.isfinite(mean), v, np.nan) for k, v in g.items()})
    if any(k in SVD_MAPS for k in names):
        u, n_bins = _svd_time_courses(stats_file, channel)
        h, w = raw_events.shape[1:]
        sigma8 = _sigma8(stats_file, channel, box, mean, curves)
        dense = np.full((3, h * w), np.nan)
        raw_w = np.full((3, h * w), np.nan)
        if u.shape[1] == 0:
            svd = {k: np.full((h, w), np.nan) for k in SVD_MAPS}
        else:
            if how == "recompute":
                wts = _regression_weights(_bins8(raw_orig + ev), u)  # (pixels, k)
            else:
                with h5py.File(stats_file, "r") as f:
                    w_old = np.swapaxes(np.asarray(f["svd/weight"][channel], np.float64), -1, -2)  # (k, rows, cols)
                r0, r1, c0, c1 = box
                full = np.full((w_old.shape[0], r1 - r0, c1 - c0), np.nan)
                a0, a1 = max(r0, 0), min(r1, w_old.shape[1])
                b0, b1 = max(c0, 0), min(c1, w_old.shape[2])
                if a0 < a1 and b0 < b1:
                    full[:, a0 - r0:a1 - r0, b0 - c0:b1 - c0] = w_old[:, a0:a1, b0:b1]
                bins_e = _bins8(np.where(np.isfinite(raw_events), raw_events, np.nan))
                wts = full.reshape(full.shape[0], -1).T[:, : u.shape[1]] + np.nan_to_num(_regression_weights(bins_e, u))
            raw_w[: wts.shape[1]] = wts.T
            with np.errstate(invalid="ignore", divide="ignore"):
                dense[: wts.shape[1]] = (wts / sigma8.reshape(-1)[:, None]).T
            svd = _svd_from_weight_ph(dense.reshape(3, h, w), n_bins)
        out.update({k: svd[k] for k in SVD_MAPS})
        out.update(svd_weight=raw_w.reshape(3, h, w), svd_weight_ph=dense.reshape(3, h, w), sigma8_ph=sigma8)
    out["mean"] = mean
    return out


def full_svd_maps(stats_file, channel: int, movie: np.ndarray, curves: dict) -> dict:
    """The shared-mode maps of a whole registered movie ``(frames, rows, cols)`` (all of its pixels: the modes
    themselves are estimated again, as registration estimates them; ``trialmaps.shared_modes_from_bins``), with
    the statistics file's geometry terms and the recording's gain curves: ``SVD_MAPS`` and ``svd_weight_ph``
    ``(3, rows, cols)``. The loader's maps keep the original's modes (``injected_maps``); the parity tool's
    ``--svd full`` uses this to see what re-estimated modes change."""
    return _svd_maps_of_blocks(stats_file, channel, (movie[i0:i0 + FIELD_BLOCK]
                                                     for i0 in range(0, movie.shape[0], FIELD_BLOCK)),
                               movie.shape, curves)


def _svd_maps_of_blocks(stats_file, channel: int, blocks: Iterable, shape: Sequence[int], curves: dict) -> dict:
    """``full_svd_maps`` of a movie of ``shape`` ``(frames, rows, cols)`` given as successive blocks of
    ``FIELD_BLOCK`` frames (the last one shorter): only the 8-frame means are kept, an eighth of the movie."""
    from .trialmaps import shared_modes_from_bins, stored_svd_geometry

    n_t, h, w = (int(v) for v in shape)
    nb = n_t // SVD_BIN
    bins = np.full((nb, h * w), np.nan, np.float32)
    cnt = np.zeros((nb, h * w), np.uint8)  # at most SVD_BIN frames each
    n, total, i0 = np.zeros((h, w), np.int64), np.zeros((h, w), np.float64), 0
    for block in blocks:
        b0 = i0 // SVD_BIN  # a block starts at a bin: FIELD_BLOCK is a multiple of SVD_BIN
        k = min(block.shape[0] // SVD_BIN, nb - b0)
        for j in range(-(-block.shape[0] // SVD_BIN)):  # frame by frame: several times faster than reducing the block
            c, s = np.zeros((h, w), np.uint8), np.zeros((h, w), np.float64)
            for frame in block[j * SVD_BIN:(j + 1) * SVD_BIN]:
                fin = np.isfinite(frame)
                c += fin
                s += np.where(fin, frame, np.float32(0))
            n += c
            total += s
            if j < k:  # not the frames after the last whole bin
                cnt[b0 + j] = c.reshape(-1)
                with np.errstate(invalid="ignore", divide="ignore"):
                    bins[b0 + j] = np.where(c >= SVD_BIN_VALID, s / c, np.nan).reshape(-1)
        i0 += block.shape[0]
    if i0 != n_t:
        raise ValueError(f"the blocks hold {i0} frames, the movie {n_t}")
    with np.errstate(invalid="ignore", divide="ignore"):
        mu = np.where(n > 0, total / np.maximum(n, 1), np.nan)
    geo = read_maps(stats_file, ("var_q", "var_qa"), channel)
    g = gains_at(curves, np.nan_to_num(mu))
    g_o = gains_at(curves, np.nan_to_num(read_maps(stats_file, ("mean",), channel)["mean"]))
    svd_geo = stored_svd_geometry(stats_file, channel, g_o)
    out = shared_modes_from_bins(bins, cnt, mu, g, geo, svd_geo)
    out["svd_weight_ph"] = np.stack([out[f"svd_w{j}"] for j in (1, 2, 3)]) * np.sqrt(max(nb, 1))
    return out


# ------------------------------------------------------------------ one injected trial


def _event_engine(fl: Field, layout: dict, inner: Sequence[int], inj: Injection, cfg: InjectConfig,
                  rng: np.random.Generator, model: Optional[PhotonModel], expected: bool) -> tuple:
    """The frame engine at ``inner`` (inside the grid), the raw pixels' sums of the events' drawn photons and,
    with ``expected``, of their expectation (else None), and the raw units per photon; ``(None, None, None, g)``
    where no raster pixel shows. ``FrameEngine.register`` forms frames from the sums, any part of them."""
    eng = FrameEngine(layout, tuple(inner), upstream=(model.reach if model is not None else 0))
    g = inj.raw_per_photon
    if eng.slots.size == 0:  # on the grid, but no raster pixel shows there
        return None, None, None, g
    courses = traces(inj, eng, float(layout["attrs"]["line_period_s"]), cfg)
    unit = cfg.photon_scale if inj.photon_scale is None else inj.photon_scale
    e = expected_counts(eng, inj, courses, unit)
    if cfg.diffuse is not None and len(inj):
        e = _add_diffuse(e, fl, eng, inj, courses * unit, cfg.diffuse, rng.spawn(1)[0])
    del courses
    if cfg.photons == "tool" and not g:
        g = raw_per_photon_of(fl.stats, fl.channel)
    if cfg.photons == "model" and model is None:
        raise ValueError("photons 'model' needs the recording's PhotonModel")
    sums = eng.pixel_sums(draw_photons(e, cfg.photons, rng, g, model, eng.photon_next))
    mean = None
    if expected:  # the expectation of what was drawn (the pulse model's spill into the next sample included)
        mean = eng.pixel_sums(e if cfg.photons == "tool" else model.expected(
            model_rate(e, model), eng.photon_next, background=False).astype(np.float32))
    return eng, sums, mean, g


def _add_diffuse(e: np.ndarray, fl: Field, eng: FrameEngine, inj: Injection, counts: np.ndarray, cfg: DiffuseConfig,
                 rng: np.random.Generator) -> np.ndarray:
    """The expected counts ``e`` with the activity beyond the sources (``virtual.diffuse_part``): the recording's mean
    image is its tissue, ``counts`` ``(sources, lines)`` are the sources' peaks in raw counts."""
    from .virtualdata import fill_missing

    mean = np.maximum(fill_missing(read_maps(fl.stats, ("mean",), fl.channel)["mean"]), 0.0)
    area = eng.tissue_area()
    pad = max(0, -area[0], -area[2], area[1] - mean.shape[0], area[3] - mean.shape[1])
    tissue = np.pad(mean, pad, mode="edge")[area[0] + pad:area[1] + pad, area[2] + pad:area[3] + pad]
    at = np.clip(np.round(inj.positions).astype(int), 0, np.array(mean.shape) - 1)
    level = np.maximum(mean[at[:, 0], at[:, 1]], max(float(np.median(mean[mean > 0])) if (mean > 0).any() else 1.0, 1e-6))
    origin, motion = (area[0], area[2]), eng.line_motion()
    part = diffuse_part(tissue.shape, origin, inj.positions, counts / level[:, None], cfg, rng)
    e += part.of(eng, eng.tissue_series(tissue[None], origin, None, motion), motion)
    return np.maximum(e, 0.0).astype(np.float32)


def render_field(fl: Field, layout: dict, boxes: Sequence[Sequence[int]], inj: Injection, cfg: InjectConfig,
                 rng: np.random.Generator, model: Optional[PhotonModel], shape: Sequence[int], n_ch: int,
                 curves: dict, svd: bool = True, see: Optional[dict] = None) -> tuple:
    """The events drawn over the whole field ``shape`` ``(rows, cols)``: ``render_events``' result cut to each of
    ``boxes``, the recording at each of them and, with ``svd``, the shared-mode maps of the whole injected movie
    (``full_svd_maps``). The field is formed and read ``FIELD_BLOCK`` frames at a time, so that a worker never holds
    a whole field; ``see``: functions that are given each block, ``(first frame, frames (frames, rows, cols))``,
    ``orig`` the recording's and ``inj`` the injected movie's."""
    R, C = (int(v) for v in shape)
    n = int(np.asarray(layout["frames/lines"]).size)
    eng, sums, mean, g = _event_engine(fl, layout, (0, R, 0, C), inj, cfg, rng, model, True)
    evs = []
    for r0, r1, c0, c1 in (tuple(int(v) for v in box) for box in boxes):
        inner = (max(r0, 0), min(r1, R), max(c0, 0), min(c1, C))
        ev = {k: np.full((n, r1 - r0, c1 - c0), np.nan, np.float32) for k in ("frames", "mean_frames")}
        if eng is not None and inner[0] < inner[1] and inner[2] < inner[3]:
            place = (slice(None), slice(inner[0] - r0, inner[1] - r0), slice(inner[2] - c0, inner[3] - c0))
            ev["frames"][place] = eng.register(sums, sub_box=inner)
            ev["mean_frames"][place] = eng.register(mean, sub_box=inner)
        ev["raw_per_photon"] = g
        evs.append(ev)
    del mean
    with h5py.File(fl.movie, "r") as f:
        n_movie = f[next(iter(f.keys()))].shape[0] // n_ch
    raws = [np.full((n_movie, b[1] - b[0], b[3] - b[2]), np.nan, np.float32) for b in boxes]

    see = see or {}
    reached = None if eng is None else eng.reached(sums)  # the events' pixels: a small part of the field

    def blocks():
        for i0 in range(0, n_movie, FIELD_BLOCK):
            i1 = min(i0 + FIELD_BLOCK, n_movie)
            x = _read_box(Path(fl.movie), n_ch, fl.channel, (0, R, 0, C), (R, C), (i0, i1))
            for raw, box in zip(raws, boxes):
                raw[i0:i1] = _crop_frames(x, box)
            if "orig" in see:
                see["orig"](i0, x)
            if eng is not None and i0 < n:  # a layout with fewer frames than the movie: no events in the rest
                f1 = min(i1, n)  # NaN stays NaN where the movie has no data
                eng.add_registered(x[: f1 - i0], sums, reached, (i0, f1))
            if "inj" in see:
                see["inj"](i0, x)
            yield x

    maps = {}
    if svd:
        maps = _svd_maps_of_blocks(fl.stats, fl.channel, blocks(), (n_movie, R, C), curves)
    else:
        for _ in blocks():
            pass
    return evs, raws, maps


def render_events(fl: Field, layout: dict, box: Sequence[int], inj: Injection, cfg: InjectConfig,
                  rng: np.random.Generator, model: Optional[PhotonModel] = None,
                  expected: bool = True) -> dict:
    """The events of ``inj`` on the field's registration at ``box`` (registered-grid rows ``r0:r1``, cols
    ``c0:c1``; it may reach beyond the grid) over the whole trial: ``frames`` (their photons, raw units, NaN where
    the engine forms no frame and beyond the grid), with ``expected`` also ``mean_frames`` (the noiseless
    expectation)."""
    at = layout["attrs"]
    n = int(np.asarray(layout["frames/lines"]).size)
    m = int(at["margin"])
    grid = (int(at["window_rows"]) + 2 * m, int(at["window_cols"]) + 2 * m)
    r0, r1, c0, c1 = (int(v) for v in box)
    inner = (max(r0, 0), min(r1, grid[0]), max(c0, 0), min(c1, grid[1]))
    out = {"frames": np.full((n, r1 - r0, c1 - c0), np.nan, np.float32)}
    if expected:
        out["mean_frames"] = out["frames"].copy()
    if inner[0] >= inner[1] or inner[2] >= inner[3]:
        return out
    eng, sums, mean, g = _event_engine(fl, layout, inner, inj, cfg, rng, model, expected)
    if eng is None:
        return out
    place = (slice(None), slice(inner[0] - r0, inner[1] - r0), slice(inner[2] - c0, inner[3] - c0))
    out["frames"][place] = eng.register(sums)
    if expected:
        out["mean_frames"][place] = eng.register(mean)
    out["raw_per_photon"] = g
    return out


def _crop_frames(a: np.ndarray, box: Sequence[int]) -> np.ndarray:
    """``(frames, rows, cols)`` cut to ``box`` of the grid (NaN beyond it)."""
    r0, r1, c0, c1 = (int(v) for v in box)
    R, C = a.shape[1:]
    out = np.full((a.shape[0], r1 - r0, c1 - c0), np.nan, np.float32)
    a0, a1, b0, b1 = max(r0, 0), min(r1, R), max(c0, 0), min(c1, C)
    if a0 < a1 and b0 < b1:
        out[:, a0 - r0:a1 - r0, b0 - c0:b1 - c0] = a[:, a0:a1, b0:b1]
    return out


def _mean_var(movie: np.ndarray, valid: np.ndarray) -> tuple:
    """Each pixel's mean and variance over its frames with data (``nanmean``, ``nanvar``), NaN at the pixels
    that are not ``valid`` or have no data, without warnings."""
    fin = np.isfinite(movie)
    n = fin.sum(0)
    x = np.where(fin, movie, 0.0).astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = x.sum(0) / n
        var = (x * x).sum(0) / n - mean ** 2
    ok = valid & (n > 0)
    return np.where(ok, mean, np.nan).astype(np.float32), np.where(ok, np.maximum(var, 0.0), np.nan).astype(np.float32)


def motion_reach(layout: dict) -> float:
    """The largest displacement (px, either axis) the registration gives any of the trial's samples: the engine's
    line motion (``FrameEngine.line_motion``, what ``expected_counts`` places the samples by). With online
    compensation that is the frames' motion less each line's own offset, which the frames' motion alone does not
    bound."""
    m = FrameEngine(layout, (0, 1, 0, 1)).line_motion()
    ok = np.isfinite(m).all(1)
    return float(np.abs(m[ok]).max()) if ok.any() else 0.0


def near_box(inj: Injection, box: Sequence[int], reach: float) -> np.ndarray:
    """The sources within ``reach`` px of ``box``: a mask."""
    pos = inj.positions
    if not len(pos):
        return np.zeros(0, bool)
    r0, r1, c0, c1 = box
    return (pos[:, 0] > r0 - reach) & (pos[:, 0] < r1 + reach) & (pos[:, 1] > c0 - reach) & (pos[:, 1] < c1 + reach)


def support_mask(inj: Injection, box: Sequence[int]) -> np.ndarray:
    """The pixels of ``box`` within each footprint's radius plus sqrt(2) px (``giant export-f0-injected``'s
    ``mask/footprint_support``)."""
    r0, r1, c0, c1 = box
    rr, cc = np.mgrid[r0:r1, c0:c1]
    out = np.zeros((r1 - r0, c1 - c0), bool)
    for p, radius in zip(inj.positions, np.broadcast_to(np.asarray(inj.radius_px, np.float64), (len(inj),))):
        reach = radius + math.sqrt(2)
        out |= (rr - p[0]) ** 2 + (cc - p[1]) ** 2 <= reach * reach
    return out


SPOT_JITTER, SPOT_RADIUS = 16, 4.0
"""``GFPInjectDataset``'s spots (px): how far off a spot its windows are centred, and the reach of its loss weight."""


KNOWN_SOURCES = 0.9
"""The share of the injected sources that the fit of the field's shared changes leaves out, as it leaves out a
recording's pixels with signs of activity (``othertrials.quiet``); the others stand for the activity it misses."""


class GFPInjectDataset(Dataset):
    """Windows of GFP fields with events injected by the loader (module docstring); ``per_trial`` consecutive
    items share one rendered trial (``mixdata.MixedWindows`` hands a group to one worker).

    Parameters
    ----------
    fields : sequence of Field
        The original registrations (``find_fields``).
    cfg : data.WindowConfig
        Window size and reach, ``min_valid_fraction``, ``edge_frac``, ``edge_frames``, ``frame_varfac``,
        ``subpixel_features``.
    inject : InjectConfig
    length, seed : int
    per_trial : int
    flip : "rows", "both" or "none"
    map_names : the maps an item carries (``ModelConfig.needed_maps``).
    pairs : also the original window (``pair_*``).
    groups, group_weights : session -> field indices, and the sessions' shares (``data.SessionShares``).
    cache : folder for the fields' summaries (default: none, computed in each worker).
    nan_thresh, rule : the trial's preparation (``registered.load_registered``).
    max_open : fields whose summaries and layouts a worker keeps.
    places : the places of its field that a rendered trial's windows are cut from, in turn: most of a trial's time goes
        into its whole field where that is rendered (``_whole_field``), which several need.
    spots : ``parse_spots``' places, where extraction found false sources or came close to it. ``spot_frac`` of the
        rendered trials of a field with spots are centred near one of them (within ``SPOT_JITTER`` px), and the loss
        within ``SPOT_RADIUS`` px of every spot weighs ``spot_weight`` times as much. A spot counts at every time of
        every trial, not when something was detected there, which would select the frames with bright noise.
    """

    def __init__(self, fields: Sequence[Field], cfg: WindowConfig, inject: Optional[InjectConfig] = None,
                 length: int = 10000, seed: int = 0, per_trial: int = 4, flip: str = "rows",
                 map_names: Sequence[str] = MAPS, pairs: bool = True, groups: Optional[dict] = None,
                 group_weights: Optional[dict] = None, cache: Optional[str] = None, nan_thresh: float = 0.33,
                 rule: str = "focus", max_open: int = 8, through_cuts: bool = False, spots: Optional[dict] = None,
                 spot_frac: float = 0.0, spot_weight: float = 1.0, places: int = 1):
        self.fields = list(fields)
        if not self.fields:
            raise ValueError("no GFP fields")
        if flip not in ("rows", "both", "none"):
            raise ValueError(f"flip must be rows, both or none, not {flip!r}")
        self.cfg, self.inject = cfg, inject or InjectConfig()
        self.length, self.seed, self.per_trial = int(length), int(seed), max(int(per_trial), 1)
        self.flip, self.map_names, self.pairs = flip, tuple(map_names), bool(pairs)
        self.cache = None if cache is None else Path(cache)
        self.nan_thresh, self.rule, self.max_open = float(nan_thresh), rule, int(max_open)
        self.through_cuts, self.places = bool(through_cuts), max(int(places), 1)
        self.spots, self.spot_frac, self.spot_weight = dict(spots or {}), float(spot_frac), float(spot_weight)
        self._own = {(f.session, f.stem) for f in self.fields}  # neighbours across cuts only from these
        names = list(self.inject.designs)
        w = np.array([1.0 if self.inject.design_weights is None else float(self.inject.design_weights.get(k, 0.0))
                      for k in names])
        if not (w >= 0).all() or w.sum() <= 0:
            raise ValueError("design weights must be >= 0, one of them positive")
        self._designs, self._design_p = names, w / w.sum()
        self._shares = None
        if groups is not None:
            self._shares = SessionShares({g: [int(i) for i in m] for g, m in groups.items()}, group_weights)
        self._open: dict = {}
        self._last: tuple = (None, None)
        self._ref_cands: dict = {}
        # sources fixed per session only where the session maps take them (module docstring)
        self._fixed = self.inject.session == "fixed" and any(k.startswith("sess_") for k in self.map_names)

    def __len__(self) -> int:
        return self.length

    def _field(self, i: int) -> tuple:
        if i not in self._open:
            fl = self.fields[i]
            try:
                summ = field_summary(fl, self.nan_thresh, self.rule, self.cache)
                layout = read_layout(fl.layout)
                model = PhotonModel.from_layout(layout, fl.channel) if self.inject.photons == "model" else None
                curves = gain_curves_of(fl.stats, fl.channel)
                stats_mean = np.asarray(summ["stats_mean"])
                cands = candidates(stats_mean, np.asarray(summ["valid"], bool) & np.isfinite(stats_mean), self.inject)
            except (OSError, KeyError, ValueError) as e:  # name the field: the error surfaces in a worker
                raise ValueError(f"GFP field {fl.movie}: {e}") from e
            summ = dict(summ, candidates=cands)
            self._open[i] = (fl, summ, layout, model, curves)
            while self.max_open > 0 and len(self._open) > self.max_open:
                self._open.pop(next(iter(self._open)))
        return self._open[i]

    def draw_injection(self, summ: dict, layout: dict, rng: np.random.Generator, box: Sequence[int],
                       field_: Optional[Field] = None, keep_all: bool = False) -> Injection:
        """A design's sources over the whole field and their events in the trial, kept where they reach the
        box (``keep_all``: every source, for maps of the whole field). With session maps and ``session`` fixed the
        sources are one of the session's ``placements`` for the design, placed on the session's reference grid
        (its first trial's) and moved onto the trial's (the same tissue in every trial of the session); else the
        trial's own."""
        k = int(rng.choice(len(self._designs), p=self._design_p))
        name = self._designs[k]
        d = self.inject.designs[name]
        n_src, sep = int(d.get("n_sources", 60)), float(d.get("min_separation_px", 6.0))
        if self._fixed and field_ is not None:
            variant = int(rng.integers(max(self.inject.placements, 1)))
            cands, shift = self._session_candidates(field_)
            place_rng = np.random.default_rng((self.seed, zlib.crc32(field_.session.encode()), field_.path, k, variant))
            pos = place(cands, n_src, sep, place_rng) + shift  # on the reference grid, then on the trial's
        else:
            place_rng, pos = rng, place(np.asarray(summ["candidates"]), n_src, sep, rng)
        sigma = self.inject.sigma_px  # a source keeps its width through the session, as its place
        if self.inject.sigma_range is not None:
            sigma = place_rng.uniform(*self.inject.sigma_range, pos.shape[0])
        tau = float(d["tau_s"]) if "tau_s" in d else None
        if tau is None and self.inject.tau_range is not None:
            tau = float(rng.uniform(*self.inject.tau_range))
        at = layout["attrs"]
        first = float(at.get("first_line", at["cycle0"] * at["lines_per_cycle"] + 1))
        last = float(at.get("last_line", at["total_lines"]))  # total_lines: the recording's last line
        src, on, sz = draw_events(pos.shape[0], first, last, float(at["line_period_s"]), d, self.inject, rng)
        inj = Injection(positions=pos, scale=np.full(pos.shape[0], 1.0 / self.inject.keep), source=src,
                        onset_line=on, size=sz, sigma_px=sigma, radius_px=self.inject.radius_sigmas * sigma,
                        design=name, tau_s=tau,
                        rise_s=float(d["rise_s"]) if "rise_s" in d else None)
        if keep_all:
            return inj
        # the registration moves a sample by up to its line's motion: sources that can reach the box
        m = max(motion_reach(layout), float(np.abs(np.nan_to_num(np.asarray(layout["frames/motion"], np.float64)))
                                            .max(initial=0.0))) if len(pos) else 0.0
        reach = self.inject.radius + m + 2
        return inj.select(near_box(inj, box, reach))

    def _spots_of(self, i: int) -> np.ndarray:
        """The field's spots on its own grid, (n, 2)."""
        fl = self.fields[i]
        pos = [p for (prefix, path), p in self.spots.items() if fl.session.startswith(prefix) and fl.path == path]
        if not pos:
            return np.zeros((0, 2))
        return np.concatenate(pos) + self._session_candidates(fl)[1]

    def _full_svd(self) -> bool:
        """Whether the shared modes are estimated again on the whole injected field: ``svd`` full and a shared-mode
        map asked for, the trial's or the session's (``sess_svd_w1`` pools the trials' ``svd_w1``)."""
        return self.inject.svd == "full" and any((k[5:] if k.startswith("sess_") else k) in SVD_MAPS
                                                 for k in self.map_names)

    def _whole_field(self) -> bool:
        """Whether a trial's whole field is rendered, not only the window's box: diffuse activity (``InjectConfig.diffuse``)
        reaches the box from sources anywhere in the field."""
        return self._full_svd() or self.cfg.shared_change or self.cfg.field_fit or self.inject.diffuse is not None

    def _shared_field(self, i: int, inj: Injection, rng: np.random.Generator) -> SharedField | fieldfit.FieldFit:
        """The images and weights of the fit of the field's shared changes (``sharedchange``) of field ``i`` with the
        sources of ``inj``, known ones left out as a recording's active pixels are (``KNOWN_SOURCES`` of them)."""
        fl, summ, _, _, _ = self._field(i)
        shape = tuple(int(v) for v in summ["shape"])
        mean = np.where(np.asarray(summ["valid"], bool), np.asarray(summ["mean_image"]), np.nan)
        known = inj.select(rng.random(len(inj.positions)) < KNOWN_SOURCES)
        if self.cfg.field_fit:
            return fieldfit.FieldFit(read_maps(fl.stats, fieldfit.MAPS, fl.channel), mean, support_mask(known, (0, shape[0], 0, shape[1])))
        return SharedField(read_maps(fl.stats, maps_of(self.cfg.shared_images), fl.channel), mean, float(summ["scale"]),
                           support_mask(known, (0, shape[0], 0, shape[1])), kind=self.cfg.shared_images)

    def _others(self, fl: Field, box: Sequence[int], orig: dict, maps_inj: dict, curves: dict,
                expected: np.ndarray) -> dict:
        """The other trials' maps (``orig``) for an injected trial, as if they had such events too: over the photon noise
        of the injected mean. ``others_slow_rel``: their slow variance and that of the events without noise
        (``expected``), not the change of the trial's own map, which holds the products of its noise with the events.
        The modes themselves come from pixels without sources (``othertrials``) and stay; the maps that give them in
        units of the noise get smaller where the events add noise."""
        own = read_maps(fl.stats, ("mean", "slow_q", "slow_qa"), fl.channel, box)
        g = gains_at(curves, np.nan_to_num(own["mean"]))
        before = own["mean"] * (g["g2"] * own["slow_q"] + 2 * g["c2"] * own["slow_qa"])
        with np.errstate(invalid="ignore", divide="ignore"):
            after = np.where(maps_inj["slow_var_ph"] > 0, maps_inj["slow_var_ph"], np.nan)
            out = dict(orig)
            if "others_slow_rel" in orig:
                events = np.nan_to_num(moments(expected)["slow_var"])
                out["others_slow_rel"] = (orig["others_slow_rel"] + 1) * before / after + events / after - 1
            if any(k in orig for k in OTHERS_SVD):  # the noise of an 8-frame mean, whose filter is another one
                less = (_sigma8(fl.stats, fl.channel, box, own["mean"], curves)
                        / _sigma8(fl.stats, fl.channel, box, maps_inj["mean"], curves))
                out.update({k: orig[k] * (less ** 2 if k == "others_svd_var_share" else less) for k in OTHERS_SVD if k in orig})
            return out

    def render_trial(self, i: int, box: Sequence[int], inj: Injection, rng: np.random.Generator) -> dict:
        """``render_trials`` at one box."""
        return self.render_trials(i, [box], inj, rng)[0]

    def render_trials(self, i: int, boxes: Sequence[Sequence[int]], inj: Injection, rng: np.random.Generator) -> list:
        """The original and the injected trial of field ``i`` at each of ``boxes`` (whole trial): prepared movies, maps,
        means and variances. Several need the trial's whole field (``_whole_field``), which is rendered once."""
        fl, summ, layout, model, curves = self._field(i)
        R, C = (int(v) for v in summ["shape"])
        full, shared, svd_full = self._full_svd(), {}, None
        if self._whole_field():  # the whole field's events and movie: the shared modes are estimated again on them,
            # and the changes that the field shares are fitted to them
            sf = (self._shared_field(i, inj, rng.spawn(1)[0]) if self.cfg.shared_change or self.cfg.field_fit
                  else None)
            gone = np.asarray(summ["discard"], bool)
            sums = {} if sf is None else {k: sf.summing(len(gone), gone) for k in ("inj",) + ("orig",) * self.pairs}
            evs, raws, svd_full = render_field(fl, layout, boxes, inj, self.inject, rng, model, (R, C), int(summ["n_ch"]),
                                               curves, svd=full, see={k: v.add for k, v in sums.items()})
            shared = {{"inj": "", "orig": "pair_"}[k]: (sf,) + v.done() for k, v in sums.items()}
            if self.cfg.field_fit:
                shared = {k: fieldfit.Fits(*v) for k, v in shared.items()}
        elif len(boxes) > 1:
            raise ValueError("several boxes of a GFP trial need its whole field")
        else:
            evs = [render_events(fl, layout, boxes[0], inj, self.inject, rng, model)]
            raws = [_read_box(Path(fl.movie), int(summ["n_ch"]), fl.channel, boxes[0], (R, C))]
        out = []
        for box in boxes:
            out.append(self._at_box(i, box, inj, evs.pop(0), raws.pop(0), svd_full if full else None))
            out[-1]["shared"] = shared
        return out

    def _at_box(self, i: int, box: Sequence[int], inj: Injection, ev: dict, raw: np.ndarray, svd_full: Optional[dict]) -> dict:
        """What ``render_trials`` gives of one box: ``ev`` the events and ``raw`` the recording there, ``svd_full`` the
        shared-mode maps of the whole injected field, where they are estimated again."""
        fl, summ, layout, model, curves = self._field(i)
        R, C = (int(v) for v in summ["shape"])
        names, full = tuple(self.map_names), svd_full is not None
        n = raw.shape[0]
        events, expected = ev["frames"][:n], ev["mean_frames"][:n]
        if events.shape[0] < n:  # a layout with fewer frames than the movie: no events in the rest
            pad = np.zeros((n - events.shape[0],) + events.shape[1:], np.float32)
            events, expected = np.concatenate([events, pad]), np.concatenate([expected, pad])
        events = np.where(np.isfinite(raw), np.nan_to_num(events), np.nan).astype(np.float32)
        sess = [k for k in names if k.startswith("sess_")]
        trial_names = tuple(dict.fromkeys([k for k in names if not (k.startswith("sess_") or is_others(k))]
                                          + [k[5:] for k in sess if k != "sess_mean"]))
        if full:  # the shared-mode maps come from the whole field (below)
            trial_names = tuple(k for k in trial_names if k not in SVD_MAPS)
        maps_inj = injected_maps(fl.stats, fl.channel, box, trial_names, curves,
                                 raw if self.inject.maps == "recompute" else None, events, self.inject.maps)
        if full:
            maps_inj.update({k: _crop_frames(svd_full[k][None], box)[0] for k in SVD_MAPS})
        maps_orig = read_maps(fl.stats, names, fl.channel, box) if names else {}
        if any(is_others(k) for k in names):  # the other trials of the recording have sources in the same places
            maps_inj.update(self._others(fl, box, {k: maps_orig[k] for k in names if is_others(k)}, maps_inj, curves,
                                         np.where(np.isfinite(raw), np.nan_to_num(expected), np.nan)))
        if sess:
            maps_inj.update(self.session_change(fl, box, sess, maps_inj, maps_orig))

        def crop(a, fill=np.nan):
            out = np.full((box[1] - box[0], box[3] - box[2]), fill, dtype=a.dtype if fill is not np.nan else np.float32)
            a0, a1, b0, b1 = max(box[0], 0), min(box[1], R), max(box[2], 0), min(box[3], C)
            if a0 < a1 and b0 < b1:
                out[a0 - box[0]:a1 - box[0], b0 - box[2]:b1 - box[2]] = a[a0:a1, b0:b1]
            return out

        valid = crop(np.asarray(summ["valid"]), False).astype(bool)
        discard = np.asarray(summ["discard"], bool)[:n]
        orig = raw.copy()
        orig[discard] = np.nan
        orig[:, ~valid] = np.nan
        injm = orig + events
        keep = ~discard
        mean_i, var_i = _mean_var(injm[keep], valid)
        act, _ = _mean_var(np.where(np.isfinite(injm), np.nan_to_num(expected), np.nan)[keep], valid)
        fvf = self._frame_varfac(fl, summ, box, valid, discard, n) if self.cfg.frame_varfac else None
        ext = self._through_cuts(fl, box, valid) if self.through_cuts else {}
        return {"orig": orig, "inj": injm, "maps_inj": maps_inj, "maps_orig": maps_orig, "valid": valid,
                "frame_varfac": fvf, "ext": ext, "box": tuple(box),
                "mean_inj": mean_i, "var_inj": var_i, "mean_orig": crop(np.asarray(summ["mean_image"])),
                "var_orig": crop(np.asarray(summ["var_map"])), "mean_act": act,
                "support": support_mask(inj, box) & valid, "labeled": crop(labeled(np.asarray(summ["stats_mean"])), False)
                .astype(bool) & valid, "varfac": crop(np.asarray(summ["varfac"]), 0.0) / np.float32(summ["varfac_ref"]),
                "subpixel": np.asarray(summ["subpixel"], np.float32)[:n], "scale": float(summ["scale"]),
                "gain": float(summ["gain"]), "n": n, "injection": inj}

    def _session_candidates(self, fl: Field) -> tuple:
        """Where a session's fixed sources may go, on its reference grid (the first trial's statistics file:
        labeled pixels with data in most frames), and the shift that moves a reference-grid position onto this
        trial's grid (``sessionmaps.pooled``'s)."""
        from .sessionmaps import pooled, siblings

        files = siblings(fl.stats)
        key = (str(files[0]), int(fl.channel))  # the reference's tissue in this field's channel
        if key not in self._ref_cands:
            ref = read_maps(files[0], ("mean", "n_valid"), fl.channel)
            nv = np.nan_to_num(ref["n_valid"])
            valid = np.isfinite(ref["mean"]) & (nv >= (1 - self.nan_thresh) * max(float(nv.max()), 1.0))
            self._ref_cands[key] = candidates(ref["mean"], valid, self.inject)
        shifts = pooled(files, ("mean",), fl.channel)["shifts"]
        s = next((v for k, v in shifts.items() if Path(k).resolve() == Path(fl.stats).resolve()), np.zeros(2))
        return self._ref_cands[key], np.asarray(s, np.float64)

    def session_change(self, fl: Field, box: Sequence[int], sess: Sequence[str], maps_inj: dict,
                       maps_orig: dict) -> dict:
        """The injected session maps ``sess``: the original's plus the change of the rendered trial's maps (all of
        it with ``session`` fixed; with cumulant this trial's share of the session's pooled frames at each pixel,
        its valid frames over those pooled into that map, which leave out the trials where the map has no value;
        module docstring)."""
        from .sessionmaps import SQUARED, SUMMED, session_maps
        from .trialmaps import _crop_box

        share = {k: 1.0 for k in sess}
        if self.inject.session == "cumulant":
            nv = np.nan_to_num(read_maps(fl.stats, ("n_valid",), fl.channel, box)["n_valid"])
            pooled_frames = session_maps(fl.stats, [k for k in sess if k[5:] not in SUMMED], fl.channel, weights=True)
            for k, den in pooled_frames.items():
                den = np.nan_to_num(_crop_box(den, box))
                with np.errstate(invalid="ignore", divide="ignore"):
                    share[k] = np.clip(np.where(den > 0, nv / den, 0.0), 0.0, 1.0)
        own = read_maps(fl.stats, tuple(dict.fromkeys(["mean"] + [k[5:] for k in sess if k != "sess_mean"])),
                        fl.channel, box)
        out = {}
        for k in sess:
            base = k[5:]
            if base in SUMMED:
                out[k] = maps_orig[k]
                continue
            d = np.nan_to_num(np.asarray(maps_inj[base], np.float64) - own[base])
            if base in SQUARED:
                d = np.nan_to_num(np.asarray(maps_inj[base], np.float64) ** 2 - own[base] ** 2)
                out[k] = np.sqrt(np.maximum(maps_orig[k] ** 2 + share[k] * d, 0.0))
            else:
                out[k] = maps_orig[k] + share[k] * d
        return out

    def _through_cuts(self, fl: Field, box: Sequence[int], valid: np.ndarray) -> dict:
        """The neighbouring trials' original frames next to the cuts (``cuts``), on the trial's grid at ``box``:
        ``{"before"|"after": {"movie": (frames, rows, cols), "subpixel": (frames, 2)}}``; empty at real trial
        boundaries or without a trial table."""
        from scipy import ndimage

        from .cuts import context_frames, neighbours

        if not fl.table:
            return {}
        moco = Path(fl.movie).parent
        out = {}
        # a window's output may start up to ceil(out_frames / 2) (or edge_frames) before the trial or end as far past
        # it, and its input runs t_reach further: the neighbour frames that keep such a window free of padding
        c = self.cfg
        n_ext = int(c.t_reach) + max((int(c.out_frames) + 1) // 2, int(c.edge_frames) if c.edge_frac > 0 else 0)
        for nb in neighbours(moco, fl.stem, fl.table):
            if (fl.session, nb.stem) not in self._own:  # a trial of another split (held out, say): not read
                continue
            other = Field(str(moco / f"{nb.stem}{MOVIE_SUFFIX}"), str(moco / f"{nb.stem}_ALIGNMENTDATA.h5"),
                          str(moco / f"{nb.stem}_REGSTATS-80Hz.h5"), fl.layout, fl.session, 0, fl.path, fl.channel)
            summ = field_summary(other, self.nan_thresh, self.rule, self.cache)
            R, C = (int(v) for v in summ["shape"])
            total = len(summ["discard"])
            idx = context_frames(nb, other.adata, total, n_ext)  # contiguous, next to the cut
            if not idx.size:
                continue
            first, k = int(idx[0]), int(idx.size)
            pad = int(np.ceil(np.abs(nb.shift).max())) + 2
            big = (box[0] - pad, box[1] + pad, box[2] - pad, box[3] + pad)
            raw = _read_box(Path(other.movie), int(summ["n_ch"]), fl.channel, big, (R, C), frames=(first, first + k))
            raw[np.asarray(summ["discard"], bool)[first:first + k]] = np.nan
            frames = np.empty((k, box[1] - box[0], box[3] - box[2]), np.float32)
            for j, f in enumerate(raw):  # onto the trial's grid: out(i) = f(i + shift)
                ok = np.isfinite(f)
                x = ndimage.shift(np.where(ok, f, 0.0), -nb.shift, order=1, mode="constant", cval=0.0)
                w = ndimage.shift(ok.astype(np.float64), -nb.shift, order=1, mode="constant", cval=0.0)
                frames[j] = np.where(w > 1 - 1e-6, x, np.nan)[pad:-pad, pad:-pad]
            frames[:, ~valid] = np.nan
            out[nb.side] = {"movie": frames,
                            "subpixel": np.asarray(summ["subpixel"], np.float32)[first:first + k]}
        return out

    @staticmethod
    def _frame_varfac(fl: Field, summ: dict, box: Sequence[int], valid: np.ndarray, discard: np.ndarray,
                      n: int) -> Optional[np.ndarray]:
        """The alignment file's per-frame variance factor at ``box`` over the trial, as ``registered.prepare_unit``
        gives it at inference (over the trial's median, 0 at invalid pixels, discarded frames and where it has
        none); None where the file has no per-frame factor."""
        with h5py.File(fl.adata, "r") as f:
            ds = f["slap2/varFacDS"] if "slap2/varFacDS" in f else None
            if ds is None or ds.ndim != 3:
                return None
            R, C = (int(v) for v in summ["shape"])
            r0, r1, c0, c1 = (int(v) for v in box)
            a0, a1, b0, b1 = max(r0, 0), min(r1, R), max(c0, 0), min(c1, C)
            out = np.zeros((n, r1 - r0, c1 - c0), np.float32)
            m = min(n, int(ds.shape[0]))
            if a0 < a1 and b0 < b1 and m:
                out[:m, a0 - r0:a1 - r0, b0 - c0:b1 - c0] = np.asarray(ds[:m, b0:b1, a0:a1], np.float32).transpose(0, 2, 1)
        out /= np.float32(summ["varfac_ref"])
        np.nan_to_num(out, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        out[:, ~valid] = 0.0
        out[np.asarray(discard, bool)[:n]] = 0.0
        return out

    def _trial(self, group: int) -> list:
        """The rendered trial that the items of ``group`` share, at each of its places."""
        if self._last[0] == group:
            return self._last[1]
        self._last = (None, None)  # its memory first
        rng = np.random.default_rng((self.seed, group, 0))
        c = self.cfg
        for _ in range(MAX_FIELD_TRIES):  # a field without valid pixels (all discarded, say) gives no window
            i = int(rng.integers(len(self.fields))) if self._shares is None else int(self._shares.draw(rng))
            _, summ, layout, _, _ = self._field(i)
            rows, cols = np.nonzero(np.asarray(summ["valid"]))
            if rows.size and np.isfinite(summ["gain"]):
                break
        else:
            raise ValueError(f"no GFP field with valid pixels in {MAX_FIELD_TRIES} draws (e.g. {self.fields[i].movie})")
        ns = c.out_px + 2 * c.s_reach
        spots = self._spots_of(i) if self.spots else np.zeros((0, 2))
        boxes, more = [], np.random.default_rng((self.seed, group, 3))  # the first place as with one alone
        for g in [rng] + [more] * (self.places - 1):
            k = int(g.integers(rows.size))
            r, col = int(rows[k]), int(cols[k])
            if len(spots) and g.random() < self.spot_frac:
                r, col = (int(round(v)) for v in spots[int(g.integers(len(spots)))]
                          + g.uniform(-SPOT_JITTER, SPOT_JITTER, 2))
            r0, c0 = r - ns // 2, col - ns // 2
            boxes.append((r0, r0 + ns, c0, c0 + ns))
        inj = self.draw_injection(summ, layout, rng, boxes[0], self.fields[i], keep_all=self._whole_field())
        trials = self.render_trials(i, boxes, inj, rng)
        mot = np.asarray(layout["frames/motion"], np.float64)
        for trial, (r0, _, c0, _) in zip(trials, boxes):
            trial.update({k: Lit(trial[k]) for k in ("orig", "inj")})
            trial["steps"] = motion_steps(mot[:, 0], mot[:, 1])[:trial["n"]]
            if len(spots) and self.spot_weight != 1:
                dr, dc = np.arange(ns)[:, None, None] + r0 - spots[:, 0], np.arange(ns)[None, :, None] + c0 - spots[:, 1]
                near = (dr ** 2 + dc ** 2 <= SPOT_RADIUS ** 2).any(2)
                trial["spot_weight"] = np.where(near, np.float32(self.spot_weight), np.float32(1))
        self._last = (group, trials)
        return trials

    def __getitem__(self, idx: int) -> dict:
        c = self.cfg
        tr = self._trial(idx // self.per_trial)[idx % self.per_trial % self.places]
        rng = np.random.default_rng((self.seed, idx, 1))
        nt = c.out_frames + 2 * c.t_reach
        n = tr["n"]
        sl = (slice(c.t_reach, c.t_reach + c.out_frames), slice(c.s_reach, c.s_reach + c.out_px),
              slice(c.s_reach, c.s_reach + c.out_px))
        ext = tr.get("ext") or {}
        before, after = ext.get("before"), ext.get("after")
        nb_ = len(before["movie"]) if before else 0
        na = len(after["movie"]) if after else 0
        for _ in range(20):
            if c.edge_frac > 0 and rng.random() < c.edge_frac:
                e = int(rng.integers(-c.edge_frames, c.edge_frames + 1))
                t0 = e if rng.random() < 0.5 else n - c.out_frames + e
            else:
                t0 = int(rng.integers(-c.out_frames // 2, n - c.out_frames // 2))
            t0 -= c.t_reach
            ts, te = max(t0, 0), min(t0 + nt, n)
            cut = {}
            for k in ("orig", "inj"):
                a = np.full((nt,) + tr[k].shape[1:], np.nan, np.float32)
                if ts < te:
                    a[ts - t0:te - t0] = tr[k][ts:te]
                # across a cut of a continuous recording: the neighbour's frames (without events)
                if nb_ and t0 < 0 and max(t0, -nb_) < min(0, t0 + nt):
                    lo, hi = max(t0, -nb_), min(0, t0 + nt)
                    a[lo - t0:hi - t0] = before["movie"][nb_ + lo:nb_ + hi]
                if na and t0 + nt > n and max(n, t0) < min(n + na, t0 + nt):
                    lo, hi = max(n, t0), min(n + na, t0 + nt)
                    a[lo - t0:hi - t0] = after["movie"][lo - n:hi - n]
                cut[k] = a
            weight = (np.isfinite(cut["inj"]) & np.isfinite(cut["orig"])).astype(np.float32)
            if weight[sl].mean() >= c.min_valid_fraction:
                break
        if c.step_weight > 0:
            weight *= frame_emphasis(tr["steps"], t0, nt, c.step_weight)[:, None, None]
        if "spot_weight" in tr:
            weight *= tr["spot_weight"][None]
        subpixel = np.zeros((nt, 2), np.float32)
        if ts < te:
            subpixel[ts - t0:te - t0] = tr["subpixel"][ts:te]
        if nb_ and t0 < 0 and max(t0, -nb_) < min(0, t0 + nt):
            lo, hi = max(t0, -nb_), min(0, t0 + nt)
            subpixel[lo - t0:hi - t0] = before["subpixel"][nb_ + lo:nb_ + hi]
        if na and t0 + nt > n and max(n, t0) < min(n + na, t0 + nt):
            lo, hi = max(n, t0), min(n + na, t0 + nt)
            subpixel[lo - t0:hi - t0] = after["subpixel"][lo - n:hi - n]
        planes = {"mean_image": tr["mean_inj"], "var_map": tr["var_inj"], "mean_act": tr["mean_act"],
                  "support": tr["support"], "labeled": tr["labeled"], "varfac": tr["varfac"],
                  "pair_mean_image": tr["mean_orig"], "pair_var_map": tr["var_orig"]}
        planes.update({k: np.asarray(tr["maps_inj"][k], np.float32) for k in self.map_names})
        planes.update({f"pair_{k}": np.asarray(tr["maps_orig"][k], np.float32) for k in self.map_names})
        fields = {}  # of the changes that the field shares: not planes alone
        for p, made in tr["shared"].items():
            if c.field_fit:
                fields[p] = made.get(not drops(c.others_drop, (self.seed, idx))).window(tr["box"], t0, nt, np.float16)
                continue
            sf, rhs, gram = made
            fields[p] = sf.window(tr["box"], rhs, gram, t0, nt, alone=sf.slow_of(rhs, gram, depth=False))
        others = [k for k in self.map_names if is_others(k)]
        for p in ("", "pair_"):  # in some windows as in a recording of one trial, both versions alike
            got = drop_others({**fields.get(p, {}), **{k: planes[p + k] for k in others}}, c.others_drop, (self.seed, idx))
            planes.update({p + k: got.pop(k) for k in others})
            if p in fields:
                fields[p] = got
        axes = []
        if self.flip != "none":
            axes = [ax for ax in ((1, 2) if self.flip == "both" else (1,)) if rng.random() < 0.5]
            if axes:
                cut = {k: np.ascontiguousarray(np.flip(v, axes)) for k, v in cut.items()}
                weight = np.ascontiguousarray(np.flip(weight, axes))
                planes = {k: np.ascontiguousarray(np.flip(v, [ax - 1 for ax in axes])) for k, v in planes.items()}
                fields = {p: flip_window(v, axes) for p, v in fields.items()}
        s = np.float32(tr["scale"])
        varfac = planes.pop("varfac")
        if c.frame_varfac:  # the per-frame factor as at inference; without one, the trial's mean in every frame
            if tr["frame_varfac"] is not None:
                plane = varfac
                varfac = np.zeros((nt,) + varfac.shape, np.float32)
                if ts < te:
                    varfac[ts - t0:te - t0] = tr["frame_varfac"][ts:te]
                if self.flip != "none" and axes:
                    varfac = np.ascontiguousarray(np.flip(varfac, axes))
                # the neighbours' frames across a cut: the trial's mean factor where they have data, as
                # registered.extend_through_cuts gives them at inference (plane and window flipped alike)
                for lo, hi in ((t0, min(0, t0 + nt)) if nb_ else (0, 0), (max(n, t0), t0 + nt) if na else (0, 0)):
                    if lo < hi:
                        seg = cut["orig"][lo - t0:hi - t0]
                        varfac[lo - t0:hi - t0] = np.where(np.isfinite(seg), plane[None], 0.0)
            else:
                varfac = np.where(np.isfinite(cut["orig"]), varfac[None], 0.0).astype(np.float32)
        item = {
            "movie": torch.from_numpy(cut["inj"]),
            "varfac": torch.from_numpy(np.asarray(varfac, np.float32)),
            "scale": torch.tensor(s),
            "gain": torch.tensor(np.float32(tr["gain"])),
            "target": torch.from_numpy(np.nan_to_num(cut["orig"] / s).astype(np.float32)),
            "noisy": torch.from_numpy(np.nan_to_num(cut["orig"] / s).astype(np.float32)),
            "weight": torch.from_numpy(weight),
            "support": torch.from_numpy(planes.pop("support").astype(np.uint8)),
            "labeled": torch.from_numpy(planes.pop("labeled").astype(np.uint8)),
        }
        if c.subpixel_features:
            item["subpixel"] = torch.from_numpy(subpixel)
        for k in ("mean_image", "var_map", "mean_act") + self.map_names:
            item[k] = torch.from_numpy(np.asarray(planes[k], np.float32))
        if self.pairs:
            item["pair"] = torch.tensor(np.float32(1.0))
            item["pair_movie"] = torch.from_numpy(cut["orig"])
            for k in ("mean_image", "var_map") + self.map_names:
                item[f"pair_{k}"] = torch.from_numpy(np.asarray(planes[f"pair_{k}"], np.float32))
        for p, v in fields.items():
            item.update({p + k: torch.from_numpy(a) for k, a in v.items()})
        return item


def pair_keys(map_names: Sequence[str]) -> tuple:
    """The fields that carry an item's original window (``GFPInjectDataset`` with ``pairs``)."""
    return ("pair", "pair_movie", "pair_mean_image", "pair_var_map") + tuple(f"pair_{k}" for k in map_names)


def config_record(cfg: InjectConfig) -> dict:
    return asdict(cfg)
