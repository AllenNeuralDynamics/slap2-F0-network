"""Random training windows from exported trials, real or simulated.

A window covers ``out_frames`` frames and ``out_px`` x ``out_px`` pixels where
the loss is computed, plus the model's temporal and spatial reach on every
side, so every output sees real data (or a real trial edge) in its context,
never an artificial window border. Windows may run past the trial's ends,
which teaches the model the trial edges.

Real windows (``sim=None``): the target is the residual movie - activity.
Loss weights (see docs/plan.md): valid pixels and frames only; footprint-
support pixels and unlabeled (off-dendrite) pixels weight 1, and so do
labeled pixels outside every footprint (``w_unfitted``, default 1): GIAnT
fits no activity there, so their target is the movie itself. Runs up to S4
used ``w_unfitted`` 0 ("Labeled pixels outside footprints get full loss" in
docs/plan.md), on the view that their residual still holds activity GIAnT
did not fit; that left every bright pixel in the loss carrying activity. In
a trial without sources (``nSources`` 0, e.g. a GFP control without an
activity sensor) every valid pixel weighs 1 whatever ``w_unfitted`` is.
Frames within ``real_edge_s`` (2 s) of a trial's first or last frame weigh
0: GIAnT's baseline is biased there, and with it the activity and the
target. With ``event_mask`` > 0,
voxels where GIAnT's activity exceeds event_mask times the pixel's activity
RMS over the trial, and ``event_margin`` frames around them, weigh 0: there
the target still holds the part of the events GIAnT did not fit (up to ~20%),
which the context makes predictable (the recordings' stimuli recur every 0.5
and 3 s, well outside the blind spot), so a network rewarded for predicting
it puts activity into the baseline. Simulations teach the baseline during
events, with the true baseline as target.

Masked real windows (``activity_mask``, the user's training notes of
2026-11-28): the target is the movie itself, not movie - activity, and the
samples in the export's ``mask/activity`` (where SILo's source-level fit says
a source may be active: frames above k noise SDs, widened in time, over the
footprint plus a margin; GIAnT-Python ``giant export-f0 --activity-mask``)
weigh 0. The baseline is then learned where the recording shows no activity,
and the noise head sees the variance without events (``noisy`` is the movie
too, with the same weights), instead of a target that holds the part of the
events the fit missed and the fit's own errors. The other real-window weights
(trial edges, fit artifacts, ``w_unfitted``, ``event_mask`` if also given)
apply as before.

GFP recordings with injected events (trial files of kind ``gfp_injected``,
GIAnT-Python ``giant export-f0-injected``): the activity is the injected
events' photons exactly, so movie - activity is the recording itself, noise
included, at every frame. The target and ``noisy`` are always that
recording, whatever ``activity_mask`` says, and every valid sample weighs 1:
the trial-edge exclusion, the fit-artifact pixels, ``w_unfitted`` and
``event_mask`` are GIAnT's and do not apply. Their windows may sit at the
trial's ends (``edge_frac``).

Simulated windows (``sim=SimConfig()``): each item is a new virtual trial
built on a random template (see ``simulate``); the target is the noise-free
baseline, and every valid pixel and frame has weight 1, or ``sim_event_weight``
where the activity exceeds half the pixel's photon-noise SD (and
``event_margin`` frames around): a baseline that follows the activity (the
v6 box models do, when many synapses respond to a stimulus together, which
looks like a frame-wide brightness change) then costs more. The item's gain
is the virtual trial's (``SimConfig.photon_gain`` can raise it), so the
network's gain input and the loss weights see the noise that was simulated.

Activity-subtracted real windows (``subtract_frac``): with this
probability a real window's input is movie - activity too, with the
whole-trial inputs of that residual (its mean and variance maps), so bright
dendrites show their real noise and excess but no fitted events; the target
is unchanged. With ``w_unfitted`` 0, every bright pixel in the loss of a
sensor session carried activity, and a network fine-tuned on them alone
learned to set the baseline of bright dendrites low even without events (v4
run, GFP control).

Trial edges (``edge_frac``): with this probability a window's loss region
starts at the trial's first frame or ends at its last (within
``edge_frames``). Uniformly placed windows put only ~7% of their outputs in the
first or last 64 frames, and the v6 baselines are biased there by 1-4% of the
baseline (simulations against the truth, and real trials).

Mixed windows (``sim`` and ``sim_frac`` < 1): each item is simulated with
probability ``sim_frac`` and real otherwise, so one batch can hold both
(e.g. fine-tuning on real residuals with simulated activity-free regions
as counterexamples to "bright labeled pixels always carry activity").

Registration's maps (``regstats``): with the trials' statistics files
(``regmaps.find_statistics``), every item also carries the trial's
``trialmaps.MAPS`` (``slow_rel``, ``fast_rel``, ``fast_skew_rel``,
``var_ph``) on the window's pixels, as ``virtualdata.VirtualWindowDataset``'s
items do: the maps of the registered movie the window was cut from, NaN
where a pixel has none. They describe the movie with its activity, so
``subtract_frac`` (residual inputs) cannot be combined with them, and the
windows of the older simulator (``sim``) have none (NaN).

Shares per session (``groups``): by default a window's trial is drawn from
all trial files alike, so a session's share of the windows is its share of
the trials (its minutes). With ``groups`` (session -> its trial files) the
session is drawn first, every session alike or by ``group_weights``, and
then one of its trials: each session then has a fixed share of the windows
whatever its length (``SessionShares``). An item's session is drawn once: a
crop that is refused (too little loss weight) is drawn again within the
session, so that the shares hold for the windows returned and not for the
attempts, which would thin out sessions with much masked activity. Only a
session that gives no window in ``SESSION_TRIES`` attempts is given up for
another.

Every item also carries ``noisy`` (movie - activity, for the noise head), the
whole-trial variance map and the trial's gain (``stats``), and the support and
labeled masks for evaluation. ``flip`` flips windows at random: "rows"
(default) up/down only, along the DMD's short axis, the one flip that leaves
the microscope's scan alike; "both" also left/right (v1-v6); "none". Never
rotations: the image is not the same rotated (``model.ModelConfig.hp_shared``).
"""

from __future__ import annotations

import hashlib
import os
import zipfile
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from . import fieldfit
from .diskcache import cache_dir, publish
from .io import TrialFile
from .regmaps import export_maps
from .sharedchange import FIELDS as SHARED_FIELDS
from .sharedchange import FIT_FIELDS
from .sharedchange import SLOW_FRAMES, maps_of
from .sharedchange import N_BASIS, SharedField, dropped, empty_window, flip_window
from .simulate import SimConfig, Template, draw, window
from .trialmaps import MAPS

GFP_INJECTED = "gfp_injected"
"""The ``kind`` attribute of a GFP recording with injected events."""
SESSION_TRIES = 25
"""Crops tried within an item's session before another session is drawn (``groups``)."""


@dataclass
class WindowConfig:
    out_frames: int = 64
    out_px: int = 32
    t_reach: int = 0  # set from the model: gap + 1 + temporal_reach
    s_reach: int = 0  # set from the model: spatial_reach
    # real windows: loss weight of labeled pixels outside every footprint (1 since 2026-11-25; S0-S4 used 0)
    w_unfitted: float = 1.0
    min_valid_fraction: float = 0.05  # of loss pixels
    event_mask: float = 0.0  # real windows: no loss where activity > event_mask x its RMS (0 = off)
    event_margin: int = 8  # frames around those voxels that weigh 0 too
    sim_event_weight: float = 1.0  # simulated windows: loss weight during events (1 = as elsewhere)
    edge_frac: float = 0.0  # share of windows whose loss region starts or ends at a trial edge (+-edge_frames)
    edge_frames: int = 64
    # real windows: no loss within real_edge_s of a trial's first or last frame, where GIAnT's
    # baseline, and so the target movie - activity, is biased (0 = keep the edges)
    real_edge_s: float = 2.0
    # real windows: target = the movie, no loss in the export's mask/activity (instead of movie - activity)
    activity_mask: bool = False
    # with activity_mask: the mask's forward widening after each event frame, in decay constants of the indicator
    # (0: as exported, 2; it can only be raised). iGluSnFR4s needs 3: see docs/plan.md, "Mask widening"
    mask_widen_tau: float = 0.0
    # with activity_mask: how much further the mask, and mask_support's, reach around a source (px; 0: as exported, about
    # 3 px from its centre, where an event still has half of its dF/F: docs/plan.md, "The extent of events")
    mask_widen_px: float = 0.0
    # with activity_mask: also zero real-window loss on footprint_support (sub-threshold events escape mask/activity)
    mask_support: bool = False
    # read 3-D per-frame varfac (nt, nr, nc) instead of trial-mean 2-D varfac (nr, nc)
    frame_varfac: bool = False
    # include subpixel (nt, 2) blur channels in dataset items
    subpixel_features: bool = False
    # loss weight of the frames at sharp motion steps, over 1 (``frame_emphasis``; 0: as the other frames)
    step_weight: float = 0.0
    # the fields of the changes that the whole field shares (``sharedchange.FIELDS``), from the whole field's frames
    shared_change: bool = False
    shared_images: str = "modes"  # the images of that fit (``sharedchange.IMAGES``)
    # the windows' part of the fit that is made before the network (``fieldfit``), from the whole trial and field
    field_fit: bool = False
    # with activity_mask: no loss on the whole field in frames in which many sources are active at once, where quiet
    # pixels brighten too (``TrialFile.synchronous``)
    mask_synchrony: bool = False
    # training windows: the share whose maps from the recording's other trials (``othertrials``) are left out, as in a
    # recording of one trial (``sharedchange.without_others``)
    others_drop: float = 0.0


class SessionShares:
    """Draws a member (a trial file, a template) so that every group (a
    session) has a fixed share of the draws, whatever its number of members.

    Parameters
    ----------
    groups : dict
        Group name -> its members. Empty groups are left out.
    weights : dict, optional
        Group name -> its share (any positive scale; a group without an
        entry gets none). Default: every group alike.
    """

    def __init__(self, groups: dict, weights: dict | None = None):
        self.names = [g for g, m in groups.items() if len(m)]
        self.members = [list(groups[g]) for g in self.names]
        w = np.array([1.0 if weights is None else float(weights.get(g, 0.0)) for g in self.names])
        if not self.names or not np.isfinite(w).all() or (w < 0).any() or w.sum() <= 0:
            raise ValueError("the groups need members and non-negative shares, one of them positive")
        self.shares = w / w.sum()
        self._cum = np.cumsum(self.shares)

    def draw_group(self, rng: np.random.Generator) -> int:
        """The index of a group, by the shares."""
        return min(int(np.searchsorted(self._cum, rng.random(), side="right")), len(self.names) - 1)

    def draw_member(self, group: int, rng: np.random.Generator):
        """One of a group's members."""
        m = self.members[group]
        return m[int(rng.integers(len(m)))]

    def draw(self, rng: np.random.Generator):
        """A member: the group by its share, then one of its members."""
        return self.draw_member(self.draw_group(rng), rng)


def _crop(a: np.ndarray, r0: int, nr: int, c0: int, nc: int, fill=np.nan) -> np.ndarray:
    out = np.full((nr, nc), fill, np.float32)
    R, C = a.shape
    rs, re, cs, ce = max(r0, 0), min(r0 + nr, R), max(c0, 0), min(c0 + nc, C)
    if rs < re and cs < ce:
        out[rs - r0: re - r0, cs - c0: ce - c0] = a[rs:re, cs:ce]
    return out


class WindowDataset(Dataset):
    """Each item is a random window from a random trial (real or simulated).

    Each worker keeps at most ``max_open`` trials open, with their simulation
    templates (about 8 MB per trial of a 15 min export), least recently used
    first out; 0 = no limit. Unbounded, 12 workers drawing from S1's 253
    trials ran the 64 GB machine out of memory (exit code 137); reopening a
    trial and rebuilding its template takes about 0.1 s.
    """

    def __init__(self, files, cfg: WindowConfig, stats: dict, length: int = 10000, seed: int = 0,
                 sim: SimConfig | None = None, flip: str | bool = "rows", sim_frac: float = 1.0,
                 subtract_frac: float = 0.0, max_open: int = 32, regstats: dict | None = None,
                 groups: dict | None = None, group_weights: dict | None = None,
                 map_names: tuple[str, ...] = MAPS):
        self.files = [str(f) for f in files]
        self.cfg = cfg
        self.stats = {str(k): v for k, v in stats.items()}
        self.length = length
        self.seed = seed
        self.sim = sim
        self.flip = {True: "both", False: "none"}.get(flip, flip) if isinstance(flip, bool) else flip
        if self.flip not in ("rows", "both", "none"):
            raise ValueError(f"flip must be rows, both or none, not {flip!r}")
        self.sim_frac = sim_frac
        self.subtract_frac = subtract_frac
        if cfg.activity_mask and subtract_frac > 0:
            raise ValueError("activity_mask trains real windows on the movie: subtract_frac (residual inputs) "
                             "does not apply")
        self.max_open = max_open
        self.map_names = tuple(map_names)
        # trial file -> its statistics file's record (regmaps.find_statistics); None: items without the maps
        self.regstats = None if regstats is None else {str(k): v for k, v in regstats.items()}
        if self.regstats is not None:
            if subtract_frac > 0:
                raise ValueError("the registration maps describe the movie with its activity: subtract_frac "
                                 "(residual inputs) does not apply")
            missing = [f for f in self.files if f not in self.regstats]
            if missing:
                raise ValueError(f"{len(missing)} of {len(self.files)} trials have no statistics file, e.g. "
                                 f"{missing[0]}: leave them out or train without the maps")
        self._shares = None  # sessions with fixed shares of the windows (module docstring)
        if groups is not None:
            self._shares = SessionShares({g: [str(f) for f in m] for g, m in groups.items()}, group_weights)
            if sorted(f for m in self._shares.members for f in m) != sorted(self.files):
                raise ValueError("groups must hold every trial file once")
        self._open: OrderedDict[str, TrialFile] = OrderedDict()
        self._tpl: dict[str, Template] = {}
        self._maps: dict[str, dict] = {}
        self._fields: dict[str, SharedField] = {}
        self._slows: dict[str, np.ndarray] = {}
        self._fits: dict[tuple, fieldfit.Change] = {}
        if (cfg.shared_change or cfg.field_fit) and self.regstats is None:
            raise ValueError("shared_change: the fit over the field needs the trials' statistics files (regstats)")

    def __len__(self) -> int:
        return self.length

    def _trial(self, fn: str) -> TrialFile:
        tf = self._open.get(fn)
        if tf is not None:
            self._open.move_to_end(fn)
            return tf
        tf = self._open[fn] = TrialFile(fn)
        while self.max_open > 0 and len(self._open) > self.max_open:
            old, otf = self._open.popitem(last=False)
            self._tpl.pop(old, None)  # a template refers to its trial
            self._maps.pop(old, None)
            self._fields.pop(old, None)
            self._slows.pop(old, None)
            for others in (True, False):
                self._fits.pop((old, others), None)
            otf.close()
        return tf

    def _regmaps(self, fn: str) -> dict:
        """The trial's registration maps on the export's grid (kept while the trial is open)."""
        if fn not in self._maps:
            self._maps[fn] = export_maps(self.regstats[fn], self.map_names)
        return self._maps[fn]

    def _shared(self, fn: str, t0: int, r0: int, c0: int) -> dict:
        """The window's fields of the changes that the field shares (``sharedchange``): the fit's sums at the output
        frames and the few around them, from the whole field's frames as the trial gives them (``TrialFile.read``)."""
        tr, c = self._trial(fn), self.cfg
        nt, ns = c.out_frames + 2 * c.t_reach, c.out_px + 2 * c.s_reach
        if fn not in self._fields:
            mean = np.where(tr.valid, tr.mean_image, np.nan)
            self._fields[fn] = SharedField(export_maps(self.regstats[fn], maps_of(c.shared_images)), mean, tr.scale,
                                           kind=c.shared_images)
        sf = self._fields[fn]
        a, b = max(t0 + c.t_reach - 3, 0), min(t0 + c.t_reach + c.out_frames + 4, tr.n_frames)
        rhs, gram = np.zeros((0, N_BASIS), np.float32), np.zeros((0, N_BASIS, N_BASIS), np.float32)
        if a < b:
            movie = tr._f["movie"][tr.channel, a:b]
            movie[tr.discard[a:b]] = np.nan
            rhs, gram = sf.sums(movie)
        slow = np.split(self._slow(fn)[a:b], 2, 1) if c.shared_images == "depth" and a < b else ()
        return sf.window((r0, r0 + ns, c0, c0 + ns), rhs, gram, t0 - a, nt, *slow)

    def _fit(self, fn: str, others: bool) -> fieldfit.Change:
        """The trial's fit as prediction makes it (``fieldfit``), without the images that come from the other trials
        unless ``others``. Made once, and kept in the shared cache."""
        if (fn, others) in self._fits:
            return self._fits[fn, others]
        tr, d, out, path = self._trial(fn), cache_dir(), None, None
        maps = export_maps(self.regstats[fn], fieldfit.MAPS)
        if d is not None:
            st = os.stat(fn)
            h = hashlib.sha1(repr((fieldfit.VERSION, others or "alone", tr.channel, str(Path(fn).resolve()), st.st_size,
                                   st.st_mtime_ns)).encode())
            for k in fieldfit.MAPS:  # as they are used: some come from the depth images and from the other trials
                h.update(np.ascontiguousarray(maps[k]).tobytes())
            path = d / "fit" / f"{h.hexdigest()[:24]}.npz"
            if path.exists():
                try:
                    out = fieldfit.Change.load(path)
                except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):  # unreadable: made again
                    out = None
        if out is None:
            fit = fieldfit.FieldFit(maps, np.where(tr.valid, tr.mean_image, np.nan))
            sums = fit.summing(tr.n_frames, tr.discard)
            for a in range(0, tr.n_frames, 256):
                sums.add(a, tr._f["movie"][tr.channel, a:a + 256])
            out = fit.solve(sums, others)
            if path is not None:
                publish(path, out.save)
        self._fits[fn, others] = out
        return out

    def _slow(self, fn: str) -> np.ndarray:
        """The field's slow brightness in every frame of a trial as prediction has it (``SharedField.slow`` of all its
        frames), then the same without the depth, ``(frames, 4)``: the window itself reads only its own frames of the
        field. Made once, and kept in the shared cache."""
        if fn not in self._slows:
            path, out = self._slow_file(fn), None
            if path is not None and path.exists():
                try:
                    out = np.load(path)
                except (OSError, ValueError, EOFError):  # unreadable: made again
                    out = None
            if out is None:
                tr, sf, sums = self._trial(fn), self._fields[fn], []
                for a in range(0, tr.n_frames, 256):
                    movie = tr._f["movie"][tr.channel, a:a + 256]
                    movie[tr.discard[a:a + 256]] = np.nan
                    sums.append(sf.sums(movie))
                sums = [np.concatenate(q) for q in zip(*sums)]
                out = np.concatenate([sf.slow(*sums), sf.slow(*sums, depth=False)], 1)
                if path is not None:
                    publish(path, lambda f: np.save(f, out))
            self._slows[fn] = out
        return self._slows[fn]

    def _slow_file(self, fn: str):
        """Where the cache keeps ``_slow`` of a trial: named by the trial and by the images of the fit, which hold all
        that it depends on besides the movie. None without a cache."""
        d = cache_dir()
        if d is None:
            return None
        sf, st = self._fields[fn], os.stat(fn)
        h = hashlib.sha1(repr((str(Path(fn).resolve()), st.st_size, st.st_mtime_ns, self._trial(fn).channel,
                               SLOW_FRAMES)).encode())
        for a in (sf.basis, sf.weight):
            h.update(np.ascontiguousarray(a).tobytes())
        return d / "slow" / f"{h.hexdigest()[:24]}.npy"

    def _template(self, fn: str) -> Template:
        if fn not in self._tpl:
            self._tpl[fn] = Template(self._trial(fn), self.stats[fn])
        return self._tpl[fn]

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        rng = np.random.default_rng((self.seed, idx))
        c = self.cfg
        nt, ns = c.out_frames + 2 * c.t_reach, c.out_px + 2 * c.s_reach
        sl = (slice(c.t_reach, c.t_reach + c.out_frames), slice(c.s_reach, c.s_reach + c.out_px),
              slice(c.s_reach, c.s_reach + c.out_px))
        use_sim = self.sim is not None and (self.sim_frac >= 1 or rng.random() < self.sim_frac)
        use_sub = not use_sim and self.subtract_frac > 0 and rng.random() < self.subtract_frac
        group = None if self._shares is None else self._shares.draw_group(rng)  # the item's session, drawn once
        for attempt in range(50):
            if self._shares is None:
                fn = self.files[rng.integers(len(self.files))]
            else:
                if attempt and attempt % SESSION_TRIES == 0:  # no usable window in this session: another
                    group = self._shares.draw_group(rng)
                fn = self._shares.draw_member(group, rng)
            tr, st = self._trial(fn), self.stats[fn]
            # a GFP recording with injected events: movie - activity is the recording itself
            exact = not use_sim and tr.attrs.get("kind") == GFP_INJECTED
            # windows at the first or last frames of the trial: simulated ones and exact ones (and other
            # real ones only when real windows keep their edges)
            if c.edge_frac > 0 and (use_sim or exact or c.real_edge_s <= 0) and rng.random() < c.edge_frac:
                e = int(rng.integers(-c.edge_frames, c.edge_frames + 1))
                t0 = e if rng.random() < 0.5 else tr.n_frames - c.out_frames + e
            else:
                t0 = int(rng.integers(-c.out_frames // 2, tr.n_frames - c.out_frames // 2))
            vr, vc = np.nonzero(tr.valid)  # centre windows on valid pixels, where the data are
            k = rng.integers(len(vr))
            r0, c0 = int(vr[k]) - c.out_px // 2 - c.s_reach, int(vc[k]) - c.out_px // 2 - c.s_reach
            t0 -= c.t_reach
            gain = float(st["gain"])
            if use_sim:
                tp = self._template(fn)
                w = window(tp, draw(tp, self.sim, rng), t0, nt, r0, ns, c0, ns, rng)
                movie, target, noisy = w["movie"], w["truth"], w["noisy"]
                mean_image, var_map, varfac, mean_act = w["mean_image"], w["var_map"], w["varfac"], w["mean_act"]
                if c.frame_varfac:
                    varfac = np.where(np.isfinite(movie), varfac[None], 0.0).astype(np.float32)
                subpixel = np.zeros((nt, 2), np.float32)
                labeled, support = w["labeled"], w["support"]
                gain = float(w.get("gain", gain))  # the virtual trial's (SimConfig.photon_gain)
                weight = np.isfinite(movie).astype(np.float32)
                if c.sim_event_weight != 1:
                    sd = np.sqrt(np.maximum(gain * np.nan_to_num(mean_image), 1e-6))
                    ev = _dilate_time(w["activity"] > 0.5 * sd[None], c.event_margin)
                    weight *= np.where(ev, np.float32(c.sim_event_weight), np.float32(1.0))
            else:
                masked = c.activity_mask and not exact
                p = tr.read(t0, nt, r0, ns, c0, ns, activity_mask=masked, frame_varfac=c.frame_varfac,
                            mask_widen_tau=c.mask_widen_tau, mask_widen_px=c.mask_widen_px)
                movie, mean_image, varfac = p.movie, p.mean_image, p.varfac
                subpixel = p.subpixel if p.subpixel is not None else np.zeros((nt, 2), np.float32)
                labeled, support = p.labeled, p.support
                # the movie itself where the activity mask leaves the loss; movie - activity otherwise
                target = noisy = p.movie.copy() if masked else p.movie - p.activity
                var_map = np.where(np.isfinite(mean_image), _crop(st["var_movie"], r0, ns, c0, ns), np.nan)
                mean_act = np.where(np.isfinite(mean_image), _crop(st["mean_act"], r0, ns, c0, ns), np.nan)
                if use_sub:  # the residual as input, with its own whole-trial maps; no events left to see
                    unf = st.get("unfit")  # GIAnT fit artifacts: the movie there (their residual is hugely negative)
                    movie = target if unf is None else np.where(_crop(unf.astype(np.float32), r0, ns, c0, ns, 0.0)[None] > 0.5,
                                                                p.movie, target)
                    inside = np.isfinite(mean_image)
                    mean_image = np.where(inside, _crop(st["mean_res"], r0, ns, c0, ns), np.nan)
                    var_map = np.where(inside, _crop(st["var_res"], r0, ns, c0, ns), np.nan)
                    mean_act = np.where(inside, 0.0, np.nan).astype(np.float32)
                weight = np.isfinite(target).astype(np.float32)
                # no sources: no activity; exact: the activity is known everywhere
                w_unf = c.w_unfitted if tr.attrs.get("nSources", 1) and not exact else 1.0
                weight *= np.where(labeled & ~support, w_unf, 1.0).astype(np.float32)[None]
                unfit = None if exact else st.get("unfit")
                if unfit is not None and unfit.any():  # GIAnT fit artifacts (stats.unfit_pixels): no loss
                    weight *= (_crop(unfit.astype(np.float32), r0, ns, c0, ns, 0.0) < 0.5).astype(np.float32)[None]
                if c.real_edge_s > 0 and not exact:  # trial edges: GIAnT's baseline is biased there
                    e = int(round(c.real_edge_s * float(tr.attrs.get("alignHz", 80.0))))
                    tt = t0 + np.arange(nt)  # the trial frame of each window frame
                    weight[(tt < e) | (tt >= tr.n_frames - e)] = 0
                if masked:  # samples a source may be active in: no loss
                    weight *= ~p.activity_mask
                    if c.mask_synchrony:
                        a, b = max(t0, 0), min(t0 + nt, tr.n_frames)
                        if a < b:
                            weight[a - t0:b - t0][tr.synchronous(c.mask_widen_tau)[a:b]] = 0
                    if c.mask_support:
                        near = support if c.mask_widen_px <= 0 else _crop(
                            tr.support_within(c.mask_widen_px).astype(np.float32), r0, ns, c0, ns, 0.0) > 0.5
                        weight *= ~near.astype(bool)[None]
                if c.event_mask > 0 and not exact:
                    rms = np.sqrt(np.maximum(_crop(st["mean_act2"], r0, ns, c0, ns, 0.0), 0))
                    ev = np.nan_to_num(p.activity) > c.event_mask * np.maximum(rms, 1e-6)[None]
                    weight *= ~_dilate_time(ev & (rms > 0)[None], c.event_margin)
            if weight[sl].mean() >= c.min_valid_fraction:
                break
        if c.step_weight > 0 and not use_sim:
            weight = weight * frame_emphasis(tr.steps, t0, nt, c.step_weight)[:, None, None]
        maps = {}
        if self.regstats is not None:
            inside = np.isfinite(mean_image)
            if use_sim:  # the older simulator has no such maps
                maps = {k: np.full((ns, ns), np.nan, np.float32) for k in self.map_names}
            else:
                full = self._regmaps(fn)
                maps = {k: np.where(inside, _crop(full[k], r0, ns, c0, ns), np.nan).astype(np.float32)
                        for k in self.map_names}
        if c.shared_change:
            maps.update(empty_window(ns, ns, nt) if use_sim else self._shared(fn, t0, r0, c0))
        if c.field_fit:
            maps.update(fieldfit.empty_window(ns, ns, nt, np.float16) if use_sim else
                        self._fit(fn, not drops(c.others_drop, (self.seed, idx))).window((r0, r0 + ns, c0, c0 + ns), t0, nt,
                                                                                         np.float16))
        maps = drop_others(maps, c.others_drop, (self.seed, idx))
        if self.flip != "none":
            axes = [ax for ax in ((1, 2) if self.flip == "both" else (1,)) if rng.random() < 0.5]
            if axes:
                f3 = lambda a: np.ascontiguousarray(np.flip(a, axes))  # noqa: E731
                f2 = lambda a: np.ascontiguousarray(np.flip(a, [ax - 1 for ax in axes]))  # noqa: E731
                movie, target, noisy, weight = f3(movie), f3(target), f3(noisy), f3(weight)
                varfac = f3(varfac) if varfac.ndim == 3 else f2(varfac)
                mean_image, var_map, mean_act, labeled, support = (
                    f2(a) for a in (mean_image, var_map, mean_act, labeled, support))
                maps = {k: v if k in SHARED_FIELDS + FIT_FIELDS else f2(v) for k, v in flip_window(maps, axes).items()}
        s = np.float32(tr.scale)
        out = {
            **{k: torch.from_numpy(v) for k, v in maps.items()},
            "movie": torch.from_numpy(movie.astype(np.float32)),
            "mean_image": torch.from_numpy(mean_image.astype(np.float32)),
            "varfac": torch.from_numpy(varfac.astype(np.float32)),
            "var_map": torch.from_numpy(var_map.astype(np.float32)),
            "mean_act": torch.from_numpy(mean_act.astype(np.float32)),
            "scale": torch.tensor(s),
            "gain": torch.tensor(np.float32(gain)),
            "target": torch.from_numpy(np.nan_to_num(target / s).astype(np.float32)),
            "noisy": torch.from_numpy(np.nan_to_num(noisy / s).astype(np.float32)),
            "weight": torch.from_numpy(weight * np.isfinite(target) * np.isfinite(noisy)),
            "support": torch.from_numpy(support.astype(np.uint8)),
            "labeled": torch.from_numpy(labeled.astype(np.uint8)),
        }
        if c.subpixel_features:
            out["subpixel"] = torch.from_numpy(subpixel.astype(np.float32))
        return out


def drop_others(fields: dict, share: float, seed: tuple) -> dict:
    """``fields`` of a window, in ``share`` of the windows without what the recording's other trials say
    (``sharedchange.without_others``); drawn apart from the window's other draws."""
    return dropped(fields, drops(share, seed))


def drops(share: float, seed: tuple) -> bool:
    """Whether the window of ``seed`` is one of the ``share`` that go without the other trials."""
    return share > 0 and np.random.default_rng(seed + (7,)).random() < share


STEP_PX = (0.3, 0.7)
"""Motion steps (px between frames) at which ``step_weight`` starts and has its full effect. In GFP session 847983
half of the steps are below 0.16 px, 1% above 0.7 px and 0.1% above 1 px."""


class Lit:
    """A movie ``(frames, rows, cols)`` of which only the pixels with data are kept in memory; a slice of frames of it is an
    array, NaN at the others. A tenth of a rendered window's pixels have data where a recording images narrow regions."""

    def __init__(self, movie: np.ndarray):
        self.shape, self.has = movie.shape, np.isfinite(movie).any(0)
        self.values = movie[:, self.has]

    def __getitem__(self, frames: slice) -> np.ndarray:
        part = self.values[frames]
        out = np.full((len(part),) + self.shape[1:], np.nan, self.values.dtype)
        out[:, self.has] = part
        return out


def frame_emphasis(steps: np.ndarray | None, t0: int, nt: int, weight: float) -> np.ndarray:
    """Loss factor of a window's frames t0..t0+nt-1 of a trial: 1, and 1 + ``weight`` where the sample moved by
    ``STEP_PX[1]`` px between frames near it (``io.motion_steps``), up to twice that for larger steps. It depends on
    the motion alone, not on the target, so the weighted loss has the same minimum."""
    out = np.ones(nt, np.float32)
    if weight > 0 and steps is not None:
        a, b = max(t0, 0), min(t0 + nt, len(steps))
        if a < b:
            lo, hi = STEP_PX
            out[a - t0:b - t0] += np.float32(weight) * np.clip((np.asarray(steps[a:b]) - lo) / (hi - lo), 0, 2)
    return out


def _dilate_time(m: np.ndarray, k: int) -> np.ndarray:
    """m (T, ...) bool, true within k frames of a true voxel."""
    if k <= 0 or not m.any():
        return m
    out = m.copy()
    for d in range(1, k + 1):
        out[d:] |= m[:-d]
        out[:-d] |= m[d:]
    return out


def loss_region(cfg: WindowConfig) -> tuple[slice, slice, slice]:
    """Index of the loss region within a window (frames, rows, cols)."""
    return (slice(cfg.t_reach, cfg.t_reach + cfg.out_frames), slice(cfg.s_reach, cfg.s_reach + cfg.out_px),
            slice(cfg.s_reach, cfg.s_reach + cfg.out_px))
