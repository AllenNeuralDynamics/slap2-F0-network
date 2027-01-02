"""Training loop for the blind-spot baseline network.

Three kinds of data (``--data``):
    sim   simulated windows built on real trials as templates, with the true,
          noise-free baseline as the target (``simulate``): pretraining
    real  real windows, with movie - activity as the (noisy) target:
          fine-tuning, usually from a simulation-pretrained checkpoint
          (``--init``)
    mix   each window simulated with probability ``--sim_frac``, else real
Kinds with fixed shares (``--shares``, the next network's training data,
instead of ``--data``): ``real`` (exported sensor trials; with
``--activity_mask`` the loss is masked during activity), ``gfp`` (GFP
recordings with injected events, ``--gfp_root`` or under the root: the
target is the recording itself; the original trials of ``--gfp_holdout``
are a validation set), ``virtual`` (virtual trials rendered from the
training trials' layout and statistics files, ``virtualdata``) and ``gfpinj``
(GFP recordings' original registrations, ``--gfpinj_root``, with events
injected by the loader: ``gfpinject``; the trials of ``--gfpinj_holdout`` are
a validation set of the same kind). Every kind
has its share of each batch's windows (``mixdata.MixedWindows``) and, with
``--session_shares equal``, every session an equal share of its kind's.
``--regstats`` names the folders of registration's statistics files: every
window then carries the trial's maps (``regmaps``), and trials without a
statistics file are left out.

``--silent_trial`` and ``--silent_frac`` make simulated windows partly or
wholly activity-free (``SimConfig``); ``--subtract_frac`` feeds real windows
with movie - activity as the input (``data``); ``--exclude`` keeps sessions (e.g. a
GFP control kept for testing) out of training and validation.

Loss (``_losses``): squared error of the baseline weighted by 1 / photon-
noise variance, which is minimized by the mean (unbiased at any brightness),
plus ``w_var`` times a Gaussian NLL for the noise head around the detached
baseline. With ``--pair_w_mu`` / ``--pair_w_var`` (S9 plan 2a-2b; off by
default) the ``gfpinj`` windows also carry their original window, and the
paired injection-invariance loss (``_pair_losses``) adds, at their loss
pixels, ``pair_w_mu`` times the squared difference of the baseline on the
injected window and on the original (``f(injected) - stopgrad(f(original))``,
weighted by 1 / photon variance as the baseline loss is) and ``pair_w_var``
times the squared difference of the log variances. The original's outputs are
computed without gradients. Both windows hold the same photons of the
recording, so the difference holds no photon noise: the small events' leak
into the baseline, and the variance they add to the noise estimate, become a
strong signal.

Files are split into training and validation by session when there are at
least three sessions (so validation measures generalization to unseen
sessions), otherwise by trial. Every validation evaluates fixed windows from
the held-out files, both real (``real_*``) and simulated (``sim_*``, and
with ``--val_free`` ``free_*``: simulated without any activity, where every
bias is spurious), and from the training files (``tr_*``); see ``evaluate``
for the metrics.

best.pt is chosen on held-out windows of the training data kind (``--select``,
default ``balanced``): the network's 8-frame MSE relative to the mean image's,
averaged over footprint-support and background pixels. The per-frame loss
can't pick checkpoints on real data: photon noise buries the 1-3% that can be
learned (v2 run). The untrained network (step 0, which predicts the mean
image, score 1) is a candidate, so best.pt is never worse than the start.

Validation sessions can be named (``--val_sessions``, and ``--train_sessions``
for the training ones), and the training data capped per session and path
(``--max_train_s``), for data-scaling experiments.

Outputs in --out: config.json, metrics.csv (one row per validation),
last.pt, best.pt, steps/step_<N>.pt with ``--keep_every`` (model only), and
stats/ (cached whole-trial statistics).

Fine-tuning regularizers (docs/plan.md, "Fine-tuning trade-off", 2026-11-21):
``--ema`` validates, selects and saves an exponential moving average of the
weights ("model"; the raw weights go to "model_raw"), which averages out the
checkpoint-to-checkpoint noise; ``--l2sp`` pulls the weights back toward the
``--init`` checkpoint after every step (decoupled, like AdamW's weight decay).
"""

from __future__ import annotations

import argparse
import copy
import csv
import itertools
import json
import math
import os
import re
import shutil
import time
import uuid
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from . import depthimage, diskcache
from .data import GFP_INJECTED, WindowConfig, WindowDataset, loss_region
from .io import TrialFile, _scalar, filter_trials, list_trials
from .losses import gaussian_nll, student_t_nll
from .mixdata import MixedWindows, parse_shares
from .model import (ModelConfig, SlabBlindSpotNet, blind_window_stats, config_from_dict, make_inputs,
                    make_stats_from_maps)
from .regmaps import find_statistics
from .sessionmaps import siblings
from .fieldfit import MAPS as FIT_MAPS
from .sharedchange import FIELDS as SHARED_FIELDS
from .sharedchange import FIT_FIELDS
from .sharedchange import IMAGES as SHARED_IMAGES
from .sharedchange import maps_of as shared_maps_of
from .simulate import SimConfig, excess_summary
from .stats import load_stats
from .trialmaps import read_maps
from .gfpinject import GFPInjectDataset, InjectConfig, field_summary, find_fields, held_out, pair_keys, parse_holdout, parse_spots, read_designs
from .checkpoints import indicator_of, indicator_record
from .virtual import DiffuseConfig, EventConfig, SceneConfig
from .virtualdata import VirtualWindowDataset, attach_event_stats, find_templates

KINDS = ("real", "virtual", "gfp", "gfpinj")
"""The kinds of training windows that ``--shares`` knows, in the order in
which their validation sets are taken for the checkpoint's choice."""
ITEM_KEYS = ("movie", "mean_image", "varfac", "var_map", "mean_act", "scale", "gain", "target", "noisy", "weight",
             "support", "labeled")
"""The fields of a training window (``data.WindowDataset``)."""


class LoaderWait:
    """Time the training loop spends waiting for the data loaders, per log
    interval. ``idle()`` when the loop goes back for the next batch, ``got()``
    when it has it; ``report()`` gives (wait, interval) since the last report
    and starts a new interval. Work between ``got()`` and ``idle()``
    (forward, backward, validation) counts towards the interval only."""

    def __init__(self, clock=time.time):
        self.clock = clock
        self.wait = 0.0
        self.t_log = self.tick = clock()

    def idle(self) -> None:
        self.tick = self.clock()

    def got(self) -> None:
        self.wait += self.clock() - self.tick

    def report(self) -> tuple[float, float]:
        now = self.clock()
        out = (self.wait, now - self.t_log)
        self.wait, self.t_log = 0.0, now
        return out


class StepProfiler:
    """--profile_steps N: profile N optimizer steps (torch.profiler, CPU and
    CUDA) and print the operations with the most self time on the GPU and on
    the CPU, the GPU's busy share of the wall time (the union of its kernels'
    intervals), and torch.compile's counters (frames compiled, graph breaks,
    recompilations). For finding what limits a training step.

    The window opens after step ``start`` has finished (its validation and
    checkpoints included) and closes after step ``start + n``'s optimizer step,
    before that step's validation; ``quiet_start`` picks a start whose window
    holds no validation or checkpoint. ``finish`` closes a window that training
    left open (it ended early or raised) and says so."""

    def __init__(self, n: int, start: int = 20, device: torch.device | str = "cuda"):
        if n < 0:
            raise ValueError(f"--profile_steps must be 0 (off) or positive, not {n}")
        self.n, self.start, self.prof, self.t = n, start, None, 0.0
        self.device = torch.device(device)  # the training device: the one to wait for
        self.acts = [torch.profiler.ProfilerActivity.CPU] + (
            [torch.profiler.ProfilerActivity.CUDA] if self.device.type == "cuda" else [])

    @staticmethod
    def quiet_start(n: int, everies, first: int = 20) -> int:
        """The first start >= first whose window (start, start + n] holds no
        multiple of any of ``everies`` (validation, saving, keeping; 0 = never)."""
        ev = [e for e in everies if e and e > 0]
        if n and ev and n >= min(ev):  # every n consecutive steps would hold a validation or checkpoint
            raise ValueError(f"--profile_steps {n} must be smaller than every enabled interval "
                             f"(--val_every, --save_every, --keep_every: {sorted(ev)})")
        s = first
        while any(k % e == 0 for e in ev for k in range(s + 1, s + n + 1)):
            s += 1
        return s

    def after_step(self, step: int) -> None:
        """At the end of an optimizer step's iteration (after validation and checkpoints)."""
        if self.n and self.prof is None and step == self.start:
            self.prof = torch.profiler.profile(activities=self.acts)
            self.prof.__enter__()
            self.t = time.time()

    def before_val(self, step: int) -> None:
        """Right after an optimizer step, before its validation and checkpoints."""
        if self.prof is not None and step == self.start + self.n:
            self._close(self.n)

    def finish(self, step: int) -> None:
        if self.prof is not None:
            self._close(max(0, step - self.start), incomplete=True)

    def _close(self, steps: int, incomplete: bool = False) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        wall = time.time() - self.t
        prof, self.prof = self.prof, None
        prof.__exit__(None, None, None)
        spans = sorted((e.time_range.start, e.time_range.end) for e in prof.events()
                       if getattr(e, "device_type", None) == torch.autograd.DeviceType.CUDA)
        busy, end = 0.0, float("-inf")  # union of kernel intervals (us)
        for a0, a1 in spans:
            if a1 > end:
                busy += a1 - max(a0, end)
                end = a1
        note = f" (incomplete: {steps} of {self.n} steps)" if incomplete else ""
        print(f"profile of {steps} steps{note}: {wall:.1f} s wall, GPU busy {busy / 1e6:.1f} s "
              f"({100 * busy / 1e6 / max(wall, 1e-9):.0f}%)", flush=True)
        ev = prof.key_averages()
        for key in ("self_cuda_time_total", "self_cpu_time_total"):
            try:
                print(ev.table(sort_by=key, row_limit=20, max_name_column_width=70), flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"profile table by {key}: {e}", flush=True)
        try:
            from torch._dynamo.utils import counters
            print("torch.compile counters: " + json.dumps({k: dict(v) for k, v in counters.items()},
                                                           default=str)[:4000], flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"torch.compile counters: {e}", flush=True)


def averaged_checkpoint(spec: str) -> dict:
    """``evaluate --ckpt name=avg:SPEC;SPEC;...``: the weighted average of
    checkpoints (``average.parse_specs``: path, path=weight or a glob whose
    every match has the glob's weight), made in memory, so soups and WiSE-FT
    interpolations are scored without saving them first. E.g. WiSE-FT 0.5 of
    the soup of fine-tuning steps 800-1700, kept every 100:
    ``avg:FT/steps/step_000000.pt=0.5;FT/steps/step_000[89]00.pt=0.05;FT/steps/step_001[0-7]00.pt=0.05``.
    The model and window settings are the first checkpoint's; all must share
    the model configuration. ``motion_gate_add=A`` among them: ``average``."""
    from .average import averaged, split_specs

    return averaged(split_specs(spec))


def quality_files(files: list[Path], args) -> list[Path]:
    """``io.filter_trials`` with the run's thresholds, reporting what it left out."""
    kept, report = filter_trials(files, getattr(args, "min_peak_r", 0.3), getattr(args, "min_path_trials", 4))
    if report:
        print(f"trial quality: left out {len(files) - len(kept)} of {len(files)} trials:\n  " + "\n  ".join(report),
              flush=True)
    return kept


def session_groups(files: list[Path]) -> dict[str, list[Path]]:
    """Trial files by session label, in the order given."""
    groups: dict[str, list[Path]] = defaultdict(list)
    for f in files:
        with TrialFile(f) as tr:
            groups[str(tr.attrs.get("label", f.parent.parent.name))].append(f)
    return dict(groups)


def real_weights(spec: str, names) -> dict[str, float] | None:
    """``--real_share "START[,START...]=SHARE"``: the shares of the sessions ``names`` in the real kind's training windows,
    as weights for ``data.SessionShares``: the sessions whose label begins with one of the names given have SHARE of the
    windows together, the others the rest, alike within each group. None (every session alike) without the option."""
    if not spec:
        return None
    starts, _, share = spec.rpartition("=")
    starts = tuple(s.strip() for s in starts.split(",") if s.strip())
    try:
        share = float(share)
    except ValueError:
        share = float("nan")
    if not starts or not 0 < share < 1:
        raise SystemExit(f'--real_share {spec!r}: "START[,START...]=SHARE" with a share between 0 and 1')
    names = list(names)
    some = [n for n in names if n.startswith(starts)]
    rest = [n for n in names if n not in some]
    lost = [s for s in starts if not any(n.startswith(s) for n in names)]
    if lost or not rest:
        raise SystemExit(f"--real_share {spec!r}: " + (f"no training session begins with {', '.join(lost)}" if lost else
                                                       "it names every training session"))
    return {**{n: share / len(some) for n in some}, **{n: (1 - share) / len(rest) for n in rest}}


def split_files(files: list[Path], val_fraction: float, seed: int = 0) -> tuple[list[Path], list[Path], str]:
    """Hold out whole sessions if there are at least 3, else whole trials."""
    groups = session_groups(files)
    rng = np.random.default_rng(seed)
    if len(groups) >= 3:
        names = sorted(groups)
        rng.shuffle(names)
        n_val = max(1, round(val_fraction * len(names)))
        val = [f for n in names[:n_val] for f in groups[n]]
        train = [f for n in names[n_val:] for f in groups[n]]
        return train, val, f"by session (validation: {', '.join(sorted(names[:n_val]))})"
    files = sorted(files)
    idx = rng.permutation(len(files))
    n_val = max(1, round(val_fraction * len(files))) if len(files) > 1 else 0
    val = [files[i] for i in idx[:n_val]]
    train = [files[i] for i in idx[n_val:]] or val
    return train, val, f"by trial ({len(groups)} session(s))"


def explicit_split(groups: dict[str, list[Path]], val_sessions: str, train_sessions: str = ""
                   ) -> tuple[list[Path], list[Path], str]:
    """Training and validation files from named sessions (comma-separated):
    validation = val_sessions; training = train_sessions, or all other sessions."""
    val_names = [s for s in val_sessions.split(",") if s]
    train_names = [s for s in train_sessions.split(",") if s] or [s for s in groups if s not in val_names]
    missing = [s for s in val_names + train_names if s not in groups]
    if missing:
        raise SystemExit(f"sessions not found: {', '.join(missing)} (have: {', '.join(sorted(groups))})")
    both = set(val_names) & set(train_names)
    if both:
        raise SystemExit(f"sessions in both training and validation: {', '.join(sorted(both))}")
    val = [f for s in val_names for f in groups[s]]
    train = [f for s in train_names for f in groups[s]]
    return train, val, f"by session (validation: {', '.join(val_names) or 'none'}; training: {', '.join(train_names)})"


def last_trials_split(groups: dict[str, list[Path]], n: int) -> tuple[list[Path], list[Path], str]:
    """Training and validation files from the same sessions (``--val_trials``): the last ``n`` trials of each session
    and path are for validation (all but one where a path has no more than ``n``), the others for training. For an
    indicator with too few recordings to hold whole ones out."""
    train, val = [], []
    for fl in groups.values():
        paths = defaultdict(list)
        for f in fl:
            paths[f.parent].append(f)
        for own in paths.values():
            own = sorted(own)
            k = min(n, len(own) - 1)
            train += own[:len(own) - k]
            val += own[len(own) - k:]
    if not val:
        raise SystemExit("--val_trials: no session and path has two trials")
    return train, val, f"by trial (validation: the last {n} of each session and path of {', '.join(groups)})"


def cap_seconds(files: list[Path], max_s: float, fps: float = 80.0) -> list[Path]:
    """The first trials of each session and path (in file order) up to max_s
    seconds of movie: a trial is kept if the ones before it make less than max_s
    (so the total exceeds max_s by less than one trial). 0 keeps all."""
    if not max_s:
        return list(files)
    used: dict[tuple[str, str], float] = defaultdict(float)
    out = []
    for f in files:
        with TrialFile(f) as tr:
            key = (str(tr.attrs.get("label", f.parent.parent.name)), f.parent.name)
            n = tr.n_frames
        if used[key] < max_s:
            out.append(f)
            used[key] += n / fps
    return out


def seconds_by_session(files: list[Path], fps: float = 80.0) -> dict[str, float]:
    """Movie seconds per session, summed over paths."""
    tot: dict[str, float] = defaultdict(float)
    for f in files:
        with TrialFile(f) as tr:
            tot[str(tr.attrs.get("label", f.parent.parent.name))] += tr.n_frames / fps
    return dict(tot)


def without_noise_stats(files: list[Path], stats: dict) -> list[Path]:
    """Files whose noise statistics are not finite. They come from the
    unlabeled valid pixels; a trial whose labeled mask covers every valid pixel
    (seen once in phase 1, a dim trial) has none, and simulating from it fails."""
    keys = ("gain", "rho_t1", "rho_t2", "rho_r", "rho_c")
    bad = lambda s: not all(np.isfinite(float(s[k])) for k in keys) or float(s["gain"]) <= 0  # noqa: E731
    return [f for f in files if bad(stats[str(f)])]


def add_mask_widen_argument(p) -> None:
    p.add_argument("--mask_widen_tau", type=float, default=0.0,
                   help="with --activity_mask: widen the export's mask forward to this many decay constants of the "
                        "indicator after each event frame (0: as exported, 2 constants; the mask's 6 shared frames "
                        "come on top). iGluSnFR4f: leave at 0; iGluSnFR4s: 3")


def check_activity_masks(files: list[Path], widen_tau: float = 0.0) -> str:
    """Refuse training files without ``mask/activity`` (``--activity_mask``); return a note on masks written
    before GIAnT-Python#77 (no ``activityMaskTauSeconds``: widened by channel 2's tau2, 0.15 s, not the
    activity channel's decay), which are used as they are. ``widen_tau`` (``--mask_widen_tau``) needs masks that say
    how they were widened, by no more than it."""
    import h5py

    missing, old, taus, narrow = [], 0, set(), []
    for f in files:
        with h5py.File(f, "r") as h:
            if "mask/activity" not in h:
                missing.append(str(f))
            elif "activityMaskTauSeconds" in h.attrs:
                taus.add(round(float(np.asarray(h.attrs["activityMaskTauSeconds"]).ravel()[0]), 4))
            else:
                old += 1
            if widen_tau and not ("activityMaskTauSeconds" in h.attrs and "activityMaskWidenTau" in h.attrs
                                  and float(np.ravel(h.attrs["activityMaskWidenTau"])[0]) <= widen_tau):
                narrow.append(str(f))
    if missing:
        raise SystemExit(f"--activity_mask: {len(missing)} training file(s) have no mask/activity (export with "
                         f"giant export-f0 --activity-mask), e.g. {missing[0]}")
    if narrow:
        raise SystemExit(f"--mask_widen_tau {widen_tau:g}: {len(narrow)} file(s) whose mask does not say how it was "
                         f"widened, or is wider, e.g. {narrow[0]}")
    note = f"activity masks: {len(files)} training files"
    if old:
        note += f"; {old} written before GIAnT-Python#77 (widened by tau2 = 0.15 s), used as they are"
    if taus:
        note += "; decay constants " + ", ".join(f"{t:g} s" for t in sorted(taus))
    if widen_tau:
        note += f"; widened to {widen_tau:g} decay constants"
    return note


def _folders(text: str) -> list[str]:
    """A comma-separated list of folders."""
    return [d.strip() for d in (text or "").split(",") if d.strip()]


def gfp_original_trials(files) -> dict[str, int]:
    """Trial file -> the recording's trial (``originalTrial``), for the files
    of kind ``gfp_injected``: GFP recordings with injected events."""
    import h5py

    out = {}
    for f in files:
        with h5py.File(f, "r") as h:
            if "kind" in h.attrs and _scalar(h.attrs["kind"]) == GFP_INJECTED:
                out[str(f)] = int(_scalar(h.attrs["originalTrial"] if "originalTrial" in h.attrs else h.attrs["trial"]))
    return out


def _report(what: str, lines: list[str], show: int = 5) -> None:
    for line in lines[:show]:
        print(f"{what}: {line}")
    if len(lines) > show:
        print(f"{what}: ... and {len(lines) - show} more")


def _file_sig(path) -> list[int] | None:
    """Size and mtime_ns of ``path`` for ``--pairing_cache`` validation."""
    try:
        st = Path(path).stat()
        return [int(st.st_size), int(st.st_mtime_ns)]
    except OSError:
        return None


def _sigs_match(sigs: dict, keys) -> bool:
    """Whether every path in ``keys`` has its recorded signature in ``sigs``."""
    return bool(sigs) and all(k in sigs and sigs[k] == _file_sig(k) for k in keys)


def kind_data(args, shares: dict, train_files: list[Path], val_files: list[Path], gfp_files: list[Path],
              gfp_orig: dict, stats: dict, cache) -> dict:
    """What the kinds of ``--shares`` and the maps of ``--regstats`` need
    beyond the sensor trials: the GFP recordings with injected events (their
    trial statistics added to ``stats``; training and held-out files by
    original trial), every trial's statistics-file record
    (``regmaps.find_statistics``; trials without one are left out), and the
    virtual kind's templates (``virtualdata.find_templates``).

    Returns ``train_files``, ``val_files``, ``gfp_train``, ``gfp_val``,
    ``found`` (None without ``--regstats``) and ``templates`` (trial file ->
    template)."""
    roots = _folders(getattr(args, "regstats", ""))
    gfp_train, gfp_val = [], []
    if "gfp" in shares:
        new = [f for f in gfp_files if str(f) not in stats]
        if new:
            stats.update(load_stats(new, cache, workers=args.workers, sidecar_dirs=args.sidecars))
        bad = _drop_files(gfp_files, stats)
        hold = {int(t) for t in _folders(getattr(args, "gfp_holdout", ""))}
        gfp_train = [f for f in gfp_files if str(f) not in bad and gfp_orig[str(f)] not in hold]
        gfp_val = [f for f in gfp_files if str(f) not in bad and gfp_orig[str(f)] in hold]
    found, templates = None, {}
    p_cache = Path(args.pairing_cache) if getattr(args, "pairing_cache", "") else None
    saved = json.loads(p_cache.read_text()) if p_cache and p_cache.exists() else {}
    dirty = False
    if roots:
        every = train_files + val_files + gfp_train + gfp_val
        every_keys = [str(f) for f in every]
        t0 = time.time()
        cached_found = saved.get("found", {}) if saved.get("roots") == roots else {}
        stats_sigs = saved.get("stats_sigs", {}) if saved.get("roots") == roots else {}
        valid_s = {k: cached_found[k] for k in every_keys
                   if k in cached_found and _sigs_match(stats_sigs, (k, cached_found[k]["file"]))}
        todo_s = [f for f in every if str(f) not in valid_s]
        if not todo_s:
            found, lines = valid_s, []
            how_s = f"from cache in {time.time() - t0:.1f} s"
        else:
            if saved.get("roots") != roots:
                for k in ("layout_roots", "templates", "template_sigs"):
                    saved.pop(k, None)
            new_s, lines = find_statistics(todo_s, roots, workers=args.workers)
            found = {k: (valid_s[k] if k in valid_s else new_s[k])
                     for k in every_keys if k in valid_s or k in new_s}
            sigs = {k: _file_sig(k) for k in found}
            sigs.update({rec["file"]: _file_sig(rec["file"]) for rec in found.values()})
            saved.update(roots=roots, found=found, stats_sigs=sigs)
            dirty = True
            how_s = (f"from cache ({len(todo_s)} retried) in {time.time() - t0:.1f} s" if valid_s
                     else f"in {time.time() - t0:.0f} s")
        print(f"registration's statistics files for {len(found)} of {len(every)} trials"
              + (f"; the other {len(lines)} are left out" if lines else ""), flush=True)
        _report("no maps", lines)
        print(f"statistics files paired {how_s}", flush=True)
        train_files, val_files, gfp_train, gfp_val = ([f for f in fl if str(f) in found]
                                                      for fl in (train_files, val_files, gfp_train, gfp_val))
    if "gfp" in shares and not gfp_train:
        raise SystemExit("--shares gfp: no GFP recording with injected events to train on (--gfp_root, "
                         "--gfp_holdout" + (", --regstats" if roots else "") + ")")
    if "virtual" in shares:
        if found is None:
            raise SystemExit("--shares virtual: virtual trials are rendered from registration's statistics files "
                             "(--regstats) and layout files (--layouts)")
        sensor = {str(f): found[str(f)] for f in train_files + val_files}
        l_roots = _folders(getattr(args, "layouts", "")) or roots
        t0 = time.time()
        same_l = saved.get("layout_roots") == l_roots
        cached_tpl = saved.get("templates", {}) if same_l else {}
        tpl_sigs = saved.get("template_sigs", {}) if same_l else {}
        valid_t = {k: cached_tpl[k] for k in sensor
                   if k in cached_tpl and cached_tpl[k][1] == sensor[k]["file"]
                   and _sigs_match(tpl_sigs, (k, cached_tpl[k][0], cached_tpl[k][1]))}
        todo_t = {k: sensor[k] for k in sensor if k not in valid_t}
        if not todo_t:
            raw_tpl, tpl_lines = valid_t, []
            how_t = f"from cache in {time.time() - t0:.1f} s"
        else:
            new_t, tpl_lines = find_templates(todo_t, l_roots, events=False, workers=args.workers)
            raw_tpl = {k: (valid_t[k] if k in valid_t else [new_t[k][0], new_t[k][1], new_t[k][3]])
                       for k in sensor if k in valid_t or k in new_t}
            tsigs = {k: _file_sig(k) for k in raw_tpl}
            for v in raw_tpl.values():
                tsigs[v[0]] = _file_sig(v[0])
                tsigs[v[1]] = _file_sig(v[1])
            saved.update(layout_roots=l_roots, templates=raw_tpl, template_sigs=tsigs)
            dirty = True
            how_t = (f"from cache ({len(todo_t)} retried) in {time.time() - t0:.1f} s" if valid_t
                     else f"in {time.time() - t0:.0f} s")
        templates, ev_lines = attach_event_stats(raw_tpl)
        lines = tpl_lines + ev_lines
        n_train = sum(str(f) in templates for f in train_files)
        quiet = sum(t[2] is None for t in templates.values())
        print(f"virtual trials: templates for {n_train} of {len(train_files)} training trials and "
              f"{len(templates) - n_train} of {len(val_files)} validation trials"
              + (f"; {quiet} without event statistics (no activity)" if quiet else ""), flush=True)
        _report("no template", lines)
        print(f"templates found {how_t}", flush=True)
        if not n_train:
            raise SystemExit("--shares virtual: no training trial has a layout file (--layouts)")
    if p_cache is not None and dirty:
        p_cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = p_cache.with_suffix(".tmp")
        tmp.write_text(json.dumps(saved, indent=1))
        tmp.replace(p_cache)
    if ("real" in shares or not shares) and not train_files:
        raise SystemExit("no training files left")
    return {"train_files": train_files, "val_files": val_files, "gfp_train": gfp_train, "gfp_val": gfp_val,
            "found": found, "templates": templates}


def _statistics_in_use(shares: dict | None, kd: dict | None, found: dict | None, train_files: list,
                       val_files: list) -> list:
    """The statistics files of the trials that this run's windows come from: of the training trials only those of the
    kinds of ``shares`` (None: all of them), and the validation trials."""
    if not found:
        return []
    use = [str(f) for f in val_files]
    if shares is None or "real" in shares:
        use += [str(f) for f in train_files]
    if shares and "gfp" in shares:
        use += [str(f) for f in kd["gfp_train"] + kd["gfp_val"]]
    if shares and "virtual" in shares:
        use += list(kd["templates"])
    return [found[k]["file"] for k in dict.fromkeys(use) if k in found]


def _window_mu_loss(b, mu, region) -> torch.Tensor:
    """The mean loss of each window of a batch (``_losses``' first term per
    window; NaN for a window without loss weight)."""
    sel = (slice(None),) + region
    w = b["weight"][sel]
    se = (w * (b["target"][sel] - mu) ** 2 / _ref_var(b, region)).sum((1, 2, 3))
    n = w.sum((1, 2, 3))
    return torch.where(n > 0, se / n.clamp_min(1e-9), torch.full_like(se, float("nan")))


def _drop_files(files: list[Path], stats: dict) -> set[str]:
    """Print and return the files without finite noise statistics."""
    bad = without_noise_stats(files, stats)
    if bad:
        print(f"left out {len(bad)} trial file(s) without finite noise statistics (no unlabeled valid pixels): "
              + ", ".join(f"{f.parent.parent.name}/{f.parent.name}/{f.name}" for f in bad), flush=True)
    return {str(f) for f in bad}


def _ref_var(b, region):
    """Photon-noise variance at the mean image (scale units), a fixed per-pixel
    weight for the mean loss that does not depend on the model."""
    s = b["scale"].view(-1, 1, 1)
    mi = (b["mean_image"] / s)[(slice(None),) + region[1:]].clamp_min(1e-3)
    gs = (b["gain"] / b["scale"]).view(-1, 1, 1)
    return torch.nan_to_num(gs * mi + 1.0 / s ** 2, nan=1.0).unsqueeze(1)


def _losses(args, b, mu, var, region):
    """Mean loss: squared error against the target weighted by 1 / photon-noise
    variance, which is minimized by the conditional mean, so it is unbiased at
    any brightness (unlike a robust likelihood on skewed low counts). Noise
    loss: Gaussian NLL of movie - activity around the detached mean, so the
    variance head learns the actual spread around the predicted baseline."""
    sel = (slice(None),) + region
    w = b["weight"][sel]
    y, yn = b["target"][sel], b["noisy"][sel]
    mu_loss = (w * (y - mu) ** 2 / _ref_var(b, region)).sum() / w.sum().clamp_min(1.0)
    var_loss = gaussian_nll(yn, mu.detach(), var, w)
    return args.w_mu * mu_loss + args.w_var * var_loss, mu_loss, var_loss


POOL_CLEAN, POOL_NOISY = ("virtual",), ("gfpinj", "gfp")
"""Kinds of windows whose target is known everywhere, for the pooled loss: noise-free, or a movie with its photon
noise."""
NOISE_PX, NOISE_FRAMES = 2, 5
"""How far a photon's noise reaches in a registered movie: the margin that ``pooled_kinds`` leaves. Frames weigh the
samples by exp(-|dt| / frame period), so the noise of frames 4 apart still correlates by 0.10, of frames 6 apart by
0.02, at any raster rate from 29 to 160 Hz; pixels 3 apart by 0.01 or less on GFP (docs/plan.md)."""


def pooled_kinds(size, cfg: ModelConfig) -> tuple:
    """The kinds whose blocks of (frames, pixels) can enter the pooled loss. Where the target has photon noise, no
    prediction in a block may read the noise of another voxel's target in it: it could add that noise to cancel the
    sum, at almost no cost per voxel, and the baseline would follow the noise that a frame's pixels share. So those
    blocks have to lie within the blind spot (box and gap) of each of their voxels; a noise-free target can be summed
    over any block."""
    t, p = size
    hidden = t - 1 <= cfg.gap - NOISE_FRAMES and (not cfg.box or p - 1 <= cfg.box_radius - NOISE_PX)
    return POOL_CLEAN + (POOL_NOISY if hidden or size == (1, 1) else ())


def parse_pooled(spec: str) -> list:
    """``--pooled_loss``: FRAMESxPIXELS=WEIGHT,...: [((frames, pixels), weight)]."""
    out = []
    for part in filter(None, (v.strip() for v in (spec or "").split(","))):
        size, _, weight = part.partition("=")
        try:
            t, p = (int(v) for v in size.split("x"))
            out.append(((t, p), float(weight)))
        except ValueError:
            raise SystemExit(f"--pooled_loss {part!r}: FRAMESxPIXELS=WEIGHT, e.g. 1x48=0.02") from None
        if t < 1 or p < 1 or not out[-1][1] >= 0:
            raise SystemExit(f"--pooled_loss {part!r}: sizes >= 1 and a weight >= 0")
    return out


def _pooled_losses(sizes, b, mu, region, use) -> list:
    """The mean loss on sums: for each (frames, pixels) the squared sum of (target - mean) over blocks of so many
    frames and pixels squared, over its photon-noise variance. An error that many pixels share in a frame, or that
    lasts over an event's length at a source-sized spot, is small at every voxel and large in the sum, as it is in
    an extracted trace. The minimum stays the conditional mean as long as no prediction reads the noise of a target in
    its block (``pooled_kinds``). ``use`` (sizes, B) bool: the windows that count, for each size."""
    sel = (slice(None),) + region
    out = []
    for (t, p), u in zip(sizes, use):
        w = b["weight"][sel] * u.view(-1, 1, 1, 1)
        r, v = (w * (b["target"][sel] - mu))[:, None], (w ** 2 * _ref_var(b, region))[:, None]
        k = (t, p, p)
        n = t * p * p
        num, den, wt = (F.avg_pool3d(a, k) for a in (r, v, w[:, None]))
        out.append((wt * n * num ** 2 / den.clamp_min(1e-9)).sum() / wt.sum().clamp_min(1e-6))
    return out


def pair_batch(b: dict) -> tuple:
    """The original windows of a batch's paired items (``gfpinject`` items with ``pair``): a batch of them with
    the shared fields (variance factor, scale, gain, sub-pixel features, ...) and the original's movie, mean
    image, variance map and maps (``pair_*``), and the items' selection. (None, None) without paired items."""
    if "pair" not in b:
        return None, None
    sel = b["pair"] > 0
    if not bool(sel.any()):
        return None, None
    n = sel.shape[0]
    ob = {k: v[sel] for k, v in b.items()
          if not k.startswith("pair") and torch.is_tensor(v) and v.dim() >= 1 and v.shape[0] == n}
    ob.update({k[len("pair_"):]: v[sel] for k, v in b.items() if k.startswith("pair_")})
    return ob, sel


def _pair_losses(net, b, mu, var, device, amp_dtype, region) -> tuple:
    """The paired injection-invariance loss of a batch (module docstring): (baseline term, log-variance term,
    number of paired items); zeros without paired items. ``mu``, ``var``: the model's outputs on the batch (the
    injected windows) at the loss region. The original windows run without gradients (the stop-gradient)."""
    ob, sel = pair_batch(b)
    if ob is None:
        z = mu.new_zeros(())
        return z, z, 0
    with torch.no_grad():
        ob, mu_o, var_o = _forward(net, ob, device, amp_dtype, region)
    w = b["weight"][(sel,) + region]
    d_mu = (mu[sel] - mu_o) ** 2 / _ref_var(b, region)[sel]  # the item's own baseline-loss weight
    d_lv = (torch.log(var[sel].clamp_min(1e-8)) - torch.log(var_o.clamp_min(1e-8))) ** 2
    n = w.sum().clamp_min(1.0)
    return (w * d_mu).sum() / n, (w * d_lv).sum() / n, int(sel.sum())


def amp_type(args, device) -> torch.dtype | None:
    """Autocast's type (``--amp``), None: float32. auto: bf16 on a GPU that computes in it (Ampere, compute
    capability 8.0, or newer), else fp16, which training scales its loss for. torch.cuda.is_bf16_supported()
    also counts GPUs that only emulate bf16, slowly (Turing, such as the T4)."""
    if device.type != "cuda" or getattr(args, "no_amp", False):
        return None
    kind = getattr(args, "amp", "auto")
    if kind == "auto":
        kind = "bf16" if torch.cuda.get_device_capability(device)[0] >= 8 else "fp16"
    return {"bf16": torch.bfloat16, "fp16": torch.float16}[kind]


def _forward(model, b, device, amp_dtype, region, aux=False):
    """Model outputs on the loss region only (mu, var: (B, frames, rows, cols))."""
    b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
    cfg = getattr(model, "_orig_mod", model).cfg
    x = make_inputs(b["movie"], b["mean_image"], b["varfac"], b["scale"], b["var_map"], b["gain"],
                    varfac_norm=cfg.varfac_norm, frame_varfac=bool(getattr(cfg, "frame_varfac", False)))
    stats = None
    if cfg.stats_width:  # the statistics encoder reads the trial's maps
        need = cfg.needed_maps()
        if any(k not in b for k in need):
            raise SystemExit("this model has a statistics encoder (--stats_width): the windows need the trials' "
                             "maps (--regstats)")
        stats = make_stats_from_maps(b["mean_image"], b["scale"], b["gain"], b, cfg)
    shared = None
    if getattr(cfg, "shared_change", False):
        if any(k not in b for k in SHARED_FIELDS):
            raise SystemExit("this model takes the changes that the field shares (--shared_change): the windows need "
                             "the sums over their field (WindowConfig.shared_change)")
        shared = {k[len("shared_"):]: b[k] for k in SHARED_FIELDS}
    fit = None
    if getattr(cfg, "field_fit", False):
        if any(k not in b for k in FIT_FIELDS):
            raise SystemExit("this model reads the movie without the changes that the field shares (--field_fit): the "
                             "windows need the fit over their field (WindowConfig.field_fit)")
        fit = {k: b[k] for k in FIT_FIELDS}
    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
        out = model(x, b["scale"], b["gain"], region, aux=aux, stats=stats, subpixel=b.get("subpixel"), shared=shared,
                    **({} if fit is None else {"fit": fit}))
    if aux:
        return b, out[0].float(), out[1].float(), out[2]
    return b, out[0].float(), out[1].float()


def fast_model(model: torch.nn.Module, device: torch.device, args) -> torch.nn.Module:
    """The model to call for forward passes on the GPU: cuDNN autotuning (the
    window shape is fixed, so algorithms are timed once per shape; on the L40S
    its default choice made a training step 1.6x slower) and torch.compile
    (1.7x faster training steps and forward passes on the A10G and the L40S;
    docs/plan.md, "GPU machine"). Saving, the optimizer and the config use the
    plain model. Without Triton (e.g. on Windows), or with --no_compile, the
    plain model; compile errors fall back to it."""
    if device.type != "cuda":
        return model
    torch.backends.cudnn.benchmark = not getattr(args, "no_cudnn_benchmark", False)
    if getattr(args, "no_compile", False):
        return model
    import importlib.util
    if importlib.util.find_spec("triton") is None:
        print("torch.compile skipped: Triton is not installed", flush=True)
        return model
    import torch._dynamo as dynamo
    dynamo.config.suppress_errors = True  # fall back to eager on a compile error
    if getattr(args, "compile_log", False):  # why torch.compile recompiles or breaks the graph
        import torch._logging as tlog
        tlog.set_logs(recompiles=True, recompiles_verbose=True, graph_breaks=True)
    return torch.compile(model)


def movmean_t(x: torch.Tensor, w: torch.Tensor, k: int = 8) -> tuple[torch.Tensor, torch.Tensor]:
    """Weighted moving mean over k frames along dim 1 (SiLo's IMs for k = 8);
    returns the mean and the summed weight."""
    T = x.shape[1]
    cs = F.pad((x * w).cumsum(1), (0, 0, 0, 0, 1, 0))
    cw = F.pad(w.cumsum(1), (0, 0, 0, 0, 1, 0))
    lo, hi = k // 2, k - k // 2
    t = torch.arange(T, device=x.device)
    a, b = (t - lo).clamp(0, T), (t + hi).clamp(0, T)
    n = cw[:, b] - cw[:, a]
    return (cs[:, b] - cs[:, a]) / n.clamp_min(1e-9), n


def silo_baseline(movie: torch.Tensor, scale: torch.Tensor, region, smooth: int = 8, window: int = 321) -> torch.Tensor:
    """Today's SiLo localization baseline on the loss region: a moving mean over
    `smooth` frames, then a moving median over `window` frames
    (localizeSources_vIM at 80 Hz: ceil(0.2 s * 80 / 2) and 4 s * 80 + 1),
    NaN-aware, in units of the trial scale. It is not blind: each frame's
    baseline includes that frame and its events."""
    tsl, rsl, csl = region
    half = window // 2
    m = movie[:, :, rsl, csl] / scale.view(-1, 1, 1, 1)
    t0, t1 = tsl.start - half - smooth, tsl.stop + half + smooth
    pad_l, pad_r = max(0, -t0), max(0, t1 - m.shape[1])
    m = F.pad(m.permute(0, 2, 3, 1), (pad_l, pad_r), value=float("nan")).permute(0, 3, 1, 2)
    m = m[:, t0 + pad_l: t1 + pad_l]
    valid = torch.isfinite(m)
    cs = F.pad(torch.where(valid, m, torch.zeros_like(m)).cumsum(1), (0, 0, 0, 0, 1, 0))
    cn = F.pad(valid.float().cumsum(1), (0, 0, 0, 0, 1, 0))
    lo, hi = smooth // 2, smooth - smooth // 2
    idx = torch.arange(lo, m.shape[1] - hi, device=m.device)
    mm = (cs[:, idx + hi] - cs[:, idx - lo]) / (cn[:, idx + hi] - cn[:, idx - lo])  # NaN where no data
    n_out = tsl.stop - tsl.start
    first = half + smooth - lo  # index in mm of the first output frame
    win = mm[:, first - half: first - half + n_out + window - 1].unfold(1, window, 1)  # (B, n_out, H, W, window)
    return torch.nanmedian(win, dim=-1).values


@torch.no_grad()
def evaluate(model, loader, region, device, amp_dtype, args, per_window: list | None = None,
             tot: dict | None = None, finish: bool = True) -> dict[str, float]:
    """Mean loss, noise calibration and baseline errors on fixed windows.

    Baselines compared against the target (the true baseline for simulated
    windows, movie - activity for real ones): the network, the mean image (its
    starting point), the blind window mean (its other built-in reference) and
    today's SiLo baseline (moving median). Two oracles that know the activity,
    as in ``ceiling``: the mean image minus the trial's mean activity (oracle,
    the best constant) and the blind window mean of movie - activity
    (oracle_blind, which also follows drift but is noisier). Errors per frame
    (mse_*) and on
    8-frame averages (mse8_*, what SiLo Z-scores), on all loss pixels and
    split into footprint support, unlabeled background and labeled pixels
    outside every footprint (lab_; in real windows of sensor sessions these
    count only with w_unfitted > 0, the default since 2026-11-25; in trials
    without sources, such as a GFP control, and in simulated windows they
    always count). For real targets
    the photon noise adds the same amount to every MSE; for simulated ones the
    MSE is the baseline error itself. bias_* = mean(target - baseline);
    mean_target per class, so bias / mean_target is the bias as a share of the
    baseline (activity-free simulations of dim sessions: 5-10% at every class).
    sup_leak_*: the slope of (baseline - target) on the activity at support
    pixels, 8-frame means: how much of the activity the baseline follows (0 =
    none; for real windows, whose target still holds the activity GIAnT did
    not fit, this is the leak minus that share).
    Calibration: z = (movie - activity - mu) / sqrt(var) should have mean 0 and
    variance 1; r8 is the variance of 8-frame averages of the residual over
    the mean predicted per-frame variance (the factor that converts the
    network's sigma to SiLo's).

    per_window, if a list, gets one dict per window with its 8-frame squared-
    error sums and weights at support and background pixels (sup_n8,
    sup_se8_<baseline>, bg_n8, bg_se8_<baseline> for net, mean_image, silo
    and oracle), so scores can be bootstrapped over windows.

    loader may be any iterable of batches. With tot (a defaultdict(float)) and
    finish=False the sums accumulate into tot and tot is returned, so windows
    can be scored in chunks; evaluate_totals(tot) turns them into the scores."""
    model.eval()
    sel = (slice(None),) + region
    tot = defaultdict(float) if tot is None else tot
    for b in loader:
        b, m, v, aux = _forward(model, b, device, amp_dtype, region, aux=True)
        y, yn, w = b["target"][sel], b["noisy"][sel], b["weight"][sel]
        s = b["scale"].view(-1, 1, 1)
        mi = (b["mean_image"] / s)[(slice(None),) + region[1:]].unsqueeze(1).expand_as(y)
        silo = silo_baseline(b["movie"], b["scale"], region)
        w = w * torch.isfinite(silo) * torch.isfinite(mi)
        if w.sum() == 0:
            continue
        oracle = torch.nan_to_num(((b["mean_image"] - b["mean_act"]) / s)[(slice(None),) + region[1:]])
        oracle = oracle.unsqueeze(1).expand_as(y)
        wv = (b["weight"] > 0).float()
        cfg = getattr(model, "_orig_mod", model).cfg
        ob, _, ob_n = blind_window_stats(b["noisy"] * wv, wv, cfg.gap, cfg.window_reach)
        ob = torch.where(ob_n[sel] > 0, ob[sel], oracle)
        preds = {"net": m, "mean_image": torch.nan_to_num(mi), "window": aux["window_mean"],
                 "silo": torch.nan_to_num(silo), "oracle": oracle, "oracle_blind": ob}
        sup = b["support"][(slice(None),) + region[1:]].bool().unsqueeze(1)
        bg = ~b["labeled"][(slice(None),) + region[1:]].bool().unsqueeze(1)
        classes = {"": w, "sup_": w * sup, "bg_": w * bg, "lab_": w * (~bg & ~sup)}
        y8, n8 = movmean_t(y, w)
        w8 = w * (n8 >= 4)
        act = torch.nan_to_num(b["movie"][sel] / s.unsqueeze(1) - yn)  # movie - (movie - activity)
        a8, _ = movmean_t(act, w)
        sw8 = (w * sup * w8).float()
        if per_window is not None:
            pw = [dict() for _ in range(y.shape[0])]
            for cname in ("sup_", "bg_"):
                cw8 = (classes[cname] * w8).float()
                for i, val in enumerate(cw8.sum((1, 2, 3)).tolist()):
                    pw[i][f"{cname}n8"] = val
                for pname in ("net", "mean_image", "silo", "oracle"):
                    p8, _ = movmean_t(preds[pname], w)
                    for i, val in enumerate((cw8 * (y8 - p8) ** 2).sum((1, 2, 3)).tolist()):
                        pw[i][f"{cname}se8_{pname}"] = val
            per_window.extend(pw)
        for cname, cw in classes.items():
            n = cw.sum().item()
            if n == 0:
                continue
            tot[cname + "n"] += n
            tot[cname + "target"] += (cw * y).sum().item()  # for bias relative to the class's baseline
            cw8 = cw * w8
            tot[cname + "n8"] += cw8.sum().item()
            for pname, p in preds.items():
                d = y - p
                tot[f"{cname}mse_{pname}"] += (cw * d ** 2).sum().item()
                p8, _ = movmean_t(p, w)
                tot[f"{cname}mse8_{pname}"] += (cw8 * (y8 - p8) ** 2).sum().item()
                tot[f"{cname}bias_{pname}"] += (cw * d).sum().item()
                if cname == "sup_":  # leak: regression of (baseline - target) on the activity
                    e8 = p8 - y8
                    for k, val in (("a", a8), ("aa", a8 * a8), ("e", e8), ("ae", a8 * e8)):
                        tot[f"leak_{k}_{pname}"] += (sw8 * val).sum().item()
                    tot[f"leak_n_{pname}"] += sw8.sum().item()
        n = w.sum().item()
        tot["loss"] += (w * (y - m) ** 2 / _ref_var(b, region)).sum().item()
        tot["var_loss"] += gaussian_nll(yn, m, v, w).item() * n
        z = (yn - m) / v.sqrt()
        tot["z"] += (z * w).sum().item()
        tot["z2"] += (z ** 2 * w).sum().item()
        tot["in2"] += ((z.abs() < 2).float() * w).sum().item()
        r8, _ = movmean_t(yn - m, w)
        tot["r8_num"] += (w8 * r8 ** 2).sum().item()
        tot["r8_den"] += (w8 * v).sum().item()
        tot["mix"] += (w * aux["mix"]).sum().item()
        ob, psel = pair_batch(b)
        if ob is not None:  # paired windows: what the events change in the outputs (gfpinj with pairs)
            with torch.no_grad():
                ob, mu_o, var_o = _forward(model, ob, device, amp_dtype, region)
            pw, ps = w[psel], sup[psel].float()
            dm = m[psel] - mu_o
            tot["pair_n"] += pw.sum().item()
            tot["pair_mu"] += (pw * dm ** 2 / _ref_var(b, region)[psel]).sum().item()
            tot["pair_var"] += (pw * (torch.log(v[psel].clamp_min(1e-8)) - torch.log(var_o.clamp_min(1e-8))) ** 2
                                ).sum().item()
            tot["pair_leak_db"] += (pw * ps * dm).sum().item()  # the baseline's change at the sources
            tot["pair_leak_act"] += (pw * ps * act[psel]).sum().item()  # the injected activity there
            tot["pair_vratio"] += (pw * ps * v[psel] / var_o.clamp_min(1e-12)).sum().item()
            tot["pair_sup_n"] += (pw * ps).sum().item()
    model.train()
    return evaluate_totals(tot) if finish else tot


def evaluate_totals(tot: dict) -> dict[str, float]:
    """Scores from evaluate's accumulated sums."""
    n = max(tot["n"], 1.0)
    out = {"loss": tot["loss"] / n, "var_loss": tot["var_loss"] / n}
    zm = tot["z"] / n
    out.update(z_mean=zm, z_var=tot["z2"] / n - zm ** 2, within_2=tot["in2"] / n,
               r8=tot["r8_num"] / max(tot["r8_den"], 1e-9), mix=tot["mix"] / n)
    for pname in [k[len("leak_n_"):] for k in tot if k.startswith("leak_n_")]:
        nn_ = tot[f"leak_n_{pname}"]
        if nn_ > 0:
            ma, me = tot[f"leak_a_{pname}"] / nn_, tot[f"leak_e_{pname}"] / nn_
            va = tot[f"leak_aa_{pname}"] / nn_ - ma ** 2
            out[f"sup_leak_{pname}"] = (tot[f"leak_ae_{pname}"] / nn_ - ma * me) / va if va > 1e-12 else math.nan
    for k, v in tot.items():
        if "_mse" in k or k.startswith("mse") or "bias_" in k:
            cname = k.split("mse")[0] if "mse" in k else k.split("bias_")[0]
            denom = tot.get(cname + ("n8" if "mse8_" in k else "n"), 0.0)
            out[k] = v / max(denom, 1.0)
    for cname in ("", "sup_", "bg_", "lab_"):  # mean target: bias_* / mean_target is the bias as a share of it
        if tot.get(cname + "n", 0.0) > 0:
            out[f"{cname}mean_target"] = tot[cname + "target"] / tot[cname + "n"]
    if tot.get("pair_n", 0.0) > 0:  # paired windows: the injection-invariance terms, the leak, the noise ratio
        out["pair_mu"] = tot["pair_mu"] / tot["pair_n"]
        out["pair_var"] = tot["pair_var"] / tot["pair_n"]
        if tot.get("pair_sup_n", 0.0) > 0:
            act = tot["pair_leak_act"]
            out["pair_leak"] = tot["pair_leak_db"] / act if abs(act) > 1e-12 else math.nan
            out["pair_vratio"] = tot["pair_vratio"] / tot["pair_sup_n"]
    return out


def selection_score(row: dict, prefix: str, how: str) -> float:
    """Checkpoint score (lower is better) from a validation row: the loss, the
    8-frame MSE relative to the mean image's, or that ratio averaged over
    footprint-support and background pixels (balanced; the overall ratio
    when neither class has pixels)."""
    if how == "loss":
        return row.get(f"{prefix}_loss", math.inf)

    def ratio(c):
        a, b = row.get(f"{prefix}_{c}mse8_net", math.nan), row.get(f"{prefix}_{c}mse8_mean_image", math.nan)
        return a / b if b > 0 and math.isfinite(a) else math.nan

    if how == "balanced":
        r = [x for x in (ratio("sup_"), ratio("bg_")) if math.isfinite(x)]
        if r:
            return float(np.mean(r))
    if how == "balanced_free":  # real support and background, and labeled pixels without activity
        a, b = row.get("free_lab_mse8_net", math.nan), row.get("free_lab_mse8_mean_image", math.nan)
        r = [x for x in (ratio("sup_"), ratio("bg_"), a / b if b > 0 else math.nan) if math.isfinite(x)]
        if r:
            return float(np.mean(r))
    r = ratio("")
    return r if math.isfinite(r) else math.inf


def parse_select_on(spec: str) -> dict[str, float]:
    """--select_on "real" or "real,fast" or "real:1,fast:0.5": validation sets
    and their weights in the checkpoint score."""
    out = {}
    for part in spec.split(","):
        name, _, w = part.strip().partition(":")
        if name:
            out[name] = float(w) if w else 1.0
    return out


def combined_selection(row: dict, per_group: dict, kinds: dict, how: str) -> float:
    """Checkpoint score (lower is better): the weighted mean over the selection
    sets of each set's score. For balanced, a set's score is the mean over
    validation mice of each mouse's balanced ratio (one pooled group: the
    pooled ratio, as before); for the other scores, selection_score on the
    group-averaged row."""
    tot = wsum = 0.0
    for name, w in kinds.items():
        if how == "balanced" and per_group.get(name):
            vals = [v for v in per_group[name].values() if math.isfinite(v)]
            v = float(np.mean(vals)) if vals else math.inf
        else:
            v = selection_score(row, name, how)
        tot, wsum = tot + w * v, wsum + w
    return tot / wsum if wsum > 0 else math.inf


def _pair_of(spec: str, flag: str) -> tuple[float, float]:
    """"lo,hi" with 0 < lo <= hi, both finite."""
    try:
        lo, hi = (float(v) for v in str(spec).split(","))
    except ValueError:
        lo = hi = math.nan
    if not (0 < lo <= hi < math.inf):
        raise SystemExit(f"{flag} {spec!r}: lo,hi with 0 < lo <= hi")
    return lo, hi


def _model_config(args) -> ModelConfig:
    mcfg = ModelConfig(gap=args.gap, width=args.width, spatial_kernel=args.spatial_kernel,
                       downsample=args.downsample, full_res_blocks=args.full_res_blocks,
                       checkpoint=not args.no_checkpoint, window_reach=args.window_reach,
                       max_log_correction=args.max_log_correction)
    if args.temporal_dilations:
        mcfg.temporal_dilations = [int(d) for d in args.temporal_dilations.split(",")]
    if args.spatial_dilations:
        mcfg.spatial_dilations = [int(d) for d in args.spatial_dilations.split(",")]
    mcfg.box_radius, mcfg.hp_width, mcfg.hp_full_res_blocks = args.box_radius, args.hp_width, args.hp_full_res_blocks
    mcfg.varfac_norm = args.varfac_norm
    mcfg.hp_shared = args.hp_shared
    mcfg.motion_features = getattr(args, "motion_features", False)
    mcfg.edge_features = getattr(args, "edge_features", False)
    mcfg.branch_mlp = getattr(args, "branch_mlp", 0)
    mcfg.fuse_blocks = getattr(args, "fuse_blocks", 0)
    mcfg.pointwise_init = getattr(args, "pointwise_init", "rezero")
    mcfg.stats_width = getattr(args, "stats_width", 0)
    mcfg.campbell_features = getattr(args, "campbell_features", False)
    mcfg.count_features = getattr(args, "count_features", False)
    mcfg.svd_features = getattr(args, "svd_features", False)
    mcfg.session_maps = getattr(args, "session_maps", False)
    mcfg.norm_channels = getattr(args, "norm_channels", False)
    mcfg.pool_weights = getattr(args, "pool_weights", 0)
    mcfg.pool_to_arms = getattr(args, "pool_to_arms", False)
    mcfg.mask_branch_inputs = getattr(args, "mask_branch_inputs", False)
    mcfg.hp_mod_in = getattr(args, "hp_mod_in", False)
    mcfg.quiet_pool_weight = getattr(args, "quiet_pool_weight", False)
    mcfg.frame_varfac = getattr(args, "frame_varfac", False)
    mcfg.subpixel_features = getattr(args, "subpixel_features", False)
    mcfg.arm_rate = getattr(args, "arm_rate", 1)
    mcfg.shared_change = getattr(args, "shared_change", False)
    mcfg.shared_images = getattr(args, "shared_images", "modes")
    mcfg.field_fit = getattr(args, "field_fit", False)
    if mcfg.field_fit and getattr(args, "through_cuts", False):
        raise SystemExit("--field_fit: not with --through_cuts (the neighbouring trial's frames come without a fit of their own)")
    mcfg.others_maps = getattr(args, "others_maps", False)
    if args.hp_temporal_dilations:
        mcfg.hp_temporal_dilations = [int(d) for d in args.hp_temporal_dilations.split(",")]
    if args.hp_spatial_dilations:
        mcfg.hp_spatial_dilations = [int(d) for d in args.hp_spatial_dilations.split(",")]
    if args.pool_scales:
        mcfg.pool_scales = [int(d) for d in args.pool_scales.split(",")]
    try:
        return replace(mcfg)  # the checks of the whole configuration, as when a checkpoint is read
    except ValueError as e:
        raise SystemExit(f"the network's options: {e}") from e


def adapt_varfac_input(state: dict, width: int) -> dict:
    """Fold a "window" checkpoint's variance-factor weights (``ModelConfig.
    varfac_norm``) so that a "trial" model starts out computing what it did.

    In most training windows the old input was saturated: +3 at imaged pixels
    and -3 at unimaged ones. The layers that take it are pointwise (the
    branches' input convolutions and the first fusion layer), so its weight w
    moves to the validity flag (6 w, with -3 w in the bias) in the branches,
    and to the bias (3 w; outputs are at imaged pixels) in the fusion layer,
    and the variance-factor weight starts at 0. Exact except on discarded
    frames and in windows that were not saturated."""
    state = dict(state)
    for k in [k for k in state if k.endswith(".inp.weight")]:
        wt, b = state[k].clone(), state[k[:-6] + "bias"].clone()
        w3 = wt[:, 3].clone()
        wt[:, 1] += 6 * w3
        b -= 3 * w3.flatten(1).sum(1)
        wt[:, 3] = 0
        state[k], state[k[:-6] + "bias"] = wt, b
    col = 2 * width + 5  # [past, future, features]: the variance factor is the last feature
    wt, b = state["fuse.0.weight"].clone(), state["fuse.0.bias"].clone()
    b += 3 * wt[:, col].flatten(1).sum(1)
    wt[:, col] = 0
    state["fuse.0.weight"], state["fuse.0.bias"] = wt, b
    return state


def skip_half_plane_blocks(state: dict, cfg: ModelConfig, n: int) -> dict:
    """A checkpoint's weights without the first ``n`` blocks of its half-plane branches (and their modulation)."""
    n_full = min(cfg.hp_full_res_blocks, len(cfg.hp_temporal_dilations))
    if n > n_full:
        raise SystemExit(f"--init_skip_hp {n}: --init has {n_full} full-resolution half-plane blocks")
    out = {}
    for k, v in state.items():
        m = re.match(r"((?:hp|hp_views\.\d+)\.)(full|mod\.layers)\.(\d+)\.(.*)", k)
        if m:
            i = int(m.group(3)) - n
            if i < 0:
                continue
            k = f"{m.group(1)}{m.group(2)}.{i}.{m.group(4)}"
        out[k] = v
    return out


def part_columns(src: list[tuple[str, int]], dst: list[tuple[str, int]], what: str, drop: bool = False
                 ) -> list[tuple[slice, slice]]:
    """(source columns, target columns) of a layer whose input is made of
    named parts (name, count), for each part the source has; the target
    must have each with the same size (``drop``: or not at all)."""
    def offsets(parts):  # name -> (first column, count)
        out, at = {}, 0
        for name, n in parts:
            out[name], at = (at, n), at + n
        return out

    s, d = offsets(src), offsets(dst)
    pairs = []
    for name, (a, n) in s.items():
        if not n:
            continue
        b, m = d[name]
        if drop and not m:
            continue
        if m != n:
            raise SystemExit(f"checkpoint {what} input {name} ({n} channels) does not fit the model's ({m})")
        pairs.append((slice(a, a + n), slice(b, b + n)))
    return pairs


def fusion_columns(src: ModelConfig, dst: ModelConfig, drop: bool = False) -> list[tuple[slice, slice]]:
    """(source columns, target columns) of the first fusion layer for each input
    part (``ModelConfig.fusion_inputs``) the source has; the target must have
    each with the same size."""
    return part_columns(src.fusion_inputs(), dst.fusion_inputs(), "fusion", drop)


def branch_columns(key: str, src: ModelConfig, dst: ModelConfig, drop: bool = False) -> list[tuple[slice, slice]] | None:
    """As ``fusion_columns`` for the first layer of a branch (``key``: its
    weight in the state: past, future, or a half-plane trunk); None for
    other tensors."""
    if key in ("past.inp.weight", "future.inp.weight"):
        temporal = True
    elif key == "hp.inp.weight" or (key.startswith("hp_views.") and key.endswith(".inp.weight")):
        temporal = False
    else:
        return None
    return part_columns(src.branch_input_parts(temporal), dst.branch_input_parts(temporal), "branch", drop)


def stats_columns(key: str, src: ModelConfig, dst: ModelConfig, drop: bool = False) -> list[tuple[slice, slice]] | None:
    """As ``fusion_columns`` for ``StatsEncoder.inp.weight``."""
    if key != "stats.inp.weight":
        return None
    return part_columns(src.stats_input_parts(), dst.stats_input_parts(), "stats", drop)


def input_columns(key: str, cfg: ModelConfig) -> int:
    """The input channels of a layer that ``fusion_columns``, ``branch_columns`` or ``stats_columns`` matches."""
    if key == "fuse.0.weight":
        parts = cfg.fusion_inputs()
    elif key == "stats.inp.weight":
        parts = cfg.stats_input_parts()
    else:
        parts = cfg.branch_input_parts(key in ("past.inp.weight", "future.inp.weight"))
    return sum(n for _, n in parts)


def load_compatible(model: torch.nn.Module, state: dict, src_config: dict | ModelConfig, drop: bool = False) -> str:
    """Load a checkpoint (its weights ``state`` and config ``src_config``) into
    a model that may have more parts (e.g. a slab model's weights into a box
    model): matching tensors are copied; a tensor whose input-channel axis grew
    gets the old columns and zeros for the new ones, so the model starts out
    computing what the old one did. The first fusion layer's columns are
    matched by input part (``ModelConfig.fusion_inputs``), whether it grew or
    not: a new part may sit before an old one (motion or box features added to
    a model with edge features), and a checkpoint part the model lacks is
    refused even when the widths agree. The branches' first layers likewise
    (``ModelConfig.branch_input_parts``): the normalised channels added to a
    checkpoint that already reads pooled inputs sit before them. ``drop``: the
    checkpoint's parts that the model lacks are left out, not refused. Returns
    a summary."""
    own = model.state_dict()
    copied, grown, new = 0, [], []
    state = dict(state)
    if not isinstance(src_config, ModelConfig):
        src_config = config_from_dict(src_config)
    if int(src_config.gap) != int(model.cfg.gap):  # no weight's shape depends on it: the weights load as they are
        print(f"load_compatible: the checkpoint's blind window is +-{src_config.gap} frames, the new model's "
              f"+-{model.cfg.gap}: weights copied unchanged (no tensor depends on the gap)", flush=True)
    if any(k.startswith("hp_views.") for k in own) and any(k.startswith("hp.") for k in state):
        for k in own:  # a shared half-plane trunk (hp.*) starts every per-direction trunk (hp_views.<k>.*)
            src = "hp." + k.split(".", 2)[2] if k.startswith("hp_views.") else None
            if src in state and k not in state:
                state[k] = state[src]
        state = {k: v for k, v in state.items() if not k.startswith("hp.")}
    left = [k for k in state if k not in own] if drop else []
    state = {k: v for k, v in state.items() if k not in left}
    for k, v in own.items():
        if k not in state:
            new.append(k)
            continue
        w = state[k]
        fits = w.dim() == v.dim() >= 2 and w.shape[0] == v.shape[0] and w.shape[2:] == v.shape[2:]
        pairs = fusion_columns(src_config, model.cfg, drop) if k == "fuse.0.weight" and fits else None
        if pairs is None and fits:
            pairs = branch_columns(k, src_config, model.cfg, drop)
        if pairs is None and fits:
            pairs = stats_columns(k, src_config, model.cfg, drop)
        if pairs is not None:  # by input part, also at equal width
            used, there = sum(s.stop - s.start for s, _ in pairs), w.shape[1]
            if drop and used < there == input_columns(k, src_config):  # the columns of the parts that are left out
                left.append(f"{there - used} columns of {k}")
                there = used
            if used != there:
                raise SystemExit(f"checkpoint tensor {k} {tuple(w.shape)} does not match its config")
            nv = torch.zeros_like(v)
            for s, d in pairs:
                nv[:, d] = w[:, s]
            own[k] = nv
            if w.shape == v.shape:
                copied += 1
            else:
                grown.append(k)
        elif w.shape == v.shape:
            own[k] = w
            copied += 1
        elif fits and w.shape[1] < v.shape[1]:
            nv = torch.zeros_like(v)
            nv[:, : w.shape[1]] = w
            own[k] = nv
            grown.append(k)
        else:
            raise SystemExit(f"checkpoint tensor {k} {tuple(w.shape)} does not fit the model's {tuple(v.shape)}")
    unused = [k for k in state if k not in own]
    if unused:
        raise SystemExit(f"checkpoint tensors the model does not have: {unused[:5]}")
    model.load_state_dict(own)
    gap = f", gap {src_config.gap} -> {model.cfg.gap}" if int(src_config.gap) != int(model.cfg.gap) else ""
    return (f"{copied} tensors copied" + (f", {len(grown)} widened ({', '.join(grown)})" if grown else "")
            + (f", {len(new)} new" if new else "") + (f", {len(left)} left out" if left else "") + gap)


def stats_cache(args, out: Path) -> Path:
    """The stats cache folder (--stats_cache, default <out>/stats), first
    seeded with the cached stats in --stats_from (e.g. an earlier run's stats/
    on a read-only mount)."""
    cache = Path(args.stats_cache) if args.stats_cache else out / "stats"
    if args.stats_from:
        cache.mkdir(parents=True, exist_ok=True)
        for p in Path(args.stats_from).glob("*.npz"):
            if not (cache / p.name).exists():
                shutil.copy2(p, cache / p.name)
    return cache


# simulated windows with fast shared brightness changes, sized like the real
# trials' (evaluate --kinds fast): field-wide and regional, 1.5-20 frames
FAST_GLOBAL_SD, FAST_FIELD_SD = 0.06, 0.04  # real: field-wide 2-5%, per 48-px region 2-4% per frame
FAST_SIM = dict(fast_global_sd=FAST_GLOBAL_SD, fast_field_sd=FAST_FIELD_SD)
# residual motion, focus and local motion at the sizes measured on the viewer trials
# (plan.md, "Residual motion and blur"): rigid 0.05-0.17 px per axis, mostly fast;
# blur 0.10-0.32 px^2 per axis; local 0.07-0.22 px beyond the simulator's level
MOTION_SIM = dict(motion_sd_px=(0.0, 0.2), motion_tau_frames=(0.5, 40.0), focus_sd_px2=(0.0, 0.25),
                  local_sd_px=(0.0, 0.2))


def eval_sim(kind: str, photon_zeros: bool = False, pz_legacy: bool = False) -> SimConfig | None:
    """The simulation of an evaluation kind (real: None). A kind may end in
    "pz" (realistic low counts), "shuf" (shuffled activity timing, no
    stimulus rhythm) and/or "dim" (a third of the photons: the template's gain
    times 3, SimConfig.photon_gain), e.g. "fastpz", "fastpzshuf", "freedim";
    photon_zeros adds "pz"; pz_legacy draws the low counts as up to 2026-11-21
    (SimConfig.pz_legacy)."""
    base = _base_kind(kind)
    cfg = {"sim": SimConfig(), "free": SimConfig(silent_trial=1.0), "fast": SimConfig(**FAST_SIM),
           "dark": SimConfig(**FAST_SIM, dark_frac=(0.3, 0.3)),
           "motion": SimConfig(**FAST_SIM, **MOTION_SIM)}.get(base)
    if cfg is not None:
        cfg.photon_zeros = photon_zeros or "pz" in kind[len(base):]
        cfg.pz_legacy = pz_legacy
        cfg.shuffle_prob = 1.0 if "shuf" in kind[len(base):] else 0.0
        if "dim" in kind[len(base):]:
            cfg.photon_gain = (DIM_GAIN, DIM_GAIN)
    return cfg


# the "dim" evaluation kinds: the template's photons divided by this, which takes
# the phase-1 mice with 1-2 photons per frame at footprint support to the 0.3-0.7
# of 776270, 876767 and 878030 (docs/plan.md, "Low photon counts")
DIM_GAIN = 3.0


def _base_kind(kind: str) -> str:
    for b in ("real", "sim", "free", "fast", "dark", "motion"):
        if kind.startswith(b):
            return b
    return kind


# dark: fast simulations where 30% of the footprint pixels sit on a nearly dark baseline;
# the "pz" and "shuf" variants use their base kind's seed, so they score the same windows
EVAL_SEEDS = {"real": 10_000, "sim": 20_000, "free": 40_000, "fast": 50_000, "dark": 60_000, "motion": 70_000}


def sim_config(args, free: bool = False) -> SimConfig:
    """Simulation settings from the arguments; free: no activity anywhere."""
    if free:
        return SimConfig(silent_trial=1.0, photon_zeros=args.photon_zeros, pz_legacy=args.pz_legacy,
                         photon_gain=tuple(float(v) for v in args.photon_gain.split(",")))
    lo, hi = (float(v) for v in args.silent_frac.split(","))
    dlo, dhi = (float(v) for v in args.dark_frac.split(","))
    pair = lambda s: tuple(float(v) for v in s.split(","))  # noqa: E731
    return SimConfig(silent_trial=args.silent_trial, silent_frac=(lo, hi), fast_global_sd=args.fast_global_sd,
                     fast_field_sd=args.fast_field_sd, n_fast_fields=args.n_fast_fields, dark_frac=(dlo, dhi),
                     shuffle_prob=args.shuffle_prob, photon_zeros=args.photon_zeros, pz_legacy=args.pz_legacy,
                     photon_gain=pair(args.photon_gain),
                     motion_sd_px=pair(args.motion_sd), motion_tau_frames=pair(args.motion_tau),
                     focus_sd_px2=pair(args.focus_sd), local_sd_px=pair(args.local_sd))


BRIGHTNESS = {"laser_sd": 0.01, "blood_prob": 0.3, "rows_prob": 0.15}
"""``--virtual_brightness``: the virtual trials' activity-free brightness changes (``SceneConfig``)."""
UPSTATES = {"upstate_prob": 0.5, "sync_spread_s": (0.003, 0.05)}
"""``--sync_upstates``: half of the synchronous virtual trials with up-states, the others' onsets spread
(``EventConfig``)."""


def pair_of(args, name: str) -> tuple | None:
    """An option's ``lo,hi`` (None where it is not given)."""
    text = str(getattr(args, name, "") or "")
    if not text:
        return None
    try:
        lo, hi = (float(v) for v in text.split(","))
    except ValueError:
        raise SystemExit(f"--{name} must be lo,hi, not {text!r}") from None
    if not (math.isfinite(lo) and math.isfinite(hi) and 0 <= lo <= hi and (lo > 0 or name == "diffuse_far")):
        raise SystemExit(f"--{name} must be two finite numbers, lo <= hi, positive, not {text}")
    return lo, hi


def diffuse_config(args) -> DiffuseConfig | None:
    """The activity beyond the sources that ``--diffuse`` and ``--diffuse_far`` ask for (None: none)."""
    far = pair_of(args, "diffuse_far")
    if not getattr(args, "diffuse", False):
        if far is not None:
            raise SystemExit("--diffuse_far needs --diffuse")
        return None
    return DiffuseConfig() if far is None else DiffuseConfig(far=far)


def keep_training(model, names: str) -> None:
    """``--only``: trains the parameters whose names start with one of these (comma-separated); the others keep their
    values."""
    starts = tuple(n.strip() for n in names.split(",") if n.strip())
    for n in starts:
        if not any(k.startswith(n) for k, _ in model.named_parameters()):
            raise SystemExit(f"--only {n}: no parameter's name starts with it")
    for k, p in model.named_parameters():
        p.requires_grad_(k.startswith(starts))
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"--only {names}: {n:,} parameters are trained, the others stay as they are", flush=True)


def scene_config(args) -> SceneConfig:
    """The virtual trials' scene from the arguments: with the fast brightness changes that pixels share, or without
    (--no-virtual_fast), and with very bright objects in a share of the trials (--virtual_bright)."""
    kw = {} if getattr(args, "virtual_fast", True) else {"fast_global_sd": 0.0, "fast_field_sd": 0.0}
    share = float(getattr(args, "virtual_bright", 0.0))
    if not 0 <= share <= 1:
        raise SystemExit(f"--virtual_bright {share}: a share, 0 to 1")
    if share > 0:
        try:
            lo, hi = (float(v) for v in str(getattr(args, "virtual_bright_peak", "30,1000")).split(","))
        except ValueError:
            lo = hi = math.nan
        if not 0 < lo <= hi < math.inf:
            raise SystemExit(f"--virtual_bright_peak {args.virtual_bright_peak!r}: lo,hi with 0 < lo <= hi")
        kw.update(bright_prob=share, bright_peak=(lo, hi))
    share = float(getattr(args, "virtual_modes", 0.0))
    if not 0 <= share <= 1:
        raise SystemExit(f"--virtual_modes {share}: a share, 0 to 1")
    if share > 0:
        kw["mode_prob"] = share
    share = float(getattr(args, "virtual_depth", 0.0))
    if not 0 <= share <= 1:
        raise SystemExit(f"--virtual_depth {share}: a share, 0 to 1")
    if share > 0:
        kw["depth_prob"] = share
    share = float(getattr(args, "virtual_depth_error", 1.0))
    if not 0 <= share <= 1:
        raise SystemExit(f"--virtual_depth_error {share}: a share, 0 to 1")
    if share != 1:
        kw["depth_image_error"] = share
    if getattr(args, "virtual_brightness", False):
        kw.update(BRIGHTNESS)
    share = float(getattr(args, "virtual_growth", 0.0))
    if not 0 <= share <= 1:
        raise SystemExit(f"--virtual_growth {share}: a share, 0 to 1")
    if share > 0:
        kw["growth_prob"] = share
    return SceneConfig(**kw)


def gfpinj_fields(args) -> tuple:
    """The GFP fields of the ``gfpinj`` kind (``--gfpinj_root``, ``--gfpinj_layouts``) split by
    ``--gfpinj_holdout`` into training and validation fields, and the injection's settings."""
    roots = _folders(getattr(args, "gfpinj_root", ""))
    if not roots:
        raise SystemExit("--shares gfpinj: give the GFP recordings' original registrations (--gfpinj_root)")
    fields = find_fields(roots, _folders(getattr(args, "gfpinj_layouts", "")))
    skip = {s for s in (getattr(args, "exclude", "") or "").split(",") if s}
    if skip:  # --exclude keeps a session out of every kind
        gone = sorted({f.session for f in fields if f.session in skip})
        fields = [f for f in fields if f.session not in skip]
        if gone:
            print(f"gfpinj: excluded {', '.join(gone)}", flush=True)
    if not fields:
        raise SystemExit(f"--gfpinj_root: no registered movie with its alignment, statistics and layout files under "
                         f"{', '.join(roots)}")
    hold = parse_holdout(getattr(args, "gfpinj_holdout", ""))
    val = [f for f in fields if held_out(f, hold)]
    train = [f for f in fields if not held_out(f, hold)]
    if not train:
        raise SystemExit("--gfpinj_holdout holds out every GFP field")
    weights = None
    if getattr(args, "gfpinj_design_weights", ""):
        weights = {k: float(v) for k, _, v in (part.partition("=") for part in args.gfpinj_design_weights.split(","))
                   if k}
    width = pair_of(args, "event_width_px")
    cfg = InjectConfig(designs=read_designs(getattr(args, "gfpinj_designs", "")), design_weights=weights,
                       diffuse=diffuse_config(args), sigma_range=width, tau_range=pair_of(args, "event_tau_range_s"),
                       # wide footprints end at 3 widths, as virtual ones (1% of the peak), not at 4: pixels within
                       # the radius are left out of the field's fit, and with many sources few would be left
                       radius_sigmas=4.0 if width is None else 3.0,
                       photons=getattr(args, "gfpinj_photons", "tool"), maps=getattr(args, "gfpinj_maps", "recompute"),
                       keep=float(getattr(args, "gfpinj_keep", 0.59)),
                       tau_s=float(getattr(args, "gfpinj_tau_s", 0.024)),
                       rise_s=float(getattr(args, "gfpinj_rise_s", 0.0)),
                       min_interval_s=float(getattr(args, "gfpinj_min_interval_s", 0.1)),
                       edge_s=float(getattr(args, "gfpinj_edge_s", 0.25)),
                       session=getattr(args, "gfpinj_session", "fixed"), svd=getattr(args, "gfpinj_svd", "full"))
    sessions = sorted({f.session for f in fields})
    print(f"gfpinj: {len(train)} training and {len(val)} held-out fields of {len(sessions)} sessions ("
          + ", ".join(sessions) + f"); designs {', '.join(cfg.designs)}; photons {cfg.photons}; maps {cfg.maps}",
          flush=True)
    return train, val, cfg


def shared_cache(args, out) -> Path:
    """The folder of what the loaders' workers compute once and share (``--gfpinj_cache``): the GFP fields'
    summaries and, through ``$SLAP2_F0_CACHE``, the sessions' maps and the focal-shift statistics."""
    return Path(getattr(args, "gfpinj_cache", "") or Path(out) / "gfpinj_cache")


def _fill_one(job, until: float = math.inf) -> float | None:
    """One entry of the shared cache made if it is not there yet (``fill_cache``): the seconds it took, None once
    the time (``time.time()``) is past ``until``."""
    if time.time() > until:
        return None
    kind, what, *rest = job
    t0 = time.time()
    torch.set_num_threads(1)
    if kind == "field":
        field_summary(what, *rest)
    else:
        read_maps(what, *rest)
    return time.time() - t0


def fill_cache(fields, rule: str, cache: Path, found, map_names, workers: int, minutes: float = 0.0) -> None:
    """``--fill_cache``: the summaries of all GFP ``fields`` and the session maps of every session and path (the
    fields' and the sensor trials' of ``found``) made before training, ``workers`` at a time, rather than by the
    first window that needs each. ``minutes`` > 0: none is started after so long; the windows make the rest."""
    t0 = time.time()
    session = tuple(k for k in map_names if k.startswith(("sess_", "others_")))
    jobs, seen = [], set()
    if session:
        for file, channel in [(f.stats, f.channel) for f in fields] + [(r["file"], r["channel"])
                                                                       for r in (found or {}).values()]:
            key = (tuple(str(p) for p in siblings(file)), int(channel))
            if key not in seen:
                seen.add(key)
                jobs.append(("session", file, session, channel))
    jobs += [("field", f, 0.33, rule, cache) for f in fields]
    with ProcessPoolExecutor(max_workers=max(int(workers), 1), mp_context=get_context("spawn")) as pool:
        # each job looks at the clock itself: the pool takes some from its queue ahead of time, past cancelling
        until = t0 + 60 * minutes if minutes > 0 else math.inf
        took = list(pool.map(_fill_one, jobs, [until] * len(jobs)))
    left = sum(t is None for t in took)
    n = len(jobs) - len(fields)
    parts = [[t for t in part if t is not None] for part in (took[:n], took[n:])]
    print(f"shared cache {cache}: {len(parts[0])} of {n} sessions' maps ({sum(parts[0]):.0f} s of work) and "
          f"{len(parts[1])} of {len(fields)} GFP fields ({sum(parts[1]):.0f} s) in {time.time() - t0:.0f} s; "
          f"{sum(t > 5 for t in parts[0] + parts[1])} took more than 5 s"
          + (f"; {left} left to the windows that need them" if left else ""), flush=True)


def gfpinj_set(fields, cfg, seed, n, flip, args, inject, map_names, out, equal, per_trial=None, train=False):
    """The ``gfpinj`` windows of these fields (``gfpinject.GFPInjectDataset``); with ``equal`` every session an
    equal share; ``train``: the training windows, with --gfpinj_spots."""
    groups, spots = None, {}
    if equal:
        groups = defaultdict(list)
        for i, f in enumerate(fields):
            groups[f.session].append(i)
        groups = dict(groups)
    if train:
        spots = parse_spots(getattr(args, "gfpinj_spots", ""))
        missing = [k for k in spots if not any(f.session.startswith(k[0]) and f.path == k[1] for f in fields)]
        if missing:
            raise SystemExit(f"--gfpinj_spots: no training field of {missing}")
        if spots:
            print(f"gfpinj: {sum(map(len, spots.values()))} spots of {len(spots)} session paths, "
                  f"{100 * args.gfpinj_spot_frac:g}% of their trials' windows, weight {args.gfpinj_spot_weight:g}",
                  flush=True)
    cache = str(shared_cache(args, out))
    return GFPInjectDataset(fields, cfg, inject, length=n, seed=seed,
                            per_trial=per_trial or getattr(args, "gfpinj_per_trial", 4), flip=flip,
                            map_names=map_names, pairs=getattr(args, "gfpinj_pairs", False), groups=groups,
                            cache=cache, rule=getattr(args, "gfpinj_discards", "focus"),
                            max_open=getattr(args, "max_open", 32),
                            through_cuts=getattr(args, "through_cuts", False), spots=spots,
                            spot_frac=getattr(args, "gfpinj_spot_frac", 0.0),
                            spot_weight=getattr(args, "gfpinj_spot_weight", 1.0),
                            places=getattr(args, "places", 1) if train else 1)


def lr_share(step: int, steps: int, warm: int, time_share: float = 0.0) -> float:
    """The learning rate at a step over the largest: up over ``warm`` steps, then along a cosine to a tenth at the last of
    ``steps``, or where ``time_share`` of the time since the first step (--lr_by_time) is further along, as far as that."""
    done = min(1.0, max(step / steps, time_share))
    return min(1.0, (step + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * done)))


def _save_whole(obj, path: Path) -> None:
    """``torch.save`` that leaves the file already at ``path`` in place until the new one is complete, so a run
    stopped while it saves (code/run --stop_after_min) keeps its last checkpoint."""
    tmp = path.with_suffix(".tmp")  # not .pt: a glob of checkpoints must not find it
    try:
        torch.save(obj, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def train(args) -> None:
    if getattr(args, "depth_images", ""):
        for d in _folders(args.depth_images):
            if not Path(d).is_dir():
                raise SystemExit(f"--depth_images: no folder {d}")
        os.environ[depthimage.ENV] = os.pathsep.join(str(d) for d in _folders(args.depth_images))  # the workers inherit it
    vt, vr = getattr(args, "virtual_tau_s", None), getattr(args, "virtual_rise_s", None)
    for flag, v in (("--virtual_tau_s", vt), ("--virtual_rise_s", vr)):
        if v is not None and not (math.isfinite(v) and (v > 0 if flag == "--virtual_tau_s" else v >= 0)):
            raise SystemExit(f"{flag} must be finite and {'positive' if flag == '--virtual_tau_s' else '>= 0'}, "
                             f"not {v}")
    rise = EventConfig().rise_s if vr is None else vr  # the rise the trials get without the flag
    drawn = pair_of(args, "event_tau_range_s")  # takes the place of --virtual_tau_s
    flag, vt = ("--virtual_tau_s", vt) if drawn is None else ("the shortest of --event_tau_range_s", drawn[0])
    if vt is not None and not rise < vt:
        raise SystemExit(f"--virtual_rise_s ({rise}{' by default' if vr is None else ''}) must be shorter than "
                         f"{flag} ({vt})")
    px = float(getattr(args, "mask_widen_px", 0.0))
    if not (math.isfinite(px) and px >= 0):
        raise SystemExit(f"--mask_widen_px must be finite and >= 0, not {px}")
    if px > 0 and not args.activity_mask:
        raise SystemExit("--mask_widen_px needs --activity_mask")
    try:  # the indicator record every checkpoint is saved with: refused before any work
        indicator_record(getattr(args, "indicator", "iGluSnFR4f"), getattr(args, "indicator_tau_s", 0.024), args.gap)
    except ValueError as e:
        raise SystemExit(f"--indicator/--indicator_tau_s: {e}") from e
    if getattr(args, "only", "") and not args.init:
        raise SystemExit("--only needs --init: the other parameters keep that checkpoint's values")
    if not (math.isfinite(args.ema) and 0 <= args.ema < 1):
        raise SystemExit(f"--ema must be a decay in [0, 1) (0: off), not {args.ema}")
    if not (math.isfinite(args.l2sp) and args.l2sp >= 0):
        raise SystemExit(f"--l2sp must be a strength >= 0 (0: off), not {args.l2sp}")
    if args.l2sp and not args.init:
        raise SystemExit("--l2sp pulls toward the --init checkpoint: give --init")
    torch.manual_seed(args.seed)
    shares = parse_shares(args.shares) if getattr(args, "shares", "") else None
    if shares is not None:
        unknown = [k for k in shares if k not in KINDS]
        if unknown:
            raise SystemExit(f"--shares: no such kind {', '.join(unknown)} (the kinds are {', '.join(KINDS)})")
    if getattr(args, "real_share", "") and ("real" not in (shares or {}) or getattr(args, "session_shares", "equal") != "equal"):
        raise SystemExit("--real_share needs the kind real in --shares, and --session_shares equal")
    n_last = int(getattr(args, "val_trials", 0))
    if n_last < 0:
        raise SystemExit(f"--val_trials must be >= 0 (0: off), not {n_last}")
    if n_last and (args.val_sessions or args.train_sessions):
        raise SystemExit("--val_trials holds out trials of every session: not with --val_sessions or --train_sessions")
    rates = _pair_of(getattr(args, "virtual_rate_factor", "0.5,2"), "--virtual_rate_factor")
    if getattr(args, "stats_width", 0) and not getattr(args, "regstats", ""):
        raise SystemExit("--stats_width: the statistics encoder reads the trials' maps; give --regstats")
    if getattr(args, "regstats", "") and args.subtract_frac > 0:
        raise SystemExit("--regstats: the maps describe the movie with its activity; --subtract_frac does not apply")
    files = quality_files(list_trials(args.root), args)
    # GFP recordings with injected events are their own kind: not split by session, not validated as sensor data
    gfp_files, gfp_orig = [], {}
    if shares is not None:
        pool = list(dict.fromkeys(files + (list_trials(args.gfp_root) if getattr(args, "gfp_root", "") else [])))
        gfp_orig = gfp_original_trials(pool)
        gfp_files = [f for f in pool if str(f) in gfp_orig]
        files = [f for f in files if str(f) not in gfp_orig]
    if args.exclude:
        skip = set(args.exclude.split(","))
        groups, gfp_groups = session_groups(files), session_groups(gfp_files)
        print("excluded from training: " + ", ".join(f"{s} ({len(g[s])} trials)" for g in (groups, gfp_groups)
                                                      for s in sorted(skip & set(g))))
        files = [f for s, fl in groups.items() if s not in skip for f in fl]
        gfp_files = [f for s, fl in gfp_groups.items() if s not in skip for f in fl]
    inj_train, inj_val, inj_cfg = [], [], None
    if shares is not None and "gfpinj" in shares:
        inj_train, inj_val, inj_cfg = gfpinj_fields(args)
    for k in ("pair_w_mu", "pair_w_var"):
        v = float(getattr(args, k, 0.0))
        if not (math.isfinite(v) and v >= 0):
            raise SystemExit(f"--{k} must be a weight >= 0 (0: off), not {v}")
    pairs_on = float(getattr(args, "pair_w_mu", 0.0)) > 0 or float(getattr(args, "pair_w_var", 0.0)) > 0
    if pairs_on and not inj_cfg:
        raise SystemExit("--pair_w_mu/--pair_w_var: the paired loss needs windows with their original, the gfpinj "
                         "kind (--shares gfpinj=..., --gfpinj_root)")
    args.gfpinj_pairs = pairs_on
    # the real and the virtual kind need sensor trials; the GFP kinds alone do not
    sensorless = shares is not None and not ({"real", "virtual"} & set(shares))
    if not files and not sensorless:
        raise SystemExit(f"no trial files under {args.root}")
    if not files:
        train_files, val_files, how = [], [], "no sensor trials"
    elif n_last:
        train_files, val_files, how = last_trials_split(session_groups(files), n_last)
    elif args.val_sessions or args.train_sessions:
        if not args.val_sessions:
            raise SystemExit("--train_sessions needs --val_sessions")
        train_files, val_files, how = explicit_split(session_groups(files), args.val_sessions, args.train_sessions)
    else:
        train_files, val_files, how = split_files(files, args.val_fraction, args.seed)
    if args.max_train_s:
        train_files = cap_seconds(train_files, args.max_train_s)
        how += f"; training capped at {args.max_train_s:g} s per session and path"
    files = train_files + val_files  # only these are read
    secs = seconds_by_session(train_files)
    print(f"training data: {sum(secs.values()):.0f} s of path-time from {len(secs)} sessions ("
          + ", ".join(f"{s} {v:.0f} s" for s, v in sorted(secs.items())) + ")", flush=True)
    mcfg = _model_config(args)
    if mcfg.gap + mcfg.window_reach > mcfg.window_frames:
        raise SystemExit("window_reach must not exceed the temporal reach + 1 (the window would run out)")
    wcfg = WindowConfig(out_frames=args.out_frames, out_px=args.out_px,
                        t_reach=mcfg.window_frames, s_reach=mcfg.spatial_reach,
                        w_unfitted=args.w_unfitted, real_edge_s=args.real_edge_s,
                        frame_varfac=mcfg.frame_varfac, subpixel_features=mcfg.subpixel_features,
                        shared_change=mcfg.shared_change, shared_images=mcfg.shared_images, field_fit=mcfg.field_fit)
    # event masking only in training windows, so validation metrics stay comparable across runs
    act_mask = args.activity_mask and ("real" in shares if shares is not None else args.data != "sim")
    wcfg_train = replace(wcfg, event_mask=args.event_mask, event_margin=args.event_margin,
                         sim_event_weight=args.sim_event_weight, edge_frac=args.edge_frac,
                         activity_mask=act_mask,
                         mask_widen_tau=getattr(args, "mask_widen_tau", 0.0) if act_mask else 0.0,
                         step_weight=getattr(args, "step_weight", 0.0),
                         mask_support=getattr(args, "mask_support", False) and act_mask,
                         mask_widen_px=float(getattr(args, "mask_widen_px", 0.0)) if act_mask else 0.0,
                         mask_synchrony=getattr(args, "mask_synchrony", False) and act_mask,
                         others_drop=getattr(args, "others_drop", 0.0) if (mcfg.shared_change or mcfg.others_maps or mcfg.field_fit) else 0.0)
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    amp_dtype = amp_type(args, device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cache = stats_cache(args, out)
    stats = load_stats(files, cache, workers=args.workers, sidecar_dirs=args.sidecars)
    print(f"trial stats for {len(files)} files in {time.time() - t0:.0f} s; gain "
          + " ".join(f"{stats[str(f)]['gain']:.1f}" for f in files[:8]) + (" ..." if len(files) > 8 else ""), flush=True)
    bad = _drop_files(files, stats)
    if bad:
        train_files = [f for f in train_files if str(f) not in bad]
        val_files = [f for f in val_files if str(f) not in bad]
        files = train_files + val_files
        secs = seconds_by_session(train_files)
        if not train_files and not sensorless:  # the GFP kind alone does not need them
            raise SystemExit("no training files left")
    found, kd = None, None
    if shares is not None or getattr(args, "regstats", ""):
        kd = kind_data(args, shares or {}, train_files, val_files, gfp_files, gfp_orig, stats, cache)
        vr, vt = getattr(args, "virtual_rise_s", None), getattr(args, "virtual_tau_s", None)
        if vr is not None and vt is None and drawn is None:  # the rise against each template recording's own decay
            slow = sorted({v[2].decay_s for v in kd["templates"].values() if v[2] is not None and vr >= v[2].decay_s})
            if slow:
                raise SystemExit(f"--virtual_rise_s {vr} is not shorter than the decay of recordings whose templates "
                                 f"the virtual kind draws ({', '.join(f'{d:g}' for d in slow)} s): give a shorter "
                                 "rise or --virtual_tau_s")
        train_files, val_files, found = kd["train_files"], kd["val_files"], kd["found"]
        files = train_files + val_files
        secs = seconds_by_session(train_files)
    if (mcfg.shared_change and mcfg.shared_images == "depth") or mcfg.field_fit:
        print(depthimage.coverage(_statistics_in_use(shares, kd, found, train_files, val_files)
                                  + [f.stats for f in inj_train + inj_val]), flush=True)
    # on the trials that are kept: one left out above (no statistics file, no noise statistics) needs no mask.
    # Validation keeps movie - activity, so its scores compare across runs
    if wcfg_train.activity_mask:
        print(check_activity_masks(train_files, wcfg_train.mask_widen_tau), flush=True)

    shared = shared_cache(args, out)
    os.environ[diskcache.ENV] = str(shared.resolve())  # the loaders' workers inherit it
    for d in _folders(getattr(args, "cache_from", "")):  # an earlier run's: entries made from other files are not used
        shutil.copytree(d, shared, dirs_exist_ok=True)
        print(f"shared cache {shared}: started from {d}", flush=True)
    if getattr(args, "fill_cache", 0):
        fill_cache(inj_train + inj_val, getattr(args, "gfpinj_discards", "focus"), shared, found,
                   mcfg.needed_maps() + (shared_maps_of(mcfg.shared_images) if mcfg.shared_change else ())
                   + (FIT_MAPS if mcfg.field_fit else ()),
                   args.fill_cache, float(getattr(args, "fill_minutes", 0.0)))

    model = SlabBlindSpotNet(mcfg).to(device)
    if args.init:
        ck = torch.load(args.init, map_location=device, weights_only=False)
        state = ck["model"]
        if config_from_dict(ck["config"]).varfac_norm == "window" and mcfg.varfac_norm == "trial":
            state = adapt_varfac_input(state, mcfg.width)
            print("variance-factor weights folded from the window-median input to the trial-median input")
        n_skip = getattr(args, "init_skip_hp", 0)
        if n_skip > 0:
            icfg = config_from_dict(ck["config"])  # with the defaults of what an older checkpoint does not name
            n_skip = min(n_skip, len(icfg.hp_temporal_dilations) - len(mcfg.hp_temporal_dilations))
        if n_skip > 0:
            state = skip_half_plane_blocks(state, icfg, n_skip)
            print(f"--init_skip_hp: the first {n_skip} blocks of its half-plane branches left out")
        print(f"initialized from {args.init} (step {ck.get('step')}): {load_compatible(model, state, ck['config'], getattr(args, 'init_drop', False))}")
        src_ind = indicator_of(ck)
        run_ind = (getattr(args, "indicator", "iGluSnFR4f"), float(getattr(args, "indicator_tau_s", 0.024)))
        if (src_ind["name"], src_ind["tau_s"]) != run_ind:
            print(f"--init: the checkpoint was trained for {src_ind['name']} (tau {1000 * src_ind['tau_s']:g} ms), "
                  f"this run is for {run_ind[0]} (tau {1000 * run_ind[1]:g} ms)", flush=True)
    n_params = sum(p.numel() for p in model.parameters())
    if getattr(args, "only", ""):
        keep_training(model, args.only)
    net = fast_model(model, device, args)  # forward passes; model for saving and the optimizer
    anchor =[p.detach().clone() for p in model.parameters()] if args.l2sp else None
    # --ema: the moving average (from the initial weights) is what validation scores and the checkpoints hold
    avg_model = copy.deepcopy(model).requires_grad_(False) if args.ema else None
    net_val = net if avg_model is None else fast_model(avg_model, device, args)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)
    warm = min(1000, max(1, args.steps // 5))
    by_time = bool(getattr(args, "lr_by_time", False))
    if by_time and not args.max_hours > 0:
        raise SystemExit("--lr_by_time needs --max_hours")
    started = []  # when the first step ended
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_share(
        s, args.steps, warm, (time.time() - started[0]) / max(t0 + 3600 * args.max_hours - started[0], 1.0) if by_time and started else 0.0))

    sim = sim_config(args) if args.data in ("sim", "mix") and shares is None else None
    frac = args.sim_frac if args.data == "mix" and shares is None else 1.0
    # validation loaders start their workers at each validation and stop them
    # after it: kept alive, the 5 sets' workers (12 each) held memory for the
    # whole run on top of the training workers'
    map_names = mcfg.needed_maps()
    kw = dict(num_workers=args.workers, pin_memory=device.type == "cuda")
    mk = lambda fl, n, seed, s, fr=1.0: DataLoader(  # noqa: E731
        WindowDataset(fl, wcfg_train if seed == args.seed else wcfg, stats, length=n, seed=seed, sim=s,
                      flip=("none" if args.no_flip else args.flip) if seed == args.seed else "none",
                      sim_frac=fr, subtract_frac=args.subtract_frac if seed == args.seed else 0.0,
                      max_open=getattr(args, "max_open", 32), regstats=found, map_names=map_names),
        batch_size=args.batch, persistent_workers=False, **kw)
    n_items = args.steps * args.batch * args.accum
    if shares is None:
        dl = mk(train_files, n_items, args.seed, sim, frac)
    else:
        every = train_files + val_files + (kd["gfp_train"] + kd["gfp_val"] if kd is not None else [])
        label = {str(f): g for g, fl in session_groups(every).items() for f in fl}
        equal = getattr(args, "session_shares", "equal") == "equal"

        def by_session(members, names):
            """Session -> its members (``names``: each member's trial file)."""
            groups = defaultdict(list)
            for m, f in zip(members, names):
                groups[label[str(f)]].append(m)
            return dict(groups)

        ev_kw = {"sync_prob": float(getattr(args, "sync_prob", 0.0))}
        if getattr(args, "sync_upstates", False):
            ev_kw.update(UPSTATES)
        spread = pair_of(args, "sync_spread_s")
        if spread is not None:
            ev_kw["sync_spread_s"] = spread
        ev_kw["diffuse"] = diffuse_config(args)
        if hasattr(EventConfig, "sub_rate_factor"):
            ev_kw["sub_rate_factor"] = tuple(float(v) for v in getattr(args, "sub_rate_factor", "0,0").split(","))
            ev_kw["sub_size_scale"] = tuple(float(v) for v in getattr(args, "sub_size_scale", "0.1,0.5").split(","))
        # the events' kinetics (--virtual_tau_s, --virtual_rise_s; None: the recording's decay, a 2 ms rise), in the
        # training and the validation windows alike
        kin_kw = {k: float(v) for k, v in (("decay_s", getattr(args, "virtual_tau_s", None)),
                                           ("rise_s", getattr(args, "virtual_rise_s", None))) if v is not None}
        kin_kw.update(width_px=pair_of(args, "event_width_px"), decay_range=pair_of(args, "event_tau_range_s"))
        kin_kw["rate_factor"] = rates  # the events' rates (--virtual_rate_factor), in both as well
        ev_cfg = EventConfig(**ev_kw, **kin_kw)
        scene_cfg = scene_config(args)
        # the validation windows have the same scenes, but no very bright object: a few pixels of it would decide the
        # scores, which would no longer compare with those of runs without the option
        scene_val = replace(scene_cfg, bright_prob=0.0)

        def virtual_set(fl, cfg, seed, n, per_trial, flip, events_cfg=ev_cfg, scene=scene_val, places=1):
            """Windows of virtual trials rendered from these trials' templates (None without any)."""
            have = [f for f in fl if str(f) in kd["templates"]]
            if not have:
                return None
            return VirtualWindowDataset([kd["templates"][str(f)] for f in have], cfg, length=n, seed=seed,
                                        scene=scene, events=events_cfg, per_trial=per_trial, flip=flip,
                                        map_names=map_names, max_open=min(getattr(args, "max_open", 32), 8),
                                        groups=by_session(range(len(have)), have) if equal else None, places=places)

        weights = None
        if getattr(args, "real_share", ""):
            weights = real_weights(args.real_share, by_session([str(f) for f in train_files], train_files))
            print("real training windows by session: " + ", ".join(f"{n} {100 * v:.1f}%" for n, v in weights.items()), flush=True)

        def kind_parts(fl, gfp, cfg, seed, n, flip, train):
            """The datasets of the kinds of --shares (``train``: the training windows, whose real kind has
            --subtract_frac as without --shares)."""
            parts = {}
            for k, (members, off) in {"real": (fl, 0), "gfp": (gfp, 1)}.items():
                if k in shares:
                    parts[k] = WindowDataset(members, cfg, stats, length=n, seed=seed + off, flip=flip,
                                             subtract_frac=args.subtract_frac if train and k == "real" else 0.0,
                                             max_open=getattr(args, "max_open", 32), regstats=found,
                                             map_names=map_names,
                                             groups=by_session([str(f) for f in members], members) if equal else None,
                                             group_weights=weights if train and k == "real" else None)
            if "virtual" in shares:
                parts["virtual"] = virtual_set(
                    fl, cfg, seed + 2, n, args.per_trial, flip,
                    events_cfg=ev_cfg if train else EventConfig(**kin_kw), scene=scene_cfg if train else scene_val,
                    places=getattr(args, "places", 1) if train else 1)
            if "gfpinj" in shares:
                parts["gfpinj"] = gfpinj_set(inj_train, cfg, seed + 3, n, flip, args, inj_cfg, map_names, out,
                                             equal, train=train)
            return parts

        with_maps = map_names if found is not None else ()  # only with --regstats, as every kind has them then
        if mcfg.shared_change:
            with_maps += SHARED_FIELDS
        if mcfg.field_fit:
            with_maps += FIT_FIELDS
        keys = (ITEM_KEYS + (("subpixel",) if mcfg.subpixel_features else ()) + with_maps
                + (pair_keys(with_maps) if pairs_on else ()))

        def mixed(seed, n, cfg, flip, train=False):
            parts = kind_parts(train_files, kd["gfp_train"], cfg, seed, n, flip, train)
            return DataLoader(MixedWindows(parts, shares, n, batch=args.batch, lanes=max(args.workers, 1), keys=keys),
                              batch_size=args.batch, persistent_workers=False, **kw)

        dl = mixed(args.seed, n_items, wcfg_train, "none" if args.no_flip else args.flip, train=True)
        print("training windows: " + ", ".join(f"{k} {v}" for k, v in dl.dataset.counts().items())
              + f" ({'every session alike' if equal else 'sessions by their trials'})", flush=True)
    # validation sets: one loader per validation mouse (session), --val_windows
    # windows each, the first windows held-out evaluation draws for that
    # session with the same seed (plan.md, "Experiments 1 and 2": the number of
    # mice, not of windows, limits checkpoint selection); --val_pooled draws
    # --val_windows from all validation files together (S0-S3 and earlier)
    vgroups = {"all": val_files} if args.val_pooled or not val_files else session_groups(val_files)
    sets = {}
    if val_files:
        sets["real"] = (10_000, None)
        sets["sim"] = (20_000, eval_sim("sim", args.photon_zeros, args.pz_legacy))
        if args.val_free:
            sets["free"] = (40_000, sim_config(args, free=True))
        if args.val_fast:
            sets["fast"] = (50_000, eval_sim("fast", args.photon_zeros, args.pz_legacy))
        if args.val_motion:
            sets["motion"] = (70_000, eval_sim("motion", args.photon_zeros, args.pz_legacy))
    evals = {name: {g: mk(fl, args.val_windows, seed0 + args.seed, s) for g, fl in vgroups.items()}
             for name, (seed0, s) in sets.items()}
    if shares is None:
        evals["tr"] = {"all": mk(train_files, args.val_windows, 30_000 + args.seed, sim, frac)}  # did it learn at all?
        default_on = "real" if args.data == "mix" else args.data
    else:
        # rendered validation trials: windows per trial, and the windows kept for the next validations
        val_per = max(int(getattr(args, "val_per_trial", 0)), args.batch, 1)
        if val_per % args.batch:
            raise SystemExit(f"--val_per_trial {val_per} must be a multiple of --batch {args.batch}")
        val_kept = Path(args.val_cache) / uuid.uuid4().hex[:12] if getattr(args, "val_cache", "") else None

        def keep_items(name, ds):
            return ds if val_kept is None else diskcache.KeptItems(ds, val_kept / name)

        def rendered(name, ds):
            """The loader of a validation set of rendered trials: a trial's windows go to one worker."""
            workers = args.workers
            if val_per > args.batch:  # no more workers than trials: with more, each would render one for few windows
                workers = min(workers, -(-len(ds) // val_per))
                ds = MixedWindows({name: ds}, {name: 1.0}, len(ds), batch=args.batch, lanes=max(workers, 1))
            return DataLoader(keep_items(name, ds), batch_size=args.batch, persistent_workers=False,
                              **{**kw, "num_workers": workers})

        tr = mixed(30_000 + args.seed, args.val_windows, wcfg, "none")
        evals["tr"] = {"all": DataLoader(keep_items("tr", tr.dataset), batch_size=args.batch,
                                         persistent_workers=False, **kw)}
        if kd is not None and kd["gfp_val"]:  # the held-out trials of the GFP recordings: exact targets
            evals["gfp"] = {"all": mk(kd["gfp_val"], args.val_windows, 80_000 + args.seed, None)}
        if inj_val:  # held-out trials of the GFP fields, events injected by the loader: exact targets
            vds = gfpinj_set(inj_val, wcfg, 90_000 + args.seed, args.val_windows, "none", args, inj_cfg, map_names,
                             out, False, per_trial=val_per)
            evals["gfpinj"] = {"all": rendered("gfpinj", vds)}
        if "virtual" in shares:  # virtual trials of the validation sessions; a batch's windows are of one trial
            vsets = {g: virtual_set(fl, wcfg, 60_000 + args.seed, args.val_windows, val_per, "none",
                                    events_cfg=EventConfig(**kin_kw))
                     for g, fl in vgroups.items()} if val_files else {}
            vsets = {g: rendered(f"virtual_{g}", ds) for g, ds in vsets.items() if ds is not None}
            if vsets:
                evals["virtual"] = vsets
        # the first validation set of a trained kind; without any, the training windows
        default_on = next((k for k in KINDS if k in shares and k in evals), "tr")
    region = loss_region(wcfg)
    if shares is None:
        sel_kinds = parse_select_on(args.select_on or default_on) if val_files else {"tr": 1.0}
    else:  # the GFP and virtual sets do not depend on the sensor trials' split
        sel_kinds = parse_select_on(args.select_on or default_on)
    missing = [k for k in sel_kinds if k not in evals]
    if missing:
        raise SystemExit(f"--select_on {','.join(missing)}: no such validation set ({', '.join(evals)})")
    sel_key = "+".join(sel_kinds) + f"_{args.select}"

    indicator = indicator_record(getattr(args, "indicator", "iGluSnFR4f"), getattr(args, "indicator_tau_s", 0.024),
                                 mcfg.gap)  # saved with every checkpoint
    (out / "config.json").write_text(json.dumps({
        "model": asdict(mcfg), "window": asdict(wcfg), "args": vars(args), "n_params": n_params,
        "indicator": indicator,
        "virtual_kinetics": {"tau_s": getattr(args, "virtual_tau_s", None),
                             "rise_s": getattr(args, "virtual_rise_s", None)},
        "device": str(device), "amp": str(amp_dtype), "split": how, "sim": asdict(sim or SimConfig()),
        "train_files": [str(f) for f in train_files], "val_files": [str(f) for f in val_files],
        "train_seconds": secs,
        "kinds": None if shares is None else {
            "shares": shares, "session_shares": getattr(args, "session_shares", "equal"),
            "real_share": getattr(args, "real_share", ""),
            "gfp_train": [str(f) for f in kd["gfp_train"]] if kd else [],
            "gfp_val": [str(f) for f in kd["gfp_val"]] if kd else [],
            "templates": {k: list(v[:2]) + [v[2] is not None, v[3]] for k, v in kd["templates"].items()} if kd else {},
            "gfpinj": None if inj_cfg is None else {
                "train": [asdict(f) for f in inj_train], "val": [asdict(f) for f in inj_val],
                "inject": asdict(inj_cfg)}},
        "regstats": found,
    }, indent=2, default=str))
    what = f"{args.data} data" if shares is None else "the kinds " + ", ".join(f"{k} {v:g}" for k, v in shares.items())
    print(f"{len(files)} trial files; split {how}: {len(train_files)} train, {len(val_files)} validation; "
          f"training on {what}, selecting on {sel_key}")
    print(f"model {n_params:,} parameters on {device} (amp {amp_dtype}); window {wcfg.out_frames + 2 * wcfg.t_reach} frames x "
          f"{wcfg.out_px + 2 * wcfg.s_reach}^2 px, loss on {wcfg.out_frames} x {wcfg.out_px}^2", flush=True)

    fields = None
    best = math.inf
    from .predict import host_memory_gb  # here: predict imports this module
    ema = None
    skipped = 0  # steps that fp16's loss scaling left out
    pooled = parse_pooled(getattr(args, "pooled_loss", ""))
    pool_ema: dict[str, list] = {}  # with --pooled_loss: the running means of its terms, by kind of windows
    if pooled:
        if shares is None:
            raise SystemExit("--pooled_loss needs --shares: it counts the kinds whose target is known everywhere "
                             f"({', '.join(POOL_CLEAN + POOL_NOISY)})")
        if any(t > args.out_frames or p > args.out_px for (t, p), _ in pooled):
            raise SystemExit("--pooled_loss: a block larger than the output region")
        by_size = [[n for n in dl.dataset.names if n in pooled_kinds(q, mcfg)] for q, _ in pooled]
        for (q, w_p), names in zip(pooled, by_size):
            if not names:
                raise SystemExit(f"--pooled_loss {q[0]}x{q[1]}: no kind of --shares can count (pooled_kinds: a target "
                                 f"with photon noise needs blocks within the blind spot)")
            print(f"pooled loss on {q[0]} frames x {q[1]}^2 px, weight {w_p:g}: {', '.join(names)}", flush=True)
        pool_kinds = torch.tensor([[n in names for n in dl.dataset.names] for names in by_size], device=device)
    pair_ema = None  # with the paired loss: the running mean of its two terms
    kind_ema: dict[int, float] = {}  # with --shares: the mean loss of each kind's windows

    def weights():  # with --ema the average is the model; the raw weights are kept beside it
        if avg_model is None:
            return {"model": model.state_dict()}
        return {"model": avg_model.state_dict(), "model_raw": model.state_dict()}

    def save(name, step):
        _save_whole({**weights(), "optimizer": opt.state_dict(), "config": asdict(mcfg),
                     "window": asdict(wcfg), "step": step, "indicator": indicator}, out / name)

    def keep(step):  # --keep_every: the model at this step, for later selection studies (no optimizer state)
        if args.keep_every:
            (out / "steps").mkdir(exist_ok=True)
            _save_whole({**weights(), "config": asdict(mcfg), "window": asdict(wcfg), "step": step,
                         "indicator": indicator}, out / "steps" / f"step_{step:06d}.pt")

    def validate(step):
        nonlocal fields, best
        row = {"step": step, "train_loss": ema if ema is not None else float("nan")}
        per_group = {}  # set -> group -> that group's selection value
        took = {}
        for name, loaders in evals.items():
            t_set = time.time()
            res = {g: evaluate(net_val, ld, region, device, amp_dtype, args) for g, ld in loaders.items()}
            took[name] = time.time() - t_set
            for k in dict.fromkeys(k for r in res.values() for k in r):  # mean over groups, the old column names
                vals = [r[k] for r in res.values() if k in r and math.isfinite(r[k])]
                row[f"{name}_{k}"] = float(np.mean(vals)) if vals else math.nan
            per_group[name] = {g: selection_score({f"x_{k}": v for k, v in r.items()}, "x", args.select)
                               for g, r in res.items()}
            if len(res) > 1:
                for g, v in per_group[name].items():
                    row[f"{name}@{g.split('_')[0]}_{args.select}"] = v
        row[sel_key] = combined_selection(row, per_group, sel_kinds, args.select)
        row.update(lr=sched.get_last_lr()[0], elapsed_s=time.time() - t0)
        if fields is None:
            fields = list(row)
            with open(out / "metrics.csv", "w", newline="") as fh:
                csv.writer(fh).writerow(fields)
        with open(out / "metrics.csv", "a", newline="") as fh:
            csv.writer(fh).writerow([row.get(k, float("nan")) for k in fields])
        show = [k for k in fields if any(k.endswith(s) for s in
                ("_loss", "_z_mean", "_z_var", "_r8", "_mix", "mse8_net", "mse8_mean_image", "mse8_window", "mse8_silo",
                 "mse8_oracle", "mse8_oracle_blind", "_bias_net", f"_{args.select}"))]
        print(f"validation at step {step}: " + " ".join(f"{k} {row[k]:.4g}" for k in show), flush=True)
        print(f"validation took {sum(took.values()):.0f} s: " + ", ".join(f"{k} {v:.0f}" for k, v in took.items()),
              flush=True)
        if row[sel_key] < best:  # step 0 counts: never keep a model worse than the start
            best = row[sel_key]
            save("best.pt", step)

    step = 0
    opt.zero_grad(set_to_none=True)
    # time spent waiting for the data loaders, per log interval: the rest is the
    # model (and validation); near the interval's length means data-bound (``waits``)
    n_prof = getattr(args, "profile_steps", 0)
    prof = StepProfiler(n_prof, StepProfiler.quiet_start(n_prof, (args.val_every, args.save_every, args.keep_every)),
                        device=device)
    try:
        validate(0)
        keep(0)
        waits = LoaderWait()
        for micro, b in enumerate(dl, 1):  # accum micro-batches per optimizer step
            waits.got()
            b, mu, var = _forward(net, b, device, amp_dtype, region)
            loss, mu_loss, var_loss = _losses(args, b, mu, var, region)
            if pairs_on:
                p_mu, p_var, n_pairs = _pair_losses(net, b, mu, var, device, amp_dtype, region)
                if n_pairs:
                    loss = loss + args.pair_w_mu * p_mu + args.pair_w_var * p_var
                    pair_ema = ((p_mu.item(), p_var.item()) if pair_ema is None else
                                (0.98 * pair_ema[0] + 0.02 * p_mu.item(), 0.98 * pair_ema[1] + 0.02 * p_var.item()))
            if pooled:
                use = pool_kinds[:, b["kind"].long()]
                if bool(use.any()):
                    terms = _pooled_losses([q for q, _ in pooled], b, mu, region, use)
                    loss = loss + sum(w_p * v for (_, w_p), v in zip(pooled, terms))
                    key = "+".join(dl.dataset.names[k] for k in b["kind"][use.any(0)].unique().tolist())
                    now, old = [v.item() for v in terms], pool_ema.get(key)
                    pool_ema[key] = now if old is None else [0.98 * o + 0.02 * v for o, v in zip(old, now)]
            scaler.scale(loss / args.accum).backward()
            if micro % args.accum:
                waits.idle()
                continue
            step = micro // args.accum
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scale = scaler.get_scale()
            scaler.update()
            skipped += scaler.get_scale() < scale  # fp16: a gradient overflowed, so the step was left out
            opt.zero_grad(set_to_none=True)
            lr_step = sched.get_last_lr()[0]  # the rate this step used
            prof.before_val(step)
            if not started:
                started.append(time.time())
            sched.step()
            with torch.no_grad():
                if anchor is not None:  # --l2sp: back toward the initial weights by lr x l2sp of the distance
                    torch._foreach_lerp_(list(model.parameters()), anchor, min(1.0, lr_step * args.l2sp))
                if avg_model is not None:
                    torch._foreach_lerp_(list(avg_model.parameters()), list(model.parameters()), 1.0 - args.ema)
            if math.isfinite(mu_now := mu_loss.item()):  # not a window that overflowed fp16
                ema = mu_now if ema is None else 0.98 * ema + 0.02 * mu_now
            if "kind" in b:  # the last micro-batch's windows, by kind
                with torch.no_grad():
                    per = _window_mu_loss(b, mu, region)
                for k in b["kind"].unique().tolist():
                    v = per[(b["kind"] == k) & torch.isfinite(per)]
                    if v.numel():
                        kind_ema[k] = v.mean().item() if k not in kind_ema else 0.98 * kind_ema[k] + 0.02 * v.mean().item()
            if step % args.log_every == 0 or step == 1:
                mem = f" gpu peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB" if device.type == "cuda" else ""
                if scaler.is_enabled():
                    mem += f" (fp16: loss scale {scaler.get_scale():.0f}, {skipped} steps left out)"
                total, free = host_memory_gb()
                if total:
                    mem += f"; host memory {total - (free or 0):.0f} of {total:.0f} GB"
                wait, interval = waits.report()
                print(f"step {step} mu_loss {mu_now:.4f} (avg {math.nan if ema is None else ema:.4f}) var_loss {var_loss.item():.4f} "
                      f"lr {sched.get_last_lr()[0]:.2e} {time.time() - t0:.0f} s{mem}; data wait {wait:.1f} of "
                      f"{interval:.1f} s"
                      + (f"; pair mu {pair_ema[0]:.4g} var {pair_ema[1]:.4g}" if pair_ema is not None else "")
                      + "".join(f"; pooled {n} " + " ".join(f"{v:.3g}" for v in q) for n, q in sorted(pool_ema.items()))
                      + ("; " + " ".join(f"{dl.dataset.names[k]} {v:.4f}" for k, v in sorted(kind_ema.items()))
                         if kind_ema else ""), flush=True)
            last_step = step == args.steps or (args.max_hours and time.time() - t0 > 3600 * args.max_hours)
            if last_step:  # close a window that training ends inside, before the final validation and saves
                prof.finish(step)
            if step % args.val_every == 0 or last_step:
                validate(step)
            if step % args.save_every == 0 or last_step:
                save("last.pt", step)
            if args.keep_every and (step % args.keep_every == 0 or last_step):
                keep(step)
            prof.after_step(step)
            if last_step:
                break
            waits.idle()
    finally:
        prof.finish(step)  # a window left open (training ended early or raised)
        if shares is not None and val_kept is not None:
            shutil.rmtree(val_kept, ignore_errors=True)
    print(f"done after {step} steps, {time.time() - t0:.0f} s; best {sel_key} {best:.5g}")


def evaluate_checkpoints(args) -> None:
    """Scores of saved checkpoints on each session's windows, real and
    simulated (see ``evaluate``): one row per checkpoint, session and data
    kind in <out>/eval.csv. The windows depend only on the seed and the
    session's files, so every checkpoint is scored on the same ones; with the
    training seed, the first ``val_windows`` of a held-out session are the
    ones its training validation used, when --w_unfitted is the training's
    (0 for runs up to S4: a window whose loss region has too few weighted
    pixels is drawn again, so the weights can change which windows are
    drawn). With --per_window, windows.csv has
    each window's error sums (see ``evaluate``). With --regstats the windows
    carry their trials' maps, which a checkpoint with a statistics encoder
    needs; trials without a statistics file are left out (the windows of
    the older simulator carry no maps: flags 0).

    With --activity_mask the real windows are scored on their quiet samples:
    the target is the movie itself and the samples of the export's
    ``mask/activity`` (where a source may be active) have no weight, as in
    masked training (``data``). No fitted activity enters the target then,
    so on a held-out recording the calibration scores say whether the
    baseline and the noise are right where nothing happens: ``z_mean`` (the
    mean of (movie - baseline) / predicted SD; 0), ``z_var`` (1), and
    ``bias_net`` against ``mean_target`` per pixel class. The MSE scores
    are then against the noisy movie, where photon noise dominates."""
    files = quality_files(list_trials(args.root), args)
    if not files:
        raise SystemExit(f"no trial files under {args.root}")
    groups = session_groups(files)
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    amp_dtype = amp_type(args, device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = stats_cache(args, out)
    t0 = time.time()
    stats = load_stats(files, cache, workers=args.workers, sidecar_dirs=args.sidecars)
    print(f"trial stats for {len(files)} files in {time.time() - t0:.0f} s; sessions: "
          + ", ".join(f"{s} ({len(f)} trials)" for s, f in sorted(groups.items())), flush=True)
    bad = _drop_files(files, stats)
    if bad:
        files = [f for f in files if str(f) not in bad]
        groups = session_groups(files)
    found = None
    if _folders(getattr(args, "regstats", "")):
        found, lines = find_statistics(files, _folders(args.regstats), workers=args.workers)
        print(f"registration's statistics files for {len(found)} of {len(files)} trials"
              + (f"; the other {len(lines)} are left out" if lines else ""), flush=True)
        _report("no maps", lines)
        files = [f for f in files if str(f) in found]
        if not files:
            raise SystemExit("no trial has a statistics file under --regstats")
        groups = session_groups(files)
    # the masks are read by real windows only: simulated kinds are scored whether the exports have them or not.
    # GFP recordings with injected events have none and need none (their target is exact, data.WindowDataset)
    if getattr(args, "activity_mask", False) and any(_base_kind(k) == "real" for k in args.kinds.split(",")):
        exact = gfp_original_trials(files)
        print(check_activity_masks([f for f in files if str(f) not in exact],
                                   getattr(args, "mask_widen_tau", 0.0)).replace("training files", "files")
              + (f"; {len(exact)} files of GFP recordings with injected events need none" if exact else ""),
              flush=True)
    excess_report(groups, stats, out / "excess.csv")
    rows = []
    specs = []
    n_avg = 0
    for spec in args.ckpt:  # name=path, or name=folder/step_*.pt for all kept steps (named name@step_<N>)
        if spec.startswith("avg:"):  # unnamed average: its weights' "=" are not a name
            n_avg += 1
            name, path = f"avg{n_avg}", spec
        else:
            name, path = spec.split("=", 1) if "=" in spec else (Path(spec).stem, spec)
        if path.startswith("avg:"):  # a weighted average of checkpoints, made in memory (average.parse_specs)
            specs.append((name, path))
        elif any(c in path for c in "*?["):
            matches = sorted(Path(path).parent.glob(Path(path).name))
            if not matches:
                raise SystemExit(f"no checkpoints match {path}")
            specs += [(f"{name}@{m.stem}", str(m)) for m in matches]
        else:
            specs.append((name, path))
    # every checkpoint with the same window configuration is scored on the same
    # windows, drawn once (the loaders were the limit once the forward pass is
    # compiled: about 5 simulated windows/s on 16 vCPUs), in chunks of
    # --share_chunk windows; checkpoints of one architecture share one
    # (compiled) model and only their weights are loaded in turn
    cks = []
    for name, path in specs:
        ck = averaged_checkpoint(path[4:]) if path.startswith("avg:") else             torch.load(path, map_location=device, weights_only=False)
        wcfg = WindowConfig(**ck["window"])  # checkpoints from before real_edge_s get its default (2 s)
        if args.real_edge_s is not None:
            wcfg = replace(wcfg, real_edge_s=args.real_edge_s)
        if getattr(args, "activity_mask", False):  # real windows on their quiet samples
            wcfg = replace(wcfg, activity_mask=True, mask_widen_tau=getattr(args, "mask_widen_tau", 0.0))
        wu = getattr(args, "w_unfitted", 1.0)
        if wu >= 0:  # the same pixels for every checkpoint, whatever it trained with
            wcfg = replace(wcfg, w_unfitted=wu)
        cks.append({"name": name, "path": path, "step": ck.get("step"), "config": ck["config"], "state": ck["model"],
                    "wcfg": wcfg})
        print(f"{name}: {path} (step {ck.get('step')})", flush=True)
    models = {}
    for c in cks:
        key = json.dumps(c["config"], sort_keys=True, default=str)
        if key not in models:
            models[key] = fast_model(SlabBlindSpotNet(config_from_dict(c["config"])).to(device), device, args)
        c["model"] = models[key]
    by_window = defaultdict(list)
    for c in cks:
        by_window[json.dumps(asdict(c["wcfg"]), sort_keys=True, default=str)].append(c)

    def write_rows(c, sess, kind, r, pw, secs):
        rows.append({"checkpoint": c["name"], "step": c["step"], "session": sess, "kind": kind,
                     "trials": len(groups[sess]), "windows": args.windows, **r})
        if pw:  # one row per window, for bootstrap intervals over windows and sessions
            new = not (out / "windows.csv").exists()
            with open(out / "windows.csv", "a", newline="") as fh:
                wr = csv.DictWriter(fh, fieldnames=["checkpoint", "step", "session", "kind", "window"] + list(pw[0]))
                if new:
                    wr.writeheader()
                for i, q in enumerate(pw):
                    wr.writerow({"checkpoint": c["name"], "step": c["step"], "session": sess, "kind": kind,
                                 "window": i, **q})
        fields = list(dict.fromkeys(k for row in rows for k in row))
        with open(out / "eval.csv.tmp", "w", newline="") as fh:  # replaced whole: a run that is stopped keeps the rows before
            wr = csv.DictWriter(fh, fieldnames=fields, restval=float("nan"))
            wr.writeheader()
            wr.writerows(rows)
        os.replace(out / "eval.csv.tmp", out / "eval.csv")

        def rel(cl, pn):
            a, b = r.get(f"{cl}mse8_{pn}", math.nan), r.get(f"{cl}mse8_mean_image", math.nan)
            return f"{100 * (a / b - 1):+.1f}%" if b > 0 else "nan"

        print(f"  {c['name']} {sess} {kind} ({secs:.0f} s for {len(by_window[wkey])} checkpoints): "
              + "; ".join(f"{cl or 'all_'}[net {rel(cl, 'net')} silo {rel(cl, 'silo')} oracle {rel(cl, 'oracle')} "
                          f"bias net {r.get(f'{cl}bias_net', math.nan):+.3f} "
                          f"mean image {r.get(f'{cl}bias_mean_image', math.nan):+.3f}]"
                          for cl in ("sup_", "bg_", ""))
              + f"; z_var {r['z_var']:.3f} mix {r['mix']:.3f}", flush=True)

    for wkey, group in by_window.items():
        wcfg = group[0]["wcfg"]
        region = loss_region(wcfg)
        group_maps = tuple(dict.fromkeys(k for c in group for k in config_from_dict(c["config"]).needed_maps()))
        for sess in sorted(groups):
            for kind in args.kinds.split(","):
                sim = eval_sim(kind, pz_legacy=args.pz_legacy)
                seed = EVAL_SEEDS[_base_kind(kind)] + args.seed
                ds = WindowDataset(groups[sess], wcfg, stats, length=args.windows, seed=seed, sim=sim, flip=False,
                                   regstats=found, map_names=group_maps)
                loader = DataLoader(ds, batch_size=args.batch, num_workers=args.workers,
                                    pin_memory=device.type == "cuda")
                t1 = time.time()
                tots = {c["name"]: defaultdict(float) for c in group}
                pws = {c["name"]: ([] if args.per_window else None) for c in group}
                it = iter(loader)
                while True:
                    chunk = list(itertools.islice(it, max(1, args.share_chunk // args.batch)))
                    if not chunk:
                        break
                    for c in group:
                        getattr(c["model"], "_orig_mod", c["model"]).load_state_dict(c["state"])
                        evaluate(c["model"], chunk, region, device, amp_dtype, args, per_window=pws[c["name"]],
                                 tot=tots[c["name"]], finish=False)
                for c in group:
                    write_rows(c, sess, kind, evaluate_totals(tots[c["name"]]), pws[c["name"]], time.time() - t1)
    print(f"done in {time.time() - t0:.0f} s")


def excess_report(groups: dict, stats: dict, path: Path) -> None:
    """Per-trial excess of the residual variance over photon noise
    (``simulate.excess_summary``) to a CSV, and session medians to the log."""
    rows = []
    for sess, fl in sorted(groups.items()):
        for f in fl:
            with TrialFile(f) as tf:
                rows.append({"session": sess, "file": str(f), **excess_summary(tf, stats[str(f)])})
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=fields, restval=float("nan"))
        wr.writeheader()
        wr.writerows(rows)
    print("residual variance over photon noise (session medians of trials), valid pixels / brightest 10% / "
          "labeled / support; 1, 8, 64-frame means:")
    for sess in sorted(groups):
        rs = [r for r in rows if r["session"] == sess and "all_r1" in r]
        if not rs:
            print(f"  {sess}: no residual maps in the stats")
            continue
        med = lambda k: float(np.nanmedian([r.get(k, math.nan) for r in rs]))  # noqa: E731
        print(f"  {sess}: all " + "/".join(f"{med(f'all_r{n}'):.2f}" for n in (1, 8, 64))
              + "  top10% " + "/".join(f"{med(f'all_top10_r{n}'):.2f}" for n in (1, 8, 64))
              + "  labeled " + "/".join(f"{med(f'lab_r{n}'):.2f}" for n in (1, 8, 64))
              + "  support " + "/".join(f"{med(f'sup_r{n}'):.2f}" for n in (1, 8, 64))
              + f"  | top10% fast {med('top10_fast'):+.2f}, slow SD/mean {med('top10_slow_sd_rel'):.3f}, "
              + f"brightness {med('top10_mean_over_scale'):.1f}x scale; support px {med('support_px'):.0f}", flush=True)


def add_quality_arguments(p) -> None:
    p.add_argument("--min_peak_r", type=float, default=0.3,
                   help="leave out trials whose activity calibration failed: the exporter's peak correlation "
                        "(attribute peakR) below this (0: keep all; io.filter_trials)")
    p.add_argument("--min_path_trials", type=int, default=4,
                   help="leave out an imaging path whole if fewer than this many of its trials are usable (calibrated "
                        "exports only; 0: keep all)")


def add_eval_arguments(p) -> None:
    p.add_argument("root", help="folder with exported trial files (searched recursively)")
    p.add_argument("--ckpt", nargs="+", required=True,
                   help="checkpoints to score, each path or name=path; a path may be a glob (e.g. "
                        "run=/data/run/train/steps/step_*.pt), each match named name@<file stem>, or "
                        "avg:SPEC;SPEC;... for a weighted average made in memory (SPEC: path, path=weight or a glob "
                        "whose every match has that weight; see train.averaged_checkpoint)")
    p.add_argument("--out", default="results/eval")
    p.add_argument("--kinds", default="real,sim",
                   help="comma-separated: real, sim, free (simulated without activity), fast (simulated with fast "
                        "shared brightness changes), motion (fast plus residual motion, focus and local motion); "
                        "suffixes pz (realistic low counts), shuf (shuffled timing), dim (a third of the photons), "
                        "e.g. freedim")
    p.add_argument("--windows", type=int, default=192, help="windows per session and data kind")
    p.add_argument("--real_edge_s", type=float, default=None,
                   help="real windows: no loss within this many seconds of a trial edge (default: the checkpoint's, "
                        "2 s for checkpoints from before the option; 0 = keep the edges)")
    p.add_argument("--w_unfitted", type=float, default=1.0,
                   help="real windows: loss weight of labeled pixels outside every footprint, the same for every "
                        "checkpoint (default 1). Checkpoints up to S4 store 0, and --w_unfitted 0 reproduces "
                        "evaluations made before 2026-11-25 (their windows and numbers); a negative value uses each "
                        "checkpoint's own")
    p.add_argument("--pz_legacy", action="store_true",
                   help="pz kinds (fastpz, motionpz, ...): draw the low counts as up to 2026-11-21, to compare with "
                        "evaluations made before (SimConfig.pz_legacy)")
    p.add_argument("--share_chunk", type=int, default=64,
                   help="windows held in memory at once while every checkpoint is scored on them (about 100 MB each)")
    p.add_argument("--per_window", action="store_true",
                   help="also write windows.csv: each window's 8-frame squared errors at support and background "
                        "pixels (for bootstrap intervals over windows and sessions)")
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--stats_cache", default="", help="folder for cached trial stats (default: <out>/stats)")
    p.add_argument("--stats_from", default="", help="copy cached trial stats from here first (e.g. a training run's)")
    p.add_argument("--sidecars", default="",
                   help="comma-separated stats overlay folders (<session>/<path>/<trial>_stats_v5.npz, e.g. a data "
                        "asset made by `slap2-f0 stats ROOT --out DIR`), searched after each trial's own sidecar")
    p.add_argument("--regstats", default="",
                   help="comma-separated folders with registration's statistics files (<stem>_REGSTATS-80Hz.h5): the "
                        "windows carry their trials' maps (needed by checkpoints with a statistics encoder); trials "
                        "without a file are left out")
    p.add_argument("--activity_mask", action="store_true",
                   help="score the real windows on their quiet samples: the movie as target, no weight in the "
                        "export's mask/activity (z_mean, z_var and bias_net are then the calibration where no "
                        "source is active)")
    add_mask_widen_argument(p)
    add_quality_arguments(p)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--device", default="auto")
    p.add_argument("--amp", choices=("auto", "bf16", "fp16"), default="auto",
                   help="mixed precision's type on the GPU (auto: bf16 where the GPU computes in it, else fp16, as on a T4)")
    p.add_argument("--no_amp", action="store_true")
    p.add_argument("--no_compile", action="store_true", help="no torch.compile (default: compiled when Triton is installed)")
    p.add_argument("--no_cudnn_benchmark", action="store_true", help="cuDNN's default algorithms instead of autotuning")
    p.add_argument("--compile_log", action="store_true",
                   help="log each torch.compile recompilation with the guard that failed, and each graph break")
    p.add_argument("--seed", type=int, default=0, help="the training seed reproduces its validation windows")


def probe(args) -> None:
    """Peak GPU memory and time per training step over a grid of settings, on
    random inputs of the real window size; writes probe.csv to --out."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = amp_type(args, device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    grid = [(b, w, fr, md, br) for br in [int(v) for v in args.box_radii.split(",")]
            for md in [int(v) for v in args.max_dilations.split(",")]
            for fr in [int(v) for v in args.full_res_list.split(",")]
            for w in [int(v) for v in args.widths.split(",")]
            for b in [int(v) for v in args.batches.split(",")]]
    for b, w, fr, md, br in grid:
        dil = [2 ** k for k in range(int(math.log2(md)) + 1)]
        mcfg = ModelConfig(width=w, full_res_blocks=fr, temporal_dilations=dil, box_radius=br, hp_width=args.hp_width,
                           branch_mlp=args.branch_mlp, fuse_blocks=args.fuse_blocks, stats_width=args.stats_width,
                           campbell_features=getattr(args, "campbell_features", False),
                           count_features=getattr(args, "count_features", False),
                           svd_features=getattr(args, "svd_features", False),
                           session_maps=getattr(args, "session_maps", False),
                           norm_channels=args.norm_channels, pool_weights=args.pool_weights,
                           pool_to_arms=args.pool_to_arms,
                           mask_branch_inputs=getattr(args, "mask_branch_inputs", False),
                           hp_mod_in=getattr(args, "hp_mod_in", False),
                           quiet_pool_weight=getattr(args, "quiet_pool_weight", False),
                           frame_varfac=getattr(args, "frame_varfac", False),
                           subpixel_features=getattr(args, "subpixel_features", False))
        T = args.out_frames + 2 * mcfg.window_frames
        S = args.out_px + 2 * mcfg.spatial_reach
        region = (slice(T // 2 - args.out_frames // 2, T // 2 + args.out_frames // 2),
                  slice(mcfg.spatial_reach, mcfg.spatial_reach + args.out_px),
                  slice(mcfg.spatial_reach, mcfg.spatial_reach + args.out_px))
        row = {"batch": b, "width": w, "full_res_blocks": fr, "max_dilation": md, "box_radius": br,
               "branch_mlp": args.branch_mlp, "fuse_blocks": args.fuse_blocks, "stats_width": args.stats_width,
               "window_frames": T, "window_px": S, "peak_gb": float("nan"), "s_per_step": float("nan"), "status": "ok"}
        model = opt = None
        try:
            model = SlabBlindSpotNet(mcfg).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
            movie = torch.rand(b, T, S, S, device=device) * 20
            mean = torch.full((b, S, S), 10.0, device=device)
            vf = torch.ones((b, T, S, S) if mcfg.frame_varfac else (b, S, S), device=device)
            sub = torch.zeros(b, T, 2, device=device) if mcfg.subpixel_features else None
            scale = torch.full((b,), 10.0, device=device)
            y = torch.rand(b, args.out_frames, args.out_px, args.out_px, device=device)
            w8 = torch.ones_like(y)
            stats = torch.randn(b, mcfg.stats_inputs, S, S, device=device) if mcfg.stats_width else None
            if device.type == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            times = []
            for _ in range(3):
                t1 = time.time()
                x = make_inputs(movie, mean, vf, scale)
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                    mu, var = model(x, scale, region=region, stats=stats, subpixel=sub)
                loss = student_t_nll(y, mu.float(), var.float(), w8)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                if device.type == "cuda":
                    torch.cuda.synchronize()
                times.append(time.time() - t1)
            row["s_per_step"] = float(np.mean(times[1:]))
            if device.type == "cuda":
                row["peak_gb"] = torch.cuda.max_memory_allocated() / 2**30
        except torch.OutOfMemoryError:
            row["status"] = "out of memory"
        finally:
            del model, opt
            if device.type == "cuda":
                torch.cuda.empty_cache()
        rows.append(row)
        print(" ".join(f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
    with open(out / "probe.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


def add_probe_arguments(p) -> None:
    p.add_argument("--out", default="results/probe")
    p.add_argument("--batches", default="1,2,4,8")
    p.add_argument("--widths", default="16,32")
    p.add_argument("--full_res_list", default="0,1,2")
    p.add_argument("--max_dilations", default="32,64")
    p.add_argument("--box_radii", default="-1", help="comma-separated; -1 = slab model")
    p.add_argument("--branch_mlp", type=int, default=0, help="pointwise blocks after every branch block (deep: 1)")
    p.add_argument("--fuse_blocks", type=int, default=0, help="pointwise blocks after the fusion (deep: 4)")
    p.add_argument("--stats_width", type=int, default=0, help="statistics encoder's context channels (0: none)")
    p.add_argument("--campbell_features", action="store_true", help="Campbell cumulant channels in StatsEncoder")
    p.add_argument("--count_features", action="store_true", help="n_fast and n_blocks channels in StatsEncoder")
    p.add_argument("--svd_features", action="store_true", help="shared-mode SVD channels in StatsEncoder")
    p.add_argument("--session_maps", action="store_true", help="the session's maps in StatsEncoder (sessionmaps)")
    p.add_argument("--norm_channels", action="store_true", help="the normalised movie channels in every branch")
    p.add_argument("--pool_weights", type=int, default=0, help="weightings of the same-frame pooling (0: none)")
    p.add_argument("--pool_to_arms", action="store_true", help="the pooled same-frame estimate in the temporal arms")
    p.add_argument("--mask_branch_inputs", action="store_true", help="zero branch inputs on invalid frames")
    p.add_argument("--hp_mod_in", action="store_true", help="pre-conv input modulation in HalfPlaneBranch")
    p.add_argument("--quiet_pool_weight", action="store_true", help="analytical inverse-excess surround pooling")
    p.add_argument("--frame_varfac", action="store_true", help="3-D per-frame varfac in make_inputs")
    p.add_argument("--subpixel_features", action="store_true", help="frame-level subpixel blur channels in fusion")
    p.add_argument("--hp_width", type=int, default=24)
    p.add_argument("--out_frames", type=int, default=64)
    p.add_argument("--out_px", type=int, default=32)


def add_arguments(p) -> None:
    p.add_argument("root", help="folder with exported trial files (searched recursively)")
    p.add_argument("--out", default="results/train")
    p.add_argument("--gap", type=int, default=8, help="frames hidden on each side of the output frame")
    p.add_argument("--indicator", default="iGluSnFR4f",
                   help="the indicator the checkpoint is for, saved with it (checkpoint key 'indicator') and written "
                        "on the baselines predicted from it (iGluSnFR4s: --gap 46 --event_margin 46)")
    p.add_argument("--indicator_tau_s", type=float, default=0.024,
                   help="the indicator's decay time constant, s, saved with the checkpoint (iGluSnFR4s 0.153)")
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--spatial_kernel", type=int, default=3, help="1 = each pixel's own trace only (v0)")
    p.add_argument("--arm_rate", type=int, default=1,
                   help="run the past and future branches on the means of blocks of this many frames and interpolate "
                        "their outputs (slap2_f0.lowrate); --temporal_dilations then count blocks")
    p.add_argument("--temporal_dilations", default="", help="comma-separated, default 1,2,4,...,64")
    p.add_argument("--spatial_dilations", default="", help="comma-separated, default 1,1,2,2,4,4,8")
    p.add_argument("--downsample", type=int, default=2, help="spatial downsampling after the full-resolution blocks")
    p.add_argument("--full_res_blocks", type=int, default=2)
    p.add_argument("--no_checkpoint", action="store_true", help="store activations instead of recomputing them")
    p.add_argument("--box_radius", type=int, default=-1,
                   help="box blind spot: pixels further than this (rows or columns) are visible at every frame; "
                        "-1 = slab blind spot (no same-frame context)")
    p.add_argument("--hp_width", type=int, default=24, help="channels of the half-plane branches (box model)")
    p.add_argument("--hp_temporal_dilations", default="", help="comma-separated, default 1,2,4,8,16")
    p.add_argument("--hp_spatial_dilations", default="", help="comma-separated, default 1,1,1,2,4")
    p.add_argument("--hp_full_res_blocks", type=int, default=2)
    p.add_argument("--pool_scales", default="", help="half-widths of the pooled same-frame features, 0 = whole window; "
                                                     "default 8,16,32,0")
    p.add_argument("--varfac_norm", default="trial", choices=["trial", "window"],
                   help="variance-factor input relative to the trial's median (default) or the window's (v1-v6)")
    p.add_argument("--out_frames", type=int, default=64)
    p.add_argument("--out_px", type=int, default=32)
    p.add_argument("--w_unfitted", type=float, default=1.0,
                   help="real windows: loss weight of labeled pixels outside every footprint, where GIAnT fits no "
                        "activity and the target is the movie (default 1; runs up to S4 used 0)")
    p.add_argument("--event_mask", type=float, default=0.0,
                   help="real training windows: no loss where GIAnT activity exceeds this times its RMS over the trial, "
                        "and --event_margin frames around (the target there holds unfitted activity; 0 = off)")
    p.add_argument("--event_margin", type=int, default=8)
    p.add_argument("--activity_mask", action="store_true",
                   help="real training windows: the target is the movie, with no loss in the export's mask/activity "
                        "(GIAnT-Python giant export-f0 --activity-mask: samples a source may be active in), instead of "
                        "movie - activity; validation is unchanged")
    add_mask_widen_argument(p)
    p.add_argument("--step_weight", type=float, default=0.0,
                   help="training windows: extra loss weight of the frames at sharp motion steps (data.frame_emphasis; "
                        "0.7 px between frames gets 1 + this, larger steps up to twice this)")
    p.add_argument("--pooled_loss", default="",
                   help="the mean loss also on sums over blocks, FRAMESxPIXELS=WEIGHT,...: 1x48=0.1 for errors that "
                        "a whole window shares in one frame, 4x3=0.2 for source-sized ones that last; only virtual "
                        "windows, whose target is free of noise, and injected or plain GFP for blocks within the "
                        "blind spot (pooled_kinds)")
    p.add_argument("--mask_support", action="store_true",
                   help="with --activity_mask: also zero real-window loss on footprint_support so unmasked "
                        "sub-threshold events at fitted sources do not bias the baseline; GFP and virtual keep all")
    p.add_argument("--mask_widen_px", type=float, default=0.0,
                   help="with --activity_mask: how much further the mask reaches around a source, and --mask_support's, px "
                        "(WindowConfig.mask_widen_px)")
    p.add_argument("--mask_synchrony", action="store_true",
                   help="with --activity_mask: no real-window loss on the whole field in frames in which many sources "
                        "are active at once (TrialFile.synchronous): the tissue between them brightens too, and nothing "
                        "says how much of it is baseline")
    p.add_argument("--sub_rate_factor", default="0,0",
                   help="lo,hi: virtual kind sub-threshold event rate as a uniform multiple of each source's rate "
                        "(EventConfig.sub_rate_factor; 0,0 = off)")
    p.add_argument("--sub_size_scale", default="0.1,0.5",
                   help="lo,hi: virtual kind sub-threshold event sizes relative to each source's 10th percentile "
                        "(EventConfig.sub_size_scale)")
    p.add_argument("--sync_prob", type=float, default=0.0,
                   help="virtual kind probability of shared synchronous onsets across sources (EventConfig.sync_prob)")
    p.add_argument("--sync_upstates", action="store_true",
                   help="virtual kind: in half of the synchronous trials the shared activity comes as up-states, in the "
                        "others the shared onsets spread over 3 to 50 ms (train.UPSTATES)")
    p.add_argument("--diffuse", action="store_true",
                   help="virtual and gfpinj kinds: activity beyond the sources, around each and over the field "
                        "(virtual.DiffuseConfig), as sensor recordings have when many sources are active at once")
    p.add_argument("--diffuse_far", default="",
                   help="lo,hi: with --diffuse, the field's share of the sources' mean dF/F (DiffuseConfig.far, default 0,0.2; "
                        "measured in iGluSnFR4s recordings: 0,0.35)")
    p.add_argument("--sync_spread_s", default="",
                   help="lo,hi: virtual kind, the SD of the sources' delays at a shared onset, s, log-uniform per trial "
                        "(EventConfig.sync_spread_s; default that of --sync_upstates, 0.003,0.05)")
    p.add_argument("--event_width_px", default="",
                   help="lo,hi: virtual and gfpinj kinds, each source's width (the SD of its Gaussian footprint, px), uniform, in "
                        "place of the recording's footprints' and of the injections' 1.33 (measured in iGluSnFR4s recordings: "
                        "1.5,2)")
    p.add_argument("--event_tau_range_s", default="",
                   help="lo,hi: virtual and gfpinj kinds, each trial's decay time constant, s, uniform, in place of "
                        "--virtual_tau_s and --gfpinj_tau_s (a design's own takes precedence)")
    p.add_argument("--virtual_fast", action=argparse.BooleanOptionalAction, default=True,
                   help="virtual kind: also the fast brightness changes that neighbouring pixels of a recording share "
                        "(SceneConfig.fast_global_sd, fast_field_sd). "
                        "--no-virtual_fast: without them, as S8 and S9 were trained. "
                        "--fast_global_sd and --fast_field_sd set those of the template simulator (kinds sim, free) only")
    p.add_argument("--virtual_bright", type=float, default=0.0,
                   help="virtual kind: share of the trials with a very bright object more, like a strip across the cell "
                        "body (virtual.bright_object; 0 = off)")
    p.add_argument("--virtual_bright_peak", default="30,1000",
                   help="lo,hi: that object's peak brightness, in units of the trial's median pixel (log-uniform)")
    p.add_argument("--virtual_modes", type=float, default=0.0,
                   help="virtual kind: share of the trials whose fast shared changes are those of their recording "
                        "(othertrials.recording_modes, which hold its motion through focus) instead of the smooth "
                        "fields of --virtual_fast (SceneConfig.mode_prob)")
    p.add_argument("--virtual_depth", type=float, default=0.0,
                   help="virtual kind: share of the trials whose tissue changes with depth as their recording's does "
                        "(depthimage.recording_depth), some of them together with synchronous activity "
                        "(SceneConfig.depth_prob); needs the trials' depth images")
    p.add_argument("--virtual_depth_error", type=float, default=1.0,
                   help="virtual kind, with --virtual_depth: how far the depth image that the network is given is off, as the "
                        "largest share of the way from the scene's own response to the stack's (SceneConfig.depth_image_error). "
                        "1 was used up to `fit2`; 0.6 has the error of GFP recordings")
    p.add_argument("--virtual_brightness", action="store_true",
                   help="virtual kind: also activity-free brightness changes over seconds: the laser's power, blood, and "
                        "the laser's line through its lens (train.BRIGHTNESS)")
    p.add_argument("--virtual_growth", type=float, default=0.0,
                   help="virtual kind: share of the trials in which single small structures grow or shrink, as spines do "
                        "(virtual.growing_spots, SceneConfig.growth_prob)")
    p.add_argument("--virtual_tau_s", type=float, default=None,
                   help="virtual kind: the events' decay time constant, s, in place of the recording's (SILo's tau_s "
                        "in event_statistics.json, else 0.024), e.g. 0.153 for iGluSnFR4s events on 4f templates")
    p.add_argument("--virtual_rate_factor", default="0.5,2",
                   help="lo,hi: virtual kind: each trial's event rates are its recording's times a factor drawn "
                        "log-uniformly from this range (EventConfig.rate_factor), in the validation windows too. Recordings "
                        "with few events need more to teach the network not to follow them (the iGluSnFR4s ones: 1,30)")
    p.add_argument("--virtual_rise_s", type=float, default=None,
                   help="virtual kind: the events' rise time constant, s (default EventConfig's 0.002)")
    p.add_argument("--real_edge_s", type=float, default=2.0,
                   help="real windows: no loss within this many seconds of a trial's first or last frame, where "
                        "GIAnT's baseline (so the target) is biased; also in validation (0 = keep the edges)")
    p.add_argument("--edge_frac", type=float, default=0.0,
                   help="share of training windows whose loss region starts or ends at a trial edge (the baseline "
                        "is biased in the first and last ~0.5 s otherwise)")
    p.add_argument("--sim_event_weight", type=float, default=1.0,
                   help="simulated training windows: loss weight where the activity exceeds half the photon-noise SD "
                        "(and --event_margin frames around); > 1 makes a baseline that follows the activity cost more")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--accum", type=int, default=1, help="micro-batches of --batch windows per optimizer step")
    p.add_argument("--profile_steps", type=int, default=0,
                   help="profile this many optimizer steps after 20 warm-up steps and print the top GPU and CPU "
                        "operations and torch.compile's counters (0: off)")
    p.add_argument("--max_open", type=int, default=32,
                   help="trials (with their simulation templates, about 8 MB each) each data-loader worker keeps "
                        "open, least recently used first out; 0 = no limit")
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--max_hours", type=float, default=0.0, help="stop (and validate, save) after this long; 0 = no limit")
    p.add_argument("--lr_by_time", action="store_true",
                   help="the learning rate falls to its end by --max_hours, or by --steps where that comes first: for a run whose "
                        "steps per hour are not known. Without it a run that ends by its time ends at a higher rate")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--data", choices=["sim", "real", "mix"], default="sim",
                   help="train on simulated windows (true baseline), real residuals or a mix (--sim_frac)")
    p.add_argument("--sim_frac", type=float, default=0.5, help="with --data mix: fraction of simulated windows")
    p.add_argument("--shares", default="",
                   help='kinds of training windows with fixed shares, e.g. "real=0.4,virtual=0.5,gfp=0.1", instead of '
                        "--data: real (the exported sensor trials), gfp (GFP recordings with injected events) and "
                        "virtual (virtual trials rendered from the training trials' layout and statistics files)")
    p.add_argument("--regstats", default="",
                   help="comma-separated folders with registration's statistics files (<stem>_REGSTATS-80Hz.h5, at "
                        "any depth): every window carries its trial's maps; trials without a file are left out")
    p.add_argument("--layouts", default="",
                   help="comma-separated folders with layout files (<stem>_F0LAYOUT.h5) for the virtual kind "
                        "(default: the --regstats folders)")
    p.add_argument("--pairing_cache", default="",
                   help="JSON file saving --regstats and --layouts pairing so a second stage reuses it without "
                        "reopening every file")
    p.add_argument("--gfp_root", default="",
                   help="folder with exports of GFP recordings with injected events (kind gfp_injected), in "
                        "addition to those under the root")
    p.add_argument("--gfp_holdout", default="4,5",
                   help="original trials of the GFP recordings kept out of training (validation set gfp)")
    p.add_argument("--per_trial", type=int, default=3, help="virtual kind: windows cut from one rendered trial")
    p.add_argument("--gfpinj_root", default="",
                   help="gfpinj kind: comma-separated folders with GFP recordings' original registrations "
                        "(<stem>_REGISTERED_DOWNSAMPLED-80Hz.h5 with its _ALIGNMENTDATA.h5 and _REGSTATS-80Hz.h5, at "
                        "any depth; copies, folders with injection_truth.h5, are left out); events are injected by "
                        "the loader (gfpinject)")
    p.add_argument("--gfpinj_layouts", default="",
                   help="gfpinj kind: folders with the registrations' layout files (<stem>_F0LAYOUT.h5 in a folder "
                        "of the same session), where they are not beside the movies")
    p.add_argument("--gfpinj_holdout", default="",
                   help="gfpinj kind: trials held out as its validation set, of every session ('4,5') or per session "
                        "prefix ('847983=4,5;890919_2026-12-15=')")
    p.add_argument("--gfpinj_designs", default="",
                   help="gfpinj kind: the event designs drawn per rendered trial: comma-separated names of the nine "
                        "gfp_copies copies (default all) or a JSON file {name: settings}")
    p.add_argument("--gfpinj_design_weights", default="",
                   help="gfpinj kind: design weights, e.g. 'small=2,small_busy=2' (default alike; unnamed designs 0)")
    p.add_argument("--gfpinj_photons", choices=["tool", "model"], default="tool",
                   help="gfpinj kind: photons as the injection tool draws them (tool) or of the recording's pulse "
                        "model, shared with the next sample (model)")
    p.add_argument("--gfpinj_maps", choices=["recompute", "cumulant"], default="recompute",
                   help="gfpinj kind: the injected trial's maps recomputed from the movie (recompute) or the events' "
                        "moments added to the statistics file's (cumulant)")
    p.add_argument("--gfpinj_spots", default="",
                   help="gfpinj kind: places to emphasize, e.g. of false sources, on the grid of each session's first "
                        "trial: SESSION:PATH=ROW/COL,ROW/COL,...;SESSION:PATH=...")
    p.add_argument("--gfpinj_spot_frac", type=float, default=0.25,
                   help="gfpinj kind: share of the rendered trials of fields with spots that are centred near one")
    p.add_argument("--gfpinj_spot_weight", type=float, default=5.0,
                   help="gfpinj kind: loss weight within 4 px of a spot")
    p.add_argument("--gfpinj_svd", choices=["full", "fixed"], default="full",
                   help="gfpinj kind: the shared-mode maps with the modes estimated again on the whole injected field "
                        "(full: as registration would, parity with the stored copies; a whole-field render per "
                        "rendered trial) or the original's modes kept (fixed: cheaper)")
    p.add_argument("--gfpinj_keep", type=float, default=0.59,
                   help="gfpinj kind: an event's share of its peak that SILo's 200 Hz frames keep (sizes are peaks "
                        "in those frames; injection tool on 847983: 0.55-0.64)")
    p.add_argument("--gfpinj_tau_s", type=float, default=0.024,
                   help="gfpinj kind: the events' decay time constant, s (iGluSnFR4f 0.024, iGluSnFR4s 0.153; a "
                        "design's tau_s or a truth file's takes precedence); re-measure --gfpinj_keep for it")
    p.add_argument("--gfpinj_rise_s", type=float, default=0.0, help="gfpinj kind: the events' rise time constant, s")
    p.add_argument("--gfpinj_min_interval_s", type=float, default=0.1,
                   help="gfpinj kind: a source's dead time between onsets, s (4s: 0.6, about 4 tau)")
    p.add_argument("--gfpinj_edge_s", type=float, default=0.25,
                   help="gfpinj kind: no onsets this close to a trial's ends, s (4s: 0.6, at least the blind window)")
    p.add_argument("--gfpinj_per_trial", type=int, default=4, help="gfpinj kind: windows cut from one rendered trial")
    p.add_argument("--places", type=int, default=1,
                   help="virtual and gfpinj kinds: the places of its field that a rendered training trial's windows are cut from, "
                        "in turn. Where the whole field is rendered (--field_fit, --shared_change) further places cost little: "
                        "with 3, and three times as many windows per trial, a window takes less than half the time")
    p.add_argument("--gfpinj_discards", choices=["focus", "recnegerr"], default="focus",
                   help="gfpinj kind: frames discarded as SILo discards them (focus: its default since December 2026)")
    p.add_argument("--pair_w_mu", type=float, default=0.0,
                   help="paired injection-invariance loss (S9 plan 2a): weight of the squared difference of the "
                        "baseline on a gfpinj window and on its original (stop-gradient), weighted by 1 / photon "
                        "variance as the baseline loss is (0: off)")
    p.add_argument("--pair_w_var", type=float, default=0.0,
                   help="paired injection-invariance loss (S9 plan 2b): weight of the squared difference of the log "
                        "predicted variance on a gfpinj window and on its original (0: off)")
    p.add_argument("--through_cuts", action="store_true",
                   help="gfpinj kind: windows read on through the cuts of continuous recordings (S9 plan 3b; the "
                        "session's trial table beside the registration says which trial ends are cuts): the "
                        "neighbouring trial's frames, moved onto the trial's grid, instead of missing frames; real "
                        "trial boundaries as before. The exported kinds are recordings of a file per trial, whose "
                        "ends are real boundaries")
    p.add_argument("--gfpinj_cache", default="",
                   help="folder for what the loaders' workers compute once and share: the GFP fields' whole-trial "
                        "summaries, the sessions' maps, the focal-shift statistics (default OUT/gfpinj_cache)")
    p.add_argument("--cache_from", default="",
                   help="folders of earlier runs' --gfpinj_cache, comma-separated, copied into this one's first (an "
                        "entry counts only for the same files: path, size and time)")
    p.add_argument("--fill_cache", type=int, default=0, metavar="N",
                   help="make the whole shared cache before training, N processes at a time (0: each entry when a "
                        "window first needs it)")
    p.add_argument("--fill_minutes", type=float, default=0.0,
                   help="--fill_cache: start no entry after this many minutes (0: no limit)")
    p.add_argument("--val_per_trial", type=int, default=0,
                   help="--shares: validation windows cut from one rendered trial of the gfpinj and virtual sets "
                        "(0: one batch; more: fewer renders, and other windows than with 0)")
    p.add_argument("--val_cache", default="",
                   help="--shares: folder that keeps the rendered validation windows (gfpinj, virtual, tr) after the "
                        "first validation, about 0.2 GB per window of 718 x 102 x 102 (removed when training ends; "
                        "nothing is added below 20 GB of free disk)")
    p.add_argument("--session_shares", choices=["equal", "trials"], default="equal",
                   help="with --shares: every session has the same share of its kind's windows (equal), or sessions "
                        "count by their trials, as without --shares (trials)")
    p.add_argument("--real_share", default="", metavar="START[,START...]=SHARE",
                   help="with --session_shares equal: the sessions whose name begins so have this share of the real "
                        "kind's training windows together, the others the rest (a few recordings of another indicator "
                        "among many: 837963,832049=0.375). Validation stays as it is")
    p.add_argument("--silent_trial", type=float, default=0.0,
                   help="probability that a simulated trial has no activity at all")
    p.add_argument("--silent_frac", default="0,0",
                   help="lo,hi: otherwise this fraction (uniform) of a simulated trial has no activity")
    p.add_argument("--subtract_frac", type=float, default=0.0,
                   help="fraction of real training windows whose input is movie - activity (no fitted events)")
    p.add_argument("--fast_global_sd", type=float, default=0.0,
                   help="simulated fast field-wide brightness changes: largest SD (fraction), 0 = none")
    p.add_argument("--fast_field_sd", type=float, default=0.0,
                   help="simulated fast regional brightness changes: largest SD per field (fraction), 0 = none")
    p.add_argument("--n_fast_fields", type=int, default=3)
    p.add_argument("--dark_frac", default="0,0",
                   help="lo,hi: fraction (uniform) of footprint pixels of a simulated trial whose baseline is scaled "
                        "down by 0.02-0.3 (sources on nearly dark pixels)")
    p.add_argument("--val_fast", action="store_true",
                   help="also validate on held-out windows simulated with fast shared brightness changes (fast_*)")
    p.add_argument("--motion_sd", default="0,0",
                   help="lo,hi: simulated rigid residual motion, SD per axis uniform in this range (px; 0,0 = none)")
    p.add_argument("--motion_tau", default="0.5,40", help="lo,hi: its time constant, log-uniform (frames)")
    p.add_argument("--focus_sd", default="0,0",
                   help="lo,hi: simulated focus fluctuations, SD of the isotropic blur change (px^2; 0,0 = none)")
    p.add_argument("--local_sd", default="0,0",
                   help="lo,hi: simulated local (non-rigid) motion, SD of its fast and of its slow part (px; 0,0 = none)")
    p.add_argument("--val_motion", action="store_true",
                   help="also validate on held-out windows simulated with fast brightness changes, residual motion, "
                        "focus fluctuations and local motion at the measured sizes (motion_*)")
    p.add_argument("--exclude", default="", help="comma-separated sessions to leave out of training and validation")
    p.add_argument("--val_sessions", default="",
                   help="comma-separated validation sessions (best.pt is chosen on these); default: drawn at random "
                        "(--val_fraction)")
    p.add_argument("--val_trials", type=int, default=0, metavar="N",
                   help="validate on the last N trials of each session and path instead of on whole sessions, and train "
                        "on their other trials: for an indicator with too few recordings to hold whole ones out (0: off)")
    p.add_argument("--train_sessions", default="",
                   help="comma-separated training sessions (needs --val_sessions); default: all other sessions")
    p.add_argument("--max_train_s", type=float, default=0.0,
                   help="use only the first trials of each training session and path, up to this many seconds "
                        "(0: all)")
    p.add_argument("--keep_every", type=int, default=0,
                   help="also keep the model every this many steps (and at step 0 and the last) as "
                        "steps/step_<N>.pt (0: off)")
    p.add_argument("--val_free", action="store_true",
                   help="also validate on held-out windows simulated without activity (free_*)")
    p.add_argument("--init", default="", help="start from this checkpoint (e.g. a simulation-pretrained best.pt)")
    p.add_argument("--init_drop", action="store_true",
                   help="with --init: leave out the parts of the checkpoint that this network does not have (half-planes, "
                        "pooled features, ...) instead of stopping")
    p.add_argument("--init_skip_hp", type=int, default=0, metavar="N",
                   help="leave out the first N blocks of --init's half-plane branches (this network has only the later "
                        "ones; no effect where --init has as few already)")
    p.add_argument("--only", default="",
                   help="train only the parameters whose names start with one of these (comma-separated), e.g. head_fit: how "
                        "much of the field's fit counts (ModelConfig.field_fit), set anew after a training; needs --init")
    p.add_argument("--ema", type=float, default=0.0,
                   help="validate, select and save an exponential moving average of the weights, this decay per "
                        "optimizer step (0.995: a 200-step horizon), starting at the initial weights; the raw "
                        "weights are saved as model_raw (0: off)")
    p.add_argument("--l2sp", type=float, default=0.0,
                   help="with --init: after each step, move the weights back toward the initial ones by "
                        "lr x l2sp of the distance (decoupled L2-SP; at lr 1e-4, 10 is a 1000-step time constant; "
                        "0: off)")
    p.add_argument("--stats_cache", default="", help="folder for cached trial stats (default: <out>/stats)")
    p.add_argument("--stats_from", default="", help="copy cached trial stats from here first (e.g. an earlier run's)")
    p.add_argument("--sidecars", default="",
                   help="comma-separated stats overlay folders (<session>/<path>/<trial>_stats_v5.npz, e.g. a data "
                        "asset made by `slap2-f0 stats ROOT --out DIR`), searched after each trial's own sidecar")
    add_quality_arguments(p)
    p.add_argument("--w_mu", type=float, default=1.0, help="weight of the mean loss")
    p.add_argument("--w_var", type=float, default=0.1, help="weight of the noise (variance) loss")
    p.add_argument("--window_reach", type=int, default=254, help="frames beyond the gap for the blind window stats")
    p.add_argument("--max_log_correction", type=float, default=0.7, help="soft cap of |log| of the baseline correction")
    p.add_argument("--select", choices=["balanced", "balanced_free", "mse8", "loss"], default="balanced",
                   help="best.pt criterion on held-out windows: 8-frame MSE vs the mean image, averaged over "
                        "support and background (balanced; balanced_free adds labeled pixels of the activity-free "
                        "simulation, needs --val_free) or over all pixels (mse8), or the mean loss")
    p.add_argument("--select_on", default="",
                   help="validation set(s) for best.pt, with optional weights: real, sim, free, fast, motion, "
                        "e.g. real,fast or real:1,fast:0.5 (the weighted mean of each set's score); default: the "
                        "training data kind (real for --data mix)")
    p.add_argument("--val_pooled", action="store_true",
                   help="validation windows drawn from all validation sessions together (S0-S3 and earlier); "
                        "default: --val_windows windows per validation session, scores averaged over sessions")
    p.add_argument("--no_flip", action="store_true", help="no random flips of training windows (= --flip none)")
    p.add_argument("--flip", default="rows", choices=["rows", "both", "none"],
                   help="random flips of training windows: up/down only (rows, the DMD's short axis; default), "
                        "also left/right (both, v1-v6), or none. Never rotations: the microscope scans")
    p.add_argument("--motion_features", action="store_true",
                   help="box model: also the local displacement and blur seen in the surround, as the change they "
                        "make at the pixel (model.motion_features); warm-starts from checkpoints without them")
    # the deep architecture is the default (docs/plan.md, "Deep arm rerun"): --fuse_blocks 0 --branch_mlp 0
    # trains the shallow model (v9, the S4 control). A shallow --init checkpoint gets the new blocks as
    # identities (zero_out), so it starts out computing what it did
    p.add_argument("--fuse_blocks", type=int, default=4,
                   help="pointwise residual blocks after the two fusion layers (ModelConfig.fuse_blocks): more "
                        "processing after the branches are combined, same reach; starts out exactly as --init "
                        "(default 4, the deep architecture; 0 for the shallow model)")
    p.add_argument("--stats_width", type=int, default=0,
                   help="statistics encoder (ModelConfig.stats_width): channels of a per-pixel context made from "
                        "the trial's maps, which modulates every block of every branch and joins the fusion; "
                        "needs --regstats; starts out exactly as --init (0: none)")
    p.add_argument("--campbell_features", action="store_true",
                   help="statistics encoder: add Campbell cumulant event-size and skewness-gated mean-activity "
                        "fraction channels (ModelConfig.campbell_features); starts out exactly as --init")
    p.add_argument("--count_features", action="store_true",
                   help="statistics encoder: add log(n_fast) and log(n_blocks) channels and flags "
                        "(ModelConfig.count_features); starts out exactly as --init")
    p.add_argument("--svd_features", action="store_true",
                   help="statistics encoder: add length-normalised 8-frame shared-mode SVD variance share and "
                        "spatial weights (ModelConfig.svd_features); starts out exactly as --init")
    p.add_argument("--session_maps", action="store_true",
                   help="statistics encoder: also the session's maps (S9 plan 3a, ModelConfig.session_maps: "
                        "frame-weighted means over the session's trials of the path, sessionmaps); starts out "
                        "exactly as --init")
    p.add_argument("--gfpinj_session", choices=["fixed", "cumulant"], default="fixed",
                   help="gfpinj kind with --session_maps: the session's sources fixed and every trial with events "
                        "(fixed: the session maps take the trial's whole change) or only the rendered trial with "
                        "events (cumulant: its share)")
    p.add_argument("--pool_to_arms", action="store_true",
                   help="the past and future branches also read the pooled same-frame deviation of every frame "
                        "(ModelConfig.pool_to_arms; box model); starts out exactly as --init")
    p.add_argument("--pool_weights", type=int, default=0,
                   help="weighted same-frame pooling (ModelConfig.pool_weights): this many weightings of the "
                        "surround, each from the statistics encoder's context (box model with --stats_width); "
                        "starts out exactly as --init (0: none)")
    p.add_argument("--norm_channels", action="store_true",
                   help="every branch also reads the movie's deviation from the mean image as a fraction of it and "
                        "in photon-noise units (ModelConfig.norm_channels); starts out exactly as --init")
    p.add_argument("--mask_branch_inputs", action="store_true",
                   help="zero all 5 branch input channels on invalid/missing frames (ModelConfig.mask_branch_inputs)")
    p.add_argument("--hp_mod_in", action="store_true",
                   help="modulate HalfPlaneBranch inputs with the statistics context before its first spatial conv "
                        "(ModelConfig.hp_mod_in; box model with --stats_width); starts out exactly as --init")
    p.add_argument("--quiet_pool_weight", action="store_true",
                   help="add analytical inverse-excess surround pooling 1 / (1 + r2 + r3) to suppress active "
                        "synapses during synchronous barrages (ModelConfig.quiet_pool_weight); starts out as --init")
    p.add_argument("--frame_varfac", action="store_true",
                   help="pass 3-D per-frame varfac (frame, row, col) into make_inputs instead of trial-mean 2-D "
                        "varfac (ModelConfig.frame_varfac); compatible with 2-D exports via broadcasting")
    p.add_argument("--subpixel_features", action="store_true",
                   help="add 2 frame-level subpixel bilinear blur channels [4*fr*(1-fr), 4*fc*(1-fc)] to fusion "
                        "(ModelConfig.subpixel_features); starts out exactly as --init")
    p.add_argument("--shared_change", action="store_true",
                   help="add the changes that the whole field shares, fitted in every frame to its quiet pixels "
                        "(sharedchange; ModelConfig.shared_change), to the fusion and, gated, to the correction. "
                        "Needs --regstats. Without a field to fit it starts out exactly as --init")
    p.add_argument("--shared_images", choices=SHARED_IMAGES, default="modes",
                   help="with --shared_change: the images of that fit besides brightness, shift and focus: the other "
                        "trials' three shared modes, or the pixels' response to depth (depthimage), with the field's "
                        "brightness given as slow changes only (ModelConfig.shared_images)")
    p.add_argument("--field_fit", action="store_true",
                   help="the changes that the field shares (depth, shift, focus, stretch, slow brightness) are fitted before "
                        "the network and taken out of its movie (fieldfit; ModelConfig.field_fit); needs --regstats, and "
                        "goes without --shared_change and, as nothing has to see the output frame, --box_radius")
    p.add_argument("--depth_images", default="",
                   help="folders (comma-separated) with the trials' depth images, <session>/<stem>_DEPTHIMAGE-80Hz.h5 "
                        "(code/depth_images.py), for trials that have none beside their statistics files")
    p.add_argument("--others_maps", action="store_true",
                   help="the statistics encoder reads the slow variance and the shared modes of the recording's other "
                        "trials (othertrials) instead of the trial's own, which hold the noise of its frames "
                        "(ModelConfig.others_maps)")
    p.add_argument("--others_drop", type=float, default=0.0,
                   help="with either: share of the training windows without the other trials' maps, as in a recording "
                        "of one trial (WindowConfig.others_drop)")
    p.add_argument("--pointwise_init", choices=["rezero", "zero_out"], default="zero_out",
                   help="how --fuse_blocks/--branch_mlp blocks start: rezero (scale 0; their weights get no gradient "
                        "until the scale moves, and warm-started they stayed off in S4's deep arm) or zero_out "
                        "(scale 1, last weights 0; the default); both start as the identity")
    p.add_argument("--branch_mlp", type=int, default=1,
                   help="pointwise residual blocks after every dilated block of every branch "
                        "(ModelConfig.branch_mlp): more nonlinear processing of the same window, same reach "
                        "(default 1, the deep architecture; 0 for the shallow model)")
    p.add_argument("--edge_features", action="store_true",
                   help="per-side window statistics into the fusion and edge-gated corrections of the baseline and "
                        "noise (ModelConfig.edge_features); starts out exactly as the --init checkpoint")
    p.add_argument("--hp_shared", action="store_true",
                   help="one half-plane trunk for all four directions (v6) instead of one per direction")
    p.add_argument("--photon_zeros", action="store_true",
                   help="simulate realistic low counts (zero-inflated, never negative; SimConfig.photon_zeros); "
                        "validation simulations too")
    p.add_argument("--pz_legacy", action="store_true",
                   help="with --photon_zeros: draw the low counts as up to 2026-11-21 (v7-v9, S0-S3), whose noise "
                        "had about half the measured correlations and too much skew (SimConfig.pz_legacy)")
    p.add_argument("--shuffle_prob", type=float, default=0.0,
                   help="share of simulated trials with shuffled activity timing (no stimulus rhythm)")
    p.add_argument("--photon_gain", default="1,1",
                   help="lo,hi: simulated windows multiply the template's gain (counts per photon) by a factor "
                        "log-uniform in this range, the noise of a dimmer session (1,1 = off; SimConfig.photon_gain)")
    p.add_argument("--val_fraction", type=float, default=0.2)
    p.add_argument("--val_windows", type=int, default=256)
    p.add_argument("--val_every", type=int, default=1000)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--device", default="auto")
    p.add_argument("--amp", choices=("auto", "bf16", "fp16"), default="auto",
                   help="mixed precision's type on the GPU (auto: bf16 where the GPU computes in it, else fp16, as on a T4)")
    p.add_argument("--no_amp", action="store_true", help="disable mixed precision on the GPU")
    p.add_argument("--no_compile", action="store_true", help="no torch.compile (default: compiled when Triton is installed)")
    p.add_argument("--no_cudnn_benchmark", action="store_true", help="cuDNN's default algorithms instead of autotuning")
    p.add_argument("--compile_log", action="store_true",
                   help="log each torch.compile recompilation with the guard that failed, and each graph break")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--save_every", type=int, default=1000)
