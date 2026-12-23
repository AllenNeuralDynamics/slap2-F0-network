"""Vendored for the stage capsule's qc_inject mode (code/qc_inject.py) from D:/GIAnT_testdata/siloref/loceval/scripts/coact_inject.py: its GFP branch only, unchanged but for the local path, now QC_ORIG_TABLE (the original's registered trial table). The events' kinetics come from QC_INJ_KINETICS (JSON of tau_s, rise_s, min_interval_s, edge_s) where a recipe sets them (iGluSnFR4s sets); unset, the injection tool's defaults as before.

Inject a co-active set (loceval, 2026-12-05) designed by coact_design.py.

The injection is the module's (giant_python.simulation.injection, the tree of dev f2116b1 snapshotted in
loceval/code/dev_f2116b1/src); only the event draw is replaced, by wrapping ``draw_events`` as
injection/scripts/inject_pairs_847983.py does for its 1:3 sizes:

- a source without a partner, or with shared fraction 0, gets the module's renewal train at the full rate (each
  interval 0.1 s dead time plus an exponential of mean 1 / rate);
- a pair with shared fraction f > 0 gets one common train at rate f (the same onsets for both members) and each
  member a private train at rate 1 - f, drawn as the module draws its trains (the dead time within each train); a
  private onset within the dead time of a common one is dropped, as the module does for its ``sync_share``, so the
  dead time holds over the union of a member's events;
- sizes are drawn independently per member and event from the size classes (the module's draw); the bright member
  of a ratio-3 pair has 3x each drawn size (``events/size_class`` keeps the drawn class).

All randomness comes from the generator the module passes (keyed by seed, path and trial). A joint event is
recognised in the truth by an onset identical to one of the partner's; coact_truth.py writes that table.

usage: coact_inject.py DESIGN_DIR OUT_DIR   (env INJ_DEVICE: auto|cpu|cuda)
"""

import json
import logging
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

from giant_python.simulation import injection as inj

design_dir, out = Path(sys.argv[1]), Path(sys.argv[2])
with open(design_dir / "design.json") as f:
    D = json.load(f)
meta = D["meta"]
P = {int(p): v for p, v in D["paths"].items()}
positions = {p: np.array(v["positions_rc"]) for p, v in P.items()}
shifts = {p: np.array(v["trial_shift_rc"]) for p, v in P.items()}

_current = {"dmd": None}
_path = inj._inject_path


def draw_events_coact(n_sources, first_line, last_line, line_period_s, settings, rng, trial=1):
    """Renewal trains per source, with common trains for the pairs of shared fraction above 0."""
    d = P[_current["dmd"]]
    partner = np.asarray(d["partner"], int)
    frac = np.asarray(d["shared_fraction"], float)
    scale = np.asarray(d["size_scale"], float)
    assert partner.size == n_sources
    edge = settings.edge_s / line_period_s
    lo, hi = float(first_line) + edge, float(last_line) - edge
    if settings.rate_hz <= 0 or n_sources == 0 or hi <= lo:
        return inj.Events.empty()
    mean_gap = 1.0 / settings.rate_hz / line_period_s
    dead = settings.min_interval_s / line_period_s
    n_draw = [int((hi - lo) / (mean_gap + dead) * 1.5) + 20]

    def train(mean):
        """Onsets of one renewal train (the module's draw)."""
        n = n_draw[0]
        while True:
            gaps = rng.exponential(mean, n) + dead
            gaps[0] -= dead
            t = lo + np.cumsum(gaps)
            if t[-1] > hi:
                n_draw[0] = n
                return t[t <= hi]
            n *= 2

    def thin(t, common):
        """Drop own onsets within the dead time of a common one."""
        if not (t.size and common.size):
            return t
        k = np.searchsorted(common, t)
        after = np.abs(common[np.minimum(k, common.size - 1)] - t)
        before = np.abs(t - common[np.maximum(k - 1, 0)])
        return t[np.minimum(after, before) >= dead]

    onsets = {}
    for j in range(n_sources):
        if j in onsets:
            continue
        k, f = int(partner[j]), float(frac[j])
        if k < 0 or f <= 0:
            onsets[j] = train(mean_gap)
            continue
        assert partner[k] == j and frac[k] == f
        common = train(mean_gap / f)
        for m in (j, k):
            own = train(mean_gap / (1.0 - f)) if f < 1 else np.zeros(0)
            onsets[m] = np.sort(np.concatenate([thin(own, common), common]))
    parts = []
    classes = np.asarray(settings.size_classes, dtype=np.float64)
    for j in range(n_sources):
        t = onsets[j]
        cls = rng.choice(len(classes), t.size, p=settings.weights)
        parts.append(inj.Events(np.full(t.size, j, dtype=np.int64), np.full(t.size, int(trial), dtype=np.int64), t,
                                cls.astype(np.int64), classes[cls] * scale[j]))
    return inj.Events.concat(parts)


def inject_path_tracked(ctx, cells, options):
    """Remember which path is being injected."""
    _current["dmd"] = int(ctx["dmd"])
    return _path(ctx, cells, options)


inj.draw_events = draw_events_coact
inj._inject_path = inject_path_tracked

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
settings = inj.InjectionSettings(rate_hz=1.0, seed=int(meta["seed"]), device=os.environ.get("INJ_DEVICE", "auto"),
                                 **json.loads(os.environ.get("QC_INJ_KINETICS") or "{}"))
t0 = time.time()
if meta["recording"] != "847983":
    raise SystemExit(f"only the GFP (847983) design is vendored, not {meta['recording']}")
summary = inj.inject_session(
    os.environ["QC_ORIG_TABLE"], out,
    positions=positions, trial_shifts=shifts, settings=settings)
summary["wall_s"] = time.time() - t0
for name in ("design.json", "pairs.csv", "sources.csv"):
    shutil.copy2(design_dir / name, out / name)
print(json.dumps(summary, indent=1, default=str))
