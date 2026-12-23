"""Vendored for the stage capsule's qc_inject mode (code/qc_inject.py) from D:/GIAnT_testdata/siloref/detect/scripts/inject_ext_847983.py: unchanged but for the local paths, now QC_ORIG_TABLE (the original's registered trial table). The events' kinetics come from QC_INJ_KINETICS (JSON of tau_s, rise_s, min_interval_s, edge_s) where a recipe sets them (iGluSnFR4s sets); unset, the injection tool's defaults as before.

Inject the extended-source GFP copy (847983_ext), as inject_dim_847983.py: same session, trials,
registration, trial shifts and event settings (rate 1 Hz, dead time 0.1 s, size classes 0.25-8 in
200 Hz frame units, tau 24 ms, instant rise) as 847983_inj; placement, per-source size scale,
footprint width and event thinning from design_ext_847983.py:

* every event of source j has the drawn size times size_scale[j];
* a source with keep_1_in = N keeps each drawn event with probability 1 / N (a seeded draw), so a
  'dist' unit of N micro-sources fires at the rate of one source, each event at one member;
* source j's footprint is a Gaussian of sigma_px[j] (zero beyond 4 sigmas).

usage: inject_ext_847983.py DESIGN_DIR OUT_DIR   (env INJ_DEVICE: auto|cpu|cuda)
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
P = {int(p): v for p, v in D["paths"].items()}
positions = {p: np.array(v["positions_rc"]) for p, v in P.items()}
scale = {p: np.array(v["size_scale"]) for p, v in P.items()}
keep = {p: np.array(v["keep_1_in"]) for p, v in P.items()}
_fps = {}  # one footprint object per width: the injection groups sources by footprint object
footprints = {p: [_fps.setdefault(float(s), inj.GaussianFootprint(float(s), 4.0)) for s in v["sigma_px"]]
              for p, v in P.items()}
shifts = {int(p): np.array(v) for p, v in D["meta"]["trial_shift_rc"].items()}

_current = {"dmd": None}
_draw = inj.draw_events
_path = inj._inject_path


def draw_events_ext(n_sources, *args, **kwargs):
    """The module's draw, thinned per source (keep_1_in) and with sizes scaled per source."""
    ev = _draw(n_sources, *args, **kwargs)
    d = _current["dmd"]
    s, k = scale[d], keep[d]
    assert s.size == n_sources
    rng = np.random.default_rng([int(D["meta"]["seed"]), d, 7])
    m = rng.random(len(ev.source)) < 1.0 / k[ev.source]
    ev = ev.select(m)
    return inj.Events(ev.source, ev.trial, ev.onset_line, ev.size_class, ev.size * s[ev.source])


def inject_path_tracked(ctx, cells, options):
    """Remember which path is being injected."""
    _current["dmd"] = int(ctx["dmd"])
    return _path(ctx, cells, options)


inj.draw_events = draw_events_ext
inj._inject_path = inject_path_tracked

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
settings = inj.InjectionSettings(rate_hz=1.0, seed=int(D["meta"]["seed"]),
                                 device=os.environ.get("INJ_DEVICE", "auto"),
                                 **json.loads(os.environ.get("QC_INJ_KINETICS") or "{}"))
t0 = time.time()
summary = inj.inject_session(
    os.environ["QC_ORIG_TABLE"],
    out,
    positions=positions,
    trial_shifts=shifts,
    footprints=footprints,
    settings=settings,
)
summary["wall_s"] = time.time() - t0
for name in ("design.json", "sources.csv"):
    shutil.copy2(design_dir / name, out / name)
print(json.dumps(summary, indent=1, default=str))
