"""Vendored for the stage capsule's qc_inject mode (code/qc_inject.py) from D:/GIAnT_testdata/siloref/injection/scripts/inject_pairs_847983.py: unchanged but for the local paths, now QC_ORIG_TABLE (the original's registered trial table). The events' kinetics come from QC_INJ_KINETICS (JSON of tau_s, rise_s, min_interval_s, edge_s) where a recipe sets them (iGluSnFR4s sets); unset, the injection tool's defaults as before.

Inject the close-pair GFP copy (WP7a stage 2, dataset 1).

Same session, trials (1-5 x DMD1-2), registration, trial shifts, event
settings (rate 1 Hz, dead time 0.1 s, sizes 0.25-8 in 200 Hz frame units,
equal class weights, tau 24 ms, instant rise) and footprint (Gaussian sigma
1.33 px) as 847983_inj; only the placement differs (design_pairs_847983.py)
and the seed (847985).

Brightness ratio 1:3: the bright member of a ratio-3 pair has every event
size multiplied by 3 (size classes 0.75-24 in frame units); its partner and
all other sources keep the drawn size class. This is done by wrapping
``draw_events``: the onsets and classes are the module's draws (no extra
random numbers), only the bright sources' sizes are scaled, so the truth's
events, ``trace`` and ``trace_frames`` and the injected photons all carry
the scaled sizes; ``events/size_class`` keeps the drawn class (0-5).

usage: inject_pairs_847983.py DESIGN_DIR OUT_DIR   (env INJ_DEVICE: auto|cpu|cuda)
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
positions = {int(p): np.array(v["positions_rc"]) for p, v in D["paths"].items()}
scale = {int(p): np.array(v["size_scale"]) for p, v in D["paths"].items()}
shifts = {int(p): np.array(v) for p, v in D["meta"]["trial_shift_rc"].items()}

_current = {"dmd": None}
_draw = inj.draw_events
_path = inj._inject_path


def draw_events_scaled(n_sources, *args, **kwargs):
    """The module's draw, with the bright sources' sizes multiplied."""
    ev = _draw(n_sources, *args, **kwargs)
    s = scale[_current["dmd"]]
    assert s.size == n_sources
    return inj.Events(ev.source, ev.trial, ev.onset_line, ev.size_class,
                      ev.size * s[ev.source])


def inject_path_tracked(ctx, cells, options):
    """Remember which path is being injected."""
    _current["dmd"] = int(ctx["dmd"])
    return _path(ctx, cells, options)


inj.draw_events = draw_events_scaled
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
    settings=settings,
)
summary["wall_s"] = time.time() - t0
for name in ("design.json", "pairs.csv", "sources.csv"):
    shutil.copy2(design_dir / name, out / name)
print(json.dumps(summary, indent=1, default=str))
