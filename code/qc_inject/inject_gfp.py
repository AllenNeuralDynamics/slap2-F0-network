"""Vendored for the stage capsule's qc_inject mode (code/qc_inject.py) from D:/GIAnT_testdata/siloref/injection/scripts/inject_847983.py: unchanged but for the local paths, now QC_ORIG_TABLE (the original's registered trial table), and the injection device, now INJ_DEVICE (default auto, as before). The events' kinetics come from QC_INJ_KINETICS (JSON of tau_s, rise_s, min_interval_s, edge_s) where a recipe sets them (iGluSnFR4s sets); unset, the injection tool's defaults as before.

Inject events into the GFP control 847983 (5 trials x 2 paths): the first
SLAP2 ground-truth dataset of WP6a.

usage: inject_847983.py OUT_DIR [RATE_HZ] [N_SOURCES]
RATE_HZ 0 makes the no-event copy of gate item 1.
"""
import json
import os
import logging
import sys
import time

from giant_python.simulation import injection as inj

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
out = sys.argv[1]
rate = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
n_src = int(sys.argv[3]) if len(sys.argv) > 3 else 60
settings = inj.InjectionSettings(rate_hz=rate, seed=847983, device=os.environ.get("INJ_DEVICE", "auto"),
    **json.loads(os.environ.get("QC_INJ_KINETICS") or "{}"),
    # no events: nothing to calibrate or render
    **({} if rate > 0 else dict(size_reference="tissue", frame_traces=False)))
t0 = time.time()
summary = inj.inject_session(
    os.environ["QC_ORIG_TABLE"],
    out,
    n_sources=n_src,
    settings=settings,
)
summary["wall_s"] = time.time() - t0
print(json.dumps(summary, indent=1, default=str))
