"""Vendored for the stage capsule's qc_inject mode (code/qc_inject.py) from D:/GIAnT_testdata/siloref/detect/scripts/design_ext_847983.py: unchanged (TRUTH0 and the brightness patch come from design_dim_847983).

Design the extended-source GFP copy (847983_ext): are large spots one source or many?

Units (objects), each >= MIN_OTHER_PX from every other, at three brightness levels SCALES (a factor on
every event size, as design_dim_847983.py), N_PER units per kind, level and path:

* 'point'  : one source, Gaussian footprint sigma 1.33 px (reference);
* 'wide'   : one source, Gaussian footprint sigma WIDE_SIGMA px (an extended structure whose events
             all look the same);
* 'dist10', 'dist15': N_MICRO point sources (sigma 1.33) at uniform random positions in a disk of
             radius 1.0 / 1.5 px around the unit's centre; each keeps 1 / N_MICRO of its drawn events
             (inject_ext_847983.py), so the unit fires at the rate of one source but each event at
             another position: a continuum of event positions;
* 'pair15', 'pair20': two independent point sources 1.5 / 2.0 px apart, equal brightness.

Positions in the path frame of 847983_inj (as the dim set); placement as design_dim_847983.py
(candidate pixels, greedy).

usage: design_ext_847983.py OUT_DIR [--dry]
"""

import csv
import json
import os
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from design_dim_847983 import TRUTH0, brightness, candidates  # noqa: E402

from giant_python.simulation import injection as inj  # noqa: E402

SCALES = (0.28, 0.5, 1.0)
KINDS = ("point", "wide", "dist10", "dist15", "pair15", "pair20")
N_PER = 3
WIDE_SIGMA = 2.0
N_MICRO = 12
MIN_OTHER_PX = 10.0
N_RESTARTS = 20
SEED = 847991


def members(kind, c, rng):
    """Source positions of a unit centred at c (list), and their footprint sigmas."""
    if kind == "point":
        return [c], [1.33]
    if kind == "wide":
        return [c], [WIDE_SIGMA]
    if kind.startswith("dist"):
        rad = int(kind[4:]) / 10.0
        pts = []
        while len(pts) < N_MICRO:
            q = rng.uniform(-rad, rad, 2)
            if np.hypot(*q) <= rad:
                pts.append(c + q)
        return pts, [1.33] * N_MICRO
    sep = int(kind[4:]) / 10.0
    a = rng.uniform(-180, 180)
    u = np.array([math.sin(math.radians(a)), math.cos(math.radians(a))])
    return [c - sep / 2 * u, c + sep / 2 * u], [1.33, 1.33]


def design_path(cand, rng):
    """Greedy placement of the units; returns them and the number missing."""
    shape = cand.shape
    pix = np.argwhere(cand)
    want = {(k, s): N_PER for k in KINDS for s in SCALES}
    count = {k: 0 for k in want}
    centres = np.zeros((0, 2))
    units = []

    def ok(p):
        q = np.rint(p).astype(int)
        return 0 <= q[0] < shape[0] and 0 <= q[1] < shape[1] and cand[q[0], q[1]]

    for i in rng.permutation(len(pix)):
        c = pix[i] + rng.uniform(-0.5, 0.5, 2)
        need = [k for k in sorted(want, key=lambda k: (count[k] - want[k], rng.random())) if count[k] < want[k]]
        if not need:
            break
        if centres.size and np.min(np.hypot(*(centres - c).T)) < MIN_OTHER_PX:
            continue
        kind, s = need[0]
        pts, sig = members(kind, c, rng)
        if not all(ok(p) for p in pts):
            continue
        units.append(dict(kind=kind, scale=s, centre=c, pts=pts, sigma=sig))
        centres = np.vstack([centres, c])
        count[(kind, s)] += 1
    return units, sum(want[k] - count[k] for k in want)


def main():
    """Write design.json and sources.csv."""
    out = Path(sys.argv[1])
    dry = "--dry" in sys.argv
    truth = inj.read_truth(TRUTH0)
    rng = np.random.default_rng(SEED)
    rows, result = [], {}
    for dmd in (1, 2):
        P = truth["paths"][dmd]
        cand = candidates(P["mean_image"], P["valid"])
        best = None
        for _ in range(N_RESTARTS):
            units, missing = design_path(cand, rng)
            if best is None or missing < best[1]:
                best = (units, missing)
        units, missing = best
        print(f"path {dmd}: {cand.sum()} candidate pixels; {len(units)} units, missing {missing}")
        if dry:
            continue
        pos, scale, sigma, thin = [], [], [], []
        for u_id, u in enumerate(units):
            for m, (p, sg) in enumerate(zip(u["pts"], u["sigma"])):
                j = len(pos)
                pos.append(p)
                scale.append(u["scale"])
                sigma.append(sg)
                thin.append(N_MICRO if u["kind"].startswith("dist") else 1)
                rows.append(dict(path=dmd, source=j, unit=u_id, kind=u["kind"], member=m, size_scale=u["scale"],
                                 sigma_px=sg, keep_1_in=thin[-1], r=round(float(p[0]), 4), c=round(float(p[1]), 4),
                                 unit_r=round(float(u["centre"][0]), 4), unit_c=round(float(u["centre"][1]), 4),
                                 local_brightness=round(brightness(P["mean_image"], p), 4)))
        result[str(dmd)] = dict(positions_rc=np.array(pos).tolist(), size_scale=scale, sigma_px=sigma, keep_1_in=thin)
    if dry:
        return
    out.mkdir(parents=True, exist_ok=True)
    meta = dict(seed=SEED, scales=SCALES, kinds=KINDS, n_per=N_PER, wide_sigma=WIDE_SIGMA, n_micro=N_MICRO,
                min_other_px=MIN_OTHER_PX, frame="path frame of 847983_inj", truth0=TRUTH0,
                trial_shift_rc={str(d): truth["paths"][d]["trial_shift_rc"].tolist() for d in (1, 2)})
    with open(out / "design.json", "w") as f:
        json.dump(dict(meta=meta, paths=result), f, indent=1)
    with open(out / "sources.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("wrote", out, len(rows), "sources")


if __name__ == "__main__":
    main()
