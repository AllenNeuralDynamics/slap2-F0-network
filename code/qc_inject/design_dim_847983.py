"""Vendored for the stage capsule's qc_inject mode (code/qc_inject.py) from D:/GIAnT_testdata/siloref/detect/scripts/design_dim_847983.py: unchanged but for TRUTH0, now QC_TRUTH0 (the gfp_inj60 copy's injection_truth.h5), and the brightness patch is clipped to the image (a source within 6 px of its edge made it fail; inside, the same values).

Design the dim-source GFP copy for GIAnT-Python#51 (seeding of dim sources).

Source positions in the path frame of 847983_inj (same trials, registration
and trial shifts as 847983_inj and 847983_pairs). Two kinds of dim source,
each at six brightness levels SCALES (a per-source factor on every event
size; event sizes are otherwise the module's draws: classes 0.25-8 in 200 Hz
frame units at equal weights, rate 1 Hz):

* 'isolated': a dim source >= MIN_OTHER_PX from every other source;
* 'near': a dim source at SEPS px (2, 3 or 4) from a bright one (scale
  BRIGHT, as the bright member of 847983_pairs' 1:3 pairs), the pair
  >= MIN_OTHER_PX from every other source.

Positions are random sub-pixel centres on candidate pixels (labeled, imaged in
every trial, >= 5 px from pixels without data), as design_pairs_847983.py
(copied from there: candidates(), brightness(), the greedy placement).

usage: design_dim_847983.py OUT_DIR [--dry]
"""

import csv
import json
import os
import math
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

from giant_python.simulation import injection as inj

SCALES = (0.05, 0.09, 0.16, 0.28, 0.5, 1.0)
SEPS = (2.0, 3.0, 4.0)
BRIGHT = 3.0
N_ISOLATED = 7  # per level and path
N_NEAR = 2  # per level, separation and path
MIN_OTHER_PX = 10.0
N_RESTARTS = 20
SEED = 847987
TRUTH0 = os.environ["QC_TRUTH0"]


def candidates(mean_image, valid):
    """Candidate pixels as place_sources finds them (default placement)."""
    ps = inj.PlacementSettings()
    m = np.where(valid, mean_image, np.nan)
    edge = ndimage.distance_transform_edt(np.pad(valid, 1))[1:-1, 1:-1]
    return inj.labeled_pixels(m, ps.label_factor) & valid & (edge >= ps.edge_px)


def brightness(mean_image, pos, sigma=1.33):
    """Mean image under a Gaussian footprint (weights summing to 1)."""
    fp = inj.GaussianFootprint(sigma, 4.0)
    patch, (r0, c0) = inj.footprint_patch(fp, pos, 6)
    # the patch's part inside the image (qc_inject: it ran over the top or left edge as a wrapped slice and over the
    # bottom or right edge as an index error; inside the image nothing changes)
    ra, ca = max(r0, 0), max(c0, 0)
    rb, cb = min(r0 + patch.shape[0], mean_image.shape[0]), min(c0 + patch.shape[1], mean_image.shape[1])
    img = mean_image[ra:rb, ca:cb]
    patch = patch[ra - r0: rb - r0, ca - c0: cb - c0]
    ok = np.isfinite(img)
    if not ok.any():
        return float("nan")
    return float(np.sum(patch[ok] * img[ok]) / np.sum(patch[ok]))


def design_path(cand, rng):
    """Greedy placement: near pairs first (largest deficit first), then the
    isolated sources; returns the units placed and the counts."""
    shape = cand.shape
    pix = np.argwhere(cand)
    want = {("near", s, d): N_NEAR for s in SCALES for d in SEPS}
    want.update({("isolated", s, 0.0): N_ISOLATED for s in SCALES})
    count = {k: 0 for k in want}
    pts = np.zeros((0, 2))
    units = []

    def ok(p):
        """A position on a candidate pixel."""
        q = np.rint(p).astype(int)
        return 0 <= q[0] < shape[0] and 0 <= q[1] < shape[1] and cand[q[0], q[1]]

    def far(p):
        """At least MIN_OTHER_PX from every placed source."""
        return (not pts.size) or np.min(np.hypot(*(pts - p).T)) >= MIN_OTHER_PX

    for i in rng.permutation(len(pix)):
        c = pix[i] + rng.uniform(-0.5, 0.5, 2)
        need = [k for k in sorted(want, key=lambda k: (k[0] != "near", count[k] - want[k], rng.random()))
                if count[k] < want[k]]
        if not need:
            break
        for kind, s, d in need[:6]:
            if kind == "isolated":
                if ok(c) and far(c):
                    units.append(dict(kind=kind, scale=s, sep=0.0, dim=c, bright=None))
                    pts = np.vstack([pts, c])
                    count[(kind, s, d)] += 1
                    break
                continue
            placed = False
            for _ in range(8):
                a = rng.uniform(-180, 180)
                u = np.array([math.sin(math.radians(a)), math.cos(math.radians(a))])
                b = c + d * u
                if ok(c) and ok(b) and far(c) and far(b):
                    units.append(dict(kind=kind, scale=s, sep=d, dim=c, bright=b, angle=a))
                    pts = np.vstack([pts, c, b])
                    count[(kind, s, d)] += 1
                    placed = True
                    break
            if placed:
                break
    missing = sum(want[k] - count[k] for k in want)
    return units, count, missing


def main():
    """Write design.json and sources.csv (or print the counts with --dry)."""
    out = Path(sys.argv[1])
    dry = "--dry" in sys.argv
    truth = inj.read_truth(TRUTH0)
    rng = np.random.default_rng(SEED)
    rows, result, report = [], {}, {}
    for dmd in (1, 2):
        P = truth["paths"][dmd]
        cand = candidates(P["mean_image"], P["valid"])
        best = None
        for _ in range(N_RESTARTS):
            units, count, missing = design_path(cand, rng)
            if best is None or missing < best[2]:
                best = (units, count, missing)
        units, count, missing = best
        print(f"path {dmd}: {cand.sum()} candidate pixels; {len(units)} units, missing {missing}")
        report[dmd] = dict(units=len(units), missing=missing)
        if dry:
            continue
        pos, scale, role, unit_id, partner = [], [], [], [], []
        for u_id, u in enumerate(units):
            j = len(pos)
            pos.append(u["dim"])
            scale.append(u["scale"])
            role.append(u["kind"])
            unit_id.append(u_id)
            partner.append(j + 1 if u["kind"] == "near" else -1)
            if u["kind"] == "near":
                pos.append(u["bright"])
                scale.append(BRIGHT)
                role.append("bright")
                unit_id.append(u_id)
                partner.append(j)
        pos = np.array(pos)
        for j, p in enumerate(pos):
            drop = [j] + ([partner[j]] if partner[j] >= 0 else [])
            others = np.delete(pos, drop, 0)
            sep = units[unit_id[j]]["sep"]
            rows.append(dict(
                path=dmd, source=j, role=role[j], unit=unit_id[j], partner=partner[j],
                size_scale=scale[j], sep_px=sep, r=round(float(p[0]), 4), c=round(float(p[1]), 4),
                nearest_nonpartner_px=round(float(np.min(np.hypot(*(others - p).T))), 3),
                local_brightness=round(brightness(P["mean_image"], p), 4)))
        result[str(dmd)] = dict(positions_rc=pos.tolist(), size_scale=scale, role=role)
    print(json.dumps(report))
    if dry:
        return
    out.mkdir(parents=True, exist_ok=True)
    meta = dict(seed=SEED, scales=SCALES, seps=SEPS, bright=BRIGHT, n_isolated=N_ISOLATED,
                n_near=N_NEAR, min_other_px=MIN_OTHER_PX, n_restarts=N_RESTARTS,
                frame="path frame of 847983_inj (original's registration, first injected trial)",
                truth0=TRUTH0,
                trial_shift_rc={str(d): truth["paths"][d]["trial_shift_rc"].tolist() for d in (1, 2)})
    with open(out / "design.json", "w") as f:
        json.dump(dict(meta=meta, paths=result), f, indent=1)
    with open(out / "sources.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("wrote", out)


if __name__ == "__main__":
    main()
