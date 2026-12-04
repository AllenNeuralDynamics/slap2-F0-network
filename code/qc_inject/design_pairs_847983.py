"""Vendored for the stage capsule's qc_inject mode (code/qc_inject.py) from D:/GIAnT_testdata/siloref/injection/scripts/design_pairs_847983.py: unchanged but for TRUTH0, now QC_TRUTH0 (the gfp_inj60 copy's injection_truth.h5), and the brightness patch is clipped to the image (a source within 6 px of its edge made it fail; inside, the same values).

Design the close-pair GFP copy (WP7a stage 2, dataset 1): source positions
in the path frame of 847983_inj (same trials, registration and trial shifts).

Pairs with independent event trains at centre separations SEPS (px), each at
equal brightness (ratio 1) and at 1:3 (ratio 3: the bright member's event
sizes are 3 x the drawn size class; the dim member keeps the size classes of
the first copy). Orientation classes relative to the scan lines, which run
along image columns: 'along' (pair axis within 22.5 deg of the column axis),
'across' (within 22.5 deg of the row axis), 'oblique' (22.5-67.5 deg).
Centres are random sub-pixel positions on candidate pixels (labeled, data in
every trial, >= 5 px from pixels without data); both members' nearest pixels
must be candidates too. Every source keeps MIN_OTHER_PX from every source
other than its partner (members of other pairs and controls).

usage: design_pairs_847983.py OUT_DIR [--dry]   (env MIN_OTHER_PX, N_RESTARTS)
"""

import csv
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

from giant_python.simulation import injection as inj

SEPS = (1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
RATIOS = (1, 3)
ORIENTS = ("along", "across", "oblique")
MIN_OTHER_PX = float(os.environ.get("MIN_OTHER_PX", "10"))
N_RESTARTS = int(os.environ.get("N_RESTARTS", "20"))
N_CONTROLS = 18
SEED = 847985
TRUTH0 = os.environ["QC_TRUTH0"]
CELLS = [(s, r, o) for s in SEPS for r in RATIOS for o in ORIENTS]


def candidates(mean_image, valid):
    """Candidate pixels as place_sources finds them (default placement)."""
    ps = inj.PlacementSettings()
    m = np.where(valid, mean_image, np.nan)
    edge = ndimage.distance_transform_edt(np.pad(valid, 1))[1:-1, 1:-1]
    return inj.labeled_pixels(m, ps.label_factor) & valid & (edge >= ps.edge_px)


def draw_angle(orient, rng):
    """Pair axis angle from the column (scan-line) axis, degrees in [-90, 90)."""
    if orient == "along":
        a = rng.uniform(-22.5, 22.5)
    elif orient == "across":
        a = 90.0 + rng.uniform(-22.5, 22.5)
    else:
        a = rng.choice([-1.0, 1.0]) * rng.uniform(22.5, 67.5)
    return (a + 90.0) % 180.0 - 90.0


def orient_class(angle):
    """Orientation class of an angle (degrees from the column axis)."""
    a = abs((angle + 90.0) % 180.0 - 90.0)
    return "along" if a < 22.5 else ("across" if a > 67.5 else "oblique")


def cell_targets(dmd):
    """Pairs wanted per (separation, ratio, orientation) on a path: 4 per
    condition and path; over both paths 3, 3, 2 per orientation, the short
    orientation rotating over the conditions."""
    out = {}
    for i, (s, r) in enumerate((s, r) for s in SEPS for r in RATIOS):
        short = i % 3
        rest = [o for o in range(3) if o != short]
        n = {short: 1, rest[0]: 2 if dmd == 1 else 1, rest[1]: 1 if dmd == 1 else 2}
        for o in range(3):
            out[(s, r, ORIENTS[o])] = n[o]
    return out


def design_path(cand, rng, target, max_tries=8, max_cells=6):
    """Greedy placement of pairs, largest deficit first, up to target."""
    shape = cand.shape
    pix = np.argwhere(cand)
    count = {c: 0 for c in CELLS}
    members = np.zeros((0, 2))
    pairs = []

    def ok(p):
        q = np.rint(p).astype(int)
        return (0 <= q[0] < shape[0] and 0 <= q[1] < shape[1]
                and cand[q[0], q[1]])

    def far(p):
        return (not members.size) or np.min(np.hypot(*(members - p).T)) >= MIN_OTHER_PX

    for i in rng.permutation(len(pix)):
        c = pix[i] + rng.uniform(-0.5, 0.5, 2)
        if members.size and np.min(np.hypot(*(members - c).T)) < MIN_OTHER_PX - 3.0:
            continue
        need = [k for k in sorted(CELLS, key=lambda k: (count[k] - target[k], rng.random()))
                if count[k] < target[k]]
        if not need:
            break
        placed = False
        for cell in need[:max_cells]:
            s, r, o = cell
            for _ in range(max_tries):
                a = draw_angle(o, rng)
                u = np.array([math.sin(math.radians(a)), math.cos(math.radians(a))])
                m1, m2 = c - 0.5 * s * u, c + 0.5 * s * u
                if ok(m1) and ok(m2) and far(m1) and far(m2):
                    bright = int(rng.integers(2)) if r == 3 else -1
                    pairs.append(dict(sep=s, ratio=r, orient=o, angle=a,
                                      centre=c, m=(m1, m2), bright=bright))
                    count[cell] += 1
                    members = np.vstack([members, m1, m2])
                    placed = True
                    break
            if placed:
                break
    return pairs, count, members


def controls(cand, members, rng, n):
    """Isolated sources at sub-pixel positions, MIN_OTHER_PX from all."""
    pix = np.argwhere(cand)
    out = []
    pts = members.copy()
    for i in rng.permutation(len(pix)):
        if len(out) >= n:
            break
        c = pix[i] + rng.uniform(-0.5, 0.5, 2)
        if not cand[tuple(np.rint(c).astype(int))]:
            continue
        if pts.size and np.min(np.hypot(*(pts - c).T)) < MIN_OTHER_PX:
            continue
        out.append(c)
        pts = np.vstack([pts, c])
    return np.array(out).reshape(-1, 2)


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


def best_design(cand, rng, target):
    """The restart with the fewest missing pairs, then the most controls."""
    best = None
    for _ in range(N_RESTARTS):
        pairs, count, members = design_path(cand, rng, target)
        n_ctrl = len(controls(cand, members, np.random.default_rng(0), N_CONTROLS))
        key = (-sum(target[k] - count[k] for k in CELLS), n_ctrl)
        if best is None or key > best[0]:
            best = (key, pairs, count, members)
    return best[1:]


def main():
    out = Path(sys.argv[1])
    dry = "--dry" in sys.argv
    truth = inj.read_truth(TRUTH0)
    rng = np.random.default_rng(SEED)
    rows_p, rows_s, result = [], [], {}
    pid = 0
    report = {}
    for dmd in (1, 2):
        P = truth["paths"][dmd]
        cand = candidates(P["mean_image"], P["valid"])
        target = cell_targets(dmd)
        pairs, count, members = best_design(cand, rng, target)
        ctrl = controls(cand, members, rng, N_CONTROLS)
        missing = sum(target[k] - count[k] for k in CELLS)
        print(f"path {dmd}: {cand.sum()} candidate pixels; {len(pairs)} pairs "
              f"(target {sum(target.values())}, missing {missing}); {len(ctrl)} controls")
        for s in SEPS:
            print("   sep", s, "ratio 1 / 3 x along, across, oblique:",
                  [count[(s, r, o)] for r in RATIOS for o in ORIENTS])
        report[dmd] = dict(pairs=len(pairs), missing=missing, controls=len(ctrl))
        if dry:
            continue
        pos, scale, role = [], [], []
        for p in pairs:
            ids = []
            for k in (0, 1):
                ids.append(len(pos))
                pos.append(p["m"][k])
                scale.append(3.0 if p["bright"] == k else 1.0)
                role.append("pair")
            pid += 1
            rows_p.append(dict(
                pair_id=pid, path=dmd, source_a=ids[0], source_b=ids[1],
                separation_px=p["sep"],
                separation_realised_px=round(float(np.hypot(*(p["m"][1] - p["m"][0]))), 6),
                orientation=p["orient"], angle_deg_from_scan_line=round(p["angle"], 3),
                ratio=p["ratio"], bright_source=(ids[p["bright"]] if p["bright"] >= 0 else -1),
                centre_r=round(float(p["centre"][0]), 4), centre_c=round(float(p["centre"][1]), 4)))
            assert orient_class(p["angle"]) == p["orient"]
        for c in ctrl:
            pos.append(c)
            scale.append(1.0)
            role.append("control")
        pos = np.array(pos)
        for j, p in enumerate(pos):
            pr = [r for r in rows_p if r["path"] == dmd and j in (r["source_a"], r["source_b"])]
            drop = [j] + ([pr[0]["source_a"], pr[0]["source_b"]] if pr else [])
            others = np.delete(pos, drop, 0)
            rows_s.append(dict(
                path=dmd, source=j, role=role[j], pair_id=(pr[0]["pair_id"] if pr else -1),
                size_scale=scale[j], r=round(float(p[0]), 4), c=round(float(p[1]), 4),
                nearest_nonpartner_px=round(float(np.min(np.hypot(*(others - p).T))), 3),
                local_brightness=round(brightness(P["mean_image"], p), 4)))
        result[str(dmd)] = dict(positions_rc=pos.tolist(), size_scale=scale, role=role)
    print(json.dumps(report))
    if dry:
        return
    out.mkdir(parents=True, exist_ok=True)
    meta = dict(seed=SEED, seps=SEPS, ratios=RATIOS, orients=ORIENTS,
                min_other_px=MIN_OTHER_PX,
                cell_targets={str(d): {f"{k[0]}_{k[1]}_{k[2]}": v for k, v in cell_targets(d).items()} for d in (1, 2)},
                n_controls=N_CONTROLS, n_restarts=N_RESTARTS,
                frame="path frame of 847983_inj (original's registration, first injected trial)",
                scan_lines="along image columns; angle_deg_from_scan_line = atan2(d_row, d_col)",
                truth0=TRUTH0,
                trial_shift_rc={str(d): truth["paths"][d]["trial_shift_rc"].tolist() for d in (1, 2)})
    with open(out / "design.json", "w") as f:
        json.dump(dict(meta=meta, paths=result), f, indent=1)
    for name, rows in (("pairs.csv", rows_p), ("sources.csv", rows_s)):
        with open(out / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    print("wrote", out)


if __name__ == "__main__":
    main()
