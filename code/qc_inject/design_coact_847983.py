"""Vendored for the stage capsule's qc_inject mode (code/qc_inject.py) from D:/GIAnT_testdata/siloref/loceval/scripts/coact_design.py: its GFP mode only, unchanged but for TRUTH_GFP, now QC_TRUTH0 (the gfp_inj60 copy's injection_truth.h5), and the brightness patch clipped to the image (as design_pairs_847983.py; inside, the same values). The 780125 mode (r780, local MATLAB plan dumps) is not vendored.

Design the co-active injected sets (loceval, 2026-12-05): pairs of sources with a shared share of their events.

Adapted from injection/scripts/design_pairs_847983.py (GFP) and design_780125_5tr.py (780125); the originals are
not changed. Each pair has a separation (px), a shared fraction f (the share of each member's events whose onsets
are common to both members; the trains are drawn at injection, coact_inject.py) and a brightness ratio (1 or 3:
every event of the bright member has 3x its drawn size, as in 847983_pairs). Orientation classes relative to the
scan lines (which run along image columns): along (pair axis within 22.5 deg of the column axis), across (within
22.5 deg of the row axis), oblique. Positions are sub-pixel: random pair centre on a candidate pixel, members at
centre +- s/2 along the angle; both members' nearest pixels must be candidates. Every source keeps MIN_OTHER_PX from
every source other than its partner; isolated controls likewise.

usage:
  coact_design.py gfp OUT_DIR SEED ROT     GFP 847983 (the trials, registration and frame of 847983_inj):
                                           separations 2-5 x f 0.25/0.5/1 x ratio 1/3, 2 pairs per condition and
                                           path; ROT rotates the orientation classes between copies
  coact_design.py r780 OUT_DIR SEED        780125 trials 1-5 (frame of 780125_5tr_inj: MATLAB consensus canvas
                                           of the 780125_5tr_plan dump): separations 3, 4 x f 0, 0.5, ratio 1,
                                           3 pairs per condition and path, >= 8 px from MATLAB's sources
  env: MIN_OTHER_PX (10), N_RESTARTS (20), N_CONTROLS (18 GFP, 10 780125)
"""

import csv
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from giant_python.simulation import injection as inj

ORIENTS = ("along", "across", "oblique")
MIN_OTHER_PX = float(os.environ.get("MIN_OTHER_PX", "10"))
N_RESTARTS = int(os.environ.get("N_RESTARTS", "20"))
TRUTH_GFP = os.environ["QC_TRUTH0"]


def gfp_candidates():
    """Per path: mean image, valid pixels and candidate pixels of 847983_inj's placement (default placement)."""
    truth = inj.read_truth(TRUTH_GFP)
    ps = inj.PlacementSettings()
    out = {}
    for dmd in (1, 2):
        P = truth["paths"][dmd]
        m = np.where(P["valid"], P["mean_image"], np.nan)
        edge = ndimage.distance_transform_edt(np.pad(P["valid"], 1))[1:-1, 1:-1]
        cand = inj.labeled_pixels(m, ps.label_factor) & P["valid"] & (edge >= ps.edge_px)
        out[dmd] = dict(mean_image=P["mean_image"], cand=cand, trial_shift_rc=P["trial_shift_rc"])
    return out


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


def targets(conds, per_path, dmd, rot):
    """Pairs wanted per (condition, orientation) on a path: per_path pairs per condition, in different
    orientation classes that rotate over the conditions, the paths and (by rot) the copies."""
    out = {}
    for i, c in enumerate(conds):
        for k in range(per_path):
            o = ORIENTS[(i + rot + (dmd - 1) * per_path + k) % 3]
            out[(c, o)] = out.get((c, o), 0) + 1
    return out


def design_path(cand, rng, target, max_tries=8, max_cells=8):
    """Greedy placement of pairs, largest deficit first, up to target (cells: ((sep, f, ratio), orient))."""
    shape = cand.shape
    pix = np.argwhere(cand)
    count = {c: 0 for c in target}
    members = np.zeros((0, 2))
    pairs = []

    def ok(p):
        q = np.rint(p).astype(int)
        return 0 <= q[0] < shape[0] and 0 <= q[1] < shape[1] and cand[q[0], q[1]]

    def far(p):
        return (not members.size) or np.min(np.hypot(*(members - p).T)) >= MIN_OTHER_PX

    for i in rng.permutation(len(pix)):
        c = pix[i] + rng.uniform(-0.5, 0.5, 2)
        if members.size and np.min(np.hypot(*(members - c).T)) < MIN_OTHER_PX - 3.0:
            continue
        need = [k for k in sorted(target, key=lambda k: (count[k] - target[k], rng.random())) if count[k] < target[k]]
        if not need:
            break
        placed = False
        for cell in need[:max_cells]:
            (s, f, r), o = cell
            for _ in range(max_tries):
                a = draw_angle(o, rng)
                u = np.array([math.sin(math.radians(a)), math.cos(math.radians(a))])
                m1, m2 = c - 0.5 * s * u, c + 0.5 * s * u
                if ok(m1) and ok(m2) and far(m1) and far(m2):
                    bright = int(rng.integers(2)) if r == 3 else -1
                    pairs.append(dict(sep=s, frac=f, ratio=r, orient=o, angle=a, centre=c, m=(m1, m2), bright=bright))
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
    # the patch's part inside the image (qc_inject, as design_pairs_847983.py: it ran over the top or left edge as a
    # wrapped slice and over the bottom or right edge as an index error; inside the image nothing changes)
    ra, ca = max(r0, 0), max(c0, 0)
    rb, cb = min(r0 + patch.shape[0], mean_image.shape[0]), min(c0 + patch.shape[1], mean_image.shape[1])
    img = mean_image[ra:rb, ca:cb]
    patch = patch[ra - r0: rb - r0, ca - c0: cb - c0]
    ok = np.isfinite(img)
    if not ok.any():
        return float("nan")
    return float(np.sum(patch[ok] * img[ok]) / np.sum(patch[ok]))


def best_design(cand, rng, target, n_ctrl_want):
    """The restart with the fewest missing pairs, then the most controls."""
    best = None
    for _ in range(N_RESTARTS):
        pairs, count, members = design_path(cand, rng, target)
        n_ctrl = len(controls(cand, members, np.random.default_rng(0), n_ctrl_want))
        key = (-sum(target[k] - count[k] for k in target), n_ctrl)
        if best is None or key > best[0]:
            best = (key, pairs, count, members)
    return best[1:]


def main():
    mode, out = sys.argv[1], Path(sys.argv[2])
    seed = int(sys.argv[3])
    if mode == "gfp":
        rot = int(sys.argv[4])
        seps, fracs, ratios, per_path = (2.0, 3.0, 4.0, 5.0), (0.25, 0.5, 1.0), (1, 3), 2
        n_ctrl_want = int(os.environ.get("N_CONTROLS", "18"))
        paths = gfp_candidates()
        frame = "path frame of 847983_inj (original's registration, first injected trial)"
        recording = "847983"
    else:
        raise SystemExit(__doc__)
    conds = [(s, f, r) for s in seps for f in fracs for r in ratios]
    rng = np.random.default_rng(seed)
    rows_p, rows_s, result, report = [], [], {}, {}
    pid = 0
    for dmd in (1, 2):
        P = paths[dmd]
        cand = P["cand"]
        target = targets(conds, per_path, dmd, rot)
        pairs, count, members = best_design(cand, rng, target, n_ctrl_want)
        ctrl = controls(cand, members, rng, n_ctrl_want)
        missing = sum(target[k] - count[k] for k in target)
        print(f"path {dmd}: {cand.sum()} candidate pixels; {len(pairs)} pairs (target {sum(target.values())}, "
              f"missing {missing}); {len(ctrl)} controls")
        for c in conds:
            got = sum(count[(c, o)] for o in ORIENTS if (c, o) in count)
            want = sum(target[(c, o)] for o in ORIENTS if (c, o) in target)
            if got < want:
                print("   condition", c, "placed", got, "of", want)
        report[dmd] = dict(pairs=len(pairs), missing=missing, controls=len(ctrl))
        pos, scale, role, partner, frac = [], [], [], [], []
        for p in pairs:
            ids = []
            for k in (0, 1):
                ids.append(len(pos))
                pos.append(p["m"][k])
                scale.append(3.0 if p["bright"] == k else 1.0)
                role.append("pair")
                frac.append(p["frac"])
            partner += [ids[1], ids[0]]
            pid += 1
            rows_p.append(dict(
                pair_id=pid, path=dmd, source_a=ids[0], source_b=ids[1], separation_px=p["sep"],
                separation_realised_px=round(float(np.hypot(*(p["m"][1] - p["m"][0]))), 6),
                shared_fraction=p["frac"], orientation=p["orient"], angle_deg_from_scan_line=round(p["angle"], 3),
                ratio=p["ratio"], bright_source=(ids[p["bright"]] if p["bright"] >= 0 else -1),
                centre_r=round(float(p["centre"][0]), 4), centre_c=round(float(p["centre"][1]), 4)))
            assert orient_class(p["angle"]) == p["orient"]
        for c in ctrl:
            pos.append(c)
            scale.append(1.0)
            role.append("control")
            partner.append(-1)
            frac.append(0.0)
        pos = np.array(pos)
        for j, p in enumerate(pos):
            pr = [r for r in rows_p if r["path"] == dmd and j in (r["source_a"], r["source_b"])]
            drop = [j] + ([pr[0]["source_a"], pr[0]["source_b"]] if pr else [])
            others = np.delete(pos, drop, 0)
            row = dict(path=dmd, source=j, role=role[j], pair_id=(pr[0]["pair_id"] if pr else -1),
                       partner=partner[j], shared_fraction=frac[j], size_scale=scale[j],
                       r=round(float(p[0]), 4), c=round(float(p[1]), 4),
                       nearest_nonpartner_px=round(float(np.min(np.hypot(*(others - p).T))), 3),
                       local_brightness=round(brightness(P["mean_image"], p), 4))
            if "matlab" in P:
                row["nearest_matlab_source_px"] = round(float(cKDTree(P["matlab"]).query(p)[0]), 3)
            rows_s.append(row)
        result[str(dmd)] = dict(positions_rc=pos.tolist(), size_scale=scale, role=role, partner=partner,
                                shared_fraction=frac,
                                trial_shift_rc=np.asarray(P["trial_shift_rc"]).tolist())
    print(json.dumps(report))
    out.mkdir(parents=True, exist_ok=True)
    meta = dict(mode=mode, recording=recording, seed=seed, rot=rot, seps=seps, fracs=fracs, ratios=ratios,
                pairs_per_condition_and_path=per_path, orients=ORIENTS, min_other_px=MIN_OTHER_PX,
                n_controls_wanted=n_ctrl_want, n_restarts=N_RESTARTS, frame=frame,
                scan_lines="along image columns; angle_deg_from_scan_line = atan2(d_row, d_col)",
                joint_events=("per pair with shared fraction f > 0: a common train at rate f (same onset for both "
                              "members) and per member a private train at rate 1 - f; a private onset within the "
                              "dead time (0.1 s) of a common one is dropped; sizes drawn independently per member "
                              "and event; the bright member of a ratio-3 pair has 3x each drawn size"))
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
