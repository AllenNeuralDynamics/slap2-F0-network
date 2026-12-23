"""Vendored for the stage capsule's qc_inject mode (code/qc_inject.py) from D:/GIAnT_testdata/siloref/sdeval/scripts/xset_inject.py: SETS is now QC_SETS (holding <name>_orig with the original's registration and SILo plan, and <name> for the copy), a path whose plan has no sources gives a spread of 0 (it raised), the brightness patch is clipped to the image on every side (it was clipped on two), the original's folder is resolved (QC_SETS may hold a link to it that is gone by the time `injection compare` reopens the alignment paths the truth file records), inj5 (780125 trials 2-6, the local inj5's trials and seed) joins the sets, and the originals are now registered with online compensation (GIAnT-Python's default since #113; the local originals were not) and their trials are the ones qc_inject.py's ORIGINALS names (i885: 885233's first five trials, where the local set had one file per path; wisc: the first five trials of WISC_TEST_REC's 600 s, where the local set had the 40 s held locally, 3 trials; still injected into channel 2 with its local seed). The events' kinetics come from QC_INJ_KINETICS (JSON of tau_s, rise_s, min_interval_s, edge_s) where a recipe sets them (iGluSnFR4s sets); unset, the injection tool's defaults as before.

Inject one of the extra sets (inj5b, i885, wisc) with the event settings of injection/780125_5tr_inj.

Recipe of 780125_5tr_inj (design_780125_5tr.py, inject_780125_5tr.py): 40 isolated sources per path, >= 6 px apart,
>= 8 px from the recording's own sources (MATLAB SILo's sources before the kinetics test), on labeled pixels with
data in every trial and >= 5 px from pixels without data; rate 1 Hz, sizes 0.25-8 (default event settings), a seed
of its own, sizes calibrated to 200 Hz frame peaks.

What differs, because no MATLAB plan dump exists for these trials (as inject_847983.py, the frame is made on the
Python side): the path frame is the registered frame of the path's first trial in a Python registration of the
original trials (sets/<name>_orig/motion_correction, giant register, no online compensation, as 780125_orig5);
trial shifts are the injection module's own estimate (align_images of the trials' mean images, plan_path's default);
the recording's own sources are the sources of a Python SILo plan of the original trials (giant silo-localize +
silo-plan, defaults with the moving-median baseline as MATLAB's, i.e. before the kinetics test), mapped from the
plan's consensus frame into the path frame through each aligned trial's map minus that trial's injection shift
(mean over trials); positions are placed by inject_session itself (place_sources, its own seed stream).

Near recipes (``near_own_px``, i885_40n): the positions are not placed by inject_session but by near_design, every
source with its nearest own source at a distance in the given band (no exclusion distance), see its docstring.

usage: xset_inject.py NAME   (env INJ_DEVICE cpu (default) | cuda)
Writes sets/NAME: raw/, trial_table.h5, injection_truth.h5 (inject_session), exclude.h5, design.json, sources.csv,
realised.md, inject_summary.json.
"""
import csv
import json
import logging
import os
import sys
import time
from pathlib import Path

import h5py
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from giant_python.extraction.raster.plan import read_plan
from giant_python.io.hdf5 import load_struct_h5
from giant_python.simulation import injection as inj

SETS = Path(os.environ["QC_SETS"])
N_SRC = 40
"""Sources per path, unless a recipe gives ``n_sources``."""


def n_sources(cfg):
    """The recipe's sources per path (``n_sources``, default N_SRC)."""
    return int(cfg.get("n_sources", N_SRC))

CFG = {  # seed and zero-based injected channel
    "inj5": dict(seed=780125, channel=0, what="780125 trials 2-6 (files TRIAL000002-06; the inj5 set, made again with a Python plan)"),
    "inj5b": dict(seed=780126, channel=0, what="780125 trials 20-24 (files TRIAL000020-24)"),
    "i885": dict(seed=885233, channel=0, what="885233, its first five trials"),
    "wisc": dict(seed=20250911, channel=1, what="WISC2 external rig (WISC_TEST_REC), its first five trials, channel 2"),
    # a 40-trial session for the seeding's session-length checks (GIAnT-Python#119): the sources' events thinned to
    # five rates, so that the dim and rare ones become detectable only as the session grows
    "i885_40": dict(seed=885240, channel=0, rate_scales=(1.0, 0.3, 0.1, 0.03, 0.01),
                    what="885233, its first 40 trials; 8 sources per path at each of five event rates "
                         "(1, 0.3, 0.1, 0.03 and 0.01 times the 1 Hz draw)"),
    # as i885_40, but every source 3-6 px from its nearest own source (dense regions: does a seeding rule that
    # grows with the session find rare neighbours of active sources, or seed beside them where nothing was added?)
    "i885_40n": dict(seed=885241, channel=0, rate_scales=(1.0, 0.3, 0.1, 0.03, 0.01), near_own_px=(3.0, 6.0),
                     near_bands=4, min_separation_px=8.0,
                     what="885233, its first 40 trials; 8 sources per path at each of five event rates "
                          "(1, 0.3, 0.1, 0.03 and 0.01 times the 1 Hz draw), each 3-6 px from its nearest own "
                          "source (two per rate and distance band 3-3.75, 3.75-4.5, 4.5-5.25, 5.25-6 px)"),
    # shoulders (GIAnT-Python#129's likelihood test): every source 2-3 px from its nearest own source, which is in the
    # more active half of the own sources, so that its cluster of events sits on the flank of a brighter neighbour
    "i885_40s": dict(seed=885242, channel=0, rate_scales=(1.0, 0.3, 0.1, 0.03, 0.01), near_own_px=(2.0, 3.0),
                     near_bands=2, near_active_share=0.5, min_separation_px=8.0, n_sources=20,
                     what="885233, its first 40 trials; 4 sources per path at each of five event rates "
                          "(1, 0.3, 0.1, 0.03 and 0.01 times the 1 Hz draw), each 2-3 px from its nearest own "
                          "source, which is in the more active half of the own sources (two per rate and distance "
                          "band 2-2.5, 2.5-3 px; one per own source): shoulders beside brighter sources"),
}


def rate_scales(cfg):
    """Per path, every source's share of the 1 Hz draw that it keeps (None without ``rate_scales``): each share
    for an equal number of sources, in an order of their own (seeded), so that rate does not follow placement."""
    if not cfg.get("rate_scales"):
        return None
    out = {}
    for p in (1, 2):
        s = np.resize(np.asarray(cfg["rate_scales"], float), n_sources(cfg))
        np.random.default_rng([cfg["seed"], p]).shuffle(s)
        out[p] = s
    return out


def candidates(mean_image, valid, placement):
    """place_sources' candidate pixels: labeled, with data in every trial, edge_px from pixels without."""
    m = np.where(valid, mean_image, np.nan)
    edge = ndimage.distance_transform_edt(np.pad(valid, 1))[1:-1, 1:-1]
    cand = inj.labeled_pixels(m, placement.label_factor) & valid & (edge >= placement.edge_px)
    return np.argwhere(cand).astype(float)


def near_design(cfg, p, mean_image, valid, own, placement, own_activity=None):
    """Positions of a near recipe (``near_own_px``) and their rate shares, for path p: every (share, distance band)
    pair for n_sources(cfg) / (shares x bands) sources, placed in a seeded order, each on a candidate pixel whose nearest own
    source lies in its band ([lo, hi] cut into ``near_bands`` equal bands), ``min_separation_px`` from the sources
    placed before, with a nearest own source of its own (no two injected sources beside the same one). With
    ``near_active_share`` s, that nearest own source must be in the most active share s of the own sources
    (``own_activity``: each own source's combined activity image value).

    Returns positions ``(n, 2)`` (row, col) in the path frame, shares ``(n,)``, bands ``(n,)`` and the
    number of candidate pixels in [lo, hi]."""
    lo, hi = cfg["near_own_px"]
    k, levels = int(cfg["near_bands"]), np.asarray(cfg["rate_scales"], float)
    n_src = n_sources(cfg)
    reps = n_src // (len(levels) * k)
    if reps * len(levels) * k != n_src:
        raise ValueError(f"{n_src} sources do not split into {len(levels)} shares x {k} bands")
    rc = candidates(mean_image, valid, placement)
    d_own, nearest = cKDTree(np.asarray(own, float)).query(rc)
    inside = (d_own >= lo) & (d_own <= hi)
    if cfg.get("near_active_share"):
        act = np.asarray(own_activity, float)
        cut = np.nanquantile(act, 1.0 - float(cfg["near_active_share"]))
        inside &= np.nan_to_num(act, nan=-np.inf)[nearest] >= cut
    rc, d_own, nearest = rc[inside], d_own[inside], nearest[inside]
    band = np.minimum(((d_own - lo) / (hi - lo) * k).astype(int), k - 1)
    rng = np.random.default_rng([cfg["seed"], p])
    pairs = [(s, b) for s in levels for b in range(k)] * reps
    pairs = [pairs[i] for i in rng.permutation(len(pairs))]
    pos, shares, bands, used = [], [], [], set()
    sep = float(cfg.get("min_separation_px", placement.min_separation_px))
    for s, b in pairs:
        for i in rng.permutation(np.flatnonzero(band == b)):
            if int(nearest[i]) in used or (pos and np.min(np.hypot(*(np.array(pos) - rc[i]).T)) < sep):
                continue
            pos.append(rc[i])
            shares.append(s)
            bands.append(b)
            used.add(int(nearest[i]))
            break
        else:
            raise ValueError(f"path {p}: no free candidate for share {s:g} in band {b} after {len(pos)} sources")
    return np.array(pos), np.array(shares), np.array(bands), int(inside.sum())


def near_columns(x, own, placed, cfg):
    """sources.csv's near columns of a source at x: its distance band from the nearest own source (-1 outside
    near_own_px) and whether inject_session moved it from where near_design placed it. Given positions are
    calibrated strictly (GIAnT-Python d4f8498): a source without data at its peak pixel aborts the build instead of
    being placed anew, since a new place (exclude_px from the own sources) would leave its band. So moved is False
    in every completed build; it stays as a check that the given positions were kept."""
    lo, hi = cfg["near_own_px"]
    d = float(cKDTree(own).query(x)[0])
    band = min(int((d - lo) / (hi - lo) * cfg["near_bands"]), cfg["near_bands"] - 1) if lo <= d <= hi else -1
    return {"near_band": band, "moved": bool(np.hypot(*(np.asarray(x) - placed)) > 1e-6)}


def rate_table(rows, n_trials):
    """realised.md's table of the events per source by rate share (empty without thinning)."""
    shares = sorted({r["rate_scale"] for r in rows}, reverse=True)
    if shares == [1.0]:
        return ""
    lines = ["", "| DMD | rate share | sources | events per source median (range) | per trial |", "|---|---|---|---|---|"]
    for p in (1, 2):
        for s in shares:
            n = [r["n_events"] for r in rows if r["path"] == p and r["rate_scale"] == s]
            if n:
                lines.append(f"| {p} | {s:g} | {len(n)} | {np.median(n):.0f} ({min(n)}-{max(n)}) | "
                             f"{np.median(n) / n_trials:.2f} |")
    return "\n".join(lines) + "\n"


def thin_events(scales, seed):
    """Make the injection keep each event of source j with probability ``scales[path][j]`` (an independent
    thinning of the module's renewal trains, seeded per path and trial), as inject_dim_847983.py scales the sizes:
    the truth's events, traces and the injected photons are those kept."""
    draw, inject_path = inj.draw_events, inj._inject_path
    current = {}

    def draw_thinned(n_sources, *args, **kwargs):
        """The module's draw, thinned by the sources' shares."""
        ev = draw(n_sources, *args, **kwargs)
        s = scales[current["dmd"]]
        assert n_sources <= s.size, (n_sources, s.size)
        trial = int(kwargs.get("trial", args[5] if len(args) > 5 else 1))
        keep = np.random.default_rng([seed, current["dmd"], trial]).random(ev.source.size) < s[ev.source]
        return ev.select(keep)

    def inject_path_tracked(ctx, cells, options):
        """Remember which path is being injected."""
        current["dmd"] = int(ctx["dmd"])
        return inject_path(ctx, cells, options)

    inj.draw_events = draw_thinned
    inj._inject_path = inject_path_tracked


def brightness(mean_image, pos, sigma=1.33):
    """Mean image under a Gaussian footprint (weights summing to 1), as design_780125_5tr.py."""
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


def own_sources(orig, p, trials, aligns, settings, placement):
    """The original's SILo plan sources of path p in the injection's path frame, and the spread over trials."""
    plan = read_plan(orig / "silo" / "work" / "plan" / f"path{p}.h5")
    ts = inj.plan_path(aligns, 0, settings, placement, np.random.default_rng(0),
                       positions=np.zeros((0, 2))).trial_shift
    cr, cc = plan.source_rows.astype(float), plan.source_cols.astype(float)
    est = []
    for k in range(len(trials)):
        if plan.warp.aligned[k]:
            r, c = plan.warp.coords(k, cr, cc)
            est.append(np.column_stack([r, c]) - ts[k][None])
    est = np.stack(est)
    pos = est.mean(0)
    spread = (float(np.max(np.hypot(*(est - pos[None]).transpose(2, 0, 1))))
              if len(est) > 1 and est.shape[1] else 0.0)
    act_im = np.asarray(plan.act_im, float)
    rr = np.clip(np.floor(cr + 0.5).astype(int), 0, act_im.shape[0] - 1)
    cc_ = np.clip(np.floor(cc + 0.5).astype(int), 0, act_im.shape[1] - 1)
    activity = act_im[rr, cc_]
    return pos, ts, dict(n_plan_sources=int(plan.n_sources), aligned_trials=int(len(est)), spread_max_px=spread,
                         plan_shifts=np.asarray(plan.shifts).tolist(),
                         # full precision: main() selects the more active own sources from these values
                         activity=[None if not np.isfinite(a) else float(a) for a in activity])


def main():
    name = sys.argv[1]
    cfg = CFG[name]
    orig, out = (SETS / f"{name}_orig").resolve(), SETS / name  # the truth records the alignment paths
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    table = load_struct_h5(orig / "trial_table.h5")
    names = np.atleast_2d(np.asarray(table["filename"], dtype=object))
    adata = np.atleast_2d(np.asarray(table["motion_correction"]["fn_adata"], dtype=object))
    trials = list(range(1, names.shape[1] + 1))
    moco = orig / "motion_correction"
    data_dir = Path(str(table["datadr"]))
    settings = inj.InjectionSettings(rate_hz=1.0, seed=cfg["seed"], channel=cfg["channel"],
                                     device=os.environ.get("INJ_DEVICE", "cpu"),
                                     **json.loads(os.environ.get("QC_INJ_KINETICS") or "{}"))
    placement = inj.PlacementSettings(exclude_px=8.0)
    near = cfg.get("near_own_px")
    exclude, ex_info, positions, bands, n_near = {}, {}, {}, {}, {}
    scales = None if near else rate_scales(cfg)
    for p in (1, 2):
        aligns = [inj.read_alignment(moco / str(adata[p - 1, t - 1])) for t in trials]
        exclude[p], _, ex_info[p] = own_sources(orig, p, trials, aligns, settings, placement)
        if near:  # placed here, in the frame inject_session uses (plan_path's mean image, trial shifts)
            pp = inj.plan_path(aligns, 0, settings, placement, np.random.default_rng(0), positions=np.zeros((0, 2)))
            scales = scales or {}
            act = np.array([np.nan if a is None else a for a in ex_info[p]["activity"]], float)
            positions[p], scales[p], bands[p], n_near[p] = near_design(cfg, p, pp.mean_image, pp.valid, exclude[p],
                                                                      placement, act)
            print(f"path {p}: {len(positions[p])} sources {near[0]:g}-{near[1]:g} px from {len(exclude[p])} own "
                  f"sources ({n_near[p]} candidate pixels); {ex_info[p]}", flush=True)
        else:
            print(f"path {p}: {len(exclude[p])} own sources to keep 8 px from; {ex_info[p]}", flush=True)
    if scales is not None:
        thin_events(scales, cfg["seed"] + 1)
    t0 = time.time()
    summary = inj.inject_session(orig / "trial_table.h5", out, trials=trials, paths=(1, 2), n_sources=n_sources(cfg),
                                 settings=settings, placement=placement, exclude=exclude, data_dir=data_dir,
                                 moco_dir=moco, positions=positions or None)
    summary["wall_s"] = time.time() - t0
    (out / "inject_summary.json").write_text(json.dumps(summary, indent=1, default=str))
    with h5py.File(out / "exclude.h5", "w") as f:
        f.attrs["what"] = ("the original's own sources (Python SILo plan, median baseline, before the kinetics test) "
                           "in the path frame, zero-based (row, col); the --exclude format of the injection CLI")
        for p in (1, 2):
            f[f"path{p}"] = exclude[p]
    truth = inj.read_truth(out / inj.TRUTH_NAME)
    rows, design, real = [], {}, []
    for p in (1, 2):
        q = truth["paths"][p]
        pos = np.asarray(q["positions_rc"], float)
        cand_rc = candidates(q["mean_image"], q["valid"], placement)
        if len(exclude[p]):  # the placement's candidates: >= exclude_px from own sources, or in the near band
            d_ex, _ = cKDTree(exclude[p]).query(cand_rc)
            cand_rc = cand_rc[(d_ex >= near[0]) & (d_ex <= near[1]) if near else d_ex >= placement.exclude_px]
        cand_b = np.array([brightness(q["mean_image"], x) for x in cand_rc[:: max(1, len(cand_rc) // 3000)]])
        g = float(q["raw_per_photon"])
        bright = []
        for j, x in enumerate(pos):
            b = brightness(q["mean_image"], x)
            bright.append(b)
            dd = np.delete(np.hypot(*(pos - x).T), j)
            rows.append(dict(path=p, source=j, r=float(x[0]), c=float(x[1]), local_brightness=round(b, 4),
                             photons_per_sample=round(b / g, 5),
                             brightness_percentile=round(float(np.mean(cand_b < b) * 100), 1),
                             frame_peak=round(float(q["frame_peak"][j]), 4),
                             rate_scale=float(scales[p][j]) if scales is not None else 1.0,
                             n_events=int(np.sum(np.asarray(q["events"]["source"]) == j)),
                             nearest_injected_px=round(float(dd.min()), 3) if dd.size else np.nan,
                             nearest_own_source_px=round(float(cKDTree(exclude[p]).query(x)[0]), 3)
                             if len(exclude[p]) else np.nan,
                             **(near_columns(x, exclude[p], positions[p][j], cfg) if near else {})))
        bright = np.array(bright)
        ev = q["events"]
        per_class = [int(np.sum(ev["size_class"] == k)) for k in range(len(settings.size_classes))]
        design[str(p)] = dict(positions_rc=pos.tolist(), trial_shift_rc=np.asarray(q["trial_shift_rc"]).tolist(),
                              rate_scale=(scales[p][: len(pos)].tolist() if scales is not None else None),
                              n_events=[r["n_events"] for r in rows if r["path"] == p],
                              n_candidates=int(q["n_candidates"]), n_own_sources=int(len(exclude[p])),
                              own_sources=ex_info[p], raw_per_photon=g,
                              **({"near_band": bands[p].tolist(), "near_candidates": n_near[p]} if near else {}))
        real.append(f"| {p} | {len(pos)} | {len(ev['source'])} | {' / '.join(map(str, per_class))} | "
                    f"{np.median(bright):.1f} ({bright.min():.1f}-{bright.max():.1f}) | "
                    f"{np.median(bright / g):.3f} ({(bright / g).min():.3f}-{(bright / g).max():.3f}) | "
                    f"{np.median([r['brightness_percentile'] for r in rows if r['path'] == p]):.0f} | "
                    f"{np.median(q['frame_peak']):.2f} | {g:.1f} |")
    meta = dict(name=name, what=cfg["what"], seed=cfg["seed"], trials=trials, n_sources=n_sources(cfg),
                exclude_px=None if near else 8.0, rate_scales=cfg.get("rate_scales"),
                near_own_px=list(near) if near else None, near_bands=cfg.get("near_bands"),
                min_separation_px=cfg.get("min_separation_px"), near_active_share=cfg.get("near_active_share"),
                near_placement=("near_design: every (rate share, band) pair for the same number of sources, placed "
                                "in a seeded order (default_rng([seed, path])) on candidate pixels whose nearest own "
                                "source is in the band, min_separation_px apart, one injected source per own source"
                                if near else None),
                thinning=("each event of source j kept with probability rate_scale[j] (numpy default_rng([seed + 1, "
                          "path, trial]) per trial-path), after the module's 1 Hz draw" if scales is not None else None),
                channel_zero_based=cfg["channel"], settings=truth["settings"], placement=truth["placement"],
                original_table=str(orig / "trial_table.h5"), original_registration=str(moco),
                original_data=str(data_dir),
                frame="registered frame of each path's first trial in the Python registration of the original "
                      "trials (sets/%s_orig/motion_correction); trial shifts by injection.align_images" % name,
                exclusion="Python SILo plan sources (median baseline, defaults, before the kinetics test) of the "
                          "original trials, mapped into the path frame",
                local_brightness="path mean image (injected channel, raw per sample) under a Gaussian sigma 1.33 "
                                 "footprint, weights sum to 1; percentile among candidate pixels; "
                                 "photons_per_sample = local_brightness / raw_per_photon")
    (out / "design.json").write_text(json.dumps(dict(meta=meta, paths=design), indent=1, default=str))
    with open(out / "sources.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    (out / "realised.md").write_text(
        f"# {name}: realised sources\n\n"
        "| DMD | sources | events | events per class (0.25/0.5/1/2/4/8) | local brightness median (range), raw per "
        "sample | photons per sample median (range) | percentile median | frame_peak median | raw per photon |\n"
        "|---|---|---|---|---|---|---|---|---|\n" + "\n".join(real) + "\n" + rate_table(rows, len(trials)))
    print(json.dumps({k: v for k, v in summary.items() if k != "paths"}, indent=1, default=str))
    print("\n".join(real))


if __name__ == "__main__":
    main()
