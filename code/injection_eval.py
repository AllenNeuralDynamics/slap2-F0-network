"""Score checkpoints on injected ground-truth sets of GFP recordings (S9 plan, evaluation).

Run by ``code/run --mode injection_eval`` (GIAnT-Python on PYTHONPATH). For every checkpoint, the baselines of the
sets under DATA (``qc_inject`` assets: each set beside the original it was injected into) are predicted by
``predict_registered.py``, on the trials asked for. Then every set is scored, all checkpoints together with the
reference baselines given (say, the asset with s8_ft's), on the same windows and frames:

* ``tools/injection_invariance.py``'s scores: leak, following, noise, bias at the sources and at the controls;
* on the original, which has no activity and is its own truth, over the whole field (``field_scores``): the bias,
  the 8-frame squared error and the calibration of the noise SD, in classes of the mean image's brightness.

Outputs::

    OUT/baselines/<label>/<session>/...   predict_registered.py's (one baseline asset per checkpoint)
    OUT/scores/<set>.json                 the scores, per checkpoint: pooled, intervals, per trial-path
    OUT/scores/<set>_sums_<k>.npz         the per-window sums (<label>/<src|ctl>/<name>), for paired comparisons;
                                          <set>.json names its file (sums)
    OUT/scores/field_<original>.json      the whole-field scores per checkpoint, trial-path and class
    OUT/summary.json                      what was predicted and scored, with times and exit codes

--models takes groups separated by ``;`` of ``label=checkpoint`` separated by ``,``; the sets are scored after each
group, so that a run that ends early (code/run's --stop_after_min) has the scores of the groups before. A label
that ends in ``+cuts`` is predicted with ``--through_cuts`` (the suffix is not part of the label).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent / "tools"
EDGE_S = 2.0
"""Seconds left out at each end of a trial, as tools/injection_invariance.py does."""
BINS = 8
"""Frames of the means the squared error is worked out on."""
CLASSES = (("dim half", 0.0, 0.5), ("middle", 0.5, 0.9), ("bright tenth", 0.9, 1.0))
"""The whole field's classes: quantiles of the mean image over its valid pixels."""


def parse_models(text: str) -> list:
    """``a=x.pt,b+cuts=y.pt;c=z.pt`` as groups of ``(label, checkpoint, through cuts)``.

    Raises
    ------
    ValueError
        For an item without a checkpoint, and for a label given twice.
    """
    groups, seen = [], set()
    for part in text.split(";"):
        group = []
        for item in filter(None, (s.strip() for s in part.split(","))):
            label, _, ckpt = item.partition("=")
            label = label.strip()
            cuts = label.endswith("+cuts")
            label = label.removesuffix("+cuts").strip()
            if not label or not ckpt.strip():
                raise ValueError(f"--models takes label=checkpoint, not {item!r}")
            if label in seen:
                raise ValueError(f"--models names {label} twice")
            seen.add(label)
            group.append((label, ckpt.strip(), cuts))
        if group:
            groups.append(group)
    return groups


def find_sets(data: Path) -> dict:
    """``{set: (folder that holds it, its original)}`` of the injected sets under ``data`` whose recipe.json names an
    original that lies beside them."""
    from predict_registered import find_sessions

    folders = dict(find_sessions(data))
    out = {}
    for name, folder in folders.items():
        recipe = folder / "recipe.json"
        if not recipe.is_file() or not (folder / "injection_truth.h5").is_file():
            continue
        orig = json.loads(recipe.read_text()).get("original")
        if orig in folders and folders[orig].parent == folder.parent:
            out[name] = (folder.parent, orig)
    return out


def injected_channel(folder: Path) -> int:
    """The channel (one-based) that a set's events were injected into; 1 where its truth file does not say."""
    import h5py

    with h5py.File(folder / "injection_truth.h5", "r") as f:
        settings = json.loads(f.attrs["settings"]) if "settings" in f.attrs else {}
    return int(settings.get("channel", 0) or 0) + 1


def kept_stems(folders: list, stems: list, scratch: Path) -> list:
    """Those of ``stems`` (E1T1DMD1) that every session of ``folders`` keeps: a trial-path that one of them set aside
    has no baselines and cannot be compared."""
    from predict_registered import kept_units, open_session

    for folder in folders:
        kept = kept_units(open_session(folder, scratch / folder.name))
        lost = [s for s in stems if s not in kept]
        if lost:
            print(f"{folder.name}: set aside or absent, left out for all sets: {', '.join(lost)}", flush=True)
        stems = [s for s in stems if s in kept]
    return stems


def usable(base: np.ndarray, sd: np.ndarray | None) -> np.ndarray:
    """The samples (frames, pixels) at which a baseline and, where its file has one, its noise SD can be scored."""
    ok = np.isfinite(base)
    return ok if sd is None else ok & np.isfinite(sd) & (sd > 0)


def without_activity(name: str) -> bool | None:
    """Whether the set's original is a GFP recording, whose movie is the baseline's truth (qc_inject.py's recipes: the
    ``xset`` ones are made in recordings with activity); None for a set that is not one of them."""
    from qc_inject import RECIPES

    return None if name not in RECIPES else not RECIPES[name].get("xset", False)


def field_sums(movie: np.ndarray, base: np.ndarray, sd: np.ndarray | None, keep: np.ndarray,
               ok: np.ndarray | None = None) -> dict:
    """The whole-field sums of one trial-path, per class of brightness (``CLASSES``).

    ``movie``, ``base``, ``sd``: (frames, pixels) at the same pixels, NaN where missing; ``keep``: the frames that
    count; ``ok``: the samples to use (default: ``usable`` of this baseline; a comparison passes those usable in all of
    its baselines). A pixel's frames are those where the movie is finite too. The squared errors are of means over ``BINS``
    consecutive frames that are all kept and observed; ``mse8_image`` is the pixel's own mean's.
    """
    T = len(keep) // BINS * BINS
    ok = keep[:, None] & np.isfinite(movie) & (usable(base, sd) if ok is None else ok)
    n = ok.sum(0)
    m = np.where(ok, movie, 0.0)
    b = np.where(ok, base, 0.0)
    image = m.sum(0, dtype=np.float64) / np.maximum(n, 1)
    whole = ok[:T].reshape(-1, BINS, ok.shape[1]).all(1)
    m8 = m[:T].reshape(-1, BINS, m.shape[1]).mean(1, dtype=np.float64)
    b8 = b[:T].reshape(-1, BINS, m.shape[1]).mean(1, dtype=np.float64)
    e_net = np.where(whole, (m8 - b8) ** 2, 0.0).sum(0)
    e_img = np.where(whole, (m8 - image) ** 2, 0.0).sum(0)
    z = None if sd is None else np.where(ok, (movie - base) / np.where(ok, sd, 1.0), 0.0)
    z1, z2 = (None, None) if z is None else (z.sum(0, dtype=np.float64), np.square(z).sum(0, dtype=np.float64))
    used = n > 0
    out = {}
    cut = lambda q: np.quantile(image[used], q)  # noqa: E731
    for name, lo, hi in CLASSES:
        sel = used & (image >= cut(lo)) & ((image < cut(hi)) if hi < 1 else True)
        out[name] = {"pixels": int(sel.sum()), "frames": int(n[sel].sum()), "windows": int(whole[:, sel].sum()),
                     "movie": float(m[:, sel].sum(dtype=np.float64)), "baseline": float(b[:, sel].sum(dtype=np.float64)),
                     "se8_net": float(e_net[sel].sum()), "se8_image": float(e_img[sel].sum()),
                     "z": None if z1 is None else float(z1[sel].sum()),
                     "z2": None if z2 is None else float(z2[sel].sum())}
    return out


def field_scores(parts: list) -> dict:
    """The scores of summed ``field_sums``: per class and over all pixels (``all``) the bias in % of the movie
    (positive = baseline below the truth), the 8-frame squared error of the baseline over the mean image's in %
    (both hold the photon noise, so a small difference counts), and the noise's calibration ``z_var``, the variance of the residuals
    over the predicted SD (1 = right; their mean is the bias's)."""
    out = {}
    for name in [c[0] for c in CLASSES] + ["all"]:
        rows = [v for p in parts for k, v in p.items() if name in (k, "all")]
        s = {k: sum(r[k] for r in rows) for k in ("frames", "windows", "movie", "baseline", "se8_net", "se8_image")}
        z, n = [r["z2"] for r in rows], s["frames"]
        out[name] = {"bias %": 100 * (s["movie"] - s["baseline"]) / s["movie"] if s["movie"] else float("nan"),
                     "8-frame error, % of the mean image's": 100 * s["se8_net"] / s["se8_image"] if s["se8_image"]
                     else float("nan"),
                     "z_var": sum(z) / n - (sum(r["z"] for r in rows) / n) ** 2 if n and None not in z
                     else float("nan")}
    return out


def score_field(folder: Path, stem: str, models: list) -> dict:
    """``{label: field_sums}`` of one trial-path of an original, for the baselines ``models`` ((label, root))."""
    import h5py
    from injection_invariance import baseline_rule

    from slap2_f0.registered import load_registered

    files = {name: Path(root) / folder.name / f"{stem}_BASELINE-80Hz.h5" for name, root in models}
    missing = [str(f) for f in files.values() if not f.exists()]
    if missing:
        raise FileNotFoundError(f"no baseline file {missing[0]}")
    rule, kw = baseline_rule(list(files.values()))
    if rule is None:
        raise ValueError(f"{stem}: the baseline files record different discard rules")
    moco = folder / "motion_correction"
    movie, valid, discard, _, hz = load_registered(moco / f"{stem}_REGISTERED_DOWNSAMPLED-80Hz.h5",
                                                   moco / f"{stem}_ALIGNMENTDATA.h5", rule=rule, fast_read=True, **kw)
    movie = movie[:, valid]
    keep = ~discard
    e = int(round(EDGE_S * hz))
    keep[:e] = False
    keep[len(keep) - e:] = False
    pages = valid.T  # the baseline files hold (MATLAB col, row) pages, as the movies
    order = np.argsort(np.arange(valid.size).reshape(valid.shape).T[pages])  # their pixels in the movie's order

    def read(f, name):
        d = f[name]
        out = np.empty((min(d.shape[0], len(keep)), int(valid.sum())), np.float32)
        for a in range(0, len(out), 256):
            b = min(a + 256, len(out))
            out[a:b] = d[a:b][:, pages][:, order]
        return out

    def load(fn):
        with h5py.File(fn, "r") as f:
            return read(f, "baseline"), read(f, "sd") if "sd" in f else None

    ok = np.ones(movie.shape, bool)  # the samples usable in every baseline: all are scored on the same ones
    for fn in files.values():  # one baseline in memory at a time
        base, sd = load(fn)
        ok = ok[: len(base)]
        ok &= usable(base, sd)[: len(ok)]
    n = len(ok)
    res = {}
    for name, fn in files.items():
        base, sd = load(fn)
        res[name] = field_sums(movie[:n], base[:n], None if sd is None else sd[:n], keep[:n], ok)
    return res


def write(path: Path, text: str) -> None:
    """Write ``path`` through a neighbouring file, so that a run that is stopped leaves the earlier version."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def _setup():
    sys.path[:0] = [str(HERE), str(TOOLS)]


def _score_unit(job):
    """One trial-path of a set (its per-window sums) or of an original (its whole-field sums)."""
    kind, folder, name, orig, dmd, trial, models, cache = job
    _setup()
    log = []
    try:
        if kind == "field":
            return job[:6], score_field(folder / orig, f"E1T{trial}DMD{dmd}", models), log
        import injection_invariance as ii

        out = ii.run(models, folder, name, orig, [trial], truth=True, cache=cache, dmds=(dmd,), log=log.append,
                     keep_sums=True)
        return job[:6], out["models"], log
    except Exception:  # keep going with the other trial-paths
        return job[:6], None, log + [traceback.format_exc()]


def score(sets: dict, models: list, units: list, out: Path, cache: Path, workers: int) -> list:
    """Score every set and original on the trial-paths ``units`` ((path, trial)) with the baselines ``models`` ((label, root)); writes OUT/scores and
    returns the trial-paths that failed, as text."""
    _setup()
    import injection_invariance as ii

    dest = out / "scores"
    dest.mkdir(parents=True, exist_ok=True)
    originals = {orig: folder for folder, orig in sets.values()}
    jobs = [("set", folder, name, orig, d, n, models, cache) for name, (folder, orig) in sets.items()
            for d, n in units]
    jobs += [("field", folder, "", orig, d, n, models, None) for orig, folder in originals.items()
             for d, n in units]
    got, failed = {}, []
    with ProcessPoolExecutor(max(1, workers)) as ex:
        for key, res, log in ex.map(_score_unit, jobs):
            kind, _, name, orig, d, n = key
            for line in log:
                print(f"{name or orig} path {d} trial {n}: {line}", flush=True)
            if not res:
                failed.append(f"{kind} {name or orig} path {d} trial {n}")
            else:
                got.setdefault((kind, name or orig), {})[f"path {d} trial {n}"] = res
    for (kind, name), units in got.items():
        if kind == "field":
            rec = {m: {"pooled": field_scores([u[m] for u in units.values()]),
                       "trials": {k: field_scores([u[m]]) for k, u in units.items()},
                       "sums": {k: u[m] for k, u in units.items()}} for m, _ in models}
            write(dest / f"field_{name}.json", json.dumps(rec, indent=1))
            print(f"\n{name}, whole field, {len(units)} trial-paths", flush=True)
            for m, r in rec.items():
                print(f"  {m:12s}" + "; ".join(f"{c}: " + ", ".join(f"{k} {v:+.3f}" for k, v in s.items())
                                              for c, s in r["pooled"].items()), flush=True)
            continue
        rec, sums = {}, {}
        for m, _ in models:
            src, ctl = (ii.pool([u[m]["sums"][k] for u in units.values()]) for k in ("src", "ctl"))
            rec[m] = {"pooled": ii.scores(src, ctl, True), "interval": ii.bootstrap(src),
                      "trials": {k: u[m]["pooled"] for k, u in units.items()}}
            sums.update({f"{m}/{kind_}/{k}": (v.astype("U") if v.dtype == object else v)
                         for kind_, s in (("src", src), ("ctl", ctl)) for k, v in s.items()})
        # The scores name their sums, and the group before's sums go last: a run that is stopped has scores and sums
        # of the same group. (A new label can change the samples that all labels are scored on.)
        old = sorted(dest.glob(f"{name}_sums_*.npz"))
        k = 1 + max((int(p.stem.rsplit("_", 1)[1]) for p in old), default=0)
        np.savez_compressed(dest / f"{name}_sums_{k}.npz", **sums)
        full = {"copy": name, "orig": sets[name][1], "sums": f"{name}_sums_{k}.npz", "models": rec}
        write(dest / f"{name}.json", json.dumps(full, indent=1))
        for p in old:
            p.unlink()
        ii.report(full, log=lambda s: print(s, flush=True))
    return failed


def predict(args, label: str, ckpt: str, cuts: bool, stems: str) -> int:
    """predict_registered.py for one checkpoint; its exit code."""
    cmd = [sys.executable, "-u", str(HERE / "predict_registered.py"), str(args.data), str(args.out / "baselines" / label),
           "--ckpt", ckpt, "--ckpt_label", label, "--sessions", ",".join(args.names), "--trial_paths", stems,
           "--asset_ids", args.asset_ids, "--device", args.device, f"--f0_args={args.f0_args}",
           "--scratch", str(args.scratch / label)] + (["--through_cuts"] if cuts else [])
    print(f"\n######## {label}: {ckpt}{' (through cuts)' if cuts else ''}", flush=True)
    return subprocess.run(cmd).returncode


def main(argv=None) -> int:
    """Entry point; returns 1 if a prediction or a trial-path failed, or no set was found."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("data", type=Path, help="folder with the attached qc_inject assets")
    p.add_argument("out", type=Path)
    p.add_argument("--models", required=True, help="label=checkpoint,label+cuts=checkpoint;label=checkpoint,...")
    p.add_argument("--reference", default="", help="label=folder with baselines (<folder>/<session>/...),...")
    p.add_argument("--sets", default="all", help="'all' (every set qc_inject.py makes in a GFP recording) or comma-separated sets made in "
                        "recordings without activity; their originals are added")
    p.add_argument("--trials", required=True, help="comma-separated trials to predict and score")
    p.add_argument("--asset_ids", default="", help="mount=id,... of the attached registration assets (recorded)")
    p.add_argument("--f0_args", default="", help="speed options for predict-registered, e.g. '--fast --prefetch 2'")
    p.add_argument("--device", default="cuda")
    p.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) // 2)),
                   help="trial-paths scored at once (up to about 10 GB each)")
    p.add_argument("--scratch", type=Path, default=None, help="working folder (default OUT/../scratch_eval)")
    args = p.parse_args(argv)
    args.scratch = args.scratch or args.out.parent / "scratch_eval"
    _setup()
    try:
        groups = parse_models(args.models)
    except ValueError as e:
        p.error(str(e))
    if not groups:
        p.error("--models names no checkpoint")
    refs = [tuple(m.split("=", 1)) for m in args.reference.split(",") if m]
    clash = {r[0] for r in refs} & {m[0] for g in groups for m in g}
    if clash or any(len(r) != 2 for r in refs) or len({r[0] for r in refs}) < len(refs):
        p.error(f"--reference takes label=folder, each label once and none of --models' ({args.reference})")
    trials = [int(t) for t in args.trials.split(",")]
    sets = find_sets(args.data)
    if args.sets == "all":
        other = [k for k in sets if not without_activity(k)]
        if other:
            print(f"Left out, not known to be made in a GFP recording: {', '.join(other)}", flush=True)
        sets = {k: v for k, v in sets.items() if k not in other}
    else:
        wanted = args.sets.split(",")
        active = [k for k in wanted if without_activity(k) is False]
        if active:
            p.error(f"made in recordings with activity, where the movie is not the baseline's truth: {', '.join(active)}")
        if set(wanted) - set(sets):
            p.error(f"no such set: {', '.join(sorted(set(wanted) - set(sets)))} (found: {', '.join(sets)})")
        sets = {k: sets[k] for k in wanted}
    if not sets:
        print("No injected sets with their originals found under", args.data)
        return 1
    # the baselines are predicted, and the original's field scored, in channel 1
    elsewhere = [f"{k} (channel {c})" for k, (p_, _) in sets.items() if (c := injected_channel(p_ / k)) != 1]
    if elsewhere:
        p.error(f"events injected into another channel than the one predicted, 1: {', '.join(elsewhere)}")
    absent = [f"{m} for {s}" for m, root in refs for s in {*sets, *(o for _, o in sets.values())}
              if not (Path(root) / s).is_dir()]
    if absent:  # before hours of prediction, not after
        p.error(f"no reference baselines of {', '.join(sorted(absent))}")
    args.names = sorted({*sets, *(o for _, o in sets.values())})
    folders = sorted({p / s for k, (p, o) in sets.items() for s in (k, o)})
    kept = kept_stems(folders, [f"E1T{t}DMD{d}" for d in (1, 2) for t in trials], args.scratch / "kept")
    if not kept:
        print(f"None of the trials {args.trials} is kept in every set")
        return 1
    units = [(d, t) for d in (1, 2) for t in trials if f"E1T{t}DMD{d}" in kept]
    stems = ",".join(kept)
    summary = {"sets": {k: v[1] for k, v in sets.items()}, "trials": trials, "trial_paths": kept, "references": dict(refs), "models": {},
               "scored": []}
    args.out.mkdir(parents=True, exist_ok=True)  # a first checkpoint that fails makes no folder
    done, code = [], 0
    for group in groups:
        for label, ckpt, cuts in group:
            t0 = time.time()
            rc = predict(args, label, ckpt, cuts, stems)
            summary["models"][label] = {"checkpoint": ckpt, "through_cuts": cuts, "exit_code": rc,
                                        "seconds": round(time.time() - t0, 1)}
            code |= int(rc != 0)
            if rc == 0:
                done.append((label, str(args.out / "baselines" / label)))
            write(args.out / "summary.json", json.dumps(summary, indent=1))
        if done or refs:
            t0 = time.time()
            failed = score(sets, refs + done, units, args.out, args.scratch / "cache", args.workers)
            code |= int(bool(failed))
            summary["scored"].append({"models": [m for m, _ in refs + done], "failed": failed,
                                      "seconds": round(time.time() - t0, 1)})
            write(args.out / "summary.json", json.dumps(summary, indent=1))
    return code


if __name__ == "__main__":
    sys.exit(main())
