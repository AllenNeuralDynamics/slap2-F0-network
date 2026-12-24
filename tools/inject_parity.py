"""Parity of loader injection with stored injected copies (S9 plan 1b: the gate before training on ``gfpinj``).

The loader (``slap2_f0.gfpinject``) makes a copy of a GFP recording with events as the original registered movie
plus the frame engine's render of the events' photons. A stored copy (``code/gfp_copies.py``, ``qc_inject``) has
the events injected into its raw samples and is registered again. The loader leaves out the copy's own
registration, the samples the recording marks invalid and the detector's nonlinearity. This tool renders a stored
copy's own events (its ``injection_truth.h5``) with the loader on the original's registration, writes the result
as a registration of its own (``<copy><suffix>``: the movie, the original's alignment file, a statistics file with
the injected maps, a truth file whose copy positions are the original's), and compares the two copies:

``make``     loader copies of the stored copies' held-out trial-paths (``--photons``, ``--maps`` as the loader's)
``maps``     the registration maps' change at the sources (copy less original, Gaussian windows on each copy's own
             grid, as ``injection_invariance`` places them) of the stored and the loader copy: mean, ratio,
             correlation over sources, and the paired difference with its 95% bootstrap interval over sources;
             the same at the controls, where nothing is injected
``compare``  with network baselines of the original and both copies (``slap2-f0 predict-registered --sd``):
             ``injection_invariance`` of each copy against the original, and the paired comparisons (loader against
             stored) of the injected activity (ratio), the leak (overall and by size class) and the noise ratios
             (differences), with 95% bootstrap intervals over sources (the same sources and events in both copies)

Kinetics: the loader copy has the stored copy's own events, decay and rise (the truth file's ``tau_s`` and
``rise_s``: an iGluSnFR4s copy such as ``inj847983_4s`` gives 0.153 s) and each source's own frame-peak share (the
truth file's ``frame_peak``); ``--tau_s``/``--rise_s`` stand in only for a value the truth file lacks, and the loader
copy's truth file and ``loader.json`` record what it was rendered with. ``make`` and ``compare`` report the stored
and the loader copy's decay and rise and, where the injection tool measured them, the sources' frame-peak shares:
the median is the ``keep`` the loader's own draws need (``train --gfpinj_keep``; 0.59 was measured at 24 ms).

"Within noise": a paired interval that holds 0, or a difference smaller than the one between two loader copies
of the same events with other photons (``make --seed``, ``--suffix``), which is what photon noise alone gives.

usage:
  python tools/inject_parity.py make ROOT [--copies base,...] [--trials 4,5] [--suffix _loader] [--seed 0]
                                         [--tau_s 0.024] [--rise_s 0]
  python tools/inject_parity.py maps ROOT [--copies ...] [--suffix _loader] [--out FILE.json]
  python tools/inject_parity.py compare ROOT NAME=BASELINE_ROOT [--copies ...] [--suffix _loader] [--out FILE.json]

ROOT holds ``orig`` (the original's registration: movies, alignment, statistics and layout files of the trials)
and the stored copies (``<copy>/injection_truth.h5``, ``<copy>/motion_correction``), as a ``gfp_copies`` asset
does (``OUT/<session>``). BASELINE_ROOT holds ``<folder>/<stem>_BASELINE-80Hz.h5`` for ``orig``, every copy and
every loader copy.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import stat
import sys
import time
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import injection_invariance as inv  # noqa: E402

from slap2_f0 import gfpinject as gi  # noqa: E402
from slap2_f0.rawsim import PhotonModel, read_layout  # noqa: E402
from slap2_f0.trialmaps import ALL_MAPS, read_maps  # noqa: E402

COPIES = ("base", "sparse", "busy", "small", "large", "dense", "dense_busy", "small_busy", "sync")
"""The nine copies of ``gfp_copies``."""
MAPS = ("mean", "var", "slow_rel", "fast_rel", "fast_skew_rel", "var_ph", "svd_var_share", "svd_w1", "svd_w2",
        "svd_w3")
"""The maps compared (``trialmaps``; mean and var are the movie's own moments)."""
WRITTEN = ("n_valid", "mean", "var", "zero_share", "n_blocks", "slow_var", "n_fast", "fast_var", "fast_m3",
           "var_ph", "var_rel", "slow_var_ph", "slow_rel", "fast_var_ph", "fast_rel", "fast_m3_ph", "fast_skew_rel",
           "gain_g2", "gain_g3", "gain_c2", "gain_c3a", "gain_c3b", "sigma8_ph")
"""The maps of a loader copy's statistics file that are recomputed (the rest are the original's: geometry)."""
STRIP = 48
"""Rows of the registered grid recomputed at a time."""


def stems(trials, dmds=(1, 2), epoch="E1"):
    return [f"{epoch}T{t}DMD{p}" for t in trials for p in dmds]


def field(root: Path, stem: str) -> gi.Field:
    moco = root / "orig" / "motion_correction"
    m = gi.STEM.match(stem)
    return gi.Field(str(moco / f"{stem}{gi.MOVIE_SUFFIX}"), str(moco / f"{stem}_ALIGNMENTDATA.h5"),
                    str(moco / f"{stem}_REGSTATS-80Hz.h5"), str(moco / f"{stem}_F0LAYOUT.h5"), trial=int(m["trial"]),
                    path=int(m["path"]))


def truth_channel(f) -> int:
    """The channel an open truth file's events were injected into (zero-based; 0 if it does not say)."""
    return int(json.loads(f.attrs["settings"]).get("channel", 0) or 0) if "settings" in f.attrs else 0


def make_copy(root: Path, copy: str, stem: str, suffix: str, cfg: gi.InjectConfig, seed: int, log=print,
              svd: str = "fixed") -> dict:
    """One trial-path of a loader copy of ``copy``'s events: movie, alignment, statistics; returns timings."""
    t0 = time.time()
    fl = field(root, stem)
    m = gi.STEM.match(stem)
    truth = root / copy / "injection_truth.h5"
    with h5py.File(truth, "r") as f:
        ch = truth_channel(f)
    fl.channel = ch
    inj = gi.truth_events(truth, int(m["path"]), int(m["trial"]))
    layout = read_layout(fl.layout)
    with h5py.File(fl.adata, "r") as f:
        n_ch = int(np.asarray(f["numChannels"]).ravel()[0])
    with h5py.File(fl.movie, "r") as f:
        name = next(iter(f.keys()))
        d = f[name]
        n, C, R = d.shape[0] // n_ch, d.shape[1], d.shape[2]
        chunks, comp, copts, dtype = d.chunks, d.compression, d.compression_opts, d.dtype
    rng = np.random.default_rng((seed, int(m["path"]), int(m["trial"]), sum(map(ord, copy))))
    model = PhotonModel.from_layout(layout, ch) if cfg.photons == "model" else None
    ev = gi.render_events(fl, layout, (0, R, 0, C), inj, cfg, rng, model, expected=False)["frames"]
    if ev.shape[0] < n:  # frames beyond the layout's: no events
        ev = np.concatenate([ev, np.zeros((n - ev.shape[0], R, C), np.float32)])
    t1 = time.time()
    folder = Path(root).resolve() / f"{copy}{suffix}"
    problem = own_folder(folder)
    if problem:
        raise SystemExit(problem)
    dest = folder / "motion_correction"
    dest.mkdir(parents=True, exist_ok=True)
    out_movie = dest / f"{stem}{gi.MOVIE_SUFFIX}"
    raw = np.empty((n, R, C), np.float32)  # the original's channel, for the maps
    with h5py.File(fl.movie, "r") as f, h5py.File(part(out_movie), "w") as g:
        src = f[name]
        dst = g.create_dataset(name, shape=src.shape, dtype=dtype, chunks=chunks, compression=comp,
                               compression_opts=copts)
        for a in range(0, n, 128):
            b = min(n, a + 128)
            pages = src[a * n_ch:b * n_ch]
            x = pages[ch::n_ch].transpose(0, 2, 1).astype(np.float32)  # (frames, rows, cols)
            raw[a:b] = x
            e = np.nan_to_num(ev[a:b])
            pages[ch::n_ch] = np.where(np.isfinite(x), x + e, x).transpose(0, 2, 1).astype(dtype)
            dst[a * n_ch:b * n_ch] = pages
        for k, v in f[name].attrs.items():
            dst.attrs[k] = v
    out_movie.with_suffix(".part").replace(out_movie)
    out_adata = dest / Path(fl.adata).name
    shutil.copy2(fl.adata, part(out_adata))
    out_adata.with_suffix(".part").replace(out_adata)
    events = np.where(np.isfinite(raw), np.nan_to_num(ev[:n]), np.nan).astype(np.float32)
    del ev
    t2 = time.time()
    curves = gi.gain_curves_of(fl.stats, ch)
    st_out = dest / Path(fl.stats).name
    shutil.copy2(fl.stats, part(st_out))
    with h5py.File(st_out.with_suffix(".part"), "r+") as f:
        have = set(f["maps"])
        wrote, maps_done = set(), set()  # the shared-mode datasets written on the original's modes; the maps
        for r0 in range(0, R, STRIP):
            r1 = min(R, r0 + STRIP)
            mp = gi.injected_maps(fl.stats, ch, (r0, r1, 0, C), ALL_MAPS, curves, raw[:, r0:r1], events[:, r0:r1],
                                  cfg.maps)
            for k in WRITTEN:
                if k in have and k in mp:
                    f["maps"][k][ch, :, r0:r1] = np.asarray(mp[k], np.float32).T  # (cols, rows)
                    maps_done.add(k)
            for key, ds in (("svd_weight", "weight"), ("svd_weight_ph", "weight_ph")):
                if key in mp and ds in f["svd"]:
                    k = f["svd"][ds].shape[1]
                    f["svd"][ds][ch, :, :, r0:r1] = np.swapaxes(np.asarray(mp[key][:k], np.float32), -1, -2)
                    wrote.add(f"svd/{ds}")
        if svd == "full":  # the shared modes estimated again on the whole injected movie, as registration does
            full = gi.full_svd_maps(fl.stats, ch, raw + np.nan_to_num(events), curves)
            k = f["svd"]["weight_ph"].shape[1]
            f["svd"]["weight_ph"][ch] = np.swapaxes(np.asarray(full["svd_weight_ph"][:k], np.float32), -1, -2)
        f.attrs["source"] = (f"loader copy of {copy} (tools/inject_parity.py; photons {cfg.photons}, maps {cfg.maps}, "
                             f"shared modes {svd})")
        # the movie these statistics describe: the loader copy's (GIAnT-Python's reg-stats takes a file whose
        # movie_size is not its movie's as stale); the alignment is the original's, copied, so its digest holds
        f.attrs["movie"] = out_movie.name
        f.attrs["movie_size"] = np.int64(out_movie.stat().st_size)
        # what describes the injected movie, and what is still the original's (the network reads only the first)
        full_ph = {"svd/weight_ph"} if svd == "full" else set()
        done = sorted(maps_done | wrote | full_ph)
        kept = sorted(f"maps/{k}" for k in have if k not in maps_done) + sorted(
            f"svd/{k}" for k in f["svd"] if f"svd/{k}" not in done) + sorted(f"gain/{k}" for k in f.get("gain", {}))
        f.attrs["recomputed"] = json.dumps(done)
        f.attrs["original"] = json.dumps(kept)
        f.attrs["shared_modes"] = "; ".join(
            [f"{k}: the injected movie on the original's modes (svd/time_courses)" for k in sorted(wrote - full_ph)]
            + [f"{k}: modes estimated again on the whole injected movie (their time courses are not stored)"
               for k in sorted(full_ph)])
    st_out.with_suffix(".part").replace(st_out)
    return {"render_s": t1 - t0, "write_s": t2 - t1, "maps_s": time.time() - t2, "events": int(inj.source.size),
            "sources": len(inj)}


def truth_kinetics(truth_file: Path) -> dict:
    """A copy's kinetics as its truth file records them: the decay and rise (s; None where it has none; a loader
    copy's file also says where a value it did not have came from, ``loader_kinetics_from``) and, where the
    injection tool measured them, its sources' frame-peak shares over both paths (the share of an event's peak that
    SILo's 200 Hz frames keep; their median is the ``keep`` of the loader's own draws). The tool fills
    ``frame_peak`` with ones when sizes are tissue amplitudes or there are no events: no shares then."""
    with h5py.File(truth_file, "r") as f:
        settings = json.loads(f.attrs["settings"]) if "settings" in f.attrs else {}
        peaks = [np.asarray(f[g]["frame_peak"][:], np.float64) for g in f
                 if g.startswith("path") and "frame_peak" in f[g]]
    peak = np.concatenate(peaks) if peaks else np.zeros(0)
    peak = peak[np.isfinite(peak) & (peak > 0)]
    measured = (settings.get("size_reference", "frames") == "frames"
                and float(settings.get("rate_hz", 1.0) or 0.0) > 0)
    out = {"tau_s": float(settings["tau_s"]) if "tau_s" in settings else None,
           "rise_s": float(settings["rise_s"]) if "rise_s" in settings else None,
           "keep_measured": bool(measured and peak.size), "sources": int(peak.size)}
    if settings.get("loader_kinetics_from"):
        out["from"] = settings["loader_kinetics_from"]
    if measured and peak.size:
        q = np.quantile(peak, (0.25, 0.5, 0.75))
        out.update(keep_median=float(q[1]), keep_iqr=[float(q[0]), float(q[2])])
    return out


def inherited(k: dict) -> dict:
    """A loader copy's ``truth_kinetics``: its frame-peak shares are the stored copy's, used to scale its events,
    not measured at its decay (``keep_measured`` false, ``keep_inherited`` true)."""
    return dict(k, keep_measured=False, keep_inherited="keep_median" in k)


def effective_kinetics(k: dict | None, tau_s: float, rise_s: float) -> dict:
    """The decay and rise a loader copy is rendered with: the truth file's (``truth_kinetics``), each value it
    lacks from the fallback (``--tau_s``, ``--rise_s``), and where each came from."""
    k = k or {}
    out = {}
    for key, fallback, flag in (("tau_s", tau_s, "--tau_s"), ("rise_s", rise_s, "--rise_s")):
        have = k.get(key) is not None
        out[key] = float(k[key]) if have else float(fallback)
        out[key[:-2] + "_from"] = "truth file" if have else flag
    return out


def describe_kinetics(k: dict | None, effective: dict | None = None, inherited: bool = False) -> str:
    """A line for a copy's kinetics (``truth_kinetics``; ``effective``: the values a loader copy was rendered with,
    ``effective_kinetics``, in place of those the file lacks). ``inherited``: a loader copy, whose frame-peak shares
    are the stored copy's, used to scale its events, not a keep measured at its decay."""
    k = k or {}
    eff = effective or {}
    fmt = lambda v: "?" if v is None else f"{1000 * v:g} ms"  # noqa: E731
    parts = []
    for key, name in (("tau_s", "decay"), ("rise_s", "rise")):
        v, note = k.get(key), ""
        if v is None and key in eff:
            v, note = eff[key], f" ({eff[key[:-2] + '_from']}: not in the truth file)"
        elif v is not None and k.get("from", {}).get(key):
            note = f" ({k['from'][key]})"
        parts.append(f"{name} {fmt(v)}{note}")
    if "keep_median" in k and inherited:
        parts.append(f"frame-peak shares inherited from the stored copy (scaling inputs, not a keep measured at "
                     f"this decay): median {k['keep_median']:.3f} over {k['sources']} sources")
    elif "keep_median" in k:
        parts.append(f"frame-peak share (keep) median {k['keep_median']:.3f} [IQR {k['keep_iqr'][0]:.3f}-"
                     f"{k['keep_iqr'][1]:.3f}] over {k['sources']} sources")
    elif k.get("sources"):
        parts.append("frame peaks not measured (tissue sizes or no events): no keep")
    return ", ".join(parts)


def write_truth(root: Path, copy: str, suffix: str, done: list, effective: dict | None = None) -> None:
    """The stored copy's truth file for the loader copy: the copy's positions are the original's (the same
    registration), its alignment files the loader copy's; a decay or rise the stored file lacks is recorded as
    the loader copy was rendered with it (``effective``: ``effective_kinetics``), with where it came from
    (settings ``loader_kinetics_from``)."""
    src, dest = root / copy / "injection_truth.h5", root / f"{copy}{suffix}" / "injection_truth.h5"
    shutil.copy2(src, part(dest))
    with h5py.File(dest.with_suffix(".part"), "r+") as f:
        if effective:
            settings = json.loads(f.attrs["settings"]) if "settings" in f.attrs else {}
            added = {k: effective[k] for k in ("tau_s", "rise_s") if k not in settings}
            if added:
                settings.update(added, loader_kinetics_from={k: effective[k[:-2] + "_from"] for k in added})
                f.attrs["settings"] = json.dumps(settings)
        for stem in done:
            m = gi.STEM.match(stem)
            d = f[f"path{m['path']}/trials_detail/T{m['trial']}"]
            d["positions_copy_rc"][...] = d["positions_rc"][...]
            d["copy_shift_rc"][...] = 0.0
            d.attrs["copy_alignment"] = str(root / f"{copy}{suffix}" / "motion_correction" / f"{stem}_ALIGNMENTDATA.h5")
            d.attrs["alignment"] = str(root / "orig" / "motion_correction" / f"{stem}_ALIGNMENTDATA.h5")
    dest.with_suffix(".part").replace(dest)


def part(path: Path) -> Path:
    """The temporary name beside ``path`` that a file is written under before it is moved into place, any old one
    removed first (a link only unlinked): a link at either name is replaced, never written through."""
    tmp = path.with_suffix(".part")
    tmp.unlink(missing_ok=True)
    return tmp


def is_junction(p: Path) -> bool:
    """Whether ``p`` is a Windows junction: ``Path.is_junction`` from Python 3.12, its reparse tag before (no
    junctions elsewhere). The resolved-path checks beside it catch a junction either way."""
    if hasattr(p, "is_junction"):
        return p.is_junction()
    try:
        tag = getattr(os.lstat(p), "st_reparse_tag", 0)
    except OSError:
        return False
    return tag != 0 and tag == getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", None)


def linked_entry(folder: Path) -> Path | None:
    """The first entry under ``folder`` that writing into it would reach something else through: a symbolic
    link, a junction, or a file that shares its data with another name (a hard link); None if there is none."""
    for p in sorted(folder.iterdir()):
        if p.is_symlink() or is_junction(p) or p.resolve() != p:
            return p
        if p.is_dir():
            inner = linked_entry(p)
            if inner is not None:
                return inner
        elif p.stat().st_nlink > 1:
            return p
    return None


def own_folder(dest: Path, protected=()) -> str | None:
    """Why a loader copy must not be written to ``dest`` (an absolute path in the copies' folder), or None: it
    is a link or one of the protected folders, or something in it (``motion_correction``, a file) is linked."""
    if dest.is_symlink() or is_junction(dest) or (dest.exists() and (dest.resolve() != dest
                                                                       or dest.resolve() in protected)):
        return f"{dest} is a link to another folder: give another --suffix"
    bad = linked_entry(dest) if dest.is_dir() else None
    if bad is not None:
        return (f"{bad} is a link (or shares its data with another file): a loader copy would write through it; "
                "remove it or give another --suffix")
    return None


FOLDER = re.compile(r"^[A-Za-z0-9_-]+$")


def check_suffix(root: Path, copies, suffix: str) -> None:
    """A loader copy's folder must be its own, a plain folder beside the copies: an empty suffix (or one naming a
    stored copy), a path (``_x/../orig``) or a link that leads elsewhere (the folder, its ``motion_correction`` or
    a file in it) would write over the original or a stored copy that the parity is measured against."""
    if not suffix:
        raise SystemExit("--suffix must not be empty: the loader copies would overwrite the stored copies")
    base = Path(root).resolve()
    protected = {(base / "orig").resolve()} | {q.resolve() for q in base.iterdir() if (q / "copy.json").exists()}
    for c in copies:
        name = f"{c}{suffix}"
        if not FOLDER.match(name):
            raise SystemExit(f"{name!r}: a loader copy's folder name has letters, digits, _ and - only")
        dest = base / name
        if (dest / "copy.json").exists() or name in copies or name == "orig":
            raise SystemExit(f"{dest} is a stored copy: give another --suffix")
        problem = own_folder(dest, protected)
        if problem:
            raise SystemExit(problem)


def stale_kinetics(folder: Path, eff: dict) -> str:
    """Why a loader copy's folder cannot take more trial-paths rendered with ``eff`` (``effective_kinetics``): it
    holds movies whose kinetics differ or were not recorded (``loader.json``); "" if it can."""
    moco = Path(folder) / "motion_correction"
    if not moco.is_dir() or not any(moco.glob("*" + gi.MOVIE_SUFFIX)):
        return ""
    rec = Path(folder) / "loader.json"
    old = json.loads(rec.read_text()).get("effective_kinetics") if rec.is_file() else None
    if old is None:
        return f"{folder} holds loader movies whose kinetics were not recorded"
    if (float(old["tau_s"]), float(old["rise_s"])) != (float(eff["tau_s"]), float(eff["rise_s"])):
        return (f"{folder} holds loader movies rendered with decay {old['tau_s']} s and rise {old['rise_s']} s, not "
                f"{eff['tau_s']} and {eff['rise_s']}")
    return ""


def cmd_make(a) -> None:
    root = Path(a.root)
    check_suffix(root, a.copies, a.suffix)
    rep, plan = {}, {}
    for copy in a.copies:  # every copy checked before anything is rendered
        truth = root / copy / "injection_truth.h5"
        kin = truth_kinetics(truth) if truth.exists() else None
        # each value from the truth file, else the fallback; the pair the copy is rendered with is the one checked
        eff = effective_kinetics(kin, getattr(a, "tau_s", 0.024), getattr(a, "rise_s", 0.0))
        cfg = gi.InjectConfig(photons=a.photons, maps=a.maps, tau_s=eff["tau_s"], rise_s=eff["rise_s"])
        why = stale_kinetics(root / f"{copy}{a.suffix}", eff)
        if why:  # its truth file and loader.json would describe every movie with this run's kinetics
            raise SystemExit(f"{why}: give a fresh --suffix")
        plan[copy] = (kin, eff, cfg)
    for copy in a.copies:
        done = []
        kin, eff, cfg = plan[copy]
        if kin is not None:
            rep[f"{copy}/kinetics"] = {"stored": kin, "loader": eff}
            print(f"{copy}: {describe_kinetics(kin, eff)}", flush=True)
        for stem in stems(a.trials):
            if not (root / copy / "motion_correction" / f"{stem}_ALIGNMENTDATA.h5").exists():
                print(f"{copy} {stem}: no stored registration, skipped", flush=True)
                continue
            t = make_copy(root, copy, stem, a.suffix, cfg, a.seed, svd=a.svd)
            done.append(stem)
            rep[f"{copy}/{stem}"] = t
            print(f"{copy}{a.suffix} {stem}: {t['sources']} sources, {t['events']} events; render "
                  f"{t['render_s']:.0f} s, movie {t['write_s']:.0f} s, maps {t['maps_s']:.0f} s", flush=True)
        if done:  # every trial-path made so far (an earlier run's too): the truth file is written anew
            moco = root / f"{copy}{a.suffix}" / "motion_correction"
            made = sorted(f.name[: -len(gi.MOVIE_SUFFIX)] for f in moco.glob("*" + gi.MOVIE_SUFFIX))
            write_truth(root, copy, a.suffix, made, eff)
            rec = root / f"{copy}{a.suffix}" / "loader.json"
            part(rec).write_text(json.dumps(
                {"copy": copy, "seed": a.seed, "svd": a.svd, "inject": gi.config_record(cfg),
                 "stored_kinetics": kin, "effective_kinetics": eff, "stems": made}, indent=1,
                default=str))
            rec.with_suffix(".part").replace(rec)
    print(json.dumps(rep, indent=1))


# ------------------------------------------------------------------ maps


def window2d(pos, sigma: float, shape) -> tuple | None:
    """A Gaussian window's pixels (rows, cols) and weights on a (rows, cols) map, or None off the grid
    (``injection_invariance.window``'s on a map instead of stored pages)."""
    R, C = shape
    rad = int(np.ceil(3 * sigma))
    r0, c0 = int(np.round(pos[0])), int(np.round(pos[1]))
    if r0 - rad < 0 or c0 - rad < 0 or r0 + rad >= R or c0 + rad >= C:
        return None
    rr, cc = np.mgrid[r0 - rad:r0 + rad + 1, c0 - rad:c0 + rad + 1]
    w = np.exp(-((rr - pos[0]) ** 2 + (cc - pos[1]) ** 2) / (2 * sigma ** 2))
    keep = w >= 1e-3 * w.max()
    return rr[keep], cc[keep], w[keep] / w[keep].sum()


def at_windows(mp: np.ndarray, positions, sigma: float) -> np.ndarray:
    out = np.full(len(positions), np.nan)
    for k, p in enumerate(positions):
        win = window2d(p, sigma, mp.shape)
        if win is None:
            continue
        rr, cc, w = win
        v = mp[rr, cc]
        if np.isfinite(v).all():
            out[k] = float(v @ w)
    return out


def paired(x: np.ndarray, y: np.ndarray, n: int = 1000, seed: int = 0) -> dict:
    """Means of x and y over the sources where both are finite, their ratio and correlation, and the mean of
    y - x with its 95% bootstrap interval over sources."""
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if x.size < 3:
        return {"n": int(x.size)}
    d = y - x
    rng = np.random.default_rng(seed)
    boot = d[rng.integers(d.size, size=(n, d.size))].mean(1)
    return {"n": int(x.size), "stored": float(x.mean()), "loader": float(y.mean()),
            "ratio": float(y.mean() / x.mean()) if x.mean() != 0 else float("nan"),
            "corr": float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else float("nan"),
            "diff": float(d.mean()), "diff_ci": [float(v) for v in np.quantile(boot, (0.025, 0.975))]}


def cmd_maps(a) -> dict:
    root = Path(a.root)
    res = {}
    for copy in a.copies:
        lc = f"{copy}{a.suffix}"
        if not (root / lc / "injection_truth.h5").exists():
            continue
        per = {k: {"src": ([], []), "ctl": ([], [])} for k in MAPS}
        for stem in stems(a.trials):
            st_c = root / copy / "motion_correction" / f"{stem}_REGSTATS-80Hz.h5"
            st_l = root / lc / "motion_correction" / f"{stem}_REGSTATS-80Hz.h5"
            st_o = root / "orig" / "motion_correction" / f"{stem}_REGSTATS-80Hz.h5"
            if not (st_c.exists() and st_l.exists()):
                continue
            m = gi.STEM.match(stem)
            dmd, t = int(m["path"]), int(m["trial"])
            tr = inv.read_truth(root / copy, dmd)
            pos_o, pos_c, _ = tr["positions"][t]
            clear = inv.clearance(tr["radius"], tr["sigma"])
            ctl_o, of = inv.controls(pos_o, clear)
            ctl_c = ctl_o + (pos_c - pos_o)[of] if len(ctl_o) else ctl_o
            with h5py.File(root / copy / "injection_truth.h5", "r") as f:
                ch = truth_channel(f)
            mo, mc, ml = (read_maps(p, MAPS[2:], ch) for p in (st_o, st_c, st_l))
            for name, p in (("mean", None), ("var", None)):
                for mp, path in ((mo, st_o), (mc, st_c), (ml, st_l)):
                    with h5py.File(path, "r") as f:
                        mp[name] = np.asarray(f["maps"][name][ch], np.float64).T
            for k in MAPS:
                for kind, po, pc in (("src", pos_o, pos_c), ("ctl", ctl_o, ctl_c)):
                    base = at_windows(mo[k], po, tr["sigma"])
                    per[k][kind][0].append(at_windows(mc[k], pc, tr["sigma"]) - base)
                    per[k][kind][1].append(at_windows(ml[k], po, tr["sigma"]) - base)
        res[copy] = {k: {kind: paired(np.concatenate(v[kind][0]), np.concatenate(v[kind][1]))
                         for kind in ("src", "ctl")} for k, v in per.items() if v["src"][0]}
    report_maps(res)
    if a.out:
        Path(a.out).write_text(json.dumps({"maps": res}, indent=1))
    return res


def report_maps(res: dict, log=print) -> None:
    for copy, maps in res.items():
        log(f"\n{copy}: change at the sources (copy less original), stored vs loader")
        log(f"{'map':16s}{'n':>5s}{'stored':>12s}{'loader':>12s}{'ratio':>8s}{'corr':>7s}"
            f"{'loader-stored [95%]':>34s}{'controls: stored / loader':>30s}")
        for k, v in maps.items():
            s, c = v["src"], v["ctl"]
            if "diff" not in s:
                continue
            ci = s["diff_ci"]
            ctl = f"{c.get('stored', float('nan')):+.4g} / {c.get('loader', float('nan')):+.4g}"
            log(f"{k:16s}{s['n']:5d}{s['stored']:+12.4g}{s['loader']:+12.4g}{s['ratio']:8.3f}{s['corr']:7.3f}"
                f"{s['diff']:+12.4g} [{ci[0]:+.4g}, {ci[1]:+.4g}]".ljust(0) + f"{ctl:>30s}")


# ------------------------------------------------------------------ compare


SCORES = ("injected %", "leak", "following", "noise, event frames", "noise, quiet frames", "control injected %",
          "control baseline change %")


def by_source(sums: dict) -> dict:
    """Per-source window sums keyed by id (``injection_invariance.run(keep_sums=True)``)."""
    src = sums["src"]
    return {i: k for k, i in enumerate(src["id"])}


def paired_leak(s_stored: dict, s_loader: dict, n: int = 1000, seed: int = 0) -> dict:
    """The leak and the injected activity of the stored and the loader copy over the sources both have, and
    the loader's less the stored with 95% bootstrap intervals over sources (pooled over the sources' sums)."""
    a, b = s_stored["src"], s_loader["src"]
    ia, ib = by_source(s_stored), by_source(s_loader)
    common = [i for i in ia if i in ib and np.isfinite(a["inj"][ia[i]]) and np.isfinite(b["inj"][ib[i]])]
    if len(common) < 5:
        return {"n": len(common)}
    ka = np.array([ia[i] for i in common])
    kb = np.array([ib[i] for i in common])
    rel = a["inj"][ka] / a["mo"][ka]
    out = {"n": len(common)}

    def stat(sel_a, sel_b):
        return (b["db"][sel_b].sum(1) / b["inj"][sel_b].sum(1) - a["db"][sel_a].sum(1) / a["inj"][sel_a].sum(1))

    rng = np.random.default_rng(seed)
    for name, part in [("all", np.arange(len(common)))] + [
            (f"injected {lo:g}-{hi:g}%" if np.isfinite(hi) else f"injected > {lo:g}%",
             np.flatnonzero((100 * rel >= lo) & (100 * rel < hi)))
            for lo, hi in zip(inv.SIZE_BINS[:-1], inv.SIZE_BINS[1:])]:
        if part.size < inv.MIN_BIN:
            continue
        la = a["db"][ka[part]].sum() / a["inj"][ka[part]].sum()
        lb = b["db"][kb[part]].sum() / b["inj"][kb[part]].sum()
        d = rng.integers(part.size, size=(n, part.size))
        with np.errstate(invalid="ignore", divide="ignore"):
            boot = stat(ka[part][d], kb[part][d])
        out[f"leak, {name}"] = {"n": int(part.size), "stored": float(la), "loader": float(lb), "diff": float(lb - la),
                                "diff_ci": [float(v) for v in np.nanquantile(boot, (0.025, 0.975))]}
    d = rng.integers(len(common), size=(n, len(common)))  # the same sources resampled for both copies

    def ci(f):
        with np.errstate(invalid="ignore", divide="ignore"):
            return [float(v) for v in np.nanquantile(f(ka[d], kb[d]), (0.025, 0.975))]

    ia_ = a["inj"][ka].sum() / a["mo"][ka].sum()
    ib_ = b["inj"][kb].sum() / b["mo"][kb].sum()
    out["injected %"] = {"stored": 100 * float(ia_), "loader": 100 * float(ib_), "ratio": float(ib_ / ia_),
                         "ratio_ci": ci(lambda sa, sb: (b["inj"][sb].sum(1) / b["mo"][sb].sum(1))
                                        / (a["inj"][sa].sum(1) / a["mo"][sa].sum(1)))}
    for key, (num, den) in (("noise, event frames", ("vc_ev", "vo_ev")), ("noise, quiet frames", ("vc_qu", "vo_qu"))):
        if num in a and num in b:
            ra = np.nan_to_num(a[num]), np.nan_to_num(a[den])
            rb = np.nan_to_num(b[num]), np.nan_to_num(b[den])
            out[key] = {"stored": float(ra[0][ka].sum() / ra[1][ka].sum()),
                        "loader": float(rb[0][kb].sum() / rb[1][kb].sum()),
                        "diff_ci": ci(lambda sa, sb: rb[0][sb].sum(1) / rb[1][sb].sum(1)
                                      - ra[0][sa].sum(1) / ra[1][sa].sum(1))}
    return out


def cmd_compare(a) -> dict:
    root = Path(a.root)
    models = [tuple(m.split("=", 1)) for m in a.models]
    res = {}
    for copy in a.copies:
        lc = f"{copy}{a.suffix}"
        if not (root / lc / "injection_truth.h5").exists():
            continue
        quiet = (lambda *x: None) if not a.verbose else print
        st = inv.run(models, root, copy, "orig", a.trials, keep_sums=True, log=quiet)
        lo = inv.run(models, root, lc, "orig", a.trials, keep_sums=True, log=quiet)
        res[copy] = {}
        truth = root / copy / "injection_truth.h5"
        rec = root / lc / "loader.json"
        kin = {"stored": truth_kinetics(truth) if truth.exists() else None,
               "loader": inherited(truth_kinetics(root / lc / "injection_truth.h5")),
               "loader_effective": json.loads(rec.read_text()).get("effective_kinetics") if rec.exists() else None}
        for name, _ in models:
            if name not in st["models"] or name not in lo["models"]:
                continue
            ps, pl = st["models"][name]["pooled"], lo["models"][name]["pooled"]
            res[copy][name] = {"stored": {k: ps.get(k) for k in SCORES}, "loader": {k: pl.get(k) for k in SCORES},
                               "stored_interval": st["models"][name]["interval"],
                               "loader_interval": lo["models"][name]["interval"],
                               "paired": paired_leak(st["models"][name]["sums"], lo["models"][name]["sums"]),
                               "kinetics": kin}
    report_compare(res)
    if a.out:
        Path(a.out).write_text(json.dumps({"compare": res}, indent=1, default=float))
    return res


def report_compare(res: dict, log=print) -> None:
    for copy, models in res.items():
        for name, r in models.items():
            p = r["paired"]
            log(f"\n{copy} ({name}, {p.get('n', 0)} source-trials): stored / loader")
            kin = r.get("kinetics") or {}
            if kin.get("stored") is not None:
                log(f"  stored copy: {describe_kinetics(kin['stored'])}")
            if kin.get("loader") is not None:
                log(f"  loader copy: {describe_kinetics(kin['loader'], kin.get('loader_effective'), inherited=True)}")
            for k in ("injected %",):
                if k in p:
                    ci = p[k]["ratio_ci"]
                    log(f"  {k:34s}{p[k]['stored']:+9.3f} / {p[k]['loader']:+9.3f}  (ratio {p[k]['ratio']:.3f} "
                        f"[{ci[0]:.3f}, {ci[1]:.3f}])")
            for k, v in p.items():
                if k.startswith("leak"):
                    ci, label = v["diff_ci"], f"{k} ({v['n']})"
                    log(f"  {label:34s}{v['stored']:+9.3f} / {v['loader']:+9.3f}  diff "
                        f"{v['diff']:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]")
            for k in ("noise, event frames", "noise, quiet frames"):
                if k in p:
                    ci = p[k]["diff_ci"]
                    log(f"  {k:34s}{p[k]['stored']:9.3f} / {p[k]['loader']:9.3f}  diff "
                        f"{p[k]['loader'] - p[k]['stored']:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]")
            for k in ("control injected %", "control baseline change %", "following"):
                s, lo = r["stored"].get(k), r["loader"].get(k)
                if s is not None and lo is not None:
                    log(f"  {k:34s}{s:+9.3f} / {lo:+9.3f}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("make", "maps", "compare"):
        q = sub.add_parser(name)
        q.add_argument("root", help="folder with orig and the stored copies (a gfp_copies asset's OUT/<session>)")
        if name == "compare":
            q.add_argument("models", nargs="+", metavar="NAME=BASELINE_ROOT")
            q.add_argument("--verbose", action="store_true")
        q.add_argument("--copies", default=",".join(COPIES), help="comma-separated stored copies")
        q.add_argument("--trials", default="4,5", help="comma-separated trials (default the held-out 4,5)")
        q.add_argument("--suffix", default="_loader", help="the loader copies' folders: <copy><suffix>")
        if name == "make":
            q.add_argument("--seed", type=int, default=0, help="the photons' seed")
            q.add_argument("--photons", choices=["tool", "model"], default="tool")
            q.add_argument("--maps", choices=["recompute", "cumulant"], default="recompute")
            q.add_argument("--tau_s", type=float, default=0.024,
                           help="the events' decay (s) for a truth file without its own tau_s (a 4s copy's file gives "
                                "0.153)")
            q.add_argument("--rise_s", type=float, default=0.0, help="the events' rise (s), likewise")
            q.add_argument("--svd", choices=["full", "fixed"], default="full",
                           help="the shared-mode maps: estimated again on the whole injected movie (full, the loader's "
                                "default) or the original's modes kept (fixed, the loader's --gfpinj_svd fixed)")
        else:
            q.add_argument("--out", default="", help="write the results to this JSON file")
    a = p.parse_args(argv)
    a.copies = [c for c in a.copies.split(",") if c]
    a.trials = [int(t) for t in a.trials.split(",") if t]
    {"make": cmd_make, "maps": cmd_maps, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    main()
