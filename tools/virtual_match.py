"""Do virtual trials match the recording they are made from?

    python tools/virtual_match.py MOCO_DIR [--stems E1T1DMD1 ...] [--windows 2] [--motion 0.05,0.15]
        [--slow_motion 0.03,0.08] [--no_drift] [--out FILE]

For every trial of a motion-correction folder that has a layout file (``<stem>_F0LAYOUT.h5``), a registered
movie and registration's statistics (``<stem>_REGSTATS-80Hz.h5``), a few windows are simulated as virtual
trials from the recording's own mean image (``slap2_f0.virtual``), without activity, and compared with the
recording on the statistics that the network sees or that its noise model rests on, pixel by pixel:

    var_rel, slow_rel, fast_rel, fast_skew_rel   registration's normalised maps (``slap2_f0.trialmaps``)
    lag 1-3                                      the fast part's correlation between frames 1-3 apart
    row, col                                     its correlation with the next pixel along a row, a column

Two readings: the medians of each statistic by brightness, recorded against simulated; and how well recorded
pixels can be told from simulated ones, as the area under the ROC curve (0.5: not at all) of each statistic
alone within a brightness band and of a logistic regression on all of them (with brightness and its products
with them), trained on some trials and scored on the others.

The comparison is meant for a label without activity (GFP): there the recording differs from the simulation
only by what the simulation leaves out or gets wrong. With activity, the statistics that events move
(``fast_skew_rel``, ``fast_rel``, ``slow_rel``) differ by the activity.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

from rawsim_check import fill_missing, movie_box, statistics  # noqa: E402
from slap2_f0.rawsim import FrameEngine, PhotonModel, read_layout  # noqa: E402
from slap2_f0.trialmaps import gain_curves, read_geometry, read_maps, trial_maps  # noqa: E402
from slap2_f0.virtual import SceneConfig, draw_scene, render, tissue_rate  # noqa: E402

MAPS = ("var_rel", "slow_rel", "fast_rel", "fast_skew_rel")
FRAME = ("lag 1", "lag 2", "lag 3", "row", "col")
FEATURES = MAPS + FRAME
BANDS = ((0, 2), (2, 5), (5, 15), (15, 45), (45, 150))


def windows(movie, n_channels, channel, size, count):
    """Up to ``count`` windows of ``size`` x ``size`` that share no pixel, those with the most pixels imaged in
    every one of a dozen frames first; windows with fewer than a tenth of their pixels imaged are left out."""
    with h5py.File(movie, "r") as f:
        data = f[next(iter(f.keys()))]
        n = data.shape[0] // n_channels
        frames = [np.swapaxes(data[k * n_channels + channel], -1, -2) for k in range(n // 4, n, max(1, n // 12))]
    finite = np.isfinite(np.stack(frames))
    finite = finite[finite.any((1, 2))]
    if finite.shape[0] == 0:
        return []
    imaged = finite.all(0).astype(np.float64)
    size_r, size_c = min(size, imaged.shape[0]), min(size, imaged.shape[1])
    cs = np.cumsum(np.cumsum(np.pad(imaged, ((1, 0), (1, 0))), 0), 1)
    total = cs[size_r:, size_c:] - cs[:-size_r, size_c:] - cs[size_r:, :-size_c] + cs[:-size_r, :-size_c]
    out = []
    for _ in range(count):
        r0, c0 = np.unravel_index(int(np.argmax(total)), total.shape)
        if total[r0, c0] < 0.1 * size_r * size_c:
            break
        out.append((int(r0), int(r0) + size_r, int(c0), int(c0) + size_c))
        # no later window shares a pixel with this one: its pixels would count twice
        total[max(r0 - size_r + 1, 0):r0 + size_r, max(c0 - size_c + 1, 0):c0 + size_c] = -1
    return out


def pixel_features(maps, stats, keep, mean):
    """``(pixels, 1 + features)``: each kept pixel's mean and statistics (NaN where one is missing)."""
    cols = [mean[keep]] + [maps[k][keep] for k in MAPS] + [stats[k] for k in FRAME]
    return np.stack(cols, 1)


def one_window(layout, model, movie, stats_file, channel, box, cfg, draws, rng):
    """The recorded and the simulated pixels' features of one window."""
    n_ch = int(layout["attrs"]["num_channels"])
    eng = FrameEngine(layout, box, upstream=model.reach)
    area = eng.tissue_area()
    wide = movie_box(movie, n_ch, channel, area)  # the tissue the window's raw pixels show: not always all of the box
    real = movie_box(movie, n_ch, channel, box)
    valid = eng.moved & np.isfinite(real).any((1, 2))
    keep = np.isfinite(real[valid]).all(0)
    if keep.sum() < 50:
        return None
    with np.errstate(all="ignore"):
        tissue = tissue_rate(fill_missing(np.nanmean(wide, 0)), model)
    ref = read_maps(stats_file, ("mean",) + MAPS, channel, box)
    geo = read_geometry(stats_file, channel, box)
    out = {"real": pixel_features(ref, statistics(real, keep, valid), keep, ref["mean"]), "sim": []}
    for _ in range(draws):
        scene = draw_scene(eng, tissue, cfg, float(layout["attrs"]["align_hz"]), rng)
        made = render(eng, model, scene["images"], (area[0], area[2]), scene["courses"], residual=scene["residual"],
                      rng=rng, keep_samples=True)
        sim = made["quiet"]
        sim[~np.isfinite(real)] = np.nan  # the recording's missing values
        maps = trial_maps(sim, geo, gain_curves(made["samples"], eng.photon_next))
        out["sim"].append(pixel_features(maps, statistics(sim, keep, valid), keep, ref["mean"]))
    out["sim"] = np.concatenate(out["sim"])
    return out


def auc(score, label):
    """Area under the ROC curve of ``score`` for ``label`` (bool): the chance that a labelled item scores
    higher than an unlabelled one (ties count half)."""
    score, label = np.asarray(score, dtype=np.float64), np.asarray(label, dtype=bool)
    n1, n0 = int(label.sum()), int((~label).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(score, kind="stable")
    ranks = np.empty(score.size)
    ranks[order] = np.arange(1, score.size + 1)
    s = score[order]
    start = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
    end = np.r_[start[1:], s.size]
    for a, b in zip(start[end - start > 1], end[end - start > 1]):  # ties share their mean rank
        ranks[order[a:b]] = 0.5 * (a + 1 + b)
    return float((ranks[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def design(x, bounds=None):
    """A classifier's inputs from pixel features: the statistics, clipped at ``bounds`` (default: their own 1st
    and 99th percentiles), the logarithm of the mean, and the statistics' products with it. Returns the inputs
    and the bounds, so that held-out pixels are clipped as the training pixels were."""
    stats = x[:, 1:]
    if bounds is None:
        bounds = np.percentile(stats, [1, 99], 0)
    stats = np.clip(stats, bounds[0], bounds[1])
    bright = np.log(np.maximum(x[:, :1], 1e-3))
    return np.concatenate([stats, bright, stats * bright], 1), bounds


def logistic(x, y, ridge=1e-2, steps=30):
    """Weights of a ridge logistic regression (inputs standardised by the caller), by Newton's method."""
    x = np.concatenate([x, np.ones((x.shape[0], 1))], 1)
    w = np.zeros(x.shape[1])
    pen = ridge * np.eye(x.shape[1])
    pen[-1, -1] = 0
    for _ in range(steps):
        p = 1 / (1 + np.exp(-np.clip(x @ w, -30, 30)))
        grad = x.T @ (p - y) / x.shape[0] + pen @ w
        hess = (x * (p * (1 - p))[:, None]).T @ x / x.shape[0] + pen
        step = np.linalg.solve(hess + 1e-9 * np.eye(x.shape[1]), grad)
        w = w - step
        if np.abs(step).max() < 1e-8:
            break
    return w


def classifier_auc(parts):
    """Recorded against simulated pixels by a logistic regression on all statistics: trained on every second
    trial and scored on the others, both ways; the mean of the two areas. NaN with fewer than two trials, or if
    either half lacks pixels with every statistic of one of the two kinds."""
    if len(parts) < 2:
        return float("nan")
    scores = []
    for fold in (0, 1):
        sets = []
        for use in ([i for i in range(len(parts)) if i % 2 == fold], [i for i in range(len(parts)) if i % 2 != fold]):
            x = np.concatenate([np.concatenate([parts[i]["real"], parts[i]["sim"]]) for i in use])
            y = np.concatenate([np.r_[np.ones(len(parts[i]["real"])), np.zeros(len(parts[i]["sim"]))] for i in use])
            ok = np.isfinite(x).all(1)
            sets.append((x[ok], y[ok]))
        if any(y.size == 0 or y.min() == y.max() for _, y in sets):
            return float("nan")
        (xa, ya), (xb, yb) = sets
        xa, bounds = design(xa)
        xb, _ = design(xb, bounds)  # the held-out pixels as the training pixels were prepared
        mu, sd = xa.mean(0), xa.std(0) + 1e-9
        w = logistic((xa - mu) / sd, ya)
        scores.append(auc(np.concatenate([(xb - mu) / sd, np.ones((xb.shape[0], 1))], 1) @ w, yb > 0.5))
    return float(np.mean(scores))


MIN_PIXELS = 50
"""A band, and a statistic within it, is summarised with at least this many recorded and simulated pixels."""


def summarise(parts):
    """Per brightness band: its pixels (recorded, simulated), and for each statistic the pixels that have it, its
    medians and its area alone. A statistic that too few pixels of a band have is listed with its counts and
    None for the rest (a short trial has no ``slow_rel``, say); the other statistics keep those pixels. Only the
    classifier needs pixels with every statistic."""
    real = np.concatenate([p["real"] for p in parts])
    sim = np.concatenate([p["sim"] for p in parts])
    rows = []
    for lo, hi in BANDS:
        a, b = real[(real[:, 0] >= lo) & (real[:, 0] < hi)], sim[(sim[:, 0] >= lo) & (sim[:, 0] < hi)]
        if len(a) < MIN_PIXELS or len(b) < MIN_PIXELS:
            continue
        row = {"band": [lo, hi], "pixels": [int(len(a)), int(len(b))], "stats": {}}
        for j, name in enumerate(FEATURES, start=1):
            x, y = a[:, j][np.isfinite(a[:, j])], b[:, j][np.isfinite(b[:, j])]
            entry = {"pixels": [int(x.size), int(y.size)], "recorded": None, "simulated": None, "auc": None}
            if x.size >= MIN_PIXELS and y.size >= MIN_PIXELS:
                label = np.r_[np.ones(x.size, bool), np.zeros(y.size, bool)]
                entry.update(recorded=float(np.median(x)), simulated=float(np.median(y)),
                             auc=auc(np.concatenate([x, y]), label))
            row["stats"][name] = entry
        rows.append(row)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("moco", help="motion-correction folder with layout, movie and statistics files")
    ap.add_argument("--stems", nargs="*", default=None, help="trials to use (default: all with the three files)")
    ap.add_argument("--channel", type=int, default=0)
    ap.add_argument("--size", type=int, default=96)
    ap.add_argument("--windows", type=int, default=2, help="windows per trial")
    ap.add_argument("--draws", type=int, default=1, help="virtual trials per window")
    ap.add_argument("--motion", default=None,
                    help="residual motion SD per axis, lowest,highest (pixels; default: SceneConfig's)")
    ap.add_argument("--slow_motion", default=None,
                    help="the same for residual motion with time constants of 1-10 s")
    ap.add_argument("--no_drift", action="store_true", help="no bleaching, no global or regional drift, slow or fast")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)
    moco = Path(args.moco)
    stems = args.stems or sorted(p.name[: -len("_F0LAYOUT.h5")] for p in moco.glob("*_F0LAYOUT.h5"))
    cfg = SceneConfig()
    motion = cfg.motion_sd_px if args.motion is None else tuple(float(v) for v in args.motion.split(","))
    slow = cfg.slow_motion_sd_px if args.slow_motion is None else tuple(float(v) for v in args.slow_motion.split(","))
    cfg = SceneConfig(motion_sd_px=motion, slow_motion_sd_px=slow)
    if args.no_drift:
        cfg = SceneConfig(bleach=0.0, global_sd=0.0, n_fields=0, fast_global_sd=0.0, fast_field_sd=0.0,
                          motion_sd_px=motion, slow_motion_sd_px=slow)
    rng = np.random.default_rng(args.seed)
    parts, used = [], []
    t0 = time.perf_counter()
    for stem in stems:
        files = [moco / f"{stem}_F0LAYOUT.h5", moco / f"{stem}_REGSTATS-80Hz.h5"]
        movie = next((p for p in (moco / f"{stem}_REGISTERED_DOWNSAMPLED-80Hz.h5",) if p.exists()), None)
        if movie is None or not all(p.exists() for p in files):
            print(f"{stem}: layout, movie or statistics missing; skipped")
            continue
        layout = read_layout(files[0])
        model = PhotonModel.from_layout(layout, args.channel)
        n_ch = int(layout["attrs"]["num_channels"])
        trial = []
        for box in windows(movie, n_ch, args.channel, args.size, args.windows):
            got = one_window(layout, model, movie, files[1], args.channel, box, cfg, args.draws, rng)
            if got is not None:
                trial.append(got)
        if trial:
            parts.append({k: np.concatenate([w[k] for w in trial]) for k in ("real", "sim")})
            used.append(stem)
            print(f"{stem}: {len(trial)} windows, {len(parts[-1]['real'])} pixels ({time.perf_counter() - t0:.0f} s)",
                  flush=True)
    if not parts:
        raise SystemExit("no trial with a layout file, a movie and statistics")
    rows = summarise(parts)
    print("\nmedians by brightness (raw units per frame value), recorded / simulated, and the area under the ROC "
          "curve of the statistic alone (0.5: recorded and simulated pixels cannot be told apart)")
    print(f"{'mean':>8s} {'pixels':>7s} " + " ".join(f"{k:>22s}" for k in FEATURES))
    for row in rows:
        s = row["stats"]
        cells = [f"{s[k]['recorded']:+7.3f}/{s[k]['simulated']:+7.3f} {s[k]['auc']:5.2f}" if s[k]["auc"] is not None
                 else f"{'not available':>22s}" for k in FEATURES]
        print(f"{row['band'][0]:3d}-{row['band'][1]:<4d} {row['pixels'][0]:7d} " + " ".join(cells))
    both = classifier_auc(parts)
    print(f"\nall statistics together, logistic regression across trials: area {both:.3f} "
          f"({len(used)} trials: {', '.join(used)})")
    if args.out:
        with open(args.out, "w") as f:
            record = {"moco": str(moco), "stems": used, "channel": args.channel, "size": args.size,
                      "windows": args.windows, "draws": args.draws, "motion_sd_px": list(motion),
                      "slow_motion_sd_px": list(slow),
                      "drift": not args.no_drift, "seed": args.seed, "bands": rows, "classifier_auc": both}
            json.dump(record, f, indent=1)
    return {"bands": rows, "classifier_auc": both, "stems": used}


if __name__ == "__main__":
    main()
