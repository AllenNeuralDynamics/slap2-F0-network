"""Calibration on quiet samples: are the baseline and the noise right where no source is active?
(docs/plan.md, "Indirect tests on held-out mice", test 2)

On a sensor recording the true baseline is not known, but outside the activity mask (the samples where SILo's
source-level fit says no source may be active; `giant export-f0 --activity-mask`) the movie itself is the
baseline plus noise. There the mean of movie - baseline should be zero and its mean square the predicted
variance. Both are reported by pixel class, by brightness and by the time since the pixel was last masked: a
deficit that grows towards the masked events points to tails of events that the mask does not cover, or to a
baseline that follows the events.

  bias %      sum(movie - baseline) / sum(movie): positive = baseline below the movie
  z mean      mean of (movie - baseline) / predicted SD
  z var       its variance (1 = the predicted noise is the spread around the baseline)
  var ratio   sum((movie - baseline)^2) / sum(predicted variance): as z var, weighted by the variance

  class       footprint support (in its quiet frames), labeled pixels outside every footprint, background
  brightness  photons per frame, mean image / gain
  since       seconds since the pixel's last masked frame ("never": not masked before in the trial)

The mask's own effect is known from the GFP check (docs/plan.md, "Activity mask"): the samples that stay are not
a truncated sample of the noise, because the mask comes from the source-level fit, not from the samples.

usage: python tools/quiet_calibration.py PRED_DIR EXPORT_ROOT [--models a,b] [--edge_s 2] [--out FILE.json]

PRED_DIR holds `slap2-f0 predict --sd` outputs (one file per trial, with baseline/<name> and sd/<name> at the
valid pixels); EXPORT_ROOT is the ROOT that predict ran on (each file's `source` attribute is its trial file
relative to it), whose trial files hold mask/activity and the movie. A trial file without a mask is left out,
except a GFP recording with injected events (kind gfp_injected), whose injected activity is subtracted: there
every sample is quiet and the movie - activity is the truth.
"""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np

CLASSES = ("support", "labeled", "background")
BRIGHT = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, np.inf)  # photons per frame
SINCE = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0, np.inf)  # seconds since the last masked frame
SUMS = ("n", "res", "movie", "res2", "var", "z", "z2")


def empty() -> dict:
    return {k: 0.0 for k in SUMS}


def add(acc: dict, res, movie, var, sel) -> None:
    """Add the samples where sel to a stratum's sums."""
    if not sel.any():
        return
    r, v = res[sel].astype(np.float64), var[sel].astype(np.float64)
    z = r / np.sqrt(v)
    for k, a in (("n", sel.sum()), ("res", r.sum()), ("movie", movie[sel].sum(dtype=np.float64)),
                 ("res2", (r * r).sum()), ("var", v.sum()), ("z", z.sum()), ("z2", (z * z).sum())):
        acc[k] += float(a)


def finish(acc: dict) -> dict:
    n = acc["n"]
    if n < 1:
        return {"n": 0}
    zm = acc["z"] / n
    return {"n": int(n), "bias %": 100 * acc["res"] / acc["movie"] if acc["movie"] else float("nan"),
            "z mean": zm, "z var": acc["z2"] / n - zm * zm,
            "var ratio": acc["res2"] / acc["var"] if acc["var"] else float("nan")}


def since_masked(mask: np.ndarray) -> np.ndarray:
    """Frames since each pixel's last masked frame, (frames, pixels); -1 where it was not masked before."""
    t = np.arange(mask.shape[0])[:, None]
    last = np.maximum.accumulate(np.where(mask, t, -1), 0)
    return np.where(last >= 0, t - last, -1)


def at_pixels(ds, rows, cols, channel=None, chunk: int = 256) -> np.ndarray:
    """A (frame, row, col) dataset (or one channel of (channel, frame, row, col)) at pixels: (frames, N)."""
    T = ds.shape[0] if channel is None else ds.shape[1]
    out = np.empty((T, len(rows)), ds.dtype)
    for i0 in range(0, T, chunk):
        block = ds[i0:i0 + chunk] if channel is None else ds[channel, i0:i0 + chunk]
        out[i0:i0 + chunk] = block[:, rows, cols]
    return out


def trial(pred_file: Path, export_root: Path, models, edge_s: float, acc: dict, log=print) -> bool:
    """Add one trial's quiet samples to the sums of every model; False if the trial has no mask. One model's
    predictions are in memory at a time, and none are read for a trial that is left out."""
    with h5py.File(pred_file, "r") as f:
        src = str(f.attrs["source"])
        hz, gain = float(f.attrs["frame_rate"]), float(f.attrs["gain"])
        rows, cols = f["rows"][:], f["cols"][:]
        names = [m for m in (models or list(f["baseline"])) if m in f["baseline"] and "sd" in f and m in f["sd"]]
        discard = f["frame/discard"][:].astype(bool)
        mean = f["mean_image"][:][rows, cols]
        cls = np.where(f["mask/footprint_support"][:][rows, cols] > 0, 0,
                       np.where(f["mask/labeled"][:][rows, cols] > 0, 1, 2))
    if not names:
        log(f"{pred_file}: no model with baseline and sd")
        return False
    with h5py.File(Path(export_root) / src, "r") as f:
        exact = "kind" in f.attrs and str(np.asarray(f.attrs["kind"]).astype(str)) == "gfp_injected"
        if "mask/activity" not in f and not exact:
            log(f"{src}: no mask/activity, left out")
            return False
        movie = at_pixels(f["movie"], rows, cols, channel=0).astype(np.float32)
        if exact:  # the recording itself, every sample quiet
            movie = movie - at_pixels(f["activity"], rows, cols, channel=0).astype(np.float32)
            mask = np.zeros(movie.shape, bool)
        else:
            mask = at_pixels(f["mask/activity"], rows, cols) > 0
    T = movie.shape[0]
    e = int(round(edge_s * hz))
    frames = ~discard
    frames[:e] = False
    frames[T - e:] = False
    quiet = frames[:, None] & ~mask & np.isfinite(movie)
    dt = since_masked(mask) / hz
    photons = mean / gain
    b_bin = np.clip(np.searchsorted(BRIGHT, photons, side="right") - 1, 0, len(BRIGHT) - 2)
    s_bin = np.where(dt < 0, len(SINCE) - 1, np.clip(np.searchsorted(SINCE, dt, side="right") - 1, 0, len(SINCE) - 2))
    for m in names:
        with h5py.File(pred_file, "r") as f:
            mu = f[f"baseline/{m}"][:].astype(np.float32)
            var = f[f"sd/{m}"][:].astype(np.float64) ** 2
        ok = quiet & np.isfinite(mu) & np.isfinite(var) & (var > 0)
        res = movie - mu
        del mu
        a = acc.setdefault(m, {"all": empty(), "class": [empty() for _ in CLASSES],
                               "brightness": [empty() for _ in BRIGHT[:-1]],
                               "since": [empty() for _ in SINCE], "support since": [empty() for _ in SINCE]})
        add(a["all"], res, movie, var, ok)
        for c in range(len(CLASSES)):
            add(a["class"][c], res, movie, var, ok & (cls == c)[None])
        for b in range(len(BRIGHT) - 1):
            add(a["brightness"][b], res, movie, var, ok & (b_bin == b)[None])
        for s in range(len(SINCE)):
            sel = ok & (s_bin == s)
            add(a["since"][s], res, movie, var, sel)
            add(a["support since"][s], res, movie, var, sel & (cls == 0)[None])
    return True


def labels() -> dict:
    span = lambda e, unit: [f"{a:g}-{b:g} {unit}" if np.isfinite(b) else f"> {a:g} {unit}"  # noqa: E731
                            for a, b in zip(e[:-1], e[1:])]
    since = span(SINCE, "s") + ["never"]
    return {"class": list(CLASSES), "brightness": span(BRIGHT, "ph"), "since": since, "support since": since}


def run(pred_dir: Path, export_root: Path, models=None, edge_s: float = 2.0, log=print) -> dict:
    acc, n = {}, 0
    for fn in sorted(Path(pred_dir).rglob("trial_*.h5")):
        with h5py.File(fn, "r") as f:
            if "slap2_f0_predictions" not in f.attrs:
                continue
        n += trial(fn, export_root, models, edge_s, acc, log)
    lab = labels()
    out = {"trials": int(n), "models": {}}
    for m, a in acc.items():
        out["models"][m] = {"all": finish(a["all"])}
        for group in ("class", "brightness", "since", "support since"):
            out["models"][m][group] = {name: finish(s) for name, s in zip(lab[group], a[group])}
    return out


def report(out: dict, log=print) -> None:
    for m, r in out["models"].items():
        log(f"\n{m}: {out['trials']} trials, {r['all']['n']} quiet samples")
        log(f"{'':32s}{'samples':>12s}{'bias %':>10s}{'z mean':>10s}{'z var':>9s}{'var ratio':>11s}")
        rows = [("all", r["all"])] + [(f"{g}: {k}", v) for g in ("class", "brightness", "since", "support since")
                                      for k, v in r[g].items()]
        for name, v in rows:
            if not v["n"]:
                continue
            log(f"{name:32s}{v['n']:12d}{v['bias %']:+10.2f}{v['z mean']:+10.3f}{v['z var']:9.3f}"
                f"{v['var ratio']:11.3f}")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("pred", type=Path, metavar="PRED_DIR")
    p.add_argument("root", type=Path, metavar="EXPORT_ROOT")
    p.add_argument("--models", default="", help="comma-separated baselines to score (default: all with an sd)")
    p.add_argument("--edge_s", type=float, default=2.0, help="seconds left out at each end of a trial")
    p.add_argument("--out", type=Path, default=None, help="write the scores to this JSON file")
    a = p.parse_args()
    out = run(a.pred, a.root, [m for m in a.models.split(",") if m] or None, a.edge_s)
    report(out)
    if a.out is not None:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
