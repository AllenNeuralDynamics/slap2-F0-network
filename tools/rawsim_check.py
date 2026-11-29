"""Simulated photon noise against a recording without activity.

    python tools/rawsim_check.py LAYOUT MOVIE [--channel 0] [--size 96] [--box r0,r1,c0,c1] [--seed 0] [--out FILE]

LAYOUT is a trial's ``<stem>_F0LAYOUT.h5`` (GIAnT-Python ``giant export-f0-layout``) and MOVIE its registered
movie (``<stem>_REGISTERED_DOWNSAMPLED-80Hz.h5``). For the densest window of the trial (or ``--box`` on the
registered grid) the script draws raw photon samples at each slot's recorded mean (``slap2_f0.rawsim``), forms
the window's frames from them, and compares the simulated movie with the recorded one, pixel by pixel:

    mean        the simulation's mean over the recording's
    zeros       share of frames that are exactly 0
    var         variance of the fast part (frame minus a 65-frame running mean)
    lag 1-8     the fast part's covariance between frames 1-8 apart, over its variance
    skew        its third moment over variance^1.5
    row, col    its covariance with the next pixel along a row and along a column, over the variance

A recording of a label without activity (GFP) differs from the simulation by what is not photon noise: drift
within 65 frames, residual motion, and whatever the pulse model misses. Results are medians over pixels in
brightness groups (photons per frame at the pixel, from the mean and the model's mean pulse height).
"""

from __future__ import annotations

import argparse
import json
import time

import h5py
import numpy as np

from slap2_f0.rawsim import FrameEngine, PhotonModel, read_layout

WINDOW = 65
LAGS = 8


def movie_box(path, n_channels, channel, box):
    """The recorded frames of one channel in ``box``: ``(frames, rows, cols)``."""
    r0, r1, c0, c1 = box
    with h5py.File(path, "r") as f:
        data = f[next(iter(f.keys()))]
        pages = data[channel::n_channels, c0:c1, r0:r1]  # pages are (cols, rows)
    return np.swapaxes(pages, -1, -2).astype(np.float32)


def densest_box(path, n_channels, channel, size):
    """The ``size`` x ``size`` window with the most imaged pixels."""
    with h5py.File(path, "r") as f:
        data = f[next(iter(f.keys()))]
        n = data.shape[0] // n_channels
        frames = [np.swapaxes(data[k * n_channels + channel], -1, -2) for k in range(n // 4, n, max(1, n // 12))]
    imaged = np.isfinite(np.stack(frames)).all(0).astype(np.float64)
    size_r, size_c = min(size, imaged.shape[0]), min(size, imaged.shape[1])
    cs = np.cumsum(np.cumsum(np.pad(imaged, ((1, 0), (1, 0))), 0), 1)
    count = cs[size_r:, size_c:] - cs[:-size_r, size_c:] - cs[size_r:, :-size_c] + cs[:-size_r, :-size_c]
    r0, c0 = np.unravel_index(int(np.argmax(count)), count.shape)
    return int(r0), int(r0) + size_r, int(c0), int(c0) + size_c


def fast_part(x):
    """Frames minus a centred running mean over ``WINDOW`` frames, for the frames with a whole window:
    ``(frames - WINDOW + 1, pixels)`` float64."""
    x = x.astype(np.float64)
    cs = np.concatenate([np.zeros((1, x.shape[1])), np.cumsum(x, 0)])
    mean = (cs[WINDOW:] - cs[:-WINDOW]) / WINDOW
    half = WINDOW // 2
    return x[half: x.shape[0] - half] - mean


def statistics(movie, keep):
    """Per-pixel statistics of a movie ``(frames, rows, cols)`` at the pixels ``keep`` (rows, cols bool)."""
    n, h, w = movie.shape
    x = movie.reshape(n, h * w)
    idx = np.flatnonzero(keep.ravel())
    fast = fast_part(x[:, idx])
    var = (fast**2).mean(0)
    out = {"mean": x[:, idx].mean(0, dtype=np.float64), "zeros": (x[:, idx] == 0).mean(0), "var": var,
           "skew": (fast**3).mean(0) / np.maximum(var, 1e-30) ** 1.5}
    for lag in range(1, LAGS + 1):
        out[f"lag {lag}"] = (fast[lag:] * fast[:-lag]).mean(0) / np.maximum(var, 1e-30)
    # neighbours that are kept too
    full = np.full((fast.shape[0], h * w), np.nan)
    full[:, idx] = fast
    full = full.reshape(-1, h, w)
    v = np.full(h * w, np.nan)
    v[idx] = var
    v = v.reshape(h, w)
    row = np.full((h, w), np.nan)
    col = np.full((h, w), np.nan)
    row[:, :-1] = (full[:, :, :-1] * full[:, :, 1:]).mean(0) / np.sqrt(v[:, :-1] * v[:, 1:])
    col[:-1] = (full[:, :-1] * full[:, 1:]).mean(0) / np.sqrt(v[:-1] * v[1:])
    out["row"], out["col"] = row.ravel()[idx], col.ravel()[idx]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("layout")
    ap.add_argument("movie")
    ap.add_argument("--channel", type=int, default=0)
    ap.add_argument("--size", type=int, default=96)
    ap.add_argument("--box", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)
    layout = read_layout(args.layout)
    n_ch = int(layout["attrs"]["num_channels"])
    box = tuple(int(v) for v in args.box.split(",")) if args.box else densest_box(args.movie, n_ch, args.channel, args.size)
    real = movie_box(args.movie, n_ch, args.channel, box)
    model = PhotonModel.from_layout(layout, args.channel)
    t0 = time.perf_counter()
    eng = FrameEngine(layout, box)
    t_setup = time.perf_counter() - t0
    mean = np.nan_to_num(layout["slots/mean"][args.channel][eng.slots].astype(np.float64))
    rate = model.rates(mean, eng.slot_next)
    rng = np.random.default_rng(args.seed)
    t0 = time.perf_counter()
    samples = model.draw(np.repeat(rate[:, None], eng.n_cycles, 1), eng.slot_next, rng)
    t_draw = time.perf_counter() - t0
    t0 = time.perf_counter()
    sim = eng.frames(samples)
    t_frames = time.perf_counter() - t0
    moved = eng.moved
    keep = np.isfinite(real[moved]).all(0) & np.isfinite(sim[moved]).all(0)
    real, sim = real[moved], sim[moved]
    s_real, s_sim = statistics(real, keep), statistics(sim, keep)
    photons = s_real["mean"] / (model.own + model.spill)
    edges = [0, 0.1, 0.3, 1, 3, 10, np.inf]
    info = {
        "layout": str(args.layout), "channel": args.channel, "box": list(box), "pixels": int(keep.sum()),
        "frames": int(moved.sum()), "slots": int(eng.slots.size), "raw_pixels": int(eng.pixel_row.size),
        "samples": int(samples.size), "pulses_per_sample": float(rate.mean()), "p_split": model.p_split,
        "mean_pulse": model.own + model.spill, "seconds": {"setup": t_setup, "draw": t_draw, "frames": t_frames},
        "groups": [],
    }
    print(f"box {box}: {info['pixels']} pixels, {info['frames']} frames, {info['slots']} slots of "
          f"{info['raw_pixels']} raw pixels, {samples.size / 1e6:.1f} M samples; p_split {model.p_split:.3f}, "
          f"mean pulse {info['mean_pulse']:.1f}")
    print(f"time: set-up {t_setup:.2f} s, draw {t_draw:.2f} s, frames {t_frames:.2f} s")
    keys = ["zeros", "var", "skew"] + [f"lag {k}" for k in range(1, LAGS + 1)] + ["row", "col"]
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (photons >= lo) & (photons < hi)
        if sel.sum() < 20:
            continue
        g = {"photons": [lo, hi if np.isfinite(hi) else None], "pixels": int(sel.sum()),
             "mean_ratio": float(np.median(s_sim["mean"][sel] / s_real["mean"][sel]))}
        print(f"\n{lo}-{hi} photons per frame: {g['pixels']} pixels; mean sim/real {g['mean_ratio']:.4f}")
        print(f"  {'':8s} {'real':>10s} {'sim':>10s} {'sim/real':>9s}")
        for k in keys:
            a, b = float(np.nanmedian(s_real[k][sel])), float(np.nanmedian(s_sim[k][sel]))
            ratio = b / a if abs(a) > 1e-12 else float("nan")
            g[k] = {"real": a, "sim": b}
            print(f"  {k:8s} {a:10.4g} {b:10.4g} {ratio:9.3f}")
        info["groups"].append(g)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(info, f, indent=1)
    return info


if __name__ == "__main__":
    main()
