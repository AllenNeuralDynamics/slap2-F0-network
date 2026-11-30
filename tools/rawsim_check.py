"""Simulated photon noise against a recording without activity.

    python tools/rawsim_check.py LAYOUT MOVIE [--channel 0] [--size 96] [--box r0,r1,c0,c1] [--static]
                                 [--seed 0] [--out FILE]

LAYOUT is a trial's ``<stem>_F0LAYOUT.h5`` (GIAnT-Python ``giant export-f0-layout``) and MOVIE its registered
movie (``<stem>_REGISTERED_DOWNSAMPLED-80Hz.h5``). For the densest window of the trial (or ``--box`` on the
registered grid) the script simulates the trial with ``slap2_f0.rawsim`` and compares the simulated movie with
the recorded one, pixel by pixel.

The simulated tissue is the recording's mean image. It moves under the raster as the registration says the
brain moved (every sample sees it at its own line's motion), the samples are Poisson photons with the
recording's measured pulses, and the frames are formed and registered as the recording's were. ``--static``
instead gives every slot its recorded mean at all times: the motion is then baked into the slots' means as a
blur, and the registration moves that blurred image about, which adds variance that the recording does not
have (kept for comparison).

    mean        the movie's mean over the noise-free simulation's
    zeros       share of frames that are exactly 0
    var         variance of the fast part (frame minus a 65-frame running mean)
    lag 1-8     the fast part's covariance between frames 1-8 frame periods apart, over its variance
    skew        its third moment over variance^1.5
    row, col    its correlation with the next pixel along a row and along a column

A recording of a label without activity (GFP) differs from the simulation by what is not photon noise: drift
within 65 frames, motion the registration left, and whatever the pulse model misses. Results are medians over
pixels, in groups by the noise-free simulation's mean (the same pixels for both movies). A group's mean, and its
variance per unit mean, are ratios of sums over its pixels: the two movies' means differ in dim pixels (the tissue
image is the recording's mean, which registration has smoothed, and the simulation smooths it again), so the
medians of the variance are not to be compared without them. Frames without data keep their places: a
running-mean window that holds one is left out, and so is a lag pair without it.
"""

from __future__ import annotations

import argparse
import json
import time

import h5py
import numpy as np

from slap2_f0.rawsim import FrameEngine, PhotonModel, read_layout
from slap2_f0.virtual import render, tissue_rate

WINDOW = 65
LAGS = 8


def movie_box(path, n_channels, channel, box):
    """The recorded frames of one channel in ``box``: ``(frames, rows, cols)``, NaN outside the movie."""
    r0, r1, c0, c1 = box
    with h5py.File(path, "r") as f:
        data = f[next(iter(f.keys()))]
        n_cols, n_rows = data.shape[1:]  # pages are (cols, rows)
        a0, a1, b0, b1 = max(r0, 0), min(r1, n_rows), max(c0, 0), min(c1, n_cols)
        pages = data[channel::n_channels, b0:b1, a0:a1]
    out = np.full((pages.shape[0], r1 - r0, c1 - c0), np.nan, dtype=np.float32)
    out[:, a0 - r0: a1 - r0, b0 - c0: b1 - c0] = np.swapaxes(pages, -1, -2)
    return out


def densest_box(path, n_channels, channel, size):
    """The ``size`` x ``size`` window with the most pixels imaged in every one of a dozen frames spread over
    the trial. Frames without any data (no motion was found for them) are left out; if none of the dozen has
    data, there is no window to choose."""
    with h5py.File(path, "r") as f:
        data = f[next(iter(f.keys()))]
        n = data.shape[0] // n_channels
        frames = [np.swapaxes(data[k * n_channels + channel], -1, -2) for k in range(n // 4, n, max(1, n // 12))]
    finite = np.isfinite(np.stack(frames))
    finite = finite[finite.any((1, 2))]
    if finite.shape[0] == 0:
        raise ValueError(f"{path}: none of the frames sampled for the window has data")
    imaged = finite.all(0).astype(np.float64)
    size_r, size_c = min(size, imaged.shape[0]), min(size, imaged.shape[1])
    cs = np.cumsum(np.cumsum(np.pad(imaged, ((1, 0), (1, 0))), 0), 1)
    count = cs[size_r:, size_c:] - cs[:-size_r, size_c:] - cs[size_r:, :-size_c] + cs[:-size_r, :-size_c]
    r0, c0 = np.unravel_index(int(np.argmax(count)), count.shape)
    return int(r0), int(r0) + size_r, int(c0), int(c0) + size_c


def fill_missing(image):
    """``image`` with its NaN pixels filled from their valid neighbours, outwards (0 if nothing is valid)."""
    out = np.array(image, dtype=np.float64)
    for _ in range(max(out.shape)):
        bad = ~np.isfinite(out)
        if not bad.any() or bad.all():
            break
        pad = np.pad(out, 1, constant_values=np.nan)
        near = np.stack([pad[1 + dr: 1 + dr + out.shape[0], 1 + dc: 1 + dc + out.shape[1]]
                         for dr in (-1, 0, 1) for dc in (-1, 0, 1)])
        ok = np.isfinite(near)
        n = ok.sum(0)
        mean = np.where(ok, near, 0).sum(0) / np.maximum(n, 1)
        out[bad & (n > 0)] = mean[bad & (n > 0)]
    return np.nan_to_num(out)


def fast_part(x, valid):
    """Frames minus a centred running mean over ``WINDOW`` frames: ``(frames, pixels)`` float64, NaN at frames
    whose window is not complete (the trial's ends, and windows that hold a frame without data). The frames keep
    their places, so that a lag is a number of frame periods whatever is missing."""
    x = np.where(valid[:, None], x, 0.0).astype(np.float64)
    half = WINDOW // 2
    cs = np.concatenate([np.zeros((1, x.shape[1])), np.cumsum(x, 0)])
    count = np.concatenate([[0], np.cumsum(valid)])
    out = np.full(x.shape, np.nan)
    whole = (count[WINDOW:] - count[:-WINDOW]) == WINDOW
    centre = np.arange(half, x.shape[0] - half)
    mean = (cs[WINDOW:] - cs[:-WINDOW]) / WINDOW
    out[centre[whole]] = x[centre[whole]] - mean[whole]
    return out


def statistics(movie, keep, valid):
    """Per-pixel statistics of a movie ``(frames, rows, cols)`` at the pixels ``keep`` (rows, cols bool), over
    the frames ``valid``; a lag pairs frames that many frame periods apart, both with a complete window."""
    n, h, w = movie.shape
    x = movie.reshape(n, h * w)
    idx = np.flatnonzero(keep.ravel())
    fast = fast_part(x[:, idx], valid)
    var = np.nanmean(fast**2, 0)
    out = {"mean": x[valid][:, idx].mean(0, dtype=np.float64), "zeros": (x[valid][:, idx] == 0).mean(0),
           "var": var, "skew": np.nanmean(fast**3, 0) / np.maximum(var, 1e-30) ** 1.5}
    for lag in range(1, LAGS + 1):
        out[f"lag {lag}"] = np.nanmean(fast[lag:] * fast[:-lag], 0) / np.maximum(var, 1e-30)
    # neighbours that are kept too
    full = np.full((n, h * w), np.nan)
    full[:, idx] = fast
    full = full.reshape(n, h, w)
    v = np.full(h * w, np.nan)
    v[idx] = var
    v = v.reshape(h, w)
    row = np.full((h, w), np.nan)
    col = np.full((h, w), np.nan)
    with np.errstate(invalid="ignore"):
        row[:, :-1] = np.nanmean(full[:, :, :-1] * full[:, :, 1:], 0) / np.sqrt(v[:, :-1] * v[:, 1:])
        col[:-1] = np.nanmean(full[:, :-1] * full[:, 1:], 0) / np.sqrt(v[:-1] * v[1:])
    out["row"], out["col"] = row.ravel()[idx], col.ravel()[idx]
    return out


def simulate(layout, movie, channel, box, static=False, seed=0, virtual=False):
    """The recorded, the simulated and the noise-free simulated movie of ``box`` (every frame of the trial),
    which frames have data, and timings."""
    n_ch = int(layout["attrs"]["num_channels"])
    model = PhotonModel.from_layout(layout, channel)
    t0 = time.perf_counter()
    eng = FrameEngine(layout, box, upstream=4)  # the rates are solved along the runs
    seconds = {"setup": time.perf_counter() - t0}
    t0 = time.perf_counter()
    if virtual:  # as a virtual trial is made: rates from the tissue image, without the solve along the runs
        area = eng.tissue_area()
        tissue = tissue_rate(fill_missing(np.nanmean(movie_box(movie, n_ch, channel, area), 0)), model)
        out = render(eng, model, tissue[None], (area[0], area[2]), rng=np.random.default_rng(seed))
        seconds.update(samples=0.0, draw=0.0, frames=time.perf_counter() - t0)
        info = {"slots": int(eng.slots.size), "photon_slots": int(eng.photon_slots.size),
                "raw_pixels": int(eng.pixel_row.size), "samples": int(eng.photon_slots.size * eng.n_cycles),
                "pulses_per_sample": out["events_per_sample"][0], "p_split": model.p_split,
                "mean_pulse": model.own + model.spill, "background_per_sample": model.background_rate,
                "background_mean": model.background_mean, "seconds": seconds}
        return movie_box(movie, n_ch, channel, box), out["quiet"], out["truth"], eng.moved, info
    if static:
        mean = np.nan_to_num(layout["slots/mean"][channel][eng.photon_slots].astype(np.float64))
        expected = np.repeat(mean[:, None], eng.n_cycles, 1)
    else:
        area = eng.tissue_area()
        tissue = fill_missing(np.nanmean(movie_box(movie, n_ch, channel, area), 0))
        expected = eng.tissue_samples(tissue, (area[0], area[2])).astype(np.float64)
    rate = model.rates(expected, eng.photon_next)
    seconds["samples"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    samples = model.draw(rate, eng.photon_next, np.random.default_rng(seed))
    seconds["draw"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    sim = eng.frames(samples)
    seconds["frames"] = time.perf_counter() - t0
    clean = eng.frames(model.expected(rate, eng.photon_next).astype(np.float32))
    real = movie_box(movie, n_ch, channel, box)
    info = {"slots": int(eng.slots.size), "photon_slots": int(eng.photon_slots.size),
            "raw_pixels": int(eng.pixel_row.size), "samples": int(samples.size),
            "pulses_per_sample": float(rate.mean()), "p_split": model.p_split, "mean_pulse": model.own + model.spill,
            "background_per_sample": model.background_rate, "background_mean": model.background_mean,
            "seconds": seconds}
    return real, sim, clean, eng.moved, info


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("layout")
    ap.add_argument("movie")
    ap.add_argument("--channel", type=int, default=0)
    ap.add_argument("--size", type=int, default=96)
    ap.add_argument("--box", default="")
    ap.add_argument("--static", action="store_true", help="every slot at its recorded mean, without motion")
    ap.add_argument("--virtual", action="store_true",
                    help="as a virtual trial: rates = (mean image - background) / mean event (virtual.render)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)
    layout = read_layout(args.layout)
    n_ch = int(layout["attrs"]["num_channels"])
    if args.box:
        box = tuple(int(v) for v in args.box.split(","))
    else:
        box = densest_box(args.movie, n_ch, args.channel, args.size)
    real, sim, clean, valid, info = simulate(layout, args.movie, args.channel, box, args.static, args.seed,
                                             args.virtual)
    valid = valid & np.isfinite(real).any((1, 2))  # frames with data, in their places
    keep = np.isfinite(real[valid]).all(0) & np.isfinite(sim[valid]).all(0)
    s_real, s_sim = statistics(real, keep, valid), statistics(sim, keep, valid)
    ref = clean[valid].reshape(int(valid.sum()), -1)[:, keep.ravel()].mean(0, dtype=np.float64)
    info.update({"layout": str(args.layout), "channel": args.channel, "box": list(box), "static": bool(args.static),
                 "pixels": int(keep.sum()), "frames": int(valid.sum()), "groups": []})
    sec = info["seconds"]
    print(f"box {box}: {info['pixels']} pixels, {info['frames']} frames, {info['slots']} slots of "
          f"{info['raw_pixels']} raw pixels, {info['samples'] / 1e6:.1f} M samples; p_split {info['p_split']:.3f}, "
          f"mean pulse {info['mean_pulse']:.1f}, background {1e6 * info['background_per_sample']:.0f} events per "
          f"million samples ({info['background_mean']:.3f} raw units per sample)")
    print(f"time: set-up {sec['setup']:.2f} s, expected samples and rates {sec['samples']:.2f} s, "
          f"draw {sec['draw']:.2f} s, frames {sec['frames']:.2f} s")
    keys = ["zeros", "var", "skew"] + [f"lag {k}" for k in range(1, LAGS + 1)] + ["row", "col"]
    unit = info["mean_pulse"]
    for lo, hi in zip([0, 0.1, 0.3, 1, 3, 10], [0.1, 0.3, 1, 3, 10, np.inf]):
        sel = (ref >= lo * unit) & (ref < hi * unit)
        if sel.sum() < 20:
            continue
        g = {"pulses_per_frame_value": [lo, hi if np.isfinite(hi) else None], "pixels": int(sel.sum()),
             "mean_real": float(s_real["mean"][sel].sum() / ref[sel].sum()),
             "mean_sim": float(s_sim["mean"][sel].sum() / ref[sel].sum())}
        # over the pixels whose variance could be measured in both movies (NaN if in none)
        has = sel & np.isfinite(s_real["var"]) & np.isfinite(s_sim["var"])
        per_real = s_real["var"][has].sum() / s_real["mean"][has].sum() if has.any() else float("nan")
        per_sim = s_sim["var"][has].sum() / s_sim["mean"][has].sum() if has.any() else float("nan")
        g["var_per_mean"] = {"recorded": float(per_real), "simulated": float(per_sim)}
        print(f"\nnoise-free mean {lo}-{hi} pulse heights: {g['pixels']} pixels; mean over it: recorded "
              f"{g['mean_real']:.4f}, simulated {g['mean_sim']:.4f}; variance per unit mean: recorded "
              f"{per_real:.2f}, simulated {per_sim:.2f} ({per_sim / per_real:.3f})")
        print(f"  {'':8s} {'recorded':>10s} {'simulated':>10s} {'sim/rec':>9s}")
        for k in keys:
            a, b = float(np.nanmedian(s_real[k][sel])), float(np.nanmedian(s_sim[k][sel]))
            ratio = b / a if abs(a) > 1e-12 else float("nan")
            g[k] = {"recorded": a, "simulated": b}
            print(f"  {k:8s} {a:10.4g} {b:10.4g} {ratio:9.3f}")
        info["groups"].append(g)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(info, f, indent=1)
    return info


if __name__ == "__main__":
    main()
