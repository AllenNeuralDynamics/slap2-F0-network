"""The raw-sample frame engine against a direct evaluation of its definition."""

import h5py
import numpy as np
import pytest

from slap2_f0.rawsim import FrameEngine, read_layout


def make_layout(seed=0, p=7, n_cycles=60, win=(14, 18), margin=3, n_frames=40, holes=0.15):
    """A small raster: pixels of a window (some missing), each on 1-3 lines of
    the cycle; frames every ~9 lines with sub-pixel motion, one whole-pixel
    shift and one frame without motion."""
    rng = np.random.default_rng(seed)
    rows, cols = np.nonzero(rng.random(win) > holes)
    line, pos, pixel = [], [], []
    per_line = {k: [] for k in range(1, p + 1)}
    for i in range(rows.size):
        for k in rng.choice(np.arange(2, p + 1), rng.integers(1, 4), replace=False):
            per_line[int(k)].append(i)
    for k in range(1, p + 1):
        ids = np.array(per_line[k], dtype=np.int64)
        rng.shuffle(ids)
        line += [k] * ids.size
        pos += list(range(ids.size))
        pixel += list(ids)
    line, pos, pixel = np.array(line), np.array(pos), np.array(pixel)
    nxt = np.full(line.size, -1)
    same = (line[:-1] == line[1:]) & (pos[1:] == pos[:-1] + 1)
    nxt[:-1][same] = np.arange(1, line.size)[same]
    dt = 9
    reach = max(3 * dt, p)
    cycle0 = 2
    lines = np.ceil(cycle0 * p + reach + 1 + 8.6 * np.arange(n_frames)).astype(np.int64)
    motion = np.cumsum(rng.normal(0, 0.25, (n_frames, 2)), 0)
    motion[5] = [1.0, -1.0]  # whole pixels: no second neighbour
    motion[9] = [0.5, 0.0]
    motion[12] = np.nan  # a frame without data
    return {
        "attrs": dict(layout_version=1, lines_per_cycle=p, kernel_dt_lines=dt, reach_lines=reach, margin=margin,
                      cycle0=cycle0, n_cycles=n_cycles, total_lines=(cycle0 + n_cycles) * p,
                      window_rows=win[0], window_cols=win[1], compensated=False),
        "frames/lines": lines, "frames/motion": motion,
        "slots/line": line.astype(np.int32), "slots/pos": pos.astype(np.int32), "slots/pixel": pixel.astype(np.int32),
        "slots/next": nxt.astype(np.int32),
        "pixels/row": rows.astype(np.int32), "pixels/col": cols.astype(np.int32),
    }


def direct_frames(layout, samples, box=None):
    """The definition, one frame and pixel at a time (all samples valid)."""
    at = layout["attrs"]
    p, dt, reach, m = at["lines_per_cycle"], at["kernel_dt_lines"], at["reach_lines"], at["margin"]
    h, w = at["window_rows"], at["window_cols"]
    r0, r1, c0, c1 = box or (0, h + 2 * m, 0, w + 2 * m)
    lines, motion = layout["frames/lines"], layout["frames/motion"]
    cyc = at["cycle0"] + np.arange(at["n_cycles"])
    g_line = cyc[None, :] * p + layout["slots/line"][:, None].astype(np.int64)
    flat = layout["pixels/row"].astype(np.int64) * w + layout["pixels/col"]
    out = np.full((lines.size, r1 - r0, c1 - c0), np.nan)
    for f, t in enumerate(lines):
        if not np.isfinite(motion[f]).all():
            continue
        d = np.abs(t - g_line)
        wgt = np.where((d <= reach) & (g_line >= 1) & (g_line <= at["total_lines"]), np.exp(-d / dt), 0.0)
        num, den = np.zeros(h * w), np.zeros(h * w)
        np.add.at(num, flat[layout["slots/pixel"]], (wgt * samples).sum(1))
        np.add.at(den, flat[layout["slots/pixel"]], wgt.sum(1))
        raw = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan).reshape(h, w)
        fresh = den.reshape(h, w)
        for i in range(r0, r1):
            for j in range(c0, c1):
                y, x = i - m + motion[f, 0], j - m + motion[f, 1]
                ys, xs = (int(np.floor(y)), int(np.ceil(y))), (int(np.floor(x)), int(np.ceil(x)))
                fy, fx = y - np.floor(y), x - np.floor(x)
                tot = wsum = 0.0
                for a, cy in zip(ys, (1 - fy, fy)):
                    for b, cx in zip(xs, (1 - fx, fx)):
                        if not (0 <= a < h and 0 <= b < w):
                            tot = np.nan
                            continue
                        tot += cy * cx * fresh[a, b] * raw[a, b]
                        wsum += cy * cx * fresh[a, b]
                out[f, i - r0, j - c0] = tot / wsum if wsum > 0 else np.nan
    return out


def test_frames_match_the_definition():
    layout = make_layout()
    rng = np.random.default_rng(1)
    samples = rng.poisson(3.0, (layout["slots/line"].size, layout["attrs"]["n_cycles"])).astype(np.float64) * 37
    want = direct_frames(layout, samples)
    eng = FrameEngine(layout)
    assert eng.slots.size == samples.shape[0]  # the whole frame uses every slot
    got = eng.frames(samples[eng.slots])
    assert got.shape == want.shape and got.dtype == np.float32
    assert np.array_equal(np.isnan(got), np.isnan(want))
    assert np.isnan(got[12]).all() and np.isfinite(got[5]).any() and np.isfinite(want).mean() > 0.2
    np.testing.assert_allclose(got, want, rtol=2e-5, atol=1e-3, equal_nan=True)


@pytest.mark.parametrize("box", [(4, 13, 6, 17), (0, 6, 0, 8), (10, 20, 12, 24)])
def test_a_window_needs_only_its_slots(box):
    layout = make_layout(seed=3)
    rng = np.random.default_rng(2)
    samples = rng.poisson(1.0, (layout["slots/line"].size, layout["attrs"]["n_cycles"])).astype(np.float32)
    frames = np.arange(3, 30)
    eng = FrameEngine(layout, box, frames)
    assert eng.slots.size < samples.shape[0]
    assert np.all(np.diff(eng.slot_line) >= 0)
    got = eng.frames(samples[eng.slots])
    want = direct_frames(layout, samples.astype(np.float64), box)[frames]
    assert got.shape == (frames.size, box[1] - box[0], box[3] - box[2])
    assert np.array_equal(np.isnan(got), np.isnan(want))
    np.testing.assert_allclose(got, want, rtol=2e-5, atol=1e-4, equal_nan=True)
    # linear: the frames of a sum are the sum of the frames
    other = rng.normal(0, 1, samples.shape).astype(np.float32)
    both = eng.frames((samples + other)[eng.slots])
    np.testing.assert_allclose(both, got + eng.frames(other[eng.slots]), rtol=1e-4, atol=1e-4, equal_nan=True)


def test_constant_samples_give_constant_frames_and_lines():
    layout = make_layout(seed=5, holes=0.0)
    eng = FrameEngine(layout, (5, 12, 5, 15))
    got = eng.frames(np.full((eng.slots.size, eng.n_cycles), 4.0))
    assert np.nanmax(np.abs(got - 4.0)) < 1e-5 and np.isfinite(got).mean() > 0.9
    lines = eng.sample_lines()
    assert lines.shape == (eng.slots.size, eng.n_cycles)
    assert np.array_equal(lines[:, 0], layout["attrs"]["cycle0"] * eng.p + eng.slot_line)
    nxt = eng.slot_next
    has = nxt >= 0
    assert has.any() and np.array_equal(eng.slot_line[nxt[has]], eng.slot_line[has])
    with pytest.raises(ValueError, match="samples are"):
        eng.frames(np.zeros((3, 3)))
    with pytest.raises(ValueError, match="box"):
        FrameEngine(layout, (0, 100, 0, 5))


def test_read_layout(tmp_path):
    layout = make_layout()
    path = tmp_path / "E1T1DMD1_F0LAYOUT.h5"
    with h5py.File(path, "w") as f:
        for k, v in layout["attrs"].items():
            f.attrs[k] = v
        for k, v in layout.items():
            if k != "attrs":
                f[k] = v
    back = read_layout(path)
    assert back["attrs"]["lines_per_cycle"] == 7 and np.array_equal(back["slots/line"], layout["slots/line"])
    with h5py.File(path, "r+") as f:
        f.attrs["compensated"] = True
    with pytest.raises(ValueError, match="compensation"):
        read_layout(path)
    with h5py.File(path, "r+") as f:
        f.attrs["layout_version"] = 0
    with pytest.raises(ValueError, match="version"):
        read_layout(path)
