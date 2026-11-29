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
        "attrs": dict(layout_version=2, lines_per_cycle=p, kernel_dt_lines=dt, reach_lines=reach, margin=margin,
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
    assert lines.shape == (eng.photon_slots.size, eng.n_cycles)
    assert np.array_equal(lines[:, 0], layout["attrs"]["cycle0"] * eng.p + eng.photon_line)
    assert np.array_equal(eng.photon_slots[: eng.slots.size], eng.slots)
    nxt = eng.photon_next
    has = nxt >= 0
    assert has.any() and np.array_equal(eng.photon_line[nxt[has]], eng.photon_line[has])
    # pulses are shared with the next sample only if it is a neighbouring pixel
    assert np.abs(eng.photon_row[nxt[has]] - eng.photon_row[has]).max() <= 1
    assert np.abs(eng.photon_col[nxt[has]] - eng.photon_col[has]).max() <= 1
    whole = FrameEngine(layout)
    listed = (layout["slots/next"][whole.slots] >= 0).sum()
    assert 0 < (whole.photon_next >= 0).sum() < listed  # the synthetic lines visit pixels in random order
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


def pulse_histograms(rng, n=400_000, p=0.5, k=4.0, theta=30.0):
    """Histograms as the layout file holds them (the pulses of a pair's
    earlier slot): gamma pulses split with probability ``p`` by a fraction
    that is triangular around 0.5, the split ones taller."""
    heights = np.clip(np.round(rng.gamma(k, theta, n)), 1, 1024).astype(int)
    split = rng.random(n) < p
    tall = np.clip(np.round(heights * 1.25), 1, 1024).astype(int)
    u = (rng.random(n) + rng.random(n)) / 2
    hs = np.bincount(heights[~split] - 1, minlength=1024)
    hp = np.bincount(tall[split] - 1, minlength=1024)
    fr = np.bincount((u[split] * 20).astype(int), minlength=20)
    return hs, hp, fr


def test_photon_model_moments():
    from slap2_f0.rawsim import PhotonModel

    rng = np.random.default_rng(0)
    model = PhotonModel(*pulse_histograms(rng))
    assert abs(model.p_split - 0.5) < 0.01
    assert abs(model.own + model.spill - (0.5 * 120 + 0.5 * 150)) < 2.0
    # a line of 6 slots at different rates, many cycles
    nxt = np.array([1, 2, 3, 4, 5, -1])
    rate = np.repeat(np.array([0.05, 0.4, 1.5, 0.2, 3.0, 0.7])[:, None], 150_000, 1)
    x = model.draw(rate, nxt, rng).astype(np.float64)
    assert x.shape == rate.shape and x.min() >= 0
    want = model.expected(rate[:, 0], nxt)
    np.testing.assert_allclose(x.mean(1), want, rtol=0.02)
    # variance: the pulses of the slot itself and the parts passed on to it
    var = model.var_own * rate[:, 0]
    var[1:] += model.var_spill * rate[:-1, 0]
    np.testing.assert_allclose(x.var(1), var, rtol=0.06)  # the dimmest slot has 7 500 pulses
    cov = [np.cov(x[i], x[i + 1])[0, 1] for i in range(5)]
    np.testing.assert_allclose(cov, model.cov_next * rate[:-1, 0], rtol=0.06)
    assert abs(np.cov(x[0], x[2])[0, 1]) < 4 * x[0].std() * x[2].std() / np.sqrt(x.shape[1])
    # zeros: no photon of its own, and no part passed on
    zero = np.exp(-rate[:, 0])
    zero[1:] *= np.exp(-model.p_split * rate[:-1, 0])
    np.testing.assert_allclose((x == 0).mean(1), zero, rtol=0.03, atol=2e-3)
    # the rates that give a wanted mean
    back = model.rates(want, nxt)
    np.testing.assert_allclose(back, rate[:, 0], rtol=1e-9)
    assert model.rates(np.array([10.0, 0.0, 5.0]), np.array([1, 2, -1]))[1] == 0.0


def test_photon_model_without_split_pulses_and_from_layout():
    from slap2_f0.rawsim import PhotonModel

    hs = np.zeros(1024)
    hs[99] = 10  # every pulse 100 raw units
    model = PhotonModel(hs, np.zeros(1024), np.zeros(20))
    assert model.p_split == 0.0 and model.own == 100.0 and model.spill == 0.0
    rng = np.random.default_rng(3)
    x = model.draw(np.full((4, 1000), 0.3), np.array([1, 2, 3, -1]), rng)
    assert set(np.unique(x)) <= {0.0, 100.0, 200.0, 300.0, 400.0, 500.0}
    layout = {"photon/height_single": np.stack([hs, hs]), "photon/height_split": np.zeros((2, 1024)),
              "photon/split_fraction": np.zeros((2, 20))}
    assert PhotonModel.from_layout(layout, 1).own == 100.0
    with pytest.raises(ValueError, match="no pulses"):
        PhotonModel(np.zeros(1024), hs, np.ones(20))


def test_tissue_stays_in_place_on_the_registered_grid():
    """Samples of a moving tissue image, formed into frames and registered
    with the same motion, give the image back: the registered movie does not
    move."""
    layout = make_layout(seed=7, holes=0.0, n_frames=60)
    layout["frames/motion"][12] = layout["frames/motion"][11]  # every frame has motion
    box = (6, 13, 7, 16)
    eng = FrameEngine(layout, box)
    r0, r1, c0, c1 = eng.tissue_area()
    assert r0 <= box[0] and r1 >= box[1] and c0 <= box[2] and c1 >= box[3]
    yy, xx = np.mgrid[r0:r1, c0:c1]
    image = (50 + 3.0 * yy + 2.0 * xx).astype(np.float32)  # a plane: bilinear interpolation is exact
    samples = eng.tissue_samples(image, (r0, c0))
    assert samples.shape == (eng.photon_slots.size, eng.n_cycles)
    frames = eng.frames(samples)
    want = image[box[0] - r0: box[1] - r0, box[2] - c0: box[3] - c0]
    inner = frames[5:-5]  # away from the trial's ends, where the motion is held
    assert np.isfinite(inner).mean() > 0.7  # the motion takes part of the box off the small window
    # the motion changes within a frame's kernel (in this layout it jumps by
    # a pixel between some frames), so a frame is a blurred view: on a plane
    # that leaves a shift far below the motion itself
    assert np.nanmedian(np.abs(inner - want[None])) < 0.6  # brightness changes by 3 and 2 per pixel
    static = eng.frames(np.repeat(samples.mean(1, keepdims=True), eng.n_cycles, 1))
    assert np.nanstd(static[5:-5] - want[None]) > 3 * np.nanstd(inner - want[None])
    # with a given motion: none, so every sample of a slot is the same
    still = eng.tissue_samples(image, (r0, c0), np.zeros((eng.n_cycles * eng.p, 2)))
    assert np.abs(still - still[:, :1]).max() == 0
    with pytest.raises(ValueError, match="NaN"):
        eng.tissue_samples(np.full_like(image, np.nan), (r0, c0))


def row_layout(n_frames=30):
    """A raster whose lines scan a row of pixels in order, so that every
    sample shares pulses with the next one: 12 x 20 pixels, each row on its
    own line of the cycle."""
    rows, cols = np.mgrid[0:12, 0:20]
    rows, cols = rows.ravel(), cols.ravel()
    p, dt = 13, 9
    reach = max(3 * dt, p)
    line = rows + 2  # line 1 has no samples
    pos = cols.copy()
    nxt = np.where(cols < 19, np.arange(rows.size) + 1, -1)
    rng = np.random.default_rng(11)
    lines = np.ceil(2 * p + reach + 1 + 8.6 * np.arange(n_frames)).astype(np.int64)
    return {
        "attrs": dict(layout_version=2, lines_per_cycle=p, kernel_dt_lines=dt, reach_lines=reach, margin=2,
                      cycle0=2, n_cycles=40, total_lines=42 * p, window_rows=12, window_cols=20, compensated=False),
        "frames/lines": lines, "frames/motion": np.cumsum(rng.normal(0, 0.1, (n_frames, 2)), 0),
        "slots/line": line.astype(np.int32), "slots/pos": pos.astype(np.int32),
        "slots/pixel": np.arange(rows.size).astype(np.int32), "slots/next": nxt.astype(np.int32),
        "pixels/row": rows.astype(np.int32), "pixels/col": cols.astype(np.int32),
    }


def test_photon_slots_include_the_slots_before_the_window():
    """A window's first slot on a line holds parts of the pulses of the slot
    before it, which the frames do not use: that slot is simulated too."""
    layout = row_layout()
    box = (5, 10, 9, 15)  # registered grid; the raw window starts 2 pixels in
    plain = FrameEngine(layout, box, upstream=0)
    assert np.array_equal(plain.photon_slots, plain.slots)
    assert plain.pixel_col.min() > 0  # the window does not reach the start of the rows
    heads = plain.photon_next.size - (plain.photon_next >= 0).sum()
    for depth in (1, 3):
        eng = FrameEngine(layout, box, upstream=depth)
        n = eng.slots.size
        assert np.array_equal(eng.photon_slots[:n], plain.slots)
        extra = eng.photon_slots[n:]
        assert extra.size == depth * np.unique(plain.pixel_row).size  # one more slot per row and step
        # every slot of the frames now has the slot before it
        prev = np.full(eng.photon_slots.size, -1)
        has = eng.photon_next >= 0
        prev[eng.photon_next[has]] = np.flatnonzero(has)
        assert (prev[:n] >= 0).all()
        assert (eng.photon_next >= 0).sum() == (plain.photon_next >= 0).sum() + extra.size
        r0, r1, c0, c1 = eng.tissue_area()
        image = np.ones((r1 - r0, c1 - c0), dtype=np.float32)
        samples = eng.tissue_samples(image, (r0, c0))
        assert samples.shape == (n + extra.size, eng.n_cycles)
        np.testing.assert_allclose(eng.frames(samples), plain.frames(samples[:n]), equal_nan=True)
    assert heads == np.unique(plain.pixel_row).size
    # the window's first slots get what the slot before passes on: with it,
    # their mean is the same as that of the slots further in
    from slap2_f0.rawsim import PhotonModel

    hs = np.zeros(1024)
    hs[99] = 1
    hp = np.zeros(1024)
    hp[99] = 1
    model = PhotonModel(hs, hp, np.ones(20))  # every pulse 100 high, half of them split
    rng = np.random.default_rng(5)
    means = {}
    for depth in (0, 1):
        eng = FrameEngine(layout, box, upstream=depth)
        rate = np.full((eng.photon_slots.size, 4000), 0.5)
        x = model.draw(rate, eng.photon_next, rng)[: eng.slots.size]
        first = eng.pixel_col[eng.slot_pixel] == eng.pixel_col.min()
        means[depth] = (x[first].mean(), x[~first & (eng.pixel_col[eng.slot_pixel] < eng.pixel_col.max())].mean())
    assert means[0][0] < 0.85 * means[0][1]  # without the slot before: a quarter of the charge is missing
    assert abs(means[1][0] / means[1][1] - 1) < 0.03


def test_frame_selection_does_not_change_the_samples():
    """The motion at the samples' lines and the tissue they show are the
    whole trial's, whichever frames are formed."""
    layout = make_layout(seed=9, holes=0.0, n_frames=60)
    layout["frames/motion"][12] = layout["frames/motion"][11]
    box = (6, 13, 7, 16)
    full = FrameEngine(layout, box)
    r0, r1, c0, c1 = full.tissue_area()
    yy, xx = np.mgrid[r0:r1, c0:c1]
    image = (20 + yy * 1.5 + np.sin(xx) * 4).astype(np.float32)
    all_frames = full.frames(full.tissue_samples(image, (r0, c0)))
    for pick in ([20], [3, 30, 31], np.arange(10, 40)):
        eng = FrameEngine(layout, box, frames=pick)
        assert np.array_equal(eng.line_motion(), full.line_motion())
        a0, a1, b0, b1 = eng.tissue_area()  # within the whole trial's: fewer raw pixels are read
        assert r0 <= a0 and a1 <= r1 and c0 <= b0 and b1 <= c1
        # the same slots, or fewer (the selected frames move the box less)
        assert np.isin(eng.photon_slots, full.photon_slots).all()
        got = eng.frames(eng.tissue_samples(image, (r0, c0)))
        np.testing.assert_allclose(got, all_frames[np.asarray(pick)], rtol=1e-5, atol=1e-4, equal_nan=True)


def test_check_tool_keeps_frame_gaps_out_of_its_statistics(tmp_path):
    """The comparison tool's fast part and lags count frame periods: a frame
    without data blanks the windows that hold it, and no lag pairs frames
    across it as neighbours."""
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "rawsim_check", Path(__file__).resolve().parents[2] / "tools" / "rawsim_check.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    rng = np.random.default_rng(0)
    n = 400
    t = np.arange(n)
    # the window is chosen among imaged pixels although some frames have no data
    pages = np.full((n, 30, 20), np.nan, dtype=np.float32)  # (frames, cols, rows): 20 rows x 30 cols
    pages[:, 18:26, 10:17] = 1.0
    empty = tmp_path / "empty.h5"
    path = tmp_path / "movie.h5"
    with h5py.File(path, "w") as f:
        sampled = np.arange(n // 4, n, n // 12)
        pages[sampled[2]] = np.nan  # one of the frames the window is chosen from
        f["data"] = pages
    assert tool.densest_box(path, 1, 0, 6) == (10, 16, 18, 24)
    with h5py.File(empty, "w") as f:
        f["data"] = np.full((n, 30, 20), np.nan, dtype=np.float32)
    with pytest.raises(ValueError, match="none of the frames"):
        tool.densest_box(empty, 1, 0, 6)
    # an alternating signal: lag 1 is -1 when frames keep their places
    movie = (np.where(t % 2 == 0, 1.0, -1.0)[:, None, None] * np.ones((1, 2, 3))).astype(np.float32)
    movie += rng.normal(0, 1e-3, movie.shape).astype(np.float32)
    keep = np.ones((2, 3), bool)
    valid = np.ones(n, bool)
    whole = tool.statistics(movie, keep, valid)
    assert np.allclose(whole["lag 1"], -1, atol=0.02) and np.allclose(whole["lag 2"], 1, atol=0.02)
    valid[200] = False  # one frame without data in the middle
    gap = tool.statistics(movie, keep, valid)
    assert np.allclose(gap["lag 1"], -1, atol=0.02) and np.allclose(gap["lag 2"], 1, atol=0.02)
    fast = tool.fast_part(movie.reshape(n, -1), valid)
    half = tool.WINDOW // 2
    assert np.isnan(fast[200 - half: 200 + half + 1]).all() and np.isfinite(fast[200 + half + 1]).all()
    assert np.isnan(fast[:half]).all() and np.isnan(fast[-half:]).all()
    # dropping the frame instead would make its neighbours lag-1 partners of the same sign
    squeezed = movie[valid]
    wrong = (squeezed[1:] * squeezed[:-1]).mean() / (squeezed**2).mean()
    assert wrong > -0.999
