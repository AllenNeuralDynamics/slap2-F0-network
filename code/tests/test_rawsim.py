"""The raw-sample frame engine against a direct evaluation of its definition."""

import h5py
import numpy as np
import pytest

from slap2_f0.rawsim import FrameEngine, PhotonModel, read_layout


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
        "attrs": dict(layout_version=3, lines_per_cycle=p, kernel_dt_lines=dt, reach_lines=reach, margin=margin,
                      cycle0=cycle0, n_cycles=n_cycles, total_lines=(cycle0 + n_cycles) * p,
                      window_rows=win[0], window_cols=win[1], compensated=False),
        "frames/lines": lines, "frames/motion": motion,
        "slots/line": line.astype(np.int32), "slots/pos": pos.astype(np.int32), "slots/pixel": pixel.astype(np.int32),
        "slots/next": nxt.astype(np.int32),
        "pixels/row": rows.astype(np.int32), "pixels/col": cols.astype(np.int32),
    }


def compensate(layout, seed=11, odd_line=None):
    """The layout as a registration that undid the online correction would give it: offsets that switch every
    15-40 lines, each frame's own offset (the kernel-weighted mean of its lines', rounded), every slot's raster
    position, and every window pixel listed (a moved sample can land on any).

    ``odd_line``: instead, offsets that never switch, except that this line of every cycle is one column off.
    Its samples then never land on their own pixels, and the pixel list is what the exporter writes: exactly
    the pixels that some sample lands on, with ``slots/pixel`` -1 for a slot whose own pixel is not among
    them."""
    rng = np.random.default_rng(seed)
    at = dict(layout["attrs"], layout_version=4, compensated=True)
    p, dt, reach = at["lines_per_cycle"], at["kernel_dt_lines"], at["reach_lines"]
    n = at["n_cycles"] * p
    x, y = np.zeros(n, dtype=np.int64), np.zeros(n, dtype=np.int64)
    a = 0
    while a < n and odd_line is None:
        b = a + int(rng.integers(15, 41))
        x[a:b], y[a:b] = rng.integers(-1, 3), rng.integers(-1, 2)
        a = b
    if odd_line is not None:
        x[np.arange(n) % p == odd_line - 1] = 1
    first = at["cycle0"] * p + 1  # the line of the offsets' first entry
    ref = np.zeros((layout["frames/lines"].size, 2), dtype=np.int64)
    for f, t in enumerate(layout["frames/lines"]):
        ln = np.arange(max(first, t - reach), min(first + n - 1, t + reach) + 1)
        wgt = np.exp(-np.abs(t - ln) / dt)
        mean = np.array([wgt @ x[ln - first], wgt @ y[ln - first]]) / wgt.sum()
        ref[f] = np.sign(mean) * np.floor(np.abs(mean) + 0.5)
    h, w = at["window_rows"], at["window_cols"]
    rows, cols = layout["pixels/row"].astype(np.int64), layout["pixels/col"].astype(np.int64)
    pix = layout["slots/pixel"].astype(np.int64)
    grid_r, grid_c = np.mgrid[0:h, 0:w]
    out = dict(layout, attrs=at)
    out.update({"lines/x": x.astype(np.int16), "lines/y_eff": y.astype(np.int16), "frames/ref_xy": ref.astype(np.int16),
                "slots/row": rows[pix].astype(np.int32), "slots/col": cols[pix].astype(np.int32),
                "slots/pixel": (rows[pix] * w + cols[pix]).astype(np.int32),
                "pixels/row": grid_r.ravel().astype(np.int32), "pixels/col": grid_c.ravel().astype(np.int32)})
    if odd_line is not None:  # the pixels that a sample lands on in some frame, and no others
        land = np.zeros(h * w, dtype=bool)
        cyc = at["cycle0"] + np.arange(at["n_cycles"])
        g_line = cyc[None, :] * p + layout["slots/line"][:, None].astype(np.int64)
        for f, t in enumerate(layout["frames/lines"]):
            rr = rows[pix][:, None] + y[g_line - first] - ref[f, 1]
            cc = cols[pix][:, None] + x[g_line - first] - ref[f, 0]
            on = (np.abs(t - g_line) <= reach) & (rr >= 0) & (rr < h) & (cc >= 0) & (cc < w)
            land[(rr * w + cc)[on]] = True
        listed = np.flatnonzero(land)
        number = np.full(h * w, -1, dtype=np.int64)
        number[listed] = np.arange(listed.size)
        out.update({"pixels/row": (listed // w).astype(np.int32), "pixels/col": (listed % w).astype(np.int32),
                    "slots/pixel": number[rows[pix] * w + cols[pix]].astype(np.int32)})
    return out


def direct_frames(layout, samples, box=None):
    """The definition, one frame and pixel at a time (all samples valid). With online compensation every
    sample is moved by its line's offset less the frame's own, and left out beyond the window."""
    at = layout["attrs"]
    p, dt, reach, m = at["lines_per_cycle"], at["kernel_dt_lines"], at["reach_lines"], at["margin"]
    h, w = at["window_rows"], at["window_cols"]
    r0, r1, c0, c1 = box or (0, h + 2 * m, 0, w + 2 * m)
    lines, motion = layout["frames/lines"], layout["frames/motion"]
    cyc = at["cycle0"] + np.arange(at["n_cycles"])
    g_line = cyc[None, :] * p + layout["slots/line"][:, None].astype(np.int64)
    if "slots/row" in layout:  # version 4: a slot's own pixel need not be in the pixel list (slots/pixel -1)
        own_r, own_c = layout["slots/row"].astype(np.int64), layout["slots/col"].astype(np.int64)
    else:  # version 3: it always is
        pix = layout["slots/pixel"].astype(np.int64)
        own_r, own_c = layout["pixels/row"].astype(np.int64)[pix], layout["pixels/col"].astype(np.int64)[pix]
    slot_r = np.broadcast_to(own_r[:, None], g_line.shape)
    slot_c = np.broadcast_to(own_c[:, None], g_line.shape)
    comp = bool(at.get("compensated", False))
    out = np.full((lines.size, r1 - r0, c1 - c0), np.nan)
    for f, t in enumerate(lines):
        if not np.isfinite(motion[f]).all():
            continue
        d = np.abs(t - g_line)
        wgt = np.where((d <= reach) & (g_line >= 1) & (g_line <= at["total_lines"]), np.exp(-d / dt), 0.0)
        rows, cols = slot_r, slot_c
        if comp:
            at_line = g_line - 1 - at["cycle0"] * p
            rows = slot_r + layout["lines/y_eff"][at_line] - layout["frames/ref_xy"][f, 1]
            cols = slot_c + layout["lines/x"][at_line] - layout["frames/ref_xy"][f, 0]
        on = (rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)
        dest = np.where(on, rows * w + cols, 0).ravel()
        num, den = np.zeros(h * w), np.zeros(h * w)
        np.add.at(num, dest, np.where(on, wgt * samples, 0.0).ravel())
        np.add.at(den, dest, np.where(on, wgt, 0.0).ravel())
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


@pytest.mark.parametrize("box", [None, (4, 13, 6, 17), (0, 6, 0, 8), (10, 20, 12, 24)])
def test_compensated_frames_match_the_definition(box):
    """With online compensation every sample lands on its slot's pixel moved by its line's offset less the
    frame's own: the whole frame and windows of it; ignoring the offsets gives other frames."""
    layout = compensate(make_layout(seed=4))
    rng = np.random.default_rng(3)
    samples = rng.poisson(3.0, (layout["slots/line"].size, layout["attrs"]["n_cycles"])).astype(np.float64) * 11
    want = direct_frames(layout, samples, box)
    eng = FrameEngine(layout, box)
    assert eng.compensated and (box is not None or eng.slots.size == samples.shape[0])
    got = eng.frames(samples[eng.slots])
    assert got.shape == want.shape
    assert np.array_equal(np.isnan(got), np.isnan(want)) and np.isfinite(want).mean() > 0.1
    np.testing.assert_allclose(got, want, rtol=2e-5, atol=1e-3, equal_nan=True)
    # the offsets matter: most frames' reach spans a switch
    ref = layout["frames/ref_xy"].astype(np.int64)
    assert np.unique(ref, axis=0).shape[0] > 3
    plain = dict(layout, attrs=dict(layout["attrs"], compensated=False))
    other = direct_frames(plain, samples, box)
    both = np.isfinite(other) & np.isfinite(want)
    assert np.abs(other - want)[both].max() > 5
    # a selection of frames; linear in the samples
    if box is not None:
        some = np.arange(5, 25)
        sub_eng = FrameEngine(layout, box, some)
        np.testing.assert_allclose(sub_eng.frames(samples[sub_eng.slots]), want[some], rtol=2e-5, atol=1e-3,
                                   equal_nan=True)
        # a slot outside the window whose samples land in it is among the window's slots
        assert (eng.slot_pixel < 0).any() or eng.slots.size == samples.shape[0]


@pytest.mark.parametrize("box", [None, (2, 15, 3, 19)])
def test_compensated_slots_without_a_listed_pixel(box):
    """A version 4 file lists the pixels that samples land on. A slot whose samples never land on its own
    pixel (here: every sample of one line of the cycle is a column off) has no pixel in the list unless other
    samples land there (``slots/pixel`` -1); its samples still count, where they land."""
    layout = compensate(make_layout(seed=6), odd_line=4)
    lost = layout["slots/pixel"] < 0
    assert lost.any() and (layout["slots/line"][lost] == 4).all()
    assert layout["pixels/row"].size < layout["attrs"]["window_rows"] * layout["attrs"]["window_cols"]
    rng = np.random.default_rng(2)
    samples = rng.poisson(3.0, (layout["slots/line"].size, layout["attrs"]["n_cycles"])).astype(np.float64) * 11
    want = direct_frames(layout, samples, box)
    eng = FrameEngine(layout, box)
    assert (eng.slot_pixel < 0).any()
    got = eng.frames(samples[eng.slots])
    assert np.array_equal(np.isnan(got), np.isnan(want)) and np.isfinite(want).mean() > 0.2
    np.testing.assert_allclose(got, want, rtol=2e-5, atol=1e-3, equal_nan=True)
    # the lost slots' samples are in the frames: without them the frames differ
    fewer = np.where(lost[:, None], 0.0, samples)
    assert np.nanmax(np.abs(eng.frames(fewer[eng.slots]) - got)) > 5


def test_compensated_tissue_stays_in_place():
    """With online compensation the brain's motion in the DMD's coordinates is the frame's shift plus the
    frame's own offset; a sample's line saw it less the line's offset. Samples of a tissue plane taken there
    and formed into frames give the plane back, also in frames whose reach spans a switch of the correction."""
    base = make_layout(seed=7, holes=0.0, n_frames=60, n_cycles=90)
    layout = compensate(base, seed=5)
    # a smooth motion of the brain in the DMD's coordinates; each frame's shift is that less its own offset
    t = np.arange(60)
    absolute = np.stack([0.8 * np.sin(t / 9.0), 0.6 * np.cos(t / 7.0)], 1)
    ref_rc = layout["frames/ref_xy"].astype(np.float64)[:, ::-1]
    layout["frames/motion"] = absolute - ref_rc
    box = (7, 12, 8, 15)
    eng = FrameEngine(layout, box)
    line = eng.line_motion()
    off = np.stack([layout["lines/y_eff"], layout["lines/x"]], 1).astype(np.float64)
    smooth = line + off  # the brain's own motion: no steps
    assert np.abs(np.diff(smooth, axis=0)).max() < 0.05 and np.abs(np.diff(line, axis=0)).max() >= 1
    at = layout["frames/lines"] - (layout["attrs"]["cycle0"] * eng.p + 1)
    np.testing.assert_allclose(smooth[at], absolute, atol=1e-9)
    r0, r1, c0, c1 = eng.tissue_area()
    assert r0 <= box[0] and r1 >= box[1] and c0 <= box[2] and c1 >= box[3]

    def error(engine, image_of, motion=None):
        a0, a1, b0, b1 = engine.tissue_area()
        image = image_of(*np.mgrid[a0:a1, b0:b1]).astype(np.float32)
        frames = engine.frames(engine.tissue_samples(image, (a0, b0), motion))[5:-5]
        assert np.isfinite(frames).all()
        return np.abs(frames - image[box[0] - a0: box[1] - a0, box[2] - b0: box[3] - b0][None])

    def plane(yy, xx):
        return 50 + 3.0 * yy + 2.0 * xx

    def texture(yy, xx):
        return 50 + 40 * np.sin(1.7 * yy + 0.3) * np.cos(2.3 * xx)

    def held(lay):  # the frames' shifts interpolated over the lines: a motion without the correction's steps
        return np.stack([np.interp(np.arange(line.shape[0]), at, lay["frames/motion"][:, a]) for a in range(2)], 1)

    # what remains is the motion's change within a frame's kernel, as on the same raster without compensation
    err = error(eng, plane)
    plain = dict(base)
    plain["frames/motion"] = absolute
    usual = error(FrameEngine(plain, box), plane)
    assert np.median(err) < 1.2 * np.median(usual) and err.max() < 1.2 * usual.max() and np.median(usual) < 0.4
    assert error(eng, plane, held(layout)).mean() > 1.5 * err.mean()
    # a brain that does not move while the correction switches: every sample shows a whole pixel of the
    # registered grid, and the frames give any image back exactly
    still = dict(layout)
    still["frames/motion"] = -ref_rc
    eng0 = FrameEngine(still, box)
    np.testing.assert_array_equal(eng0.line_motion(), -off)
    assert error(eng0, texture).max() < 1e-3
    assert error(eng0, texture, held(still)).mean() > 5
    # extra motion of the brain per frame adds to the smooth part
    more = eng.line_motion(np.full((60, 2), 0.25))
    np.testing.assert_allclose(more - line, 0.25, atol=1e-9)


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
    # a version 3 file has no slot positions: they are its slots' pixels in its pixel list
    assert np.array_equal(back["slots/row"], layout["pixels/row"][layout["slots/pixel"]])
    assert np.array_equal(back["slots/col"], layout["pixels/col"][layout["slots/pixel"]])
    with h5py.File(path, "r+") as f:
        f.attrs["compensated"] = True
    with pytest.raises(ValueError, match="compensated registration in a version 3"):
        read_layout(path)
    with h5py.File(path, "r+") as f:
        f.attrs["layout_version"] = 0
    with pytest.raises(ValueError, match="version"):
        read_layout(path)
    # version 4, a registration with online compensation: read with its offsets, and the engine forms its frames
    comp = compensate(layout)
    path4 = tmp_path / "E1T2DMD1_F0LAYOUT.h5"
    with h5py.File(path4, "w") as f:
        for k, v in comp["attrs"].items():
            f.attrs[k] = v
        for k, v in comp.items():
            if k != "attrs":
                f[k] = v
    back = read_layout(path4)
    assert back["attrs"]["compensated"] and back["attrs"]["layout_version"] == 4
    assert np.array_equal(back["lines/x"], comp["lines/x"])
    assert np.array_equal(back["frames/ref_xy"], comp["frames/ref_xy"])
    rng = np.random.default_rng(0)
    samples = rng.poisson(2.0, (comp["slots/line"].size, comp["attrs"]["n_cycles"])).astype(np.float32)
    a, b = FrameEngine(back), FrameEngine(comp)
    np.testing.assert_array_equal(a.frames(samples[a.slots]), b.frames(samples[b.slots]))
    bad = dict(comp)
    bad["lines/x"] = comp["lines/x"][:-3]
    bad["lines/y_eff"] = comp["lines/y_eff"][:-3]
    with pytest.raises(ValueError, match="line offsets"):
        FrameEngine(bad)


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
    model = PhotonModel.from_histograms(*pulse_histograms(rng))
    assert abs(model.p_split - 0.5) < 0.01
    assert abs(model.own + model.spill - (0.5 * 120 + 0.5 * 150)) < 2.0
    # a line of 6 slots at different rates, many cycles
    nxt = np.array([1, 2, 3, 4, 5, -1])
    rate = np.repeat(np.array([0.05, 0.4, 1.5, 0.2, 3.0, 0.7])[:, None], 150_000, 1)
    x = model.draw(rate, nxt, rng).astype(np.float64)
    assert x.shape == rate.shape and x.min() >= 0
    want = model.expected(rate[:, 0], nxt)
    np.testing.assert_allclose(x.mean(1), want, rtol=0.02, atol=0.1)  # the dimmest slot: 2% is 1.5 s.e.
    # variance: the pulses of the slot itself and the parts passed on to it
    var = model.var_own * rate[:, 0]
    var[1:] += model.var_spill * rate[:-1, 0]
    np.testing.assert_allclose(x.var(1), var, rtol=0.06)  # the dimmest slot has 7 500 pulses
    cov = [np.cov(x[i], x[i + 1])[0, 1] for i in range(5)]
    se = x.std(1)[:-1] * x.std(1)[1:] / np.sqrt(x.shape[1])  # of a covariance of two samples
    assert np.all(np.abs(cov - model.cov_next * rate[:-1, 0]) < 0.03 * np.abs(cov) + 3 * se)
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
    model = PhotonModel.from_histograms(hs, np.zeros(1024), np.zeros(20))
    assert model.p_split == 0.0 and model.own == 100.0 and model.spill == 0.0
    rng = np.random.default_rng(3)
    x = model.draw(np.full((4, 1000), 0.3), np.array([1, 2, 3, -1]), rng)
    assert set(np.unique(x)) <= {0.0, 100.0, 200.0, 300.0, 400.0, 500.0}
    layout = {"photon/height_single": np.stack([hs, hs]), "photon/height_split": np.zeros((2, 1024)),
              "photon/split_fraction": np.zeros((2, 20))}
    assert PhotonModel.from_layout(layout, 1).own == 100.0
    with pytest.raises(ValueError, match="no pulses"):
        PhotonModel.from_histograms(np.zeros(1024), hs, np.ones(20))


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
        "attrs": dict(layout_version=3, lines_per_cycle=p, kernel_dt_lines=dt, reach_lines=reach, margin=2,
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
    model = PhotonModel.from_histograms(hs, hp, np.ones(20))  # every pulse 100 high, half of them split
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
    # events of three samples reach two slots on: the window needs two slots before it (the model's reach), and
    # the engine's default covers the layout library's longest burst of four
    long = PhotonModel([np.zeros((0, 1)), np.zeros((0, 2)), np.full((8, 3), 50.0)], [0, 0, 1])
    assert long.reach == 2 and model.reach == 1 and FrameEngine(layout, box).upstream == 3
    for depth in (1, long.reach):
        eng = FrameEngine(layout, box, upstream=depth)
        x = long.draw(np.full((eng.photon_slots.size, 4000), 0.5), eng.photon_next, rng)[: eng.slots.size]
        first = eng.pixel_col[eng.slot_pixel] == eng.pixel_col.min()
        means[depth] = (x[first].mean(), x[~first & (eng.pixel_col[eng.slot_pixel] < eng.pixel_col.max() - 1)].mean())
    assert means[1][0] < 0.72 * means[1][1]  # one slot before: a third of the charge is missing
    assert abs(means[2][0] / means[2][1] - 1) < 0.03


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


def test_split_events_keep_their_height_and_fraction_together():
    """Split events that are two pulses (twice the height, near one half)
    carry most of the covariance of consecutive samples; drawn from the
    joint histogram it is kept, drawn independently it is lost."""
    from slap2_f0.rawsim import PhotonModel

    rng = np.random.default_rng(8)
    n = 600_000
    heights = np.clip(np.round(rng.normal(110, 12, n)), 1, 1024).astype(int)
    kind = rng.random(n)
    unsplit = kind < 0.5
    one = (kind >= 0.5) & (kind < 0.85)  # one pulse on the boundary: any fraction
    two = kind >= 0.85  # two pulses: twice the height, a fraction near one half
    total = np.where(two, np.clip(heights + np.round(rng.normal(110, 12, n)).astype(int), 1, 1024), heights)
    u = np.where(two, np.clip(rng.normal(0.5, 0.05, n), 0.01, 0.99), rng.random(n))
    split = one | two
    hs = np.bincount(total[unsplit] - 1, minlength=1024)
    hp = np.bincount(total[split] - 1, minlength=1024)
    fb = np.minimum((u[split] * 20).astype(int), 19)
    fr = np.bincount(fb, minlength=20)
    joint = np.zeros((64, 20), dtype=np.int64)
    np.add.at(joint, ((total[split] - 1) // 16, fb), 1)
    truth = (total[split] ** 2 * u[split] * (1 - u[split])).sum() / n  # per event
    both = PhotonModel.from_histograms(hs, hp, fr, joint)
    apart = PhotonModel.from_histograms(hs, hp, fr)
    assert abs(both.p_split - 0.5) < 0.01 and both.p_split == apart.p_split
    assert abs(both.cov_next / truth - 1) < 0.03
    assert apart.cov_next < 0.9 * truth
    assert abs((both.own + both.spill) / (apart.own + apart.spill) - 1) < 0.01
    nxt = np.array([1, 2, 3, -1])
    rate = np.full((4, 200_000), 0.3)
    for model in (both, apart):
        x = model.draw(rate, nxt, rng).astype(np.float64)
        cov = np.mean([np.cov(x[i], x[i + 1])[0, 1] for i in range(3)])
        assert abs(cov / (model.cov_next * 0.3) - 1) < 0.05
        assert abs(x[1].mean() / (0.3 * (model.own + model.spill)) - 1) < 0.02
        assert abs(x[1].var() / (0.3 * (model.var_own + model.var_spill)) - 1) < 0.03


def burst_layout(rng):
    """The photon group of a layout file with events of one to three
    samples: single pulses, pulses on a boundary, and two pulses with parts
    in three samples."""
    n = 4000
    one = np.round(rng.normal(110, 10, (n, 1)))
    u = rng.random(n)
    total = np.round(rng.normal(115, 10, n))
    two = np.stack([total * u, total * (1 - u)], 1)
    v = rng.random((n, 2))
    three = np.stack([110 * v[:, 0], np.full(n, 125.0), 110 * v[:, 1]], 1)
    pad = np.zeros((1, 8192, 4), dtype=np.int16)
    out = {"photon/burst_counts": np.array([[5000, 4500, 500, 0, 3]]),
           "photon/burst_examples": np.array([[n, n, n, 0]]), "photon/burst_4": pad}
    for k, b in enumerate((one, two, three), start=1):
        full = np.zeros((1, 8192, k), dtype=np.int16)
        full[0, :n] = np.round(b)
        out[f"photon/burst_{k}"] = full
    return out


def test_bursts_of_three_samples():
    """Events drawn from a burst library: mean, variance and the covariance
    of samples one and two apart follow from the library's moments, and
    ``rates`` undoes ``expected``."""
    from slap2_f0.rawsim import PhotonModel

    rng = np.random.default_rng(12)
    model = PhotonModel.from_layout(burst_layout(rng))
    np.testing.assert_allclose(model.share, [0.5, 0.45, 0.05])
    assert model.mean_parts.shape == (3,) and model.moments.shape == (3, 3)
    assert abs(model.p_split - 0.5) < 1e-9 and abs(model.own + model.spill - model.mean_parts.sum()) < 1e-9
    assert abs(model.mean_parts.sum() - (0.5 * 110 + 0.45 * 115 + 0.05 * 235)) < 2
    nxt = np.array([1, 2, 3, 4, 5, -1])
    level = np.array([0.05, 0.4, 1.5, 0.2, 3.0, 0.7])
    rate = np.repeat(level[:, None], 200_000, 1)
    x = model.draw(rate, nxt, rng).astype(np.float64)
    want = model.expected(level, nxt)
    np.testing.assert_allclose(x.mean(1), want, rtol=0.02)
    m = model.moments
    var = m[0, 0] * level
    var[1:] += m[1, 1] * level[:-1]
    var[2:] += m[2, 2] * level[:-2]
    np.testing.assert_allclose(x.var(1), var, rtol=0.05)
    lag1 = m[0, 1] * level[:-1]
    lag1[1:] += m[1, 2] * level[:-2]
    got1 = [np.cov(x[i], x[i + 1])[0, 1] for i in range(5)]
    np.testing.assert_allclose(got1, lag1, rtol=0.08)
    lag2 = m[0, 2] * level[:-2]
    got2 = [np.cov(x[i], x[i + 2])[0, 1] for i in range(4)]
    np.testing.assert_allclose(got2, lag2, rtol=0.25, atol=3 * x[0].std() * x[2].std() / np.sqrt(x.shape[1]))
    assert np.isclose(model.cov_next, m[0, 1] + m[1, 2]) and np.isclose(model.var_spill, m[1, 1] + m[2, 2])
    np.testing.assert_allclose(model.rates(want, nxt), level, rtol=1e-9)
    # the last slots lose what would go beyond the run
    assert x[5].mean() < 1.01 * want[5] and model.expected(level, np.full(6, -1))[3] == model.mean_parts[0] * level[3]
    # a library without bursts
    empty = {k: np.zeros_like(v) for k, v in burst_layout(rng).items()}
    with pytest.raises(KeyError):
        PhotonModel.from_layout(empty)
    with pytest.raises(ValueError, match="no pulses"):
        PhotonModel([np.zeros((0, 1))], [0])


def cells_of(parts):
    """GIAnT-Python's burst_cells for bursts of one or two samples."""
    total = parts.sum(1)
    if parts.shape[1] == 1:
        return np.minimum((total // 10).astype(int), 40)
    share = np.minimum((parts.min(1) / total * 6).astype(int), 2)
    return 41 + np.minimum((total // 20).astype(int), 30) * 3 + share


def strata_layout(rng, nu=0.0012, strata=7):
    """The photon group of a layout file whose dim bursts are photon events
    (one sample of about 110, or two that share about 140) and background
    events at ``nu`` per sample (one sample of 60 to 90); the counts by
    stratum hold both, without noise."""
    n = 4000
    p_one = np.round(rng.normal(110, 6, (n, 1)))
    total = np.round(rng.normal(140, 8, n))
    u = rng.uniform(0.05, 0.95, n)
    p_two = np.round(np.stack([total * u, total * (1 - u)], 1))
    b_one = np.round(rng.uniform(60, 90, (n, 1)))
    share = np.array([0.55, 0.45])  # of the photon events
    e_p = share[0] * p_one.mean() + share[1] * p_two.sum(1).mean()
    mean = np.array([0.9, 1.2, 1.7, 2.4, 3.4, 4.8, 6.9])[:strata]
    lam = (mean - nu * b_one.mean()) / e_p
    free = np.full(mean.size, 2e6)
    cell_p = np.zeros(162)
    np.add.at(cell_p, cells_of(p_one), share[0] / n)
    np.add.at(cell_p, cells_of(p_two), share[1] / n)
    cell_b = np.zeros(162)
    np.add.at(cell_b, cells_of(b_one), 1 / n)
    counts = free[:, None] * (nu * cell_b[None] + lam[:, None] * cell_p[None])
    # the library: the events of the dim strata, a third of the one-sample ones background
    one = np.concatenate([p_one, b_one[: n // 2]])
    rng.shuffle(one)
    out = {"photon/burst_counts": np.array([[one.shape[0], n, 0, 0, 0]]),
           "photon/burst_examples": np.array([[one.shape[0], n, 0, 0]]),
           "photon/strata_mean": mean[None], "photon/strata_free": free[None], "photon/strata_bursts": counts[None]}
    for k, b in enumerate((one, p_two, np.zeros((0, 3)), np.zeros((0, 4))), start=1):
        full = np.zeros((1, 8192, k), dtype=np.int16)
        full[0, : b.shape[0]] = b
        cell = np.zeros((1, 8192), dtype=np.int16)
        if b.shape[0]:
            cell[0, : b.shape[0]] = cells_of(b) if k < 3 else 0
        out[f"photon/burst_{k}"], out[f"photon/burst_cell_{k}"] = full, cell
    return out, {"e_p": e_p, "share": share, "e_b": b_one.mean(), "nu": nu,
                 "sq_p": share[0] * (p_one**2).mean() + share[1] * (p_two**2).sum(1).mean(),
                 "sq_b": (b_one**2).mean()}


def test_photon_and_background_events_are_separated():
    """From the counts by stratum, the model takes the events whose rate
    follows brightness as photon events and the rest as a background at one
    rate; its samples have the mean and the variance of both."""
    from slap2_f0.rawsim import PhotonModel, split_events

    rng = np.random.default_rng(21)
    layout, truth = strata_layout(rng)
    model = PhotonModel.from_layout(layout)
    np.testing.assert_allclose(model.share, truth["share"], atol=0.01)
    assert abs((model.own + model.spill) / truth["e_p"] - 1) < 0.01
    assert abs(model.background_rate / truth["nu"] - 1) < 0.03
    assert abs(model.background_mean / (truth["nu"] * truth["e_b"]) - 1) < 0.03
    assert model.background.share.tolist() == [1.0] and model.background.bursts[0].max() <= 90
    assert (model.bursts[0] < 90).mean() < 0.01  # hardly a background event among the photon ones
    photon, back = split_events(layout["photon/strata_mean"][0], layout["photon/strata_free"][0],
                                layout["photon/strata_bursts"][0])
    assert back[:6].sum() == 0 and back[9:].sum() == 0 and abs(back.sum() / truth["nu"] - 1) < 0.03
    assert abs(photon.sum() * truth["e_p"] - 1) < 0.02  # events per raw unit of mean
    # samples of a run: mean and variance of both kinds
    nxt = np.array([1, 2, 3, 4, 5, -1])
    level = np.array([0.0, 0.01, 0.05, 0.2, 0.02, 0.4])
    x = model.draw(np.repeat(level[:, None], 400_000, 1), nxt, rng).astype(np.float64)
    want = model.expected(level, nxt)
    assert abs(want[0] / (truth["nu"] * truth["e_b"]) - 1) < 0.04  # a slot without photons: the background
    np.testing.assert_allclose(x.mean(1), want, rtol=0.03, atol=0.02)
    m, mb = model.moments, model.background.moments
    var = m[0, 0] * level + model.background_rate * mb[0, 0]
    var[1:] += m[1, 1] * level[:-1]
    np.testing.assert_allclose(x.var(1), var, rtol=0.05, atol=1.0)
    assert abs((m[0, 0] + m[1, 1]) / truth["sq_p"] - 1) < 0.01 and abs(mb[0, 0] / truth["sq_b"] - 1) < 0.03
    # per unit mean, the variance rises with brightness towards the photon events' own
    per_mean = var / want
    assert per_mean[1] < per_mean[2] < per_mean[3] < truth["sq_p"] / truth["e_p"] * 1.05
    np.testing.assert_allclose(model.rates(want, nxt), level, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(model.rates(np.full((6, 2), 0.01), nxt), 0.0)  # below the background
    # too few strata: the library as it is
    few, _ = strata_layout(rng, strata=2)
    plain = PhotonModel.from_layout(few)
    assert plain.background is None and plain.background_rate == 0.0 and plain.bursts[0].min() < 90
    assert split_events(few["photon/strata_mean"][0], few["photon/strata_free"][0],
                        few["photon/strata_bursts"][0]) is None
    # strata of one brightness cannot tell the two kinds apart either
    flat = dict(layout)
    flat["photon/strata_mean"] = np.full_like(layout["photon/strata_mean"], 2.0)
    assert split_events(flat["photon/strata_mean"][0], flat["photon/strata_free"][0],
                        flat["photon/strata_bursts"][0]) is None
    assert PhotonModel.from_layout(flat).background is None
    # two brightnesses among four strata: a constant and a proportional term, without the square
    two = np.array([[1.0, 1.0, 3.0, 3.0]])
    counts = layout["photon/strata_bursts"][:, :4]
    fit = split_events(two[0], layout["photon/strata_free"][0, :4], counts[0])
    assert fit is not None and np.isfinite(fit[0]).all() and np.isfinite(fit[1]).all()


def test_background_bursts_of_several_samples():
    """A background whose events span four samples, longer than the photon
    events: its charge is passed along the run and cut off at the run's
    ends; mean, variance and covariance up to three samples apart follow
    from the burst, and ``rates`` undoes ``expected``."""
    from slap2_f0.rawsim import PhotonModel

    rng = np.random.default_rng(31)
    parts = np.array([20.0, 30.0, 40.0, 50.0])
    nu = 0.05
    empty = [np.zeros((0, k)) for k in (1, 2, 3)]
    model = PhotonModel([np.full((4, 1), 100.0)], [1], (nu, empty + [np.tile(parts, (4, 1))], [0, 0, 0, 1]))
    assert model.reach == 3 and model.background.share.tolist() == [0, 0, 0, 1]
    assert abs(model.background_mean - nu * parts.sum()) < 1e-12
    nxt = np.array([1, 2, 3, 4, 5, 6, -1])  # one run of seven slots
    level = np.array([0.0, 0.1, 0.0, 0.3, 0.0, 0.0, 0.2])
    want = model.expected(level, nxt)
    # a slot holds the parts of the events of the slots before it, as far as the run reaches back
    held = nu * np.cumsum(parts)[np.minimum(np.arange(7), 3)]
    np.testing.assert_allclose(want, 100 * level + held)
    np.testing.assert_allclose(model.rates(want, nxt), level, atol=1e-12)
    np.testing.assert_allclose(model.rates(np.repeat(want[:, None], 3, 1), nxt), np.repeat(level[:, None], 3, 1),
                               atol=1e-12)
    x = model.draw(np.repeat(level[:, None], 500_000, 1), nxt, rng).astype(np.float64)
    np.testing.assert_allclose(x.mean(1), want, rtol=0.03)
    # what goes beyond the run's last slot is lost: three events in four are cut short there
    assert abs(x.sum(0).mean() - (100 * level.sum() + held.sum())) < 0.02 * held.sum()
    assert held.sum() < 0.75 * 7 * nu * parts.sum()
    var = 100.0**2 * level + nu * np.cumsum(parts**2)[np.minimum(np.arange(7), 3)]
    np.testing.assert_allclose(x.var(1), var, rtol=0.04)
    for lag in (1, 2, 3):
        # events that started up to 3 - lag slots before the earlier sample hold both
        pairs = np.cumsum(parts[:-lag] * parts[lag:])
        cov = nu * pairs[np.minimum(np.arange(7 - lag), pairs.size - 1)]
        got = np.array([np.cov(x[i], x[i + lag])[0, 1] for i in range(7 - lag)])
        se = x.std(1)[:-lag] * x.std(1)[lag:] / np.sqrt(x.shape[1])
        assert np.all(np.abs(got - cov) < 0.04 * cov + 3 * se), (lag, got, cov)
    assert abs(np.cov(x[0], x[4])[0, 1]) < 4 * x[0].std() * x[4].std() / np.sqrt(x.shape[1])
    # a run of one slot: only the first part of a background event is recorded
    alone = model.draw(np.zeros((1, 400_000)), np.array([-1]), rng)
    assert set(np.unique(alone)) <= {0.0, 20.0, 40.0, 60.0} and abs(alone.mean() / (nu * 20) - 1) < 0.03


@pytest.mark.parametrize("box", [None, (3, 12, 4, 17)])
@pytest.mark.parametrize("compensated", [False, True])
def test_frames_formed_where_the_events_are(box, compensated):
    """``add_registered`` gives, at the pixels ``reached`` finds alone, exactly what adding the whole registered
    frames gives, for any range of frames; slots of zeros do not change the sums."""
    lay = make_layout(seed=5)
    if compensated:
        lay = compensate(lay)
    eng = FrameEngine(lay, box)
    rng = np.random.default_rng(3)
    samples = np.zeros((eng.slots.size, eng.n_cycles), np.float32)
    some = rng.choice(eng.slots.size, 3, replace=False)
    samples[some] = rng.gamma(1.0, 30.0, (3, eng.n_cycles)) * (rng.random((3, eng.n_cycles)) < 0.3)
    sums = eng.pixel_sums(samples)
    reached = eng.reached(sums)
    assert 0 < max(px.size for px, _ in reached) < eng.shape[1] * eng.shape[2]
    n = eng.shape[0]
    base = rng.normal(100, 5, eng.shape).astype(np.float32)
    base[rng.random(eng.shape) < 0.1] = np.nan
    want = base + np.nan_to_num(eng.register(sums), posinf=0, neginf=0)
    got = base.copy()
    for f0, f1 in ((0, 7), (7, 8), (8, n)):
        eng.add_registered(got[f0:f1], sums, reached, (f0, f1), chunk=11)
    np.testing.assert_array_equal(got, want)
    assert (got != base)[np.isfinite(base)].any()


def moving_layout(compensated):
    lay = make_layout(seed=5)
    return compensate(lay) if compensated else lay


@pytest.mark.parametrize("box", [None, (3, 12, 4, 17)])
@pytest.mark.parametrize("compensated", [False, True])
def test_bins_and_mean_variance_factor_at_some_pixels(box, compensated):
    """``register_8bins`` and ``mean_varfac``, which visit only the wanted pixels, give what the whole registered
    movie and the whole variance-factor movie give there, and nothing elsewhere."""
    eng = FrameEngine(moving_layout(compensated), box)
    rng = np.random.default_rng(4)
    sums = eng.pixel_sums(rng.gamma(1.0, 30.0, (eng.slots.size, eng.n_cycles)).astype(np.float32))
    n, h, w = eng.shape
    hidden = rng.random((h, w)) < 0.4
    movie = eng.register(sums)
    movie[:, hidden] = np.nan
    fin = np.isfinite(movie)
    assert fin.any() and not fin.all()
    mu, bins, cnt = eng.register_8bins(sums, hidden)
    count = fin.sum(0)
    want = np.where(count > 0, np.where(fin, movie, 0).sum(0, dtype=np.float64) / np.maximum(count, 1), np.nan)
    np.testing.assert_allclose(mu, want, rtol=1e-12)
    nb = n // 8
    c = fin[:nb * 8].reshape(nb, 8, h * w).sum(1)
    s = np.where(fin, movie, 0)[:nb * 8].reshape(nb, 8, h * w).sum(1, dtype=np.float64)
    np.testing.assert_array_equal(cnt, c)
    np.testing.assert_allclose(bins, np.where(c >= 6, s / np.maximum(c, 1), np.nan), rtol=1e-6)
    vf = eng.register_varfac()
    on = (vf > 0).sum(0)
    want = np.where((on > 0) & ~hidden, vf.sum(0, dtype=np.float64) / np.maximum(on, 1), np.nan)
    np.testing.assert_allclose(eng.mean_varfac(~hidden), want, rtol=1e-6)


@pytest.mark.parametrize("compensated", [False, True])
def test_frames_of_a_part_need_only_its_slots(compensated):
    """The frames of a part of the box, summed over ``slots_of`` it alone, are the whole box's frames there."""
    eng = FrameEngine(moving_layout(compensated))
    rng = np.random.default_rng(6)
    x = rng.gamma(1.0, 30.0, (eng.slots.size, eng.n_cycles)).astype(np.float32)
    whole = eng.frames(x)
    for r0, r1, c0, c1 in ((2, 6, 3, 9), (8, 9, 10, 11), (0, eng.shape[1], 0, eng.shape[2])):
        use = eng.slots_of((r0, r1, c0, c1))
        np.testing.assert_array_equal(eng.frames(x, (r0, r1, c0, c1)), whole[:, r0:r1, c0:c1])
        x2 = np.where(use[:, None], x, 1e6)  # what the other slots hold does not matter
        np.testing.assert_array_equal(eng.frames(x2, (r0, r1, c0, c1)), whole[:, r0:r1, c0:c1])
    assert 0 < eng.slots_of((8, 9, 10, 11)).sum() < eng.slots.size / 2


@pytest.mark.parametrize("compensated", [False, True])
def test_samples_show_the_moving_images(compensated):
    """``tissue_series`` and ``add_source`` against bilinear interpolation at every sample's own position: an
    image's border is held beyond it, a footprint is 0 there."""
    eng = FrameEngine(moving_layout(compensated), upstream=1)
    rng = np.random.default_rng(8)
    motion = eng.line_motion()

    def look(img, origin, held):
        pad = 40
        big = np.pad(np.asarray(img, dtype=np.float64), pad, mode="edge" if held else "constant")
        y, x, lines = eng._where(np.arange(eng.photon_slots.size), origin, motion)
        y, x = y + pad, x + pad
        i, j = np.floor(y).astype(int), np.floor(x).astype(int)
        fy, fx = y - i, x - j
        return ((big[i, j] * (1 - fx) + big[i, j + 1] * fx) * (1 - fy)
                + (big[i + 1, j] * (1 - fx) + big[i + 1, j + 1] * fx) * fy), lines

    images = rng.gamma(2.0, 1.0, (2, 12, 13)).astype(np.float32)  # smaller than the area: its border is seen
    origin = (4, 5)
    course = rng.random(motion.shape[0]).astype(np.float32)
    a, lines = look(images[0], origin, True)
    b, _ = look(images[1], origin, True)
    got = eng.tissue_series(images, origin, [None, course])
    np.testing.assert_allclose(got, a + b * course[lines], rtol=2e-5)
    spot = rng.random((4, 3)).astype(np.float32)
    lit = np.where(rng.random(motion.shape[0]) < 0.3, course, 0).astype(np.float32)
    want, _ = look(spot, (9, 11), False)
    out = got.copy()
    seen = eng.add_source(out, spot, (9, 11), lit)
    np.testing.assert_allclose(out - got, want * lit[lines], atol=2e-5)
    assert 0 < seen.size < eng.photon_slots.size and (want * lit[lines])[seen].max() > 0.1


def test_expectation_of_some_slots():
    """``PhotonModel.expected`` for some slots alone gives their rows of the whole."""
    eng = FrameEngine(make_layout(seed=5), upstream=2)
    model = PhotonModel([np.array([[60.0], [80.0]]), np.array([[50.0, 30.0]]), np.array([[40.0, 30.0, 10.0]])],
                        [5, 3, 1])
    rate = np.random.default_rng(2).random((eng.photon_slots.size, eng.n_cycles)).astype(np.float32)
    rows = np.flatnonzero(np.random.default_rng(3).random(eng.slots.size) < 0.3)
    for background in (True, False):
        whole = model.expected(rate, eng.photon_next, background)
        np.testing.assert_array_equal(model.expected(rate, eng.photon_next, background, rows), whole[rows])


def test_a_box_without_raster_pixels_has_no_values():
    """Bins and mean variance factor of a box that no raster pixel shows in: NaN and counts of 0, as ``register``."""
    lay = make_layout(seed=5, win=(14, 18), margin=8)
    lay["frames/motion"] = np.zeros_like(lay["frames/motion"])
    eng = FrameEngine(lay, (0, 3, 0, 4))
    assert eng.slots.size == 0
    sums = eng.pixel_sums(np.zeros((0, eng.n_cycles), np.float32))
    assert np.isnan(eng.register(sums)).all()
    mu, bins, cnt = eng.register_8bins(sums)
    assert mu.shape == (3, 4) and np.isnan(mu).all() and np.isnan(bins).all() and not cnt.any()
    assert np.isnan(eng.mean_varfac(np.ones((3, 4), bool))).all()


def test_samples_follow_a_motion_changed_in_place():
    """The steps and weights kept from the last motion are not used for an array whose values changed since."""
    eng = FrameEngine(make_layout(seed=5))
    r0, r1, c0, c1 = eng.tissue_area()
    image = np.random.default_rng(1).random((r1 - r0, c1 - c0)).astype(np.float32)
    motion = eng.line_motion()
    before = eng.tissue_samples(image, (r0, c0), motion)
    motion += 0.3
    after = eng.tissue_samples(image, (r0, c0), motion)
    np.testing.assert_array_equal(after, FrameEngine(make_layout(seed=5)).tissue_samples(image, (r0, c0), motion))
    assert not np.array_equal(before, after)


def test_many_events_in_a_sample_keep_poisson_statistics():
    """Where many events start in a sample their bursts are drawn as one sum: mean, variance and the covariance with
    the next sample are those of single bursts, below and above the switch, and dim samples are drawn as before."""
    model = PhotonModel([np.array([[80.0], [140.0]]), np.array([[60.0, 50.0], [90.0, 20.0]])], [3.0, 1.0])
    nxt = np.array([1, 2, 3, -1])
    for rate in (10.0, model.MANY - 1.0, 60.0, 400.0):  # all, half and none of the samples below the switch
        x = model.draw(np.full((4, 200_000), rate), nxt, np.random.default_rng(3)).astype(np.float64)
        want = model.expected(np.full((4, 1), rate), nxt, True)[:, 0]
        np.testing.assert_allclose(x.mean(1), want, rtol=2e-3)
        inner = x[1:3]  # they have a sample before and one after
        np.testing.assert_allclose(inner.var(1), rate * (model.var_own + model.var_spill), rtol=0.02)
        assert abs(np.cov(inner)[0, 1] / (rate * model.cov_next) - 1) < 0.12
    # rare long bursts: a sample after a bright one, with no events of its own, never holds less than nothing
    rare = PhotonModel([np.array([[80.0], [120.0]]), np.array([[50.0, 50.0], [90.0, 10.0]])], [99.0, 1.0])
    rate = np.zeros((2, 200_000))
    for rate[0] in (40.0, 400.0, 4000.0):
        x = rare.draw(rate, np.array([1, -1]), np.random.default_rng(4)).astype(np.float64)
        mean, square = 0.01 * 30.0, 0.01 * (50.0 ** 2 + 10.0 ** 2) / 2  # of what one event leaves there
        assert x.min() >= 0 and abs(x[1].mean() / (rate[0, 0] * mean) - 1) < 0.02
        assert abs(x[1].var() / (rate[0, 0] * square) - 1) < 0.03
    fixed = PhotonModel([np.zeros((0, 1)), np.array([[50.0, 30.0]])], [0.0, 1.0])  # one example: no spread of its own
    x = fixed.draw(np.array([[200.0] * 1000, [0.0] * 1000]), np.array([1, -1]), np.random.default_rng(5))
    np.testing.assert_allclose(x[1], x[0] * 0.6, rtol=1e-5)
    dim = np.full((4, 500), 2.0)
    before = model.draw(dim, nxt, np.random.default_rng(1))
    bright = np.vstack([dim, np.full((1, 500), 300.0)])  # another slot is bright: the same model, no error
    assert model.draw(bright, np.append(nxt, -1), np.random.default_rng(1)).shape == (5, 500)
    many, model.MANY = model.MANY, 10 ** 9
    np.testing.assert_array_equal(before, model.draw(dim, nxt, np.random.default_rng(1)))
    model.MANY = many
