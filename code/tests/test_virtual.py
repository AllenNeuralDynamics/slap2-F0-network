"""Virtual trials from raw samples: the scene every sample sees, and the four movies."""

import numpy as np
import pytest

from slap2_f0.rawsim import FrameEngine, PhotonModel
from slap2_f0.virtual import (DiffuseConfig, EventConfig, EventStats, SceneConfig, Source, bright_object,
                              brightness_changes, depth_steps, diffuse_part, draw_scene, draw_sources, event_course, growing_spots,
                              labeled_pixels, labeled_threshold, mode_courses, render, tissue_rate)
from test_rawsim import make_layout


def simple_model(background=None):
    """Photon events of 100 raw units, half of them split evenly with the
    next sample."""
    return PhotonModel([np.full((4, 1), 100.0), np.full((4, 2), 50.0)], [1, 1], background)


def moving_layout(n_frames=60, seed=7):
    layout = make_layout(seed=seed, holes=0.0, n_frames=n_frames)
    layout["frames/motion"][12] = layout["frames/motion"][11]  # every frame has motion
    return layout


def test_event_course():
    """An event's size is its peak; events add; a tail from before the first
    line counts."""
    dt = 1e-4
    one = event_course(5000, dt, [0.1], [3.0])
    assert one[:1000].max() == 0 and abs(one.max() - 3.0) < 0.01
    peak = np.argmax(one) * dt - 0.1
    want = np.log(0.024 / 0.002) * 0.024 * 0.002 / 0.022
    assert abs(peak - want) < 2 * dt
    late = one[np.argmax(one) + 240] / one[np.argmax(one)]  # 24 ms after the peak
    kernel = lambda t: np.exp(-t / 0.024) - np.exp(-t / 0.002)  # noqa: E731
    assert abs(late - kernel(want + 0.024) / kernel(want)) < 0.01
    two = event_course(5000, dt, [0.1, 0.3], [3.0, 1.0])
    np.testing.assert_allclose(two, one + event_course(5000, dt, [0.3], [1.0]), atol=1e-6)
    sharp = event_course(5000, dt, [0.1], [2.0], rise_s=0.0)
    assert abs(sharp[1000] - 2.0) < 1e-6 and sharp[999] == 0
    tail = event_course(5000, dt, [-0.01], [1.0], rise_s=0.0)
    assert abs(tail[0] - np.exp(-0.01 / 0.024)) < 1e-6
    assert event_course(100, dt, [], []).max() == 0 and event_course(100, dt, [5.0], [1.0]).max() == 0
    with pytest.raises(ValueError, match="rise"):
        event_course(100, dt, [0.0], [1.0], rise_s=0.03)
    with pytest.raises(ValueError, match="onsets"):
        event_course(100, dt, [0.0, 1.0], [1.0])


def test_tissue_series_and_sources_follow_the_samples():
    """A sum of images with courses is the sum of each image's samples times
    its course at the sample's line; a source is its footprint, zero beyond
    it, times its course."""
    layout = moving_layout()
    eng = FrameEngine(layout, (6, 13, 7, 16))
    r0, r1, c0, c1 = eng.tissue_area()
    rng = np.random.default_rng(1)
    images = rng.random((3, r1 - r0, c1 - c0)).astype(np.float32)
    n_lines = eng.n_cycles * eng.p
    courses = [None, np.linspace(0.5, 1.5, n_lines), rng.random(n_lines)]
    got = eng.tissue_series(images, (r0, c0), courses)
    lines = (np.arange(eng.n_cycles) * eng.p)[None, :] + (eng.photon_line[:, None] - 1)
    want = eng.tissue_samples(images[0], (r0, c0))
    for k in (1, 2):
        want = want + eng.tissue_samples(images[k], (r0, c0)) * courses[k][lines].astype(np.float32)
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6)
    with pytest.raises(ValueError, match="courses"):
        eng.tissue_series(images, (r0, c0), [None])
    with pytest.raises(ValueError, match="NaN"):
        eng.tissue_series(np.full((1, 4, 4), np.nan), (r0, c0))
    # a course given at the trial's frames, at the lines
    at = eng.line_course(np.arange(layout["frames/lines"].size, dtype=float))
    first = layout["frames/lines"][0] - (eng.cycle0 * eng.p + 1)
    assert at.shape == (n_lines,) and at[:first].max() == 0 and abs(at[first + 9] - 9 / 9.0) < 0.2
    with pytest.raises(ValueError, match="frames"):
        eng.line_course(np.zeros(3))
    # a source: the same as a whole image that is zero beyond the footprint
    foot = rng.random((3, 4)).astype(np.float32)
    org = (r0 + 4, c0 + 5)
    whole = np.zeros((r1 - r0, c1 - c0), dtype=np.float32)
    whole[4:7, 5:9] = foot
    course = rng.random(n_lines).astype(np.float32)
    out = np.zeros((eng.photon_slots.size, eng.n_cycles), dtype=np.float32)
    rows = eng.add_source(out, foot, org, course)
    np.testing.assert_allclose(out, eng.tissue_samples(whole, (r0, c0)) * course[lines], rtol=1e-5, atol=1e-6)
    untouched = np.setdiff1d(np.arange(eng.photon_slots.size), rows)
    assert rows.size and untouched.size and not out[untouched].any()
    # a source beyond every sample adds nothing
    assert eng.add_source(out.copy(), foot, (r0 - 50, c0 - 50), course).size == 0


def test_render_gives_the_four_movies():
    """Truth is the expected baseline, quiet its photons, activity the
    expected events and movie all photons; sources do not change truth or
    quiet; the residual motion moves the scene."""
    layout = moving_layout(n_frames=200)
    layout["attrs"]["n_cycles"] = 260
    layout["attrs"]["total_lines"] = (2 + 260) * 7
    model = simple_model((0.01, [np.full((4, 1), 60.0)], [1]))
    eng = FrameEngine(layout, (6, 13, 7, 16), upstream=model.reach)
    r0, r1, c0, c1 = eng.tissue_area()
    yy, xx = np.mgrid[r0:r1, c0:c1]
    tissue = (0.3 + 0.02 * yy + 0.05 * np.sin(xx)).astype(np.float32)
    n_lines = eng.n_cycles * eng.p
    ramp = np.linspace(1.0, 0.6, n_lines).astype(np.float32)
    foot = np.zeros((3, 3), dtype=np.float32)
    foot[1, 1], foot[1, 2] = 1.0, 0.5
    course = event_course(n_lines, 1e-3, [0.3, 0.9], [2.0, 4.0], rise_s=0.0, decay_s=0.08)
    src = Source(foot, (r0 + 5, c0 + 6), course)
    out = render(eng, model, tissue[None], (r0, c0), [ramp], [src], rng=np.random.default_rng(3))
    plain = render(eng, model, tissue[None], (r0, c0), [ramp], rng=np.random.default_rng(3))
    assert out["movie"].shape == eng.shape and out["moved"].all()
    # the same draws for the baseline: sources leave truth and quiet as they are
    np.testing.assert_array_equal(out["truth"], plain["truth"])
    np.testing.assert_array_equal(out["quiet"], plain["quiet"])
    np.testing.assert_array_equal(plain["movie"], plain["quiet"])
    assert np.nanmax(np.abs(plain["activity"])) == 0
    assert out["events_per_sample"][1] > 0 and plain["events_per_sample"][1] == 0
    assert "samples" not in out
    kept = render(eng, model, tissue[None], (r0, c0), [ramp], [src], rng=np.random.default_rng(3), keep_samples=True)
    assert kept["samples"].shape == (eng.photon_slots.size, eng.n_cycles)
    np.testing.assert_array_equal(eng.frames(kept["samples"]), out["movie"])  # the movie's own samples
    # truth: the expected samples of the baseline, background included, falling with the ramp
    rate = np.maximum(eng.tissue_series(tissue[None], (r0, c0), [ramp]), 0)
    np.testing.assert_allclose(out["truth"], eng.frames(model.expected(rate, eng.photon_next).astype(np.float32)),
                               equal_nan=True)
    t = np.nanmean(out["truth"], (1, 2))
    assert t[-1] < 0.75 * t[0] and (np.nanmin(out["truth"]) > 0.01 * 60 * 0.9)
    # quiet scatters around truth; the movie's surplus over quiet is the activity
    assert abs(np.nanmean(out["quiet"] - out["truth"])) < 0.05 * np.nanmean(out["truth"])
    extra = out["movie"] - out["quiet"]
    act = out["activity"]
    assert np.nanmax(act) > np.nanmedian(out["truth"])  # the events stand out
    on = act > 0.2 * np.nanmax(act)
    assert on.sum() > 20 and abs(np.nansum(extra[on]) / np.nansum(act[on]) - 1) < 0.15
    off = act == 0
    assert off.sum() > 1000 and np.nanmax(np.abs(extra[off])) == 0
    # the activity sits at the source, in the frames after its events
    peak = np.unravel_index(np.nanargmax(act), act.shape)
    assert abs(peak[1] + eng.box[0] - (r0 + 6)) <= 1 and abs(peak[2] + eng.box[2] - (c0 + 7)) <= 1
    frames = np.nanmax(act.reshape(act.shape[0], -1), 1)
    assert frames[:20].max() == 0  # before the first event (0.3 s = line 300)
    # in time the activity is the source's course seen through the frames' kernel: each frame the mean of the
    # course around its line, weighted by exp(-|distance| / dt)
    first = eng.cycle0 * eng.p + 1
    at = layout["frames/lines"][:, None] - (first + np.arange(n_lines))[None, :]
    w = np.exp(-np.abs(at) / eng.dt) * (np.abs(at) <= eng.reach)
    smooth = (w * course[None, :]).sum(1) / w.sum(1)
    trace = np.nansum(act, (1, 2))  # over the window: the motion moves the source between pixels
    assert np.corrcoef(trace, smooth)[0, 1] > 0.97
    assert abs(np.argmax(trace) - np.argmax(smooth)) <= 1
    # residual motion: the scene moves in the registered frames
    shift = np.zeros((layout["frames/lines"].size, 2))
    shift[:, 1] = 1.0
    moved = render(eng, model, tissue[None], (r0, c0), [ramp], residual=shift, rng=np.random.default_rng(3))
    # a column to the left of the scene: sin(x - 1) in place of sin(x)
    still = eng.frames(model.expected(np.maximum(eng.tissue_series(np.roll(tissue, 1, 1)[None], (r0, c0), [ramp]), 0),
                                      eng.photon_next).astype(np.float32))
    inner = (slice(None), slice(None), slice(2, -2))
    np.testing.assert_allclose(moved["truth"][inner], still[inner], rtol=2e-3, equal_nan=True)


def test_draw_scene_and_tissue_rate():
    """The drift factor is 1 plus small processes at the frames; the scene
    renders; the tissue's rate gives back its mean."""
    layout = moving_layout(n_frames=120)
    layout["attrs"]["n_cycles"] = 160
    layout["attrs"]["total_lines"] = (2 + 160) * 7
    model = simple_model((0.01, [np.full((4, 1), 60.0)], [1]))
    eng = FrameEngine(layout, (6, 13, 7, 16))
    r0, r1, c0, c1 = eng.tissue_area()
    mean = np.full((r1 - r0, c1 - c0), 40.0)
    tissue = tissue_rate(mean, model)
    np.testing.assert_allclose(tissue, (40.0 - 0.6) / 100.0)
    assert tissue_rate(np.zeros((2, 2)), model).max() == 0
    rng = np.random.default_rng(5)
    cfg = SceneConfig(motion_sd_px=(0.2, 0.4), slow_motion_sd_px=(0.0, 0.0), fast_global_sd=0.0, fast_field_sd=0.0)
    scene = draw_scene(eng, tissue, cfg, 80.0, rng)
    n = layout["frames/lines"].size
    assert scene["images"].shape == (3, r1 - r0, c1 - c0) and len(scene["courses"]) == 3
    assert scene["drift"].shape == (3, n) and scene["residual"].shape == (n, 2)
    assert np.abs(scene["drift"]).max() < 0.2 and 0.1 < scene["residual"].std() < 0.8
    assert abs(scene["courses"][0].mean() - 1) < 0.15 and scene["courses"][0].shape == (eng.n_cycles * eng.p,)
    out = render(eng, model, scene["images"], (r0, c0), scene["courses"], residual=scene["residual"], rng=rng)
    # a flat tissue: the truth is the mean times the drift, less what events lose at the ends of this
    # raster's short runs (up to a quarter)
    assert 0.65 * 40 < np.nanmean(out["truth"]) < 1.1 * 40
    assert abs(np.nanmean(out["quiet"]) / np.nanmean(out["truth"]) - 1) < 0.05
    usual = draw_scene(eng, tissue, SceneConfig(), 80.0, rng)  # slow residual motion by default
    assert 0.03 < usual["residual"].std() < 0.3
    still = draw_scene(eng, tissue, SceneConfig(slow_motion_sd_px=(0.0, 0.0)), 80.0, rng)
    assert still["residual"] is None
    # slow residual motion: its own process, added to the fast one
    slow = draw_scene(eng, tissue, SceneConfig(slow_motion_sd_px=(0.3, 0.3), slow_motion_tau_s=(2.0, 2.0)), 80.0, rng)
    step = np.abs(np.diff(slow["residual"], axis=0)).mean()
    fast = draw_scene(eng, tissue, SceneConfig(motion_sd_px=(0.3, 0.3), motion_tau_s=(0.02, 0.02),
                                               slow_motion_sd_px=(0.0, 0.0)), 80.0, rng)
    assert step < 0.3 * np.abs(np.diff(fast["residual"], axis=0)).mean()  # it changes far less from frame to frame
    both = draw_scene(eng, tissue, SceneConfig(motion_sd_px=(0.3, 0.3), slow_motion_sd_px=(0.3, 0.3)), 80.0, rng)
    assert both["residual"].shape == (n, 2)


def test_fast_brightness():
    """SceneConfig's fast brightness changes: shared by neighbours, fast; the rest of the scene stays."""
    layout = moving_layout(n_frames=400)
    layout["attrs"]["n_cycles"] = 480
    layout["attrs"]["total_lines"] = (2 + 480) * 7
    eng = FrameEngine(layout, (6, 13, 7, 16))
    r0, r1, c0, c1 = eng.tissue_area()
    tissue = np.full((r1 - r0, c1 - c0), 0.4, np.float32)
    n = layout["frames/lines"].size
    one, two = np.random.default_rng(3), np.random.default_rng(3)
    none = {"fast_global_sd": 0.0, "fast_field_sd": 0.0}
    off = draw_scene(eng, tissue, SceneConfig(**none), 80.0, one)
    cfg = SceneConfig(fast_global_sd=0.05, fast_field_sd=0.08, n_fast_fields=2, fast_tau_s=(0.02, 0.05))
    on = draw_scene(eng, tissue, cfg, 80.0, two)
    assert one.random() == two.random()  # the sources' draws, which follow, stay those without it
    assert off["images"].shape[0] == 3 and on["images"].shape[0] == len(on["courses"]) == 5
    np.testing.assert_array_equal(on["images"][:3], off["images"])
    np.testing.assert_array_equal(on["residual"], off["residual"])
    np.testing.assert_array_equal(on["courses"][1], off["courses"][1])
    assert on["drift"].shape == (5, n) and off["drift"].shape == (3, n)
    np.testing.assert_array_equal(on["drift"][1:3], off["drift"][1:])
    extra = on["drift"][0] - off["drift"][0]  # the global part: in the first image's course too
    assert 0 < extra.std() < 0.08
    np.testing.assert_allclose(on["courses"][0] - off["courses"][0], eng.line_course(extra), atol=1e-6)
    for x in (extra, *on["drift"][3:]):  # fast: hardly correlated 0.25 s apart
        x = x - x.mean()
        assert abs((x[20:] * x[:-20]).mean()) < 0.35 * x.var()
    # only a global part, and none with sizes of 0
    alone = draw_scene(eng, tissue, SceneConfig(**none | {"fast_global_sd": 0.05}), 80.0, np.random.default_rng(3))
    assert alone["images"].shape[0] == 3 and np.abs(alone["drift"][0] - off["drift"][0]).max() > 0
    again = draw_scene(eng, tissue, SceneConfig(fast_global_sd=0.0, n_fast_fields=0), 80.0, np.random.default_rng(3))
    np.testing.assert_array_equal(again["drift"], off["drift"])
    # on by default, at the sizes that match recordings
    usual = draw_scene(eng, tissue, SceneConfig(), 80.0, np.random.default_rng(3))
    assert usual["images"].shape[0] == 6 and (SceneConfig().fast_global_sd, SceneConfig().fast_field_sd) == (0.03, 0.05)


def test_modes_of_the_recording():
    """A scene with the recording's own shared changes: its images and courses, in place of the fast fields, and a
    smaller drift and residual motion; the courses keep their slow part and get a faster one."""
    layout = moving_layout(n_frames=400)
    layout["attrs"]["n_cycles"] = 480
    layout["attrs"]["total_lines"] = (2 + 480) * 7
    eng = FrameEngine(layout, (6, 13, 7, 16))
    r0, r1, c0, c1 = eng.tissue_area()
    tissue = np.full((r1 - r0, c1 - c0), 0.4, np.float32)
    n = layout["frames/lines"].size
    g = np.random.default_rng(0)
    bins = [np.cumsum(g.standard_normal((n // 8, 3)), 0) for _ in range(4)]
    bins = [b / b.std(0) for b in bins]
    cfg = SceneConfig(mode_size=(1.0, 1.0), mode_fast=(0.5, 0.5))
    z = mode_courses(bins, n, 80.0, cfg, np.random.default_rng(1))
    assert z.shape == (3, n)
    means = z[:, : n // 8 * 8].reshape(3, -1, 8).mean(2)
    fit = max(abs(np.corrcoef(means[0], b[::s, 0])[0, 1]) for b in bins for s in (1, -1))
    assert fit > 0.9  # one of the trials' courses, forwards or backwards
    assert 0.2 < np.diff(z, axis=1).std() / z.std() < 1.0  # and faster changes on top
    images = 0.1 * g.standard_normal((3,) + tissue.shape).astype(np.float32)
    on = draw_scene(eng, tissue, cfg, 80.0, np.random.default_rng(3), (images, z))
    off = draw_scene(eng, tissue, SceneConfig(fast_global_sd=0.0, fast_field_sd=0.0), 80.0, np.random.default_rng(3))
    assert on["images"].shape[0] == len(on["courses"]) == 6 and on["drift"].shape == (6, n)
    np.testing.assert_allclose(on["images"][3:], tissue * images)
    np.testing.assert_allclose(on["courses"][4], eng.line_course(z)[1], rtol=1e-6)
    np.testing.assert_allclose(on["residual"], cfg.mode_rest * off["residual"])
    np.testing.assert_allclose(on["drift"][1:3], cfg.mode_rest * off["drift"][1:])


def stats_record(n=40, seed=0):
    """One path of an event_statistics.json: sources of two kinds, one
    listed as unavailable and one without events."""
    rng = np.random.default_rng(seed)
    sources = []
    for i in range(n):
        big = i % 2 == 0
        q = np.array([0.5, 0.7, 1.0, 1.5, 2.5]) * (3.0 if big else 1.0)
        sources.append({"rc": [10.0 + i, 20.0], "width": 1.3 if big else 1.5, "snr": 8.0, "kineticScore": 1.0,
                        "events": 100, "ratePerMin": 120.0 if big else 30.0,
                        "sizeRaw": None, "sizeDff": {f"q{int(100 * v)}": float(x) for v, x in zip(
                            (0.1, 0.25, 0.5, 0.75, 0.9), q * rng.uniform(0.95, 1.05))} | {"mean": float(q.mean())},
                        "f0Median": 100.0})
    sources.append({"rc": [0.0, 0.0], "width": 1.4, "snr": 3.0, "kineticScore": 1.0, "events": None,
                    "ratePerMin": None, "sizeRaw": None, "sizeDff": None, "unavailable": "no noise estimate"})
    sources.append({"rc": [1.0, 1.0], "width": 1.4, "snr": 3.0, "kineticScore": 1.0, "events": 0,
                    "ratePerMin": 0.0, "sizeRaw": None, "sizeDff": None})
    return {"path": 1, "analyzeHz": 200.0, "tau_s": 0.024, "tau2_s": 0.15, "sources": sources, "keptMinutes": 2.0,
            "synchronyFrames": 2, "synchrony": {"observed": 0.2, "expected": 0.1, "events": 4000}}


def test_event_stats(tmp_path):
    """The statistics of a path: unavailable sources left out, the density
    from the export summary, sizes drawn within each source's quantiles."""
    import json

    record = stats_record()
    stats = EventStats.from_record(record, labeled_pixels=4100)
    assert stats.width.size == 41 and stats.rate_hz.max() == 2.0 and stats.rate_hz.min() == 0.0
    assert stats.decay_s == 0.024 and abs(stats.density - 0.01) < 1e-9 and stats.sync == (0.2, 0.1)
    assert np.isnan(stats.size_q[-1]).all() and np.isfinite(stats.size_q[:-1]).all()
    assert np.isnan(EventStats.from_record(record).density)
    rng = np.random.default_rng(1)
    x = stats.sizes(0, 200_000, rng)  # a big source: quantiles 1.5, 2.1, 3, 4.5, 7.5 within 5%
    got = np.quantile(x, [0.1, 0.25, 0.5, 0.75, 0.9])
    np.testing.assert_allclose(got, stats.size_q[0], rtol=0.02)
    assert x.min() >= 0.1 * stats.size_q[0, 0] * 0.999 and x.max() <= 10 * stats.size_q[0, -1] * 1.001
    assert stats.sizes(41 - 1, 5, rng).max() == 0  # the source without events
    # from the files of an export
    with open(tmp_path / "event_statistics.json", "w") as f:
        json.dump({"label": "x", "paths": [dict(record, path=2), record]}, f)
    with open(tmp_path / "export_summary.json", "w") as f:
        json.dump({"trials": [{"path": 1, "labeledPixels": 4000}, {"path": 1, "labeledPixels": 4200},
                              {"path": 2, "labeledPixels": 9000}]}, f)
    read = EventStats.from_json(tmp_path / "event_statistics.json", 1)
    assert read.width.size == 41 and abs(read.density - 41 / 4100) < 1e-9
    assert abs(EventStats.from_json(tmp_path / "event_statistics.json", 2).density - 41 / 9000) < 1e-9
    with pytest.raises(ValueError, match="path 3"):
        EventStats.from_json(tmp_path / "event_statistics.json", 3)
    (tmp_path / "export_summary.json").unlink()
    assert np.isnan(EventStats.from_json(tmp_path / "event_statistics.json", 1).density)


def test_draw_sources():
    """Sources sit on labeled tissue at the statistics' density, with their
    recording's widths, rates and sizes; a synchronous trial adds shared
    onsets; the sources render."""
    layout = moving_layout(n_frames=200)
    layout["attrs"]["n_cycles"] = 2600
    layout["attrs"]["total_lines"] = (2 + 2600) * 7
    model = simple_model()
    eng = FrameEngine(layout, (3, 17, 3, 21), upstream=model.reach)
    r0, r1, c0, c1 = eng.tissue_area()
    tissue = np.full((r1 - r0, c1 - c0), 0.02)
    tissue[:, : (c1 - c0) // 2] = 0.4  # the left half is labeled
    lab = labeled_pixels(tissue)
    assert lab[:, : (c1 - c0) // 2 - 1].all() and not lab[:, (c1 - c0) // 2 + 1:].any()
    stats = EventStats.from_record(stats_record(), labeled_pixels=41 / 0.05)  # one source per 20 labeled pixels
    line_s = 1e-3
    seconds = eng.n_cycles * eng.p * line_s  # 18 s
    rng = np.random.default_rng(2)
    cfg = EventConfig(density_factor=(1.0, 1.0), rate_factor=(1.0, 1.0), size_factor=(1.0, 1.0))
    counts, rates, sizes, widths = [], [], [], []
    for _ in range(30):
        act = draw_sources(eng, tissue, (r0, c0), stats, cfg, line_s, rng)
        counts.append(len(act["sources"]))
        pos = act["position"] - np.array([r0, c0])
        assert (pos[:, 1] < (c1 - c0) // 2 + 0.5).all()  # on the labeled half
        assert np.allclose(act["brightness"][pos[:, 1] < (c1 - c0) // 2 - 2], 0.4)
        ev = act["events"]
        assert act["shared"].size == 0 and ev[:, 1].min() >= -0.24 and ev[:, 1].max() <= seconds
        per = np.bincount(ev[:, 0].astype(int), minlength=counts[-1]) / (seconds + 0.24)
        rates.append(per)
        widths.append(act["width"])
        sizes.append(np.array([np.median(ev[ev[:, 0] == i, 2]) if (ev[:, 0] == i).any() else np.nan
                               for i in range(counts[-1])]))
    assert abs(np.mean(counts) / (0.05 * lab.sum()) - 1) < 0.15
    rates, sizes, widths = np.concatenate(rates), np.concatenate(sizes), np.concatenate(widths)
    big = widths == 1.3
    assert set(np.unique(widths)) <= {1.3, 1.4, 1.5}
    assert abs(rates[big].mean() / 2.0 - 1) < 0.1 and abs(rates[widths == 1.5].mean() / 0.5 - 1) < 0.15
    assert abs(np.nanmedian(sizes[big]) / 3.0 - 1) < 0.1 and abs(np.nanmedian(sizes[widths == 1.5]) / 1.0 - 1) < 0.15
    # a source: its footprint peaks at its centre with the tissue's brightness; its course holds its events
    i = int(np.argmax(act["width"] == 1.3))
    src = act["sources"][i]
    peak = np.unravel_index(np.argmax(src.footprint), src.footprint.shape)
    np.testing.assert_allclose(np.array(src.origin) + peak, act["position"][i], atol=0.51)
    assert abs(src.footprint.max() / act["brightness"][i] - 1) < 0.1
    mine = act["events"][act["events"][:, 0] == i]
    assert src.course.shape == (eng.n_cycles * eng.p,) and src.course.max() > 0.9 * mine[:, 2].max()
    out = render(eng, model, tissue[None], (r0, c0), sources=act["sources"], rng=rng)
    assert np.nanmax(out["activity"]) > 0 and np.nanmean(out["movie"]) > np.nanmean(out["quiet"])
    # the factors and the density where the statistics do not give one
    more = draw_sources(eng, tissue, (r0, c0), EventStats.from_record(stats_record()),
                        EventConfig(density=0.2, density_factor=(1.0, 1.0)), line_s, rng)
    assert abs(len(more["sources"]) / (0.2 * lab.sum()) - 1) < 0.3
    # where the sources sit: in proportion to the brightness, or anywhere on the labeled tissue alike
    two = np.full((r1 - r0, c1 - c0), 0.02)
    two[:, :6], two[:, 6:10] = 0.9, 0.3
    dense = EventStats.from_record(stats_record(), labeled_pixels=41 / 2.0)
    share = {}
    for power in (1.0, 0.0):
        act = draw_sources(eng, two, (r0, c0), dense, EventConfig(density_factor=(1.0, 1.0), brightness_power=power),
                           line_s, rng)
        col = act["position"][:, 1] - c0
        share[power] = (col < 5.5).sum() / max(((col > 5.5) & (col < 9.5)).sum(), 1)
    assert share[1.0] > 2.5 * share[0.0] and 0.9 < share[0.0] < 2.4  # 6 columns against 4: 4.5 and 1.5
    # a synchronous trial: shared onsets that a share of the sources joins
    sync = EventConfig(density_factor=(1.0, 1.0), rate_factor=(1.0, 1.0), sync_prob=1.0, sync_rate_hz=(1.0, 1.0),
                       sync_share=(0.8, 0.8), sync_jitter_s=0.001)
    act = draw_sources(eng, tissue, (r0, c0), stats, sync, line_s, rng)
    shared, ev = act["shared"], act["events"]
    assert abs(shared.size / (seconds + 0.24) - 1) < 0.5
    near = np.abs(ev[:, 1][:, None] - shared[None, :]).min(1) < 0.005
    joined = near.sum() / (shared.size * len(act["sources"]))
    assert 0.7 < joined < 1.0  # 0.8, plus the events that fall there by chance
    # sub-threshold small events: rate scales with sub_rate_factor and sizes sit in sub_size_scale * q10
    sub_cfg = EventConfig(density_factor=(1.0, 1.0), rate_factor=(1.0, 1.0), size_factor=(1.0, 1.0),
                          sub_rate_factor=(2.0, 2.0), sub_size_scale=(0.1, 0.25))
    sub_act = draw_sources(eng, tissue, (r0, c0), stats, sub_cfg, line_s, np.random.default_rng(19))
    base_act = draw_sources(eng, tissue, (r0, c0), stats, cfg, line_s, np.random.default_rng(19))
    assert sub_act["events"].shape[0] > 2.2 * base_act["events"].shape[0]
    assert np.quantile(sub_act["events"][:, 2], 0.25) < 0.5 * np.quantile(base_act["events"][:, 2], 0.25)
    # nothing to draw: no sources in the statistics, or no labeled tissue
    none = EventStats(np.zeros(0), np.zeros(0), np.zeros((0, 5)))
    assert draw_sources(eng, tissue, (r0, c0), none, cfg, line_s, rng)["sources"] == []
    flat = draw_sources(eng, np.full_like(tissue, 0.1), (r0, c0), stats, cfg, line_s, rng)
    assert flat["sources"] == [] and flat["events"].shape == (0, 3)


def test_labels_belong_to_the_whole_field():
    """A window inside bright tissue has no pixel above three times its own
    25th percentile; with the whole field's threshold it is labeled and gets
    sources at the recording's density. A source's events scale with the
    tissue at its centre, between pixels."""
    layout = moving_layout(n_frames=60)
    eng = FrameEngine(layout, (3, 17, 3, 21))
    r0, r1, c0, c1 = eng.tissue_area()
    field = np.full((60, 80), 0.02)  # the whole field: a bright band, not imaged in a corner
    field[20:40] = 0.5
    field[:5, :5] = np.nan
    limit = labeled_threshold(field)
    assert abs(limit - 0.06) < 1e-9
    # a pixel that was not imaged is not labeled, whatever its neighbours are; an image without values has none
    hole = np.full((9, 9), 0.5)
    hole[4, 4] = np.nan
    lab = labeled_pixels(hole, threshold=limit)
    assert not lab[4, 4] and lab.sum() == 80
    blank = np.full((6, 6), np.nan)
    assert np.isnan(labeled_threshold(blank)) and not labeled_pixels(blank).any()
    assert not labeled_pixels(blank, threshold=limit).any()
    assert labeled_pixels(np.nan_to_num(field)).sum() == labeled_pixels(np.nan_to_num(field), threshold=limit).sum()
    window = np.full((r1 - r0, c1 - c0), 0.5)  # a window wholly inside the band
    assert not labeled_pixels(window).any() and labeled_pixels(window, threshold=limit).all()
    stats = EventStats.from_record(stats_record(), labeled_pixels=41 / 0.05)
    cfg = EventConfig(density_factor=(1.0, 1.0))
    rng = np.random.default_rng(4)
    assert draw_sources(eng, window, (r0, c0), stats, cfg, 1e-3, rng)["sources"] == []
    mask = labeled_pixels(window, threshold=limit)
    counts = [len(draw_sources(eng, window, (r0, c0), stats, cfg, 1e-3, rng, labeled=mask)["sources"])
              for _ in range(20)]
    assert abs(np.mean(counts) / (0.05 * window.size) - 1) < 0.2
    with pytest.raises(ValueError, match="labeled mask"):
        draw_sources(eng, window, (r0, c0), stats, cfg, 1e-3, rng, labeled=np.ones((2, 2), bool))
    # brightness at the centre: a ramp, where the 3 x 3 mean at the rounded pixel would differ
    ramp = np.tile(np.linspace(0.1, 1.0, c1 - c0), (r1 - r0, 1))
    act = draw_sources(eng, ramp, (r0, c0), stats, cfg, 1e-3, rng, labeled=np.ones(ramp.shape, bool))
    x = act["position"][:, 1] - c0
    inside = (x > 0) & (x < c1 - c0 - 1)
    step = 0.9 / (c1 - c0 - 1)
    np.testing.assert_allclose(act["brightness"][inside], 0.1 + step * x[inside], rtol=1e-9)
    assert inside.sum() > 5 and act["brightness"].min() >= 0.1 - 1e-12


def test_bright_object():
    """A bright object has its peak in the range asked for, holds the point given and leaves the rest of the field."""
    cfg = SceneConfig(bright_prob=1.0, bright_peak=(50.0, 200.0), bright_px=(6.0, 8.0))
    peaks, at_point = [], []
    for seed in range(40):
        image = bright_object((90, 120), (40, 60), 0.02, cfg, np.random.default_rng(seed))
        assert image.shape == (90, 120) and image.dtype == np.float32 and image.min() == 0
        peaks.append(image.max() / 0.02)
        at_point.append(image[40, 60] / image.max())
        rows, cols = np.nonzero(image > 0.05 * image.max())
        assert np.hypot(rows - 40, cols - 60).max() < 2 * 8 + 3 * 5 + 2  # its far side and the rim's blur
        assert image[0, 0] == 0 and (image == 0).mean() > 0.5
    assert 49 < min(peaks) < 70 and 150 < max(peaks) < 201  # log-uniform over the range
    assert min(at_point) > 0.05
    again = bright_object((90, 120), (40, 60), 0.02, cfg, np.random.default_rng(0))
    np.testing.assert_array_equal(again, bright_object((90, 120), (40, 60), 0.02, cfg, np.random.default_rng(0)))


def test_brightness_changes():
    """The laser changes the whole field, blood in blotches by steps, the laser's line a band of rows; none by default."""
    shape, n, hz = (80, 100), 1600, 80.0
    assert not brightness_changes(shape, n, hz, SceneConfig(), np.random.default_rng(0))
    laser = [brightness_changes(shape, n, hz, SceneConfig(laser_sd=0.01), np.random.default_rng(k))[0] for k in range(30)]
    assert all(im is None and c.shape == (n,) for im, c in laser) and 0.001 < np.mean([c.std() for _, c in laser]) < 0.02
    for k in range(5):
        (im, c), = brightness_changes(shape, n, hz, SceneConfig(blood_prob=1.0), np.random.default_rng(k))
        assert im.shape == shape and abs(c.mean()) < 1e-9 and 0.01 < np.ptp(c) < 0.7 and im.min() >= -1 and im.max() <= 3
        assert np.abs(np.diff(c)).max() < 0.2 / (1.0 / 6 * 4 * hz) * 1.5 * 3  # no jumps: a second at least
        (im, c), = brightness_changes(shape, n, hz, SceneConfig(rows_prob=1.0), np.random.default_rng(k))
        assert np.ptp(im, axis=1).max() == 0 and np.ptp(im[:, 0]) > 0.3


def test_growing_spots():
    """Small structures on bright pixels change for good, a third of them down; a scene has them only when asked for."""
    tissue = np.full((80, 100), 0.1)
    tissue[10:70, 20:85] = 1.0
    n, hz, cfg, signs = 1600, 80.0, SceneConfig(growth_prob=1.0), []
    for k in range(12):
        spots = growing_spots(tissue, n, hz, cfg, np.random.default_rng(k))
        assert 1 <= len(spots) <= 4
        for im, c in spots:
            assert im.shape == tissue.shape and im.dtype == np.float32 and -0.7 <= im.min() and im.max() <= 1
            assert not im[:2].any() and not im[:, 93:].any() and abs(c.mean()) < 1e-9 and np.all(np.diff(c) >= 0)
            assert np.ptp(c) <= 1 and np.diff(c).max() < 6 / (1.0 * hz)  # a second at least
            signs += [im.max() > 0.04, im.min() < -0.04]
    assert 0.5 < np.mean(signs) <= 1
    seen = np.zeros(tissue.shape, bool)
    seen[30:40, 5:60] = True  # a small part is imaged: there, on its brighter pixels, and nowhere else
    for im, _ in growing_spots(tissue, n, hz, cfg, np.random.default_rng(0), seen):
        r, c = np.nonzero(np.abs(im) == np.abs(im).max())
        assert im.any() and seen[r, c].all() and (c >= 20).all() and not im[:22].any() and not im[48:].any()
    eng = FrameEngine(moving_layout(n_frames=200), (3, 17, 3, 21), upstream=0)
    r0, r1, c0, c1 = eng.tissue_area()
    small, still = np.full((r1 - r0, c1 - c0), 0.4), dict(bleach=0.0, global_sd=0.0, field_sd=0.0, fast_global_sd=0.0, fast_field_sd=0.0)
    plain, grown = (draw_scene(eng, small, SceneConfig(**still, growth_prob=p), 80.0, np.random.default_rng(4)) for p in (0.0, 1.0))
    more = len(grown["images"]) - len(plain["images"])
    assert 1 <= more <= 4 and len(grown["courses"]) == len(grown["images"]) and len(grown["drift"]) == len(plain["drift"]) + more
    np.testing.assert_array_equal(grown["residual"], plain["residual"])  # the other draws are the same


def test_depth_steps():
    """At the shared onsets the tissue moves and comes back within seconds."""
    z = depth_steps(np.array([3.0]), 0.1, 800, 80.0, 0.0, SceneConfig(), np.random.default_rng(1))
    assert not z[:230].any() and 0.02 < np.abs(z).max() < 0.4 and abs(z[-1]) < 0.02 * np.abs(z).max()
    assert not depth_steps(np.zeros(0), 0.1, 100, 80.0, 0.0, SceneConfig(), np.random.default_rng(1)).any()


def test_a_scene_with_depth_and_brightness():
    """The drift that the truth takes holds what the images and courses add; without the options the scene is the old."""
    layout = moving_layout(n_frames=200)
    eng = FrameEngine(layout, (3, 17, 3, 21), upstream=0)
    r0, r1, c0, c1 = eng.tissue_area()
    tissue = np.full((r1 - r0, c1 - c0), 0.4)
    n = eng._all_lines.size
    still = SceneConfig(bleach=0.0, global_sd=0.0, field_sd=0.0, fast_global_sd=0.0, fast_field_sd=0.0)
    rel, z = 0.3 * np.random.default_rng(0).standard_normal(tissue.shape), np.sin(np.arange(n) / 9.0)
    plain = draw_scene(eng, tissue, still, 80.0, np.random.default_rng(4))
    deep = draw_scene(eng, tissue, still, 80.0, np.random.default_rng(4), None, (rel, z))
    assert len(deep["images"]) == len(plain["images"]) + 1 and len(deep["courses"]) == len(deep["images"])
    np.testing.assert_allclose(deep["images"][-1], tissue * rel, rtol=1e-5)
    np.testing.assert_allclose(deep["drift"][-1], z)
    np.testing.assert_array_equal(deep["residual"], plain["residual"])  # the other draws are the same


def test_up_states_and_spread_onsets():
    """Up-states: many events per second while they last, few between them; onsets with a spread."""
    layout = moving_layout(n_frames=200)
    layout["attrs"]["n_cycles"] = 2600
    layout["attrs"]["total_lines"] = (2 + 2600) * 7
    eng = FrameEngine(layout, (3, 17, 3, 21), upstream=0)
    r0, r1, c0, c1 = eng.tissue_area()
    tissue = np.full((r1 - r0, c1 - c0), 0.4)
    stats = EventStats.from_record(stats_record(), labeled_pixels=41 / 0.05)
    quiet = dict(sync_prob=1.0, sync_share=(1.0, 1.0), rate_factor=(1e-3, 1.001e-3))
    lab = np.ones(tissue.shape, bool)
    act = draw_sources(eng, tissue, (r0, c0), stats, EventConfig(**quiet, upstate_prob=1.0, upstate_hz=(0.3, 0.31),
                       upstate_s=(0.4, 0.41), upstate_rate_hz=(20.0, 20.1)), 1e-3, np.random.default_rng(3), labeled=lab)
    n, on = len(act["sources"]), act["events"][:, 1]
    since = on[:, None] - act["shared"][None]
    inside = ((since >= 0) & (since <= 0.41)).any(1)
    assert n > 5 and inside.mean() > 0.95
    assert len(on) / n / len(act["shared"]) == pytest.approx(20 * 0.405, rel=0.25)
    for spread in (0.003, 0.04):
        act = draw_sources(eng, tissue, (r0, c0), stats, EventConfig(**quiet, sync_rate_hz=(0.3, 0.31), sync_spread_s=(
            spread, spread * 1.001)), 1e-3, np.random.default_rng(3), labeled=lab)
        d = act["events"][:, 1][:, None] - act["shared"][None]
        assert np.std(d[np.arange(len(d)), np.abs(d).argmin(1)]) == pytest.approx(spread, rel=0.25)


def test_diffuse_part():
    """The brightening around a source falls with the distance and ends; that of the field follows the sources' mean;
    both are shares of the light where the sample looks, and render adds them to the activity."""
    cfg = DiffuseConfig(near=(0.3, 0.3), near_px=(4.0, 4.0), far=(0.1, 0.1))
    layout = moving_layout()
    eng, model = FrameEngine(layout, (3, 17, 3, 21), upstream=0), simple_model()
    r0, r1, c0, c1 = eng.tissue_area()
    size, n_lines = (r1 - r0, c1 - c0), eng.n_cycles * eng.p
    assert diffuse_part(size, (r0, c0), np.zeros((0, 2)), np.zeros((0, 50)), cfg, np.random.default_rng(0)) is None
    course = np.zeros((2, n_lines), np.float32)
    course[0, n_lines // 2:], course[1, 3 * n_lines // 4:] = 1.0, 9.0
    centres = np.array([[8.0, 9.0], [60.0, 70.0]])  # the second is outside
    part = diffuse_part(size, (r0, c0), centres, course, cfg, np.random.default_rng(0))
    assert part._shape(np.array([0.0, 4.0, 8.0, 10.0])) == pytest.approx([0.3, 0.3 * np.exp(-1), 0.02, 0], rel=0.25)
    assert part.courses.max() == cfg.limit  # no source counts more
    assert 0.02 < part.far.mean() < 0.2 and part.far.min() > 0
    # against the images themselves: the patch around the source and the field, each times its course
    motion = eng.line_motion()
    image = np.random.default_rng(1).uniform(0.5, 1.5, size).astype(np.float32)
    got = part.of(eng, eng.tissue_series(image[None], (r0, c0), None, motion), motion)
    d = np.hypot(np.arange(r0, r1)[:, None] - 8.0, np.arange(c0, c1)[None] - 9.0)
    want = eng.tissue_series(np.stack([part._shape(d) * image, part.far * image]), (r0, c0),
                             [part.courses[0], part.courses.mean(0)], motion)
    assert np.abs(got - want).max() < 0.1 * want.max() and np.corrcoef(got.ravel(), want.ravel())[0, 1] > 0.995
    assert got.sum() == pytest.approx(want.sum(), rel=0.02)
    # a field-wide part that is steep across the field moves with the tissue
    part.near, part.far = 0.0, np.linspace(0.0, 0.2, size[1], dtype=np.float32)[None].repeat(size[0], 0)
    flat = np.ones(size, np.float32)
    got = part.of(eng, eng.tissue_series(flat[None], (r0, c0), None, motion), motion)
    want = eng.tissue_series(part.far[None], (r0, c0), [part.courses.mean(0)], motion)
    np.testing.assert_allclose(got, want, atol=1e-5 * want.max())
    assert np.ptp(motion, 0).max() > 0.5
    # one source that does not change, the whole field
    flat, only = np.full(size, 0.4, np.float32), DiffuseConfig(near=(0.0, 0.0), far=(0.1, 0.1))
    part = diffuse_part(size, (r0, c0), centres[:1], np.ones((1, n_lines)), only, np.random.default_rng(0))
    part.far[:] = 0.1
    got = render(eng, model, flat[None], (r0, c0), rng=np.random.default_rng(0), diffuse=part)
    quiet = render(eng, model, flat[None], (r0, c0), rng=np.random.default_rng(0))
    ok = np.isfinite(got["activity"]) & np.isfinite(quiet["truth"])
    np.testing.assert_allclose(got["activity"][ok] / quiet["truth"][ok], 0.1, rtol=0.02)
    np.testing.assert_allclose(got["truth"][ok], quiet["truth"][ok])
