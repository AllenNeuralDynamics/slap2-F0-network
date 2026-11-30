"""Virtual trials from raw samples: the scene every sample sees, and the four movies."""

import numpy as np
import pytest

from slap2_f0.rawsim import FrameEngine, PhotonModel
from slap2_f0.virtual import SceneConfig, Source, draw_scene, event_course, render, tissue_rate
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
    cfg = SceneConfig(motion_sd_px=(0.2, 0.4))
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
    still = draw_scene(eng, tissue, SceneConfig(), 80.0, rng)
    assert still["residual"] is None
