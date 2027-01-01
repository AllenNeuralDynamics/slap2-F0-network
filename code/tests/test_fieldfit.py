"""The changes that a field's pixels share, taken out before the network (``fieldfit``, ``ModelConfig.field_fit``)."""

from dataclasses import asdict, replace

import h5py
import numpy as np
import pytest
import torch
from scipy import ndimage

from slap2_f0 import fieldfit as ff
from slap2_f0 import sharedchange as sc
from slap2_f0.model import ModelConfig, SlabBlindSpotNet, fit_inputs, make_inputs
from test_sharedchange import with_images

R, C, T = 72, 84, 480
NET = dict(gap=2, width=8, temporal_dilations=[1, 1], spatial_dilations=[1, 1], window_reach=5, stats_width=4, svd_features=True,
           field_fit=True, others_maps=True, full_res_blocks=1, mask_branch_inputs=True)


def field(seed=0, noise=True, level=40.0):
    """A field that changes with depth (fast), shifts, and changes in brightness (all over, and more on one side):
    movie, maps, mean image, and the changes as fractions: motion, slow, that of single frames."""
    g = np.random.default_rng(seed)
    smooth = lambda s: ndimage.gaussian_filter(g.standard_normal((R, C)), s)  # noqa: E731
    m, d = smooth(2.0), smooth(3.0)
    mean = level * np.exp(0.7 * m / m.std())
    mean[:, :4] = np.nan
    rel = np.where(np.isfinite(mean), 0.2 * d / d.std(), np.nan)
    maps = {"var_ph": mean * 0.5, "fast_skew_rel": g.normal(0, 0.05, (R, C)), "others_fast_skew_rel": g.normal(0, 0.05, (R, C)),
            "depth_rel": rel, "sync_rel": np.full((R, C), np.nan)}
    images = sc.basis_images(mean, None)
    z, dy = 0.3 * g.standard_normal(T), ndimage.gaussian_filter1d(g.standard_normal(T), 3) * 0.4
    motion = z[:, None, None] * rel + dy[:, None, None] * images[-3] / mean
    t, x = np.arange(T), np.linspace(-1, 1, C)
    slow = np.broadcast_to((0.06 * np.sin(t / 100))[:, None, None] + (0.08 * np.cos(t / 130))[:, None, None] * x, (T, R, C))
    quick = 0.1 * (t % 40 == 7)
    movie = mean * (1 + motion + slow + quick[:, None, None])
    if noise:
        movie = movie + g.standard_normal(movie.shape) * np.sqrt(maps["var_ph"])
    return movie.astype(np.float32), maps, mean, motion, slow, quick


@pytest.fixture(scope="module")
def made():
    movie, maps, mean, motion, slow, quick = field()
    fit = ff.FieldFit(maps, mean)
    sums = fit.sums(movie)
    return dict(movie=movie, maps=maps, mean=mean, motion=motion, slow=slow, quick=quick, fit=fit, sums=sums, change=fit.solve(sums))


def keep_gates(monkeypatch, gates):
    """Every later fit has the gates of the first one (two calls where it has the image of synchronous activity)."""
    def first(x, y, w, *bands, of=ff._gates):
        got = [g for g in gates if g[0].shape[0] == x.shape[1]]
        if not got:
            gates.append(of(x, y, w, *bands))
        return (got or gates[-1:])[0]
    monkeypatch.setattr(ff, "_gates", first)


def share(got, want, w):
    """How much of ``want`` is in ``got``, both without their means over the trial."""
    a, b = got - got.mean(0), want - want.mean(0)
    return (w * a * b).sum() / (w * b * b).sum()


def test_the_parts_go_where_they_belong(made):
    """Motion, slow brightness (all over and on one side) and the brightness of single frames are told apart."""
    r, c = np.nonzero(np.isfinite(made["mean"]))
    motion, slow = made["change"].pixels(r, c, 0, T)
    w = made["mean"][r, c]
    assert share(motion, made["motion"][:, r, c], w) > 0.9 and share(slow, made["slow"][:, r, c], w) > 0.8
    for got, other in ((motion, made["slow"]), (slow, made["motion"])):
        left = other[:, r, c]
        size = np.sqrt((w * (got - got.mean(0)) ** 2).sum() / (w * (left - left.mean(0)) ** 2).sum())
        assert abs(share(got, left, w)) < 0.05 * max(size, 1)
    np.testing.assert_allclose(share(made["change"].fast[:, None], made["quick"][:, None], 1.0), 1, atol=0.1)
    at = made["quick"] > 0
    assert abs(slow[at].mean() - slow[np.roll(at, 1)].mean()) < 5e-3  # it is not in the fit
    # what is left is noise
    left = made["movie"][:, r, c] / made["change"].factor(r, c, 0, T) / made["mean"][r, c]
    left = left[made["quick"] == 0]
    before = (made["movie"][:, r, c] / made["mean"][r, c])[made["quick"] == 0]
    noise = 0.5 / made["mean"][r, c]
    assert np.mean(left.var(0) / noise) < 1.15 < 1.5 < np.mean(before.var(0) / noise)


def test_a_pixels_own_values_do_not_enter_its_fit(made, monkeypatch):
    """Neither its values nor those within MARGIN px, at all frames; those farther away do."""
    fit, movie = made["fit"], made["movie"].copy()
    r, c = 33, 40
    k = ff.MARGIN
    movie[:, r - k:r + k + 1, c - k:c + k + 1] *= np.linspace(0.85, 1.15, T)[:, None, None].astype(np.float32)
    movie[50:60, r - 1:r + 2, c - 1:c + 2] *= 3
    sums = fit.sums(movie)
    a, b = made["change"], fit.solve(sums)
    at = (np.array([r]), np.array([c]), 0, T)
    own = max(np.abs(p - q).max() for p, q in zip(a.pixels(*at), b.pixels(*at)))
    far = (np.array([r + 20]), np.array([c]), 0, T)
    other = max(np.abs(p - q).max() for p, q in zip(a.pixels(*far), b.pixels(*far)))
    assert own < other and own < 4e-3, (own, other)  # what is left goes through the gates, one for the field
    j = fit.tile[r, c]
    near, whole = sums.near[j] - made["sums"].near[j], sums.half.sum(0) - made["sums"].half.sum(0)
    np.testing.assert_allclose(near, whole, atol=1e-4 * np.abs(whole).max())  # the sums without the tile are the same
    gates = []
    keep_gates(monkeypatch, gates)
    a, b = fit.solve(made["sums"]), fit.solve(sums)
    assert max(np.abs(p - q).max() for p, q in zip(a.pixels(*at), b.pixels(*at))) < 1e-5
    assert max(np.abs(p - q).max() for p, q in zip(a.pixels(*far), b.pixels(*far))) > 1e-3


def test_one_value_hardly_reaches_its_neighbours(made):
    """The network reads other pixels' fits some frames away: a pixel's value in one frame changes them by less than a
    thousandth of its own change (more only where a bin comes to lie on the other side of the slow level)."""
    fit, movie = made["fit"], made["movie"].copy()
    y, x = np.unravel_index(fit.px[len(fit.px) // 2], fit.shape)
    movie[240, y, x] += made["mean"][y, x]
    r, c = np.nonzero(fit.valid)
    moved = np.abs(fit.solve(fit.sums(movie)).factor(r, c, 0, T) - made["change"].factor(r, c, 0, T))
    moved = moved[np.abs(np.arange(T) - 240) >= 9]
    assert np.sqrt((moved ** 2).mean()) < 1e-3 and moved.max() < 1e-2


def test_a_ring_with_all_its_data(made):
    """Pixels that are missing elsewhere do not change what the fit takes out around a cell that has all its data."""
    fit, movie = made["fit"], made["movie"].copy()
    movie[100:300, :, 60:] = np.nan
    r, c = (v.ravel() for v in np.mgrid[20:50, 6:20])
    a, b = (ch.pixels(r, c, 130, 270)[1] for ch in (made["change"], fit.solve(fit.sums(movie))))
    assert np.abs((a - a.mean(0)) - (b - b.mean(0))).max() < 0.02


def test_the_level_below_shared_activity():
    """The slow level follows a change of the light, up or down, and stays below up-states that the field shares."""
    t = np.arange(900) / 10  # bins of 8 frames, 10 per second
    light = 0.1 / (1 + np.exp(-(t - 30) / 1.5)) - 0.15 / (1 + np.exp(-(t - 60) / 1.5))
    waves = 0.12 * (np.sin(2 * np.pi * 0.7 * t) > 0.2)
    noise = np.random.default_rng(0).normal(0, 0.004, t.size)
    sd, one, mid = ff.SLOW / ff.BIN, np.ones(t.size), slice(30, -30)
    level = lambda x, **k: (lambda v: v - v[mid].mean())(ff.lower_level(x[None], one, sd, **k)[0][0])  # noqa: E731
    want = light - light[mid].mean()
    for x in (light + noise, light + noise + waves):
        assert np.abs(level(x) - want)[mid].max() < 0.025 and np.corrcoef(level(x)[mid], want[mid])[0, 1] > 0.98
    wave = np.sin(2 * np.pi * 0.7 * t)[mid]
    assert abs((level(light + noise + waves)[mid] - level(light + noise)[mid]) @ wave) / abs(waves[mid] @ wave) < 0.03
    asleep = np.where((t > 40) & (t < 55), waves, 0)  # up-states for a while: their mean of 5% is not followed
    rise = lambda **k: np.ptp((level(light + asleep, **k) - level(light, **k))[mid])  # noqa: E731
    assert rise() < 0.55 * rise(low=0.5)
    np.testing.assert_allclose(ff.lower_level(light[None], one, sd, 0.5)[0], ff.slowly(light[None], one, sd))


def test_frames_that_lack_pixels(made, monkeypatch):
    """A frame's fit comes from the pixels that have data in it: what a tile's own pixels hold there does not enter by way
    of the missing ones, and with none left beyond the tile there is no fit."""
    fit, movie = made["fit"], made["movie"].copy()
    r, c = 33, 40
    j = fit.tile[r, c]
    a, b = fit.corner[j]
    own = (slice(a, a + ff.TILE), slice(b, b + ff.TILE))
    movie[150:220, :, 50:] = np.nan  # more than a third of the field
    movie[180:200, 30:36, 38:42] = np.nan  # some of the tile's own
    other = movie.copy()
    other[(slice(None),) + own] *= np.linspace(0.6, 1.4, T)[:, None, None].astype(np.float32)
    gates = []
    keep_gates(monkeypatch, gates)
    p, q = fit.solve(fit.sums(movie)), fit.solve(fit.sums(other))
    size = np.abs(p.course[j]).max()
    np.testing.assert_allclose(q.course[j], p.course[j], atol=1e-4 * size)
    assert np.abs(q.course - p.course).max() > 0.01 * size
    # the pixels that are there tell the same courses as the whole field
    for k in (0, 1):
        x, y = (v.course[j, 160:210, k] - v.course[j, 160:210, k].mean() for v in (p, made["change"]))
        assert np.corrcoef(x, y)[0, 1] > (0.9 if k else 0.8)
    # quiet pixels in one tile alone
    alone = np.ones((R, C), bool)
    alone[own] = False
    fit = ff.FieldFit(made["maps"], made["mean"], exclude=alone)
    movie[170:175, a:a + 3] = np.nan
    gone = fit.solve(fit.sums(np.where(alone, made["movie"], movie)))
    assert np.abs(gone.course[j]).max() < 1e-3 < 0.01 < np.abs(gone.course).max()


def active(made, lasting=True, seed=3):
    """The field with synchronous activity: how far each pixel follows it (``sync_rel``), and its course, which lasts for
    2 s now and then (or comes in bursts)."""
    g = np.random.default_rng(seed)
    a = ndimage.gaussian_filter(g.standard_normal((R, C)), 1.2)
    loading = np.clip(0.4 + 0.2 * a / a.std(), 0, None)
    t = np.arange(T)
    course = 0.2 * (ndimage.gaussian_filter1d(((t % 240) < 150).astype(float), 8) if lasting else (t % 40 == 7))
    return loading, course, {**made["maps"], "sync_rel": np.where(np.isfinite(made["mean"]), loading, np.nan)}


def test_synchronous_activity_is_not_light(made):
    """Activity that lasts for seconds passes for light where the fit has no image of it; with it, it is found, does not
    enter the baseline, and the light is followed as before, also light that changes in one part of the field."""
    loading, course, maps = active(made)
    mean, r, c = made["mean"], *np.nonzero(np.isfinite(made["mean"]))
    w, both = mean[r, c], made["movie"] + (mean * loading * course[:, None, None]).astype(np.float32)
    took, light = {}, {}
    for name, m in (("without", made["maps"]), ("with", maps)):
        fit = ff.FieldFit(m, mean)
        quiet, loud = (fit.solve(fit.sums(x)) for x in (made["movie"], both))
        a, b = (ch.pixels(r, c, 0, T)[1] for ch in (quiet, loud))
        took[name] = share(b - a, loading[r, c] * course[:, None], w)
        light[name] = [share(v, made["slow"][:, r, c], w) for v in (a, b)]
    assert took["without"] > 0.25 and abs(took["with"]) < 0.05, took
    np.testing.assert_allclose(light["with"][0], light["without"][0], atol=0.03)
    assert light["with"][1] > 0.8, light
    got = loud.courses()["synchrony"]
    assert np.corrcoef(got, course)[0, 1] > 0.95 and abs(np.polyfit(course, got, 1)[0] - 1) < 0.15
    motion = loud.pixels(r, c, 0, T)[0]
    assert abs(share(motion, loading[r, c] * course[:, None], w)) < 0.05 and loud.gate[1, ff.SYNC] > 0.8
    # a band of rows that brightens where the loading is high is light
    rows = np.exp(-0.5 * ((np.arange(R) - 40) / 15.0) ** 2)
    up = {**maps, "sync_rel": maps["sync_rel"] * (0.5 + rows[:, None])}
    band = (0.1 * np.sin(np.arange(T) / 60))[:, None] * rows[r]
    x = made["movie"].copy()
    x[:, r, c] *= 1 + band.astype(np.float32)
    got = []
    for m in (made["maps"], up):
        fit = ff.FieldFit(m, mean)
        got.append(share(fit.solve(fit.sums(x)).pixels(r, c, 0, T)[1] - fit.solve(fit.sums(made["movie"])).pixels(r, c, 0, T)[1], band, w))
    assert got[1] > 0.5 and got[1] > got[0] - 0.1, got  # 0.19 less if the whole map gave the course


def test_a_map_that_tells_nothing_is_not_there(made):
    """A map without a value, or the same everywhere: the fit is the one without it, to the last bit."""
    for v in (np.nan, 0.5):
        fit = ff.FieldFit({**made["maps"], "sync_rel": np.where(np.isfinite(made["mean"]), v, np.nan)}, made["mean"])
        got = fit.solve(fit.sums(made["movie"]))
        np.testing.assert_array_equal(got.course[:, :, :ff.SYNC], made["change"].course[:, :, :ff.SYNC])
        np.testing.assert_array_equal(got.near, made["change"].near)
        assert not got.course[:, :, ff.SYNC].any()


def test_the_blind_spot_with_synchronous_activity(made, monkeypatch):
    """With the image of synchronous activity too, a tile's own pixels do not enter its fit, also where pixels are
    missing; and frames that lack pixels tell the same course."""
    loading, course, maps = active(made)
    fit = ff.FieldFit(maps, made["mean"])
    movie = made["movie"] + (made["mean"] * loading * course[:, None, None]).astype(np.float32)
    whole = fit.solve(fit.sums(movie))
    movie[120:200, :, 50:] = np.nan
    movie[160:180, 30:36, 38:42] = np.nan
    j = fit.tile[33, 40]
    a, b = fit.corner[j]
    other = movie.copy()
    other[:, a:a + ff.TILE, b:b + ff.TILE] *= np.linspace(0.6, 1.4, T)[:, None, None].astype(np.float32)
    keep_gates(monkeypatch, [])
    p, q = fit.solve(fit.sums(movie)), fit.solve(fit.sums(other))
    size = np.abs(p.course[j]).max()
    np.testing.assert_allclose(q.course[j], p.course[j], atol=1e-4 * size)
    assert np.abs(q.course - p.course).max() > 0.01 * size
    x, y = (v.course[j, 120:200, ff.SYNC] for v in (p, whole))
    assert np.corrcoef(x, y)[0, 1] > 0.95 and abs(x.mean() - y.mean()) < 0.1 * np.ptp(y)


def test_halves_that_lack_different_pixels_still_agree(made):
    """The courses of the field's halves are those of all their pixels where one half lacks many and the other none, so
    the motion is trusted, and followed, as before."""
    fit, movie = made["fit"], made["movie"].copy()
    r, c = np.unravel_index(fit.px, fit.shape)
    gone = np.zeros((R, C), bool)
    gone[r, c] = ((r // ff.TILE + c // ff.TILE) % 2 == 0) & (r < 40)
    lack = np.arange(T) % 3 == 0
    movie[np.ix_(lack, *(np.arange(n) for n in (R, C)))] = np.where(gone, np.nan, movie[lack])
    got, want = fit.solve(fit.sums(movie)), made["change"]
    for a, b in zip(got.halves, want.halves):
        for i in (1, 2):  # depth, shift
            assert np.corrcoef(a[lack, i], b[lack, i])[0, 1] > 0.9
            assert np.polyfit(b[lack, i], a[lack, i], 1)[0] == pytest.approx(1, abs=0.1)
    assert np.abs(got.gate[:, 1:3] - want.gate[:, 1:3]).max() < 0.05
    rows, cols = np.nonzero(np.isfinite(made["mean"]))
    w = made["mean"][rows, cols]
    assert share(got.pixels(rows, cols, 0, T)[0], made["motion"][:, rows, cols], w) > 0.9


def test_motion_stays_out_of_the_slow_brightness_beside_a_gap():
    """Where the pixels that get darker with depth have no data for a while, those around them, which get brighter, do not
    pass for light: the motion is taken out of the brightness around a pixel with the images of the pixels that are seen."""
    g = np.random.default_rng(3)
    mean = 40 * np.exp(0.3 * ndimage.gaussian_filter(g.standard_normal((R, C)), 2.0) * 7)
    rel = np.where((np.arange(R)[:, None] // 3 + np.arange(C) // 3) % 2, 0.2, -0.2)
    maps = {"var_ph": mean * 0.5, **{k: g.normal(0, 0.05, (R, C)) for k in ("fast_skew_rel", "others_fast_skew_rel")},
            "depth_rel": rel, "sync_rel": np.full((R, C), np.nan)}
    z = np.sin(np.arange(T) / 50)
    movie = (mean * (1 + z[:, None, None] * rel)).astype(np.float32)
    fit = ff.FieldFit(maps, mean)
    at = (np.repeat(np.arange(24, 48), 24), np.tile(np.arange(30, 54), 24), 0, T)
    whole = fit.solve(fit.sums(movie)).pixels(*at)
    gap = np.zeros((R, C), bool)
    gap[20:52, 26:58] = rel[20:52, 26:58] < 0
    movie[150:330, gap] = np.nan
    motion, slow = fit.solve(fit.sums(movie)).pixels(*at)
    assert np.abs(motion - whole[0]).max() < 0.02 and np.abs(whole[0]).max() > 0.15
    assert np.abs(slow).max() < 0.015, np.abs(slow).max()


def test_blocks_of_frames_and_pixels(made):
    """The sums added up from blocks of frames, or given pixel by pixel, are those of the whole movie; frames to skip
    are as frames without data."""
    fit, movie = made["fit"], made["movie"].copy()
    movie[100:130] = np.nan
    movie[200:210, :30] = np.nan
    want = fit.solve(fit.sums(movie, T))
    skip = np.zeros(T, bool)
    skip[100:130] = True
    s = fit.summing(T, skip)
    filled = movie.copy()
    filled[100:130] = 7
    for a in (0, 40, 41, 300):
        s.add(a, filled[a:{0: 40, 40: 41, 41: 300, 300: T}[a]])
    x = movie.reshape(T, -1)[:, fit.px].T
    (p,) = fit.sums_of_pixels(((slice(a, a + 700), x[a:a + 700]) for a in range(0, len(x), 700)), T)
    for got in (fit.solve(s), fit.solve(p)):
        np.testing.assert_allclose(got.course, want.course, atol=2e-3 * np.abs(want.course).max())
        np.testing.assert_allclose(got.near, want.near, atol=1e-5)
        np.testing.assert_allclose(got.fast, want.fast, atol=1e-5)
    assert not want.course[:, 100:130, 1:].any() and want.course[:, 200:210, 1].any() and np.isfinite(want.course).all()
    r, c = np.nonzero(fit.valid)
    np.testing.assert_allclose(want.pixels(r, c, 0, 90)[0], made["change"].pixels(r, c, 0, 90)[0], atol=0.03)


def test_windows_pixels_and_files(made, tmp_path):
    """A window holds the values of its pixels, 0 beyond the field and the trial, also from a file; dividing takes the
    factor out."""
    ch = made["change"]
    r, c = np.nonzero(ch.fit.valid)
    whole = np.zeros((2, T, R, C), np.float32)
    whole[:, :, r, c] = ch.pixels(r, c, 0, T)
    w = ch.window((-5, 20, 60, 90), -10, 50)
    assert set(w) == set(ff.FIELDS) and w["fit_motion"].shape == (50, 25, 30)
    for k, a in zip(ff.FIELDS, whole):
        assert not w[k][:10].any() and not w[k][:, :5].any() and not w[k][:, :, C - 60:].any()
        np.testing.assert_allclose(w[k][10:, 5:, :C - 60], a[:40, :20, 60:], atol=1e-6)
    end = ch.window((10, 20, 10, 20), T - 5, 20)["fit_slow"]
    assert end[:5].any() and not end[5:].any()
    ch.save(tmp_path / "f.npz")
    back = ff.Change.load(tmp_path / "f.npz")
    for k, a in back.window((3, 40, 30, 70), 100, 64, np.float16).items():
        assert a.dtype == np.float16
        np.testing.assert_allclose(a, ch.window((3, 40, 30, 70), 100, 64)[k], atol=2e-3)
    movie = made["movie"].copy()
    ch.divide(movie)
    np.testing.assert_allclose(movie[:, r, c] * ch.factor(r, c, 0, T), made["movie"][:, r, c], rtol=1e-5)
    assert ff.factor(np.float32(-0.9), np.float32(0)) == 0.5 and ff.factor(torch.tensor(3.0), torch.tensor(0.0)) == 2


def test_fields_that_tell_nothing(made):
    """Without quiet pixels, with too few frames or without data there is no change; without an image of depth, none
    with depth."""
    none = ff.FieldFit(made["maps"], made["mean"], np.ones((R, C), bool))
    for ch in (none.solve(none.sums(made["movie"])), made["fit"].solve(made["fit"].sums(made["movie"][:10])),
               made["fit"].solve(made["fit"].sums(np.full_like(made["movie"], np.nan)))):
        w = ch.window((0, 30, 0, 30), 0, 10)
        assert not any(v.any() for v in w.values()) and np.isfinite(ch.course).all()
    alone = made["fit"].solve(made["sums"], others=False)
    missing = ff.FieldFit({**made["maps"], "depth_rel": np.full((R, C), np.nan)}, made["mean"])
    without = missing.solve(missing.sums(made["movie"]))
    np.testing.assert_allclose(alone.course, without.course, atol=1e-5 * np.abs(alone.course).max())
    # a recording of one trial has no image of synchronous activity either; one that only lacks the depth image keeps it
    sync = np.where(np.isfinite(made["mean"]), np.random.default_rng(5).normal(1, 0.5, (R, C)), np.nan)
    both = ff.FieldFit({**made["maps"], "sync_rel": sync}, made["mean"])
    sums = both.sums(made["movie"] * (1 + 0.2 * (np.arange(T) % 90 < 8)[:, None, None] * np.nan_to_num(sync)).astype(np.float32))
    one = missing.solve(missing.sums(made["movie"] * (1 + 0.2 * (np.arange(T) % 90 < 8)[:, None, None]
                                                      * np.nan_to_num(sync)).astype(np.float32)))
    np.testing.assert_allclose(both.solve(sums, others=False).course, one.course, atol=1e-4 * np.abs(one.course).max())
    nodepth = ff.FieldFit({**made["maps"], "depth_rel": np.full((R, C), np.nan), "sync_rel": sync}, made["mean"])
    assert np.abs(nodepth.solve(sums).course - one.course).max() > 1e-2 * np.abs(one.course).max()
    assert not alone.course[:, :, 1].any() and made["change"].course[:, :, 1].any() and np.isnan(alone.gate[0, 1])
    pair = ff.Fits(made["fit"], made["sums"])
    assert pair.get(True) is pair.get(True) and pair.get(False) is not pair.get(True)


def test_gates():
    """An image that nothing moves is not followed; one that moves is."""
    movie, maps, mean, *_ = field(3)
    still = np.random.default_rng(1).standard_normal(movie.shape) * np.sqrt(maps["var_ph"]) + mean
    fit = ff.FieldFit(maps, mean)
    g0, g1 = fit.solve(fit.sums(still.astype(np.float32))).gate, fit.solve(fit.sums(movie)).gate
    assert np.nanmax(np.abs(g0[0])) < 0.3 and g1[0, 1] > 0.9 and g1[1, 2] > 0.8


def test_flips_and_kept_windows():
    """A flipped window's fit is flipped with it, and the fit is that of the window's own trial (``dropped``)."""
    g = np.random.default_rng(0)
    w = {k: g.standard_normal((4, 6, 6)).astype(np.float32) for k in ff.FIELDS}
    for k, v in sc.flip_window(dict(w), [1, 2]).items():
        np.testing.assert_array_equal(v, w[k][:, ::-1, ::-1])
    kept = sc.dropped(dict(w, others_slow_rel=np.ones((6, 6), np.float32)), True)
    assert all(np.array_equal(kept[k], w[k]) for k in ff.FIELDS)


def nets():
    torch.manual_seed(0)
    return SlabBlindSpotNet(ModelConfig(**NET)).eval().double()


def call(net, movie, mean, fit, seed=0):
    g = torch.Generator().manual_seed(seed)
    n, h, w = movie.shape[1:]
    maps = {k: torch.rand(1, h, w, generator=g, dtype=torch.float64) for k in net.cfg.needed_maps()}
    from slap2_f0.model import make_stats_from_maps

    scale, gain, ones = torch.tensor([20.0]).double(), torch.tensor([1.0]).double(), torch.ones(1, h, w).double()
    x = make_inputs(movie, mean, ones, scale, mean, gain)
    return net(x, scale, gain, (slice(None),) * 3, stats=make_stats_from_maps(mean, scale, gain, maps, net.cfg), fit=fit)


def test_the_network_multiplies_what_was_taken_out():
    """The movie is divided by the fit before the network and the baseline multiplied with it: a network that has learned
    nothing about the fit gives the same baseline for a movie that changes as the fit says as for one that does not,
    times the change; the fit is read by the last layers alone."""
    net = nets()
    torch.nn.init.normal_(net.head_mu.weight, std=0.2)
    net.fuse[0].weight.data[:, -2:] = 0  # the columns of the fit, which is the last part, start at 0 after a warm start
    assert net.cfg.fusion_inputs()[-1] == ("fit", 2)
    g = torch.Generator().manual_seed(1)
    mean = 20 + 10 * torch.rand(1, 24, 24, generator=g, dtype=torch.float64)
    movie = mean[:, None] * (1 + 0.1 * torch.randn(1, 30, 24, 24, generator=g, dtype=torch.float64))
    fit = {"fit_motion": 0.2 * torch.randn(1, 30, 24, 24, generator=g, dtype=torch.float64),
           "fit_slow": 0.1 * torch.randn(1, 30, 24, 24, generator=g, dtype=torch.float64)}
    by = ff.factor(*(fit[k] for k in ff.FIELDS))
    zero = {k: torch.zeros_like(v) for k, v in fit.items()}
    with torch.no_grad():
        plain, plain_var = call(net, movie, mean, zero)
        mu, var = call(net, movie * by, mean, fit)
    torch.testing.assert_close(mu, (plain * by).float(), rtol=1e-5, atol=1e-5)
    assert not torch.allclose(var, plain_var)
    with torch.no_grad():
        torch.testing.assert_close(call(net, movie, mean, None)[0].float(), plain.float())  # nothing given: no change
    assert fit_inputs(torch.tensor([3.0, 0.01])).tolist() == pytest.approx([5.0, 0.1])


def test_a_constant_on_the_motion_gate(tmp_path):
    """average ... motion_gate_add=A: F0 times exp(A * motion), everything else as it was; only for networks with the gates."""
    from slap2_f0.average import add_to_motion_gate
    from slap2_f0.cli import main
    from slap2_f0.train import averaged_checkpoint

    net = nets()
    for m in (net.head_mu, net.head_fit):
        torch.nn.init.normal_(m.weight, std=0.05)
    g = torch.Generator().manual_seed(1)
    mean = 20 + 10 * torch.rand(1, 24, 24, generator=g, dtype=torch.float64)
    movie = mean[:, None] * (1 + 0.1 * torch.randn(1, 30, 24, 24, generator=g, dtype=torch.float64))
    fit = {k: 0.1 * torch.randn(1, 30, 24, 24, generator=g, dtype=torch.float64) for k in ff.FIELDS}
    ck = {"model": net.state_dict(), "config": asdict(net.cfg), "window": {}, "step": 7}
    torch.save(ck, tmp_path / "a.pt")
    main(["average", str(tmp_path / "b.pt"), str(tmp_path / "a.pt"), "motion_gate_add=0.1"])
    new = torch.load(tmp_path / "b.pt", weights_only=True)
    assert new["motion_gate_add"] == 0.1 and new["averaged"][0]["step"] == 7
    assert [k for k, v in new["model"].items() if not torch.equal(v, ck["model"][k])] == ["head_fit.bias"]
    with torch.no_grad():
        mu = call(net, movie, mean, fit)[0]
        net.load_state_dict(new["model"])
        want = mu * torch.exp(0.1 * fit["fit_motion"]).to(mu)  # but for the soft cap of large corrections
        torch.testing.assert_close(call(net, movie, mean, fit)[0], want, rtol=2e-4, atol=0)
        assert (want / mu - 1).abs().max() > 0.02
    for state, add in (({"head_mu.bias": torch.zeros(1)}, 0.1), (new["model"], float("nan"))):
        with pytest.raises(ValueError):
            add_to_motion_gate(state, add)
    torch.save({**ck, "model": {k: v for k, v in ck["model"].items() if not k.startswith("head_fit")}}, tmp_path / "c.pt")
    with pytest.raises(SystemExit, match="no gates"):
        main(["average", str(tmp_path / "d.pt"), str(tmp_path / "c.pt"), "motion_gate_add=0.1"])
    for sep in ";|":  # the same in memory
        got = averaged_checkpoint(sep.join((str(tmp_path / "a.pt"), "motion_gate_add=0.1")))
        assert all(torch.equal(v, new["model"][k]) for k, v in got["model"].items())
    for bad in ("motion_gate_add=x", ""):
        with pytest.raises(SystemExit, match="number|at least one"):
            averaged_checkpoint(bad or "motion_gate_add=0.1")


def test_a_warm_start_leaves_out_what_the_network_lacks():
    """``load_compatible(drop=True)`` from a network with pooled inputs in its branches and more statistics: those columns
    are left out by name in every first layer, and refused without ``drop``."""
    from slap2_f0.train import load_compatible

    new = SlabBlindSpotNet(ModelConfig(**NET))
    kw = {**NET, "field_fit": False, "box_radius": 1, "hp_width": 4, "hp_temporal_dilations": [1], "hp_spatial_dilations": [1],
          "pool_to_arms": True, "campbell_features": True}
    old = SlabBlindSpotNet(ModelConfig(**kw))
    keys = ("past.inp.weight", "future.inp.weight", "stats.inp.weight", "fuse.0.weight")
    state = old.state_dict()
    assert all(state[k].shape[1] > new.state_dict()[k].shape[1] for k in keys[:3])
    with pytest.raises(SystemExit):
        load_compatible(new, state, old.cfg)
    msg = load_compatible(new, state, old.cfg, drop=True)
    assert "left out" in msg
    n = new.cfg.n_inputs
    got = new.state_dict()
    torch.testing.assert_close(got[keys[0]][:, :n], state[keys[0]][:, :n])
    a, b = (dict(zip([k for k, m in c.stats_input_parts() if m], np.cumsum([m for _, m in c.stats_input_parts() if m])))
            for c in (new.cfg, old.cfg))
    torch.testing.assert_close(got[keys[2]][:, a["svd"] - 5:a["svd"]], state[keys[2]][:, b["svd"] - 5:b["svd"]])


def test_the_configuration():
    cfg = ModelConfig(**NET)
    assert set(ff.MAPS) <= set(cfg.input_maps()) and cfg.reads_maps
    with pytest.raises(ValueError, match="field_fit"):
        ModelConfig(**{**NET, "shared_change": True})
    with pytest.raises(ValueError, match="slab"):
        ModelConfig(**{**NET, "box_radius": 2})
    assert ModelConfig(**asdict(cfg)) == cfg


def test_training_windows_carry_the_fit(tmp_path, monkeypatch):
    """The windows of the real, the injected and the virtual kind; a real window's fit is the one that prediction makes,
    from the shared cache and without it, and in some windows without the image of depth."""
    from slap2_f0 import gfpinject as gi
    from slap2_f0.data import WindowConfig, WindowDataset, drops
    from slap2_f0.io import TrialFile
    from slap2_f0.regmaps import export_maps
    from slap2_f0.stats import load_stats
    from slap2_f0.virtual import EventConfig, SceneConfig
    from slap2_f0.virtualdata import VirtualWindowDataset
    from test_gfpinject import SESSION, write_field
    from test_mixdata import BOX
    from test_mixdata import write_trial as export

    monkeypatch.setattr(ff, "quiet", lambda maps, ok: ok)  # these fields are 12 x 16 px and hardly any pixel is quiet
    monkeypatch.setattr(gi, "KNOWN_SOURCES", 0.0)
    monkeypatch.setattr(ff, "TILE", 4)
    monkeypatch.setattr(ff, "MARGIN", 1)
    root = tmp_path / "reg" / SESSION / "motion_correction"
    fields = [write_field(root, stem=f"E1T{k}DMD1", seed=k) for k in (4, 5, 6)]
    with_images(root, [f"E1T{k}DMD1" for k in (4, 5, 6)])
    names = ("slow_rel", "var_ph", "others_slow_rel")
    cfg = WindowConfig(out_frames=16, out_px=6, t_reach=8, s_reach=3, edge_frac=0.0, field_fit=True, others_drop=0.5)
    inj = gi.GFPInjectDataset([f for f, _ in fields], cfg, gi.InjectConfig(edge_px=1.0, label_factor=1.0), length=4, seed=0,
                              per_trial=2, rule="recnegerr", map_names=names, pairs=True, flip="both")
    vir = VirtualWindowDataset([(f.layout, f.stats) for f, _ in fields], cfg, length=4, seed=0, per_trial=2,
                               scene=SceneConfig(depth_prob=1.0), events=EventConfig(), map_names=names)
    # several places of a rendered field: the windows of the first as without others, the rest elsewhere in it, one fit
    many = [gi.GFPInjectDataset([f for f, _ in fields], cfg, gi.InjectConfig(edge_px=1.0, label_factor=1.0), length=6, seed=0,
                                per_trial=6, rule="recnegerr", map_names=names, pairs=True, flip="both", places=3),
            VirtualWindowDataset([(f.layout, f.stats) for f, _ in fields], cfg, length=6, seed=0, per_trial=6, places=3,
                                 scene=SceneConfig(depth_prob=1.0), events=EventConfig(), map_names=names)]
    for ds, one in zip(many, (inj, vir)):
        for k, v in one[0].items():
            torch.testing.assert_close(ds[0][k], v, equal_nan=True, msg=k)
        trials = ds._trial(0) if ds is many[0] else ds._trial(0)[1]
        assert len(trials) == 3 and len({t["box"] for t in trials}) > 1
        for i in range(6):
            t, mean = trials[i % 3], ds[i]["mean_image"].nan_to_num()
            own = np.nan_to_num(t["mean_inj"] if ds is many[0] else t["maps"]["mean"]).astype(np.float32)
            assert any(np.allclose(mean, np.flip(own, ax)) for ax in ((), 0, 1, (0, 1)))
            assert trials[0]["shared"] is t["shared"]
    with pytest.raises(ValueError, match="whole field"):
        gi.GFPInjectDataset([fields[0][0]], replace(cfg, field_fit=False), gi.InjectConfig(svd="fixed"), length=2, places=2,
                            rule="recnegerr", map_names=("slow_rel",))[0]
    fn = str(export(tmp_path / "exp" / "Path1" / "trial_004.h5", np.nan_to_num(np.nanmean(fields[0][1], 0), nan=1.0)))
    found = {fn: {"file": fields[0][0].stats, "channel": 0, "box": list(BOX), "r": 1.0, "scale": 1.0}}
    real = lambda **kw: WindowDataset([fn], cfg, load_stats([fn]), length=4, seed=0, regstats=found, map_names=names, **kw)  # noqa: E731
    for ds, prefixes in ((inj, ("", "pair_")), (vir, ("",)), (real(), ("",)), (real(flip="both"), ("",))):
        moved = 0
        for i in range(4):
            it = ds[i]
            for p in prefixes:
                w = [it[p + k] for k in ff.FIELDS]
                assert all(v.shape == (32, 12, 12) and v.dtype == torch.float16 and torch.isfinite(v).all() for v in w)
                moved = max(moved, float(w[0].abs().max()))
        assert moved > 0, type(ds)
    monkeypatch.setenv("SLAP2_F0_CACHE", str(tmp_path / "cache"))
    ds = real()
    with TrialFile(fn) as tr:
        want = {d: ff.trial_fit(tr, {**export_maps(found[fn], ff.MAPS), **({} if d else {k: np.full(tr.valid.shape, np.nan) for k in ("depth_rel", "sync_rel")})})
                for d in (True, False)}
    for again in range(2):
        for d in (True, False):
            got = ds._fit(fn, d)
            np.testing.assert_allclose(got.course, want[d].course, atol=1e-3 * max(np.abs(want[d].course).max(), 1e-9))
        ds = real()  # from the cache
    assert len(list((tmp_path / "cache" / "fit").glob("*.npz"))) == 2
    seen = {drops(0.5, (0, i)) for i in range(4)}
    assert seen == {True, False}
    # another image of the change with depth: another fit, under another name
    from slap2_f0.data import export_maps as read

    monkeypatch.setattr("slap2_f0.data.export_maps", lambda rec, names: {
        k: v * 2 if k == "depth_rel" else v for k, v in read(rec, names).items()})
    new = real()._fit(fn, True)
    assert len(list((tmp_path / "cache" / "fit").glob("*.npz"))) == 3
    assert new.fit.unit[1] == pytest.approx(want[True].fit.unit[1] / 2, rel=1e-3)


ARGS = ["--stats_width", "4", "--svd_features", "--field_fit", "--others_maps", "--others_drop", "0.3"]


def test_train_from_a_network_with_half_planes(tmp_path, capsys):
    """A run on all three kinds of windows that starts from a network with half-planes, pooled features and the shared
    changes (``--init_drop``); the gates learn, and the checkpoint predicts."""
    from slap2_f0.cli import main
    from test_gfpinject import SESSION, write_field
    from test_mixdata import MODEL, SESSIONS, make_data

    data, reg, lays, _ = make_data(tmp_path, gfp=False)
    for f in sorted(reg.rglob("*_REGSTATS-80Hz.h5")):
        with h5py.File(f, "r+") as h:
            h["maps/sigma8_ph"] = np.full(h["maps/mean"].shape, 2.0, np.float32)
        with_images(f.parent, [f.name[:-len("_REGSTATS-80Hz.h5")]])
    root = tmp_path / "gfpreg" / SESSION / "motion_correction"
    for t in (4, 5):
        write_field(root, stem=f"E1T{t}DMD1", seed=t)
    with_images(root, ["E1T4DMD1", "E1T5DMD1"])
    args = ["train", str(data), "--shares", "real=0.4,gfpinj=0.3,virtual=0.3", "--regstats", f"{reg},{tmp_path / 'gfpreg'}",
            "--layouts", str(lays), "--gfpinj_root", str(tmp_path / "gfpreg"), "--gfpinj_holdout", "5", "--gfpinj_discards",
            "recnegerr", "--val_sessions", SESSIONS[3], "--steps", "3", "--val_every", "3", "--device", "cpu", "--pair_w_mu", "1"]
    old = ["--stats_width", "4", "--svd_features", "--box_radius", "1", "--hp_width", "4", "--hp_temporal_dilations", "1",
           "--hp_spatial_dilations", "1", "--shared_change", "--others_maps", "--shared_images", "depth"]
    main(args + ["--out", str(tmp_path / "old")] + old + MODEL)
    first = str(tmp_path / "old" / "last.pt")
    with pytest.raises((SystemExit, ValueError, RuntimeError)):
        main(args + ["--out", str(tmp_path / "no"), "--init", first] + ARGS + MODEL)
    capsys.readouterr()
    main(args + ["--out", str(tmp_path / "new"), "--init", first, "--init_drop", "--norm_channels", "--virtual_growth", "1",
          "--virtual_depth", "1", "--virtual_brightness", "--places", "2", "--per_trial", "4", "--gfpinj_per_trial", "4",
          "--lr_by_time", "--max_hours", "1"] + ARGS + MODEL)
    assert "left out" in capsys.readouterr().out
    ck, was = (torch.load(p, weights_only=False) for p in (tmp_path / "new" / "last.pt", first))
    assert ck["config"]["field_fit"] and ck["window"]["field_fit"] and not ck["config"]["shared_change"]
    assert ck["model"]["head_fit.weight"].abs().max() > 0
    assert not any(k.startswith(("head_shared", "hp_")) for k in ck["model"])
    name = next(k for k in ck["model"] if k.startswith("past") and k.endswith("weight") and k in was["model"]
                and ck["model"][k].shape == was["model"][k].shape)
    assert (ck["model"][name] - was["model"][name]).abs().max() < 0.05  # it started from the old network


@pytest.mark.parametrize("cuts", [False, True])
def test_baseline_files_hold_the_components(tmp_path, cuts):
    """predict-registered writes the fit beside the baseline, alike with both engines: the courses, and of every pixel the
    parts whose product with the mean image and its own change is the baseline; also of a movie read on through a cut."""
    from slap2_f0.cli import main
    from slap2_f0.data import WindowConfig
    from slap2_f0.trialmaps import ALL_MAPS
    from test_cuts import continuous
    from test_model_stats import activate

    moco, _ = continuous(tmp_path)
    for stem in ("E1T1DMD1", "E1T2DMD1"):
        with h5py.File(moco / f"{stem}_REGISTERED_DOWNSAMPLED-80Hz.h5", "r") as f:
            mean = np.nanmean(f["data"][()], 0)
        g = np.random.default_rng(2)
        with h5py.File(moco / f"{stem}_REGSTATS-80Hz.h5", "a") as f:
            for k in dict.fromkeys(ALL_MAPS + ("mean", "n_valid", "sigma8_ph")):
                v = {"mean": mean, "var_ph": mean, "sigma8_ph": np.sqrt(mean), "n_valid": np.full(mean.shape, 100.0)}.get(k)
                f[f"maps/{k}"] = (0.02 * g.standard_normal(mean.shape) if v is None else v)[None].astype(np.float32)
    with_images(moco, ["E1T1DMD1", "E1T2DMD1"])
    torch.manual_seed(5)
    cfg = ModelConfig(**NET)
    net = SlabBlindSpotNet(cfg).eval()
    activate(net)
    torch.nn.init.normal_(net.head_fit.weight, std=0.1)
    ck = tmp_path / "ck.pt"
    wcfg = WindowConfig(out_frames=16, out_px=8, t_reach=cfg.window_frames, s_reach=cfg.spatial_reach, field_fit=True)
    torch.save({"model": net.state_dict(), "config": asdict(cfg), "window": asdict(wcfg), "step": 3}, ck)
    common = ["predict-registered", str(moco), "--ckpt", str(ck), "--device", "cpu", "--out_frames", "48", "--motion_discards",
              "recnegerr", "--files", "E1T1DMD1_REGISTERED"] + ["--through_cuts"] * cuts
    made = []
    for name, more in (("tiles", []), ("stream", ["--fast", "--sparse", "--files", "DMD1_REGISTERED"]), ("inline", ["--engine", "stream", "--sparse"])):
        main(common + ["--out", str(tmp_path / name)] + more)
        file = tmp_path / name / "E1T1DMD1_BASELINE-80Hz.h5"
        with h5py.File(file, "r") as f:
            b = f["baseline"][()].transpose(0, 2, 1).astype(np.float32)
            assert list(f["components"].attrs["images"]) == list(ff.IMAGES)
        made.append((b, ff.read_components(file)))
    assert (tmp_path / "stream" / "E1T2DMD1_BASELINE-80Hz.h5").exists()  # every trial, by two writers
    b, ch = made[0]
    for b2, ch2 in made[1:]:
        np.testing.assert_allclose(b2, b, rtol=2e-3, equal_nan=True)
        np.testing.assert_allclose(ch2.course, ch.course, atol=1e-3 * max(np.abs(ch.course).max(), 1e-6))
    assert ch.n == len(b) and set(ch.courses()) == {"field", "fast"} | set(ff.IMAGES[1:])
    assert all(v.shape == (len(b),) for v in ch.courses().values())
    r, c = np.nonzero(ch.fit.valid)
    own = ch.own(b[:, r, c], r, c)
    np.testing.assert_allclose(own * ch.factor(r, c, 0, ch.n) * ch.fit.image[r, c], b[:, r, c], rtol=1e-3)
    with pytest.raises(ValueError, match="components"):
        ff.read_components(moco / "E1T1DMD1_REGSTATS-80Hz.h5")
