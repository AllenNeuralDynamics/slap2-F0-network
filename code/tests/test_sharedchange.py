"""The changes that the whole field shares (``sharedchange``, ``model.shared_features``)."""

import h5py
import numpy as np
import pytest
import torch
from scipy import ndimage

from slap2_f0 import sharedchange as sc
from slap2_f0.model import (N_SHARED, SHARED_START, SHARED_START_DEPTH, ModelConfig, SlabBlindSpotNet, make_inputs, make_stats_from_maps,
                            shared_features)
from slap2_f0.train import load_compatible

R, C, T, SCALE = 60, 70, 60, 25.0


def field(seed=0, sizes=(0.04, 0.05, 0.03), noise=True, step=None):
    """A field that changes along its brightness, three modes and a shift: movie, maps, mean image, changes."""
    g = np.random.default_rng(seed)
    smooth = lambda s: ndimage.gaussian_filter(g.standard_normal((R, C)), s)  # noqa: E731
    m = smooth(2.0)
    mean = 30 * np.exp(0.8 * m / m.std())
    mean[:, :4] = np.nan
    modes = np.stack([mean * (a / a.std()) for a in (smooth(3.0), smooth(3.0), smooth(3.0))]) * 0.1
    var = mean * 0.8
    maps = {"var_ph": var, "fast_skew_rel": g.normal(0, 0.05, (R, C)), "others_fast_skew_rel": g.normal(0, 0.05, (R, C)),
            "others_n": np.where(np.isfinite(mean), 9.0, 0.0), **{k: a for k, a in zip(sc.MODES, modes)}}
    images = sc.basis_images(mean, modes)
    a = np.zeros((T, sc.N_BASIS))
    a[:, 0] = sizes[0] * g.standard_normal(T)
    a[:, 1:4] = sizes[1] * 10 * g.standard_normal((T, 3))
    a[:, 4:6] = sizes[2] * 10 * g.standard_normal((T, 2))
    true = np.einsum("tk,krc->trc", a, images)
    movie = np.where(np.isfinite(mean), mean + true, np.nan)
    if noise:
        movie = movie + g.standard_normal(movie.shape) * np.sqrt(var)
    return movie.astype(np.float32), maps, mean, true, a


def window(movie, maps, mean, box, t0=0, nt=T, field_movie=None, dtype=torch.float64, kind="modes"):
    """The window's inputs and fields, the sums made from ``field_movie`` (default ``movie``)."""
    sf = sc.SharedField(maps, mean, SCALE, kind=kind)
    w = sf.window(box, *sf.sums(movie if field_movie is None else field_movie), t0, nt)
    shared = {k[len("shared_"):]: torch.from_numpy(v)[None].to(dtype) for k, v in w.items()}
    r0, r1, c0, c1 = box
    cut = lambda a: torch.from_numpy(np.asarray(a[..., r0:r1, c0:c1], np.float64))[None].to(dtype)  # noqa: E731
    x = make_inputs(cut(movie[t0:t0 + nt]), cut(mean), torch.ones(1, r1 - r0, c1 - c0, dtype=dtype),
                    torch.tensor([SCALE], dtype=dtype), cut(maps["var_ph"]), torch.tensor([1.0], dtype=dtype))
    return x, shared


def test_basis_images():
    """The mean image, the modes and the mean image's derivatives; 0 without data and beside it."""
    _, maps, mean, *_ = field()
    b = sc.basis_images(mean, np.stack([maps[k] for k in sc.MODES]))
    assert b.shape == (sc.N_BASIS, R, C) and np.isfinite(b).all() and not b[:, :, :4].any()
    assert not b[5:, :, 4].any()  # no neighbour to the left
    np.testing.assert_allclose(b[4, 10, 20], (mean[11, 20] - mean[9, 20]) / 2)
    np.testing.assert_allclose(b[5, 10, 20], (mean[10, 21] - mean[10, 19]) / 2)
    np.testing.assert_allclose(b[6, 10, 20], mean[11, 20] + mean[9, 20] + mean[10, 21] + mean[10, 19] - 4 * mean[10, 20])
    assert not sc.basis_images(mean, None)[1:4].any()


def test_the_fit_finds_the_changes():
    """The features of the frame give the planted changes of each group, in fractions of the mean image."""
    movie, maps, mean, true, a = field()
    box = (10, 50, 20, 60)
    x, shared = window(movie, maps, mean, box)
    f = shared_features(x, shared, 5, T - 5, 4, slice(8, 32), slice(8, 32))[0].numpy()
    assert f.shape == (N_SHARED, T - 10, 24, 24)
    images = sc.basis_images(mean, np.stack([maps[k] for k in sc.MODES]))
    for g, (i, j) in enumerate(sc.GROUPS):
        want = (np.einsum("tk,krc->trc", a[:, i:j], images[i:j]) / mean)[5:T - 5, 18:42, 28:52].clip(-1, 1)
        assert np.corrcoef(f[g].ravel(), want.ravel())[0, 1] > (0.9, 0.97, 0.9)[g], g
    k = np.ones(8) / 8  # the wide fit: the mean change of the frames t-3..t+4
    total = np.apply_along_axis(lambda v: np.convolve(v, k, "valid"), 0, (true / mean)[:, 18:42, 28:52])
    assert np.corrcoef(f[3:6].sum(0).ravel(), total[2:2 + T - 10].ravel())[0, 1] > 0.98
    np.testing.assert_allclose(f[9], np.log1p(9) / 2, rtol=1e-6)
    assert (f[10] == 1).all() and (f[6:9] < 2).all()


def test_blind_spot():
    """The features of a pixel and frame do not change with the values in the pixel's box in that frame (and those of the
    wide fit neither in its 8 frames), though the sums of the field are made from the changed movie; they do change with
    the values outside the box."""
    movie, maps, mean, *_ = field()
    box, radius = (10, 50, 20, 60), 2
    t, r, c = 20, 25, 33  # in the window
    at = (slice(None), t)
    r_, c_ = r + box[0], c + box[2]
    x, shared = window(movie, maps, mean, box, dtype=torch.float32)
    want = shared_features(x, shared, 0, T, radius, slice(r, r + 1), slice(c, c + 1))[0][at].numpy()
    inside = movie.copy()
    inside[t - 3:t + 5, r_ - radius:r_ + radius + 1, c_ - radius:c_ + radius + 1] *= 3
    inside[t, r_, c_ + 1] = np.nan  # and without a value
    x, shared = window(inside, maps, mean, box, dtype=torch.float32)
    got = shared_features(x, shared, 0, T, radius, slice(r, r + 1), slice(c, c + 1))[0][at].numpy()
    lost = np.abs(got - want).max()
    outside = movie.copy()
    outside[t, r_ - radius - 1:r_ + radius + 2, c_ - radius - 1:c_ + radius + 2] *= 3
    x, shared = window(outside, maps, mean, box, dtype=torch.float32)
    seen = np.abs(shared_features(x, shared, 0, T, radius, slice(r, r + 1), slice(c, c + 1))[0][at].numpy() - want).max()
    assert lost < 2e-4 and seen > 50 * lost, (lost, seen)


def test_frames_without_sums_and_the_trials_ends():
    """A frame of which the field gives nothing has no change, whatever the window shows there; beyond the trial's ends
    the wide fit takes the frames there are."""
    movie, maps, mean, *_ = field()
    box = (10, 50, 20, 60)
    x, shared = window(movie, maps, mean, box)
    shared["rhs"][:, 30:33] = 0
    shared["gram"][:, 30:33] = 0
    f = shared_features(x, shared, 0, T, 4, slice(8, 32), slice(8, 32))[0]
    assert torch.count_nonzero(f[:3, 30:33]) == 0 and f[:3, 29].abs().max() > 0 and torch.isfinite(f).all()
    # sums before the window's first frame are not there: as a trial that starts with the window
    x2, s2 = window(movie, maps, mean, box, t0=0, nt=20)
    g = shared_features(x2, s2, 0, 16, 4, slice(8, 32), slice(8, 32))[0]
    x3, s3 = window(movie, maps, mean, box, t0=0, nt=T)
    h = shared_features(x3, s3, 0, 16, 4, slice(8, 32), slice(8, 32))[0]
    torch.testing.assert_close(g, h)


def test_active_pixels_do_not_enter():
    """Skewed pixels, and those excluded, have no weight, so what they do does not move the fit."""
    movie, maps, mean, *_ = field()
    maps = dict(maps, fast_skew_rel=maps["fast_skew_rel"].copy())
    maps["fast_skew_rel"][30:36, 40:46] = 4.0
    known = np.zeros((R, C), bool)
    known[45:50, 50:60] = True
    sf = sc.SharedField(maps, mean, SCALE, exclude=known)
    assert not sf.weight[27:39, 37:49].any() and not sf.weight[known].any() and (sf.weight > 0).mean() > 0.4
    a = sf.sums(movie)[0]
    movie[:, 30:36, 40:46] += 100
    movie[:, 45:50, 50:60] += 100
    np.testing.assert_array_equal(sf.sums(movie)[0], a)


def test_sums_in_pieces():
    """The three ways to make the sums agree: whole frames, values at the pixels, some pixels at a time."""
    movie, maps, mean, *_ = field()
    movie[7, 20:30] = np.nan
    movie[9] = np.nan
    own = np.where(np.isfinite(mean), np.nanmean(movie, 0), np.nan)
    sf = sc.SharedField(maps, own, SCALE)
    rhs, gram = sf.sums(movie, block=17)
    assert not rhs[9].any() and not gram[9].any()
    np.testing.assert_allclose(gram[0], sf.gram0, atol=1e-5)
    v = movie.reshape(T, -1)[:, sf.px]
    parts = [slice(a, a + 500) for a in range(0, len(sf.px), 500)]
    other = sc.SharedField(maps, own, SCALE)
    other._mean = other._mean * 1.1  # frames in blocks: the pixels' means over them, whatever the field's mean image is
    blocks = other.summing(T, np.arange(T) == 12)
    for a in range(0, T, 13):
        blocks.add(a, movie[a:a + 13].copy())
    skipped = movie.copy()
    skipped[12] = np.nan
    s1 = sc.SharedField(maps, np.where(np.isfinite(mean), np.nanmean(skipped, 0), np.nan), SCALE)
    s1.weight, s1._rhs, s1._gram = sf.weight, sf._rhs, sf._gram
    want = s1.sums(skipped)
    for got, (r, g) in ((sf.sums_at(v), (rhs, gram)), (blocks.done(), want),
                        (sf.sums_of_pixels(((p, v[:, p].T) for p in parts), T), (rhs, gram))):
        np.testing.assert_allclose(got[0], r, atol=2e-3)
        np.testing.assert_allclose(got[1], g, atol=1e-5)
    assert len(blocks.partial) == 1 and not want[0][12].any()


def test_injected_trials_other_trials(tmp_path, monkeypatch):
    """What an injected trial's other trials have: a larger slow variance at the sources, which does not depend on the
    trial's own noise; and the injected and the original movie's sums, each from the pixels' own means."""
    from slap2_f0 import gfpinject as gi
    from slap2_f0.data import WindowConfig
    from slap2_f0.trialmaps import read_maps
    from test_gfpinject import SESSION, injection, write_field

    fields = [write_field(tmp_path / SESSION / "motion_correction", stem=f"E1T{k}DMD1", seed=k) for k in (4, 5, 6)]
    cfg = WindowConfig(out_frames=32, out_px=8, t_reach=20, s_reach=4, shared_change=True)
    names = ("slow_rel", "others_slow_rel", "others_svd_var_share", "others_svd_w1", "others_svd_w2", "others_svd_w3")
    ds = gi.GFPInjectDataset([f for f, _ in fields], cfg, gi.InjectConfig(), length=2, rule="recnegerr", map_names=names,
                             pairs=True)
    box, inj = (2, 18, 3, 19), injection(size=20.0)
    monkeypatch.setattr(gi, "KNOWN_SOURCES", 0.0)
    got = ds.render_trial(0, box, inj, np.random.default_rng(5))
    at = got["support"]
    change = got["maps_inj"]["others_slow_rel"] - got["maps_orig"]["others_slow_rel"]
    assert np.nanmax(change[at]) > 0.5 and np.nanmedian(np.abs(change[~at])) < 0.05
    # the modes in units of a noise that the events have made larger: as much as the mean at the sources, about
    old, new = got["maps_orig"], got["maps_inj"]
    noise = new["others_svd_var_share"] / old["others_svd_var_share"]
    assert np.nanmin(noise[at]) < 0.9 and np.nanmax(noise) < 1.02 and np.nanmedian(np.abs(noise[~at] - 1)) < 0.02
    np.testing.assert_allclose(noise[at], (got["mean_orig"] / got["mean_inj"])[at], rtol=0.1)
    curves = ds._field(0)[4]
    sigma = [gi._sigma8(fields[0][0].stats, 0, box, m, curves)
             for m in (read_maps(fields[0][0].stats, ("mean",), 0, box)["mean"], new["mean"])]
    ok = np.isfinite(noise)
    np.testing.assert_allclose(noise[ok], ((sigma[0] / sigma[1]) ** 2)[ok], rtol=1e-4)  # of 8-frame means, not of the slow filter
    np.testing.assert_allclose(sum(new[f"others_svd_w{k}"] ** 2 for k in (1, 2, 3)), new["others_svd_var_share"], rtol=1e-4)
    # also where the gain depends on the brightness, which weighs in the two filters differently
    fl = fields[0][0]
    with h5py.File(fl.stats, "r+") as f:
        f["maps/slow_qa"][...] = 0.0
        f["maps/var_qa"][...] = 0.4 * f["maps/var_q"][...]
    monkeypatch.setattr(gi, "gains_at", lambda c, m: {"g2": np.ones_like(m), "c2": 0.05 * np.asarray(m)})
    svd = {k: old[k] for k in names if "svd" in k}
    bent = ds._others(fl, box, svd, new, curves, None)["others_svd_var_share"] / old["others_svd_var_share"]
    m0, m1 = read_maps(fl.stats, ("mean",), 0, box)["mean"], new["mean"]
    np.testing.assert_allclose(bent[ok], (m0 * (1 + 0.04 * m0) / (m1 * (1 + 0.04 * m1)))[ok], rtol=1e-4)
    monkeypatch.undo()
    monkeypatch.setattr(gi, "KNOWN_SOURCES", 0.0)
    movie = fields[0][1]
    assert set(got["shared"]) == {"", "pair_"}
    sf, rhs, gram = got["shared"]["pair_"]
    keep = np.where(got["discard"][:, None, None], np.nan, movie) if "discard" in got else movie
    want = sc.SharedField(read_maps(fields[0][0].stats, sc.MAPS, 0), np.nanmean(keep, 0), sf.scale)
    want._rhs, want._gram, want.px = sf._rhs, sf._gram, sf.px
    want._mean = np.nanmean(keep, 0).reshape(-1)[sf.px].astype(np.float32)
    r = want.sums(keep)[0]
    seen = gram[:, 0, 0] > 0
    np.testing.assert_allclose(rhs[seen], r[seen], atol=0.02)
    assert np.abs(got["shared"][""][1] - rhs).max() > 0.05  # sources that are not known enter the injected one
    monkeypatch.setattr(gi, "KNOWN_SOURCES", 1.0)
    known = ds.render_trial(0, box, inj, np.random.default_rng(5))["shared"]
    assert np.abs(known[""][1] - known["pair_"][1]).max() < 0.1 * np.abs(got["shared"][""][1] - rhs).max()


def test_windows_beyond_the_field_and_flips():
    movie, maps, mean, *_ = field()
    sf = sc.SharedField(maps, mean, SCALE)
    rhs, gram = sf.sums(movie)
    w = sf.window((-5, 15, 60, 80), rhs, gram, -4, 20)
    assert set(w) == set(sc.FIELDS) and w["shared_basis"].shape == (sc.N_BASIS, 20, 20)
    assert not w["shared_basis"][:, :5].any() and not w["shared_weight"][:, 10:].any() and not w["shared_rhs"][:4].any()
    np.testing.assert_array_equal(w["shared_basis"][:, 5:, :10], sf.basis[:, :15, 60:])
    np.testing.assert_array_equal(w["shared_rhs"][4:], rhs[:16])
    f = sc.flip_window(w, [1])
    np.testing.assert_array_equal(f["shared_basis"], w["shared_basis"][:, ::-1])
    np.testing.assert_array_equal(f["shared_n"], w["shared_n"][::-1])
    np.testing.assert_array_equal(f["shared_rhs"], w["shared_rhs"])
    e = sc.empty_window(20, 20, 20)
    assert {k: v.shape for k, v in e.items()} == {k: v.shape for k, v in w.items()} and not any(v.any() for v in e.values())


def test_without_others_is_a_recording_of_one_trial():
    """Dropping the other trials' part gives what a recording of one trial has: brightness, shift and focus alone."""
    movie, maps, mean, *_ = field()
    box = (10, 50, 20, 60)
    sf = sc.SharedField(maps, mean, SCALE)
    w = sc.without_others(dict(sf.window(box, *sf.sums(movie), 0, T), others_slow_rel=np.ones((40, 40)), slow_rel=np.ones(3)))
    assert np.isnan(w["others_slow_rel"]).all() and np.isfinite(w["slow_rel"]).all()
    one = dict(maps, others_n=np.zeros((R, C)), **{k: np.full((R, C), np.nan) for k in sc.MODES})
    s1 = sc.SharedField(one, mean, SCALE)
    want = s1.window(box, *s1.sums(movie), 0, T)
    for k in sc.FIELDS:
        np.testing.assert_allclose(w[k], want[k], atol=1e-6, err_msg=k)


KW = dict(gap=2, width=4, temporal_dilations=[1, 2], spatial_dilations=[1, 1], window_reach=6, checkpoint=False,
          box_radius=1, hp_width=4, hp_temporal_dilations=[1], hp_spatial_dilations=[1], stats_width=6, svd_features=True)


def nets(**change):
    torch.manual_seed(0)
    old = SlabBlindSpotNet(ModelConfig(**KW)).double().eval()
    for p in old.parameters():
        torch.nn.init.normal_(p, std=0.2)
    new = SlabBlindSpotNet(ModelConfig(**{**KW, "shared_change": True, "others_maps": True, **change})).double().eval()
    load_compatible(new, old.state_dict(), old.cfg)
    return old, new


def run(net, x, maps, mean, shared=None):
    s, g = torch.tensor([SCALE], dtype=torch.float64), torch.tensor([1.0], dtype=torch.float64)
    with torch.no_grad():
        return net(x, s, g, (slice(None),) * 3, stats=make_stats_from_maps(mean, s, g, maps, net.cfg), shared=shared)


def test_warm_start():
    """A checkpoint without the inputs gives the same baselines while nothing is known of the field, and with them
    starts as its baseline times the changes with the gates of ``SHARED_START``; the statistics encoder's weights stay
    for maps that now come from the other trials."""
    movie, maps, mean, *_ = field()
    x, shared = window(movie, maps, mean, (10, 30, 20, 40))
    old, new = nets()
    g = torch.Generator().manual_seed(1)
    names = dict.fromkeys(old.cfg.needed_maps() + new.cfg.needed_maps())
    m = {k: torch.rand(1, 20, 20, generator=g, dtype=torch.float64) + 0.5 for k in names}
    for k in new.cfg.needed_maps():  # the other trials' maps with the values of the trial's own
        if k.startswith("others_") and k[len("others_"):] in m:
            m[k] = m[k[len("others_"):]]
    mi = torch.from_numpy(mean[10:30, 20:40])[None]
    a, b, c = run(old, x, m, mi), run(new, x, m, mi), run(new, x, m, mi, shared)
    for u, v in zip(a, b):
        torch.testing.assert_close(u, v)
    f = shared_features(x, shared, 0, T, 1, slice(None), slice(None))
    want = (torch.tensor(SHARED_START).view(-1, 1, 1, 1) * f[0, :6]).sum(0).double()
    small = (torch.log(a[0][0] / x[0, 2]).abs() < 0.3) & (want.abs() < 0.05)  # far from the bound of the correction
    ratio = torch.log(c[0] / a[0])[0]
    assert small.sum() > 100 and np.corrcoef(ratio[small], want[small])[0, 1] > 0.95
    assert not torch.allclose(c[0], a[0])


def test_blind_spot_of_the_network():
    """The baseline of a pixel does not depend on its box's values in the hidden frames through the field's sums."""
    movie, maps, mean, *_ = field()
    old, new = nets()
    for p in new.parameters():
        torch.nn.init.normal_(p, std=0.2)
    m = {k: torch.full((1, 20, 20), 0.5, dtype=torch.float64) for k in new.cfg.needed_maps()}
    mi, box = torch.from_numpy(mean[10:30, 20:40])[None], (10, 30, 20, 40)
    base = run(new, *[window(movie, maps, mean, box)[0], m, mi], window(movie, maps, mean, box)[1])
    other = movie.copy()
    other[30, 19:22, 29:32] += 500  # the box of the pixel (10, 10) of the window, frame 30
    x, shared = window(other, maps, mean, box)
    got = run(new, x, m, mi, shared)
    for u, v in zip(base, got):
        d = (torch.log(v / u)[0]).abs()
        assert d[30, 10, 10] < 1e-3 and d[30].max() > 0.05


def test_what_the_configuration_needs():
    plain, both = ModelConfig(**KW), ModelConfig(**KW, shared_change=True, others_maps=True)
    assert plain.input_maps() == plain.needed_maps() and set(sc.MAPS) <= set(both.input_maps())
    small = dict(gap=0, temporal_dilations=[], window_reach=1, box_radius=1)
    assert ModelConfig(**small).window_frames == 1 and ModelConfig(**small, shared_change=True).window_frames == 4
    assert both.window_frames == plain.window_frames
    with pytest.raises(ValueError, match="session_maps"):
        ModelConfig(**KW, others_maps=True, session_maps=True)
    assert "others_slow_rel" in both.needed_maps() and "slow_rel" not in both.needed_maps()
    assert both.n_fuse_inputs == plain.n_fuse_inputs + N_SHARED if hasattr(plain, "n_fuse_inputs") else True
    with pytest.raises(ValueError, match="box"):
        SlabBlindSpotNet(ModelConfig(**{**KW, "box_radius": -1, "stats_width": 0, "svd_features": False}, shared_change=True))


def test_training_windows_hold_the_fields(tmp_path):
    """The windows of the real, the injected and the virtual kind carry the fields."""
    from slap2_f0 import gfpinject as gi
    from slap2_f0.data import WindowConfig, WindowDataset
    from slap2_f0.stats import load_stats
    from slap2_f0.virtual import EventConfig, SceneConfig
    from slap2_f0.virtualdata import VirtualWindowDataset
    from test_gfpinject import SESSION, write_field
    from test_mixdata import BOX
    from test_mixdata import write_trial as export

    root = tmp_path / "reg" / SESSION / "motion_correction"
    fields = [write_field(root, stem=f"E1T{k}DMD1", seed=k) for k in (4, 5, 6)]
    names = ("slow_rel", "var_ph", "others_slow_rel", "others_svd_w1")
    cfg = WindowConfig(out_frames=16, out_px=6, t_reach=8, s_reach=3, edge_frac=0.0, shared_change=True)
    inj = gi.GFPInjectDataset([f for f, _ in fields], cfg, gi.InjectConfig(edge_px=1.0, label_factor=1.0), length=4, seed=0,
                              per_trial=2, rule="recnegerr", map_names=names, pairs=True, flip="both")
    vir = VirtualWindowDataset([(f.layout, f.stats) for f, _ in fields], cfg, length=4, seed=0, per_trial=2,
                               scene=SceneConfig(mode_prob=1.0), events=EventConfig(), map_names=names)
    fn = export(tmp_path / "exp" / "Path1" / "trial_004.h5", np.nan_to_num(np.nanmean(fields[0][1], 0), nan=1.0))
    found = {str(fn): {"file": fields[0][0].stats, "channel": 0, "box": list(BOX), "r": 1.0, "scale": 1.0}}
    real = WindowDataset([fn], cfg, load_stats([fn]), length=4, seed=0, regstats=found, map_names=names)
    for ds, prefixes in ((inj, ("", "pair_")), (vir, ("",)), (real, ("",))):
        for i in range(2):
            it = ds[i]
            for p in prefixes:
                w = {k: it[p + k] for k in sc.FIELDS}
                assert all(torch.isfinite(v).all() for v in w.values())
                assert w["shared_basis"].shape == (sc.N_BASIS, 12, 12) and w["shared_rhs"].shape == (32, sc.N_BASIS)
                assert (w["shared_gram"][5:28, 0, 0] > 0).any()
    with pytest.raises(ValueError, match="statistics files"):
        WindowDataset([fn], cfg, load_stats([fn]), length=4, seed=0)


def test_a_virtual_trials_modes_are_the_whole_fields(tmp_path):
    """What the other trials of a virtual trial would hold does not depend on the window, with and without the fit."""
    from slap2_f0.virtual import EventConfig, SceneConfig
    from slap2_f0.virtualdata import VirtualTemplate, virtual_trial
    from test_gfpinject import SESSION, write_field

    root = tmp_path / "reg" / SESSION / "motion_correction"
    f = [write_field(root, stem=f"E1T{k}DMD1", seed=k)[0] for k in (4, 5)][0]
    tp, names = VirtualTemplate.load(f.layout, f.stats), ("others_svd_var_share", "others_svd_w1", "others_n")
    a, b = ((0, 12, 0, 12), (2, 14, 4, 16))

    def maps(box, **kw):
        return virtual_trial(tp, box, SceneConfig(mode_prob=1.0), EventConfig(), np.random.default_rng(3), names, **kw)["maps"]

    first, moved, fitted = maps(a), maps(b), maps(b, shared=True)
    for k in names:
        assert np.isfinite(first[k][2:12, 4:12]).any()
        np.testing.assert_allclose(first[k][2:12, 4:12], moved[k][:10, :8], equal_nan=True, err_msg=k)
        np.testing.assert_allclose(moved[k], fitted[k], equal_nan=True, err_msg=k)


def test_train_with_every_option(tmp_path):
    """A run with every new option on injected fields and their pairs; the gates learn."""
    from slap2_f0.cli import main
    from test_gfpinject import MODEL, SESSION, write_field

    root = tmp_path / "reg" / SESSION / "motion_correction"
    for k in (4, 5, 6):
        write_field(root, stem=f"E1T{k}DMD1", seed=k)
    out = tmp_path / "out"
    args = ["train", str(tmp_path / "reg"), "--out", str(out), "--shares", "gfpinj=1", "--gfpinj_root",
            str(tmp_path / "reg"), "--gfpinj_holdout", "5", "--stats_width", "4", "--regstats", str(tmp_path / "reg"),
            "--svd_features", "--box_radius", "1", "--hp_width", "4", "--hp_temporal_dilations", "1",
            "--hp_spatial_dilations", "1", "--shared_change", "--others_maps", "--others_drop", "0.3", "--pair_w_mu",
            "1"] + MODEL
    with pytest.raises(SystemExit, match="session_maps"):  # refused before training: its checkpoints could not be read
        main(args + ["--session_maps"])
    assert not list(tmp_path.rglob("*.pt"))
    main(args)
    ck = torch.load(out / "last.pt", weights_only=False)
    assert ck["config"]["shared_change"] and ck["config"]["others_maps"] and ck["window"]["shared_change"]
    assert ck["model"]["head_shared.weight"].abs().max() > 0  # the gates learn


def depth_field(seed=0, noise=True):
    """A field that changes with depth (fast) and in brightness (slowly, and by single frames): movie, maps, mean image,
    the pixels' change per unit of depth, and the courses (depth, slow brightness, that of single frames)."""
    movie, maps, mean, _, _ = field(seed, sizes=(0.0, 0.0, 0.0), noise=noise)
    g = np.random.default_rng(seed + 50)
    a = ndimage.gaussian_filter(g.standard_normal((R, C)), 3.0)
    rel = np.where(np.isfinite(mean), 0.2 * a / a.std(), np.nan)
    z, slow, quick = 0.3 * g.standard_normal(T), 0.05 * np.sin(np.arange(T) / 20), 0.1 * (np.arange(T) % 15 == 7)
    movie = movie + mean * (z[:, None, None] * rel + (slow + quick)[:, None, None])
    maps = {**maps, "depth_rel": rel, "depth_n": np.where(np.isfinite(mean), 6.0, 0.0)}
    return movie.astype(np.float32), maps, mean, rel, (z, slow, quick)


def test_depth_in_place_of_the_modes():
    """The fit finds the change with depth; the brightness comes averaged over 0.5 and 2 s in place of the frame's; the
    sums of a part of the trial take the whole trial's."""
    movie, maps, mean, rel, (z, slow, quick) = depth_field()
    box = (10, 30, 20, 40)
    x, shared = window(movie, maps, mean, box, kind="depth")
    f = shared_features(x, shared, 0, T, 1, slice(None), slice(None), "depth")[0].numpy()
    want = z[:, None, None] * rel[10:30, 20:40]
    assert np.corrcoef(f[1].ravel(), want.ravel())[0, 1] > 0.95 and np.std(f[1]) == pytest.approx(np.std(want), rel=0.1)
    b = slow + quick
    b = b - b.mean()
    for k, sd in ((0, 40), (3, 160)):
        np.testing.assert_allclose(f[k], np.broadcast_to(f[k][:, :1, :1], f[k].shape))  # one value per frame
        got = f[k][:, 0, 0] - f[k][:, 0, 0].mean()
        smooth = sc.smoothed(b, np.ones(T), sd)
        assert np.abs(got - (smooth - smooth.mean())).max() < 0.01
        assert np.abs(np.diff(f[k][:, 0, 0])).max() < 0.005  # not the bright single frames
    sf = sc.SharedField(maps, mean, SCALE, kind="depth")
    rhs, gram = sf.sums(movie)
    w, part = sf.window(box, rhs, gram, 20, 16), sf.window(box, rhs[20:36], gram[20:36], 0, 16, sf.slow(rhs, gram)[20:36])
    for k in sc.FIELDS:
        np.testing.assert_allclose(part[k], w[k], err_msg=k)
    assert set(sc.maps_of("depth")) - set(sc.maps_of("modes")) == {"depth_rel", "depth_n"}
    with pytest.raises(ValueError, match="shared images"):
        sc.SharedField(maps, mean, SCALE, kind="other")
    plain = window(movie, maps, mean, box)[1]["slow"]  # the modes' network does not get it
    assert not plain.any()


def test_a_window_without_its_image_has_the_brightness_of_such_a_recording():
    """A training window whose image of the change with depth is left out carries all that a recording without a stack
    has: also the slow brightness, which is another once the depth is not fitted beside it."""
    from slap2_f0.data import drop_others

    movie, maps, mean, rel, _ = depth_field()
    rel = rel + 0.2  # a change with depth that looks like brightness in part
    maps = {**maps, "depth_rel": rel}
    movie = movie + (0.3 * np.sin(np.arange(len(movie)) / 15))[:, None, None].astype(np.float32) * mean * rel
    box, whole = (4, 24, 6, 26), sc.SharedField(maps, mean, 2.0, kind="depth")
    bare = sc.SharedField({**maps, "depth_rel": np.full_like(rel, np.nan), "depth_n": np.zeros_like(rel)}, mean, 2.0, kind="depth")
    sums = whole.sums(movie)
    want = bare.window(box, *bare.sums(movie), 20, 16)
    w = whole.window(box, *sums, 20, 16, alone=whole.slow_of(*sums, depth=False))
    kept, left = drop_others(w, 0.0, (0, 0)), drop_others(w, 1.0, (0, 0))
    assert set(kept) == set(left) == set(sc.FIELDS)
    for k in sc.FIELDS:
        np.testing.assert_array_equal(kept[k], w[k])
        np.testing.assert_allclose(left[k], want[k], rtol=1e-4, atol=1e-5 * max(np.abs(want[k]).max(), 1e-6), err_msg=k)
    assert np.abs(kept["shared_slow"] - left["shared_slow"]).max() > 0.01


def test_the_slow_brightness_is_made_once_for_a_pair(monkeypatch):
    """The windows of a trial and of its pair take turns with their sums; each one's brightness is computed once."""
    movie, maps, mean, *_ = depth_field()
    sf = sc.SharedField(maps, mean, SCALE, kind="depth")
    sums, calls, slow = [sf.sums(movie), sf.sums(1.1 * movie)], [], sf.slow
    monkeypatch.setattr(sf, "slow", lambda *a: calls.append(0) or slow(*a))
    for t in (0, 10, 20):
        for rhs, gram in sums:
            np.testing.assert_array_equal(sf.window((0, 8, 0, 8), rhs, gram, t, 5)["shared_slow"], slow(rhs, gram)[t:t + 5])
    assert len(calls) == 2


def test_a_field_without_a_stack():
    """Without a response to depth the network still gets brightness, shift and focus."""
    movie, maps, mean, _, _ = depth_field()
    maps = {**maps, "depth_rel": np.full((R, C), np.nan), "depth_n": np.zeros((R, C))}
    x, shared = window(movie, maps, mean, (10, 30, 20, 40), kind="depth")
    f = shared_features(x, shared, 0, T, 1, slice(None), slice(None), "depth")
    assert torch.isfinite(f).all() and not f[0, 1].any() and f[0, 0].any() and f[0, 2].any()
    assert sc.maps_of("depth") == sc.DEPTH_MAPS and "depth_rel" in ModelConfig(
        **KW, shared_change=True, shared_images="depth").input_maps()
    with pytest.raises(ValueError, match="shared_images"):
        ModelConfig(**KW, shared_change=True, shared_images="planes")


def test_the_network_with_depth():
    """It starts as the baseline times the changes with the gates of ``SHARED_START_DEPTH``, and a pixel's box in the
    hidden frames does not reach its baseline through the field's sums."""
    movie, maps, mean, *_ = depth_field()
    box = (10, 30, 20, 40)
    x, shared = window(movie, maps, mean, box, kind="depth")
    old, new = nets(shared_images="depth")
    np.testing.assert_allclose(new.head_shared.bias.detach().numpy(), SHARED_START_DEPTH)
    m = {k: torch.full((1, 20, 20), 0.5, dtype=torch.float64) for k in dict.fromkeys(old.cfg.needed_maps() + new.cfg.needed_maps())}
    mi = torch.from_numpy(mean[10:30, 20:40])[None]
    a, c = run(old, x, m, mi), run(new, x, m, mi, shared)
    f = shared_features(x, shared, 0, T, 1, slice(None), slice(None), "depth")
    want = (torch.tensor(SHARED_START_DEPTH).view(-1, 1, 1, 1) * f[0, :6]).sum(0).double()
    small = (torch.log(a[0][0] / x[0, 2]).abs() < 0.3) & (want.abs() < 0.05)
    ratio = torch.log(c[0] / a[0])[0]
    assert small.sum() > 100 and np.corrcoef(ratio[small], want[small])[0, 1] > 0.95
    for p in new.parameters():
        torch.nn.init.normal_(p, std=0.2)
    base = run(new, x, m, mi, shared)
    other = movie.copy()
    other[30, 19:22, 29:32] += 500
    x2, shared2 = window(other, maps, mean, box, kind="depth")
    for u, v in zip(base, run(new, x2, m, mi, shared2)):
        d = torch.log(v / u)[0].abs()
        assert d[30, 10, 10] < 1e-3 and d[30].max() > 0.05


def with_images(root, stems):
    """Depth images beside the statistics files of ``stems``."""
    from slap2_f0.depthimage import SUFFIX, write_image

    for k, stem in enumerate(stems):
        with h5py.File(root / f"{stem}_REGSTATS-80Hz.h5", "r") as f:
            shape = f["maps/mean"].shape[:0:-1]
        a = ndimage.gaussian_filter(np.random.default_rng(3).standard_normal(shape), 1.5)
        write_image(root / f"{stem}{SUFFIX}", (0.2 * a / a.std())[None].astype(np.float32), z=0.0)


def test_training_windows_with_depth(tmp_path):
    """The windows of the real, the injected and the virtual kind carry the response to depth and the slow brightness;
    the virtual trials change with depth and with the laser, blood and rows; their activity has a diffuse part."""
    from slap2_f0 import gfpinject as gi
    from slap2_f0.data import WindowConfig, WindowDataset
    from slap2_f0.stats import load_stats
    from slap2_f0.train import BRIGHTNESS, UPSTATES
    from slap2_f0.virtual import DiffuseConfig, EventConfig, SceneConfig
    from slap2_f0.virtualdata import VirtualWindowDataset
    from test_gfpinject import SESSION, write_field
    from test_mixdata import BOX
    from test_mixdata import write_trial as export
    from test_virtualdata import events_record

    root = tmp_path / "reg" / SESSION / "motion_correction"
    fields = [write_field(root, stem=f"E1T{k}DMD1", seed=k) for k in (4, 5, 6)]
    with_images(root, [f"E1T{k}DMD1" for k in (4, 5, 6)])
    names = ("slow_rel", "var_ph", "others_slow_rel")
    cfg = WindowConfig(out_frames=16, out_px=6, t_reach=8, s_reach=3, edge_frac=0.0, shared_change=True,
                       shared_images="depth", mask_synchrony=True, activity_mask=True)
    inj = gi.GFPInjectDataset([f for f, _ in fields], cfg, gi.InjectConfig(
        edge_px=1.0, label_factor=1.0, diffuse=DiffuseConfig(), designs={
            k: {**v, "n_sources": 3} for k, v in gi.read_designs("bursts,upstates").items()}), length=4,
        seed=0, per_trial=2, rule="recnegerr", map_names=names, pairs=True, flip="both")
    vir = VirtualWindowDataset([(f.layout, f.stats, events_record()) for f, _ in fields], cfg, length=4, seed=0,
                               per_trial=2, scene=SceneConfig(depth_prob=1.0, **{**BRIGHTNESS, "blood_prob": 1.0, "rows_prob": 1.0}),
                               events=EventConfig(sync_prob=1.0, diffuse=DiffuseConfig(), **UPSTATES), map_names=names)
    fn = export(tmp_path / "exp" / "Path1" / "trial_004.h5", np.nan_to_num(np.nanmean(fields[0][1], 0), nan=1.0))
    found = {str(fn): {"file": fields[0][0].stats, "channel": 0, "box": list(BOX), "r": 1.0, "scale": 1.0}}
    real = WindowDataset([fn], cfg, load_stats([fn]), length=4, seed=0, regstats=found, map_names=names)
    for ds, prefixes in ((inj, ("", "pair_")), (vir, ("",)), (real, ("",))):
        for i in range(2):
            it = ds[i]
            for p in prefixes:
                w = {k: it[p + k] for k in sc.FIELDS}
                assert all(torch.isfinite(v).all() for v in w.values())
                assert w["shared_basis"][1].abs().max() > 0 and not w["shared_basis"][2:4].any()
                assert w["shared_slow"].shape == (32, 2) and w["shared_slow"].abs().max() > 0


def test_real_windows_have_predictions_slow_brightness(tmp_path, monkeypatch):
    """A real window's slow brightness is what prediction makes of all the trial's frames, with the shared cache and
    without; the cache is used again, not for another trial's mean image."""
    from slap2_f0.data import WindowConfig, WindowDataset
    from slap2_f0.stats import load_stats
    from test_gfpinject import SESSION, write_field
    from test_mixdata import BOX
    from test_mixdata import write_trial as export

    root = tmp_path / "reg" / SESSION / "motion_correction"
    fields = [write_field(root, stem=f"E1T{k}DMD1", seed=k) for k in (4, 5)]
    with_images(root, ["E1T4DMD1", "E1T5DMD1"])
    cfg = WindowConfig(out_frames=16, out_px=6, t_reach=8, s_reach=3, edge_frac=0.0, shared_change=True, shared_images="depth")
    fn = str(export(tmp_path / "exp" / "Path1" / "trial_004.h5", np.nan_to_num(np.nanmean(fields[0][1], 0), nan=1.0)))
    found = {fn: {"file": fields[0][0].stats, "channel": 0, "box": list(BOX), "r": 1.0, "scale": 1.0}}

    def slow_of():
        ds = WindowDataset([fn], cfg, load_stats([fn]), length=2, seed=0, regstats=found, map_names=("var_ph",))
        ds[0]
        return ds, ds._slow(fn)

    ds, got = slow_of()
    tr, sf = ds._trial(fn), ds._fields[fn]
    movie = tr._f["movie"][tr.channel]
    movie[tr.discard] = np.nan
    sums = sf.sums(movie)
    np.testing.assert_allclose(got[:, :2], sf.slow(*sums), atol=1e-7)
    np.testing.assert_allclose(got[:, 2:], sf.slow(*sums, depth=False), atol=1e-7)
    assert got.shape == (tr.n_frames, 4) and got.std() > 0
    monkeypatch.setenv("SLAP2_F0_CACHE", str(tmp_path / "cache"))
    np.testing.assert_array_equal(slow_of()[1], got)
    kept = list((tmp_path / "cache" / "slow").iterdir())
    assert len(kept) == 1
    np.save(kept[0], got + 1)
    ds, again = slow_of()
    np.testing.assert_array_equal(again, got + 1)
    ds._fields[fn].weight[:] *= 2
    assert ds._slow_file(fn) != kept[0]
    kept[0].write_bytes(b"")  # unreadable: made again
    np.testing.assert_array_equal(slow_of()[1], got)


def test_a_virtual_trials_depth_and_activity(tmp_path):
    """The truth holds the change with depth and brightness, the activity its diffuse part, and the network's image is
    the recording's response."""
    from slap2_f0.virtual import DiffuseConfig, EventConfig, SceneConfig
    from slap2_f0.virtualdata import VirtualTemplate, virtual_trial
    from test_gfpinject import SESSION, write_field
    from test_virtualdata import events_record

    root = tmp_path / "reg" / SESSION / "motion_correction"
    f = [write_field(root, stem=f"E1T{k}DMD1", seed=k)[0] for k in (4, 5)][0]
    with_images(root, ["E1T4DMD1", "E1T5DMD1"])
    tp, box = VirtualTemplate.load(f.layout, f.stats, 0, events_record()), (2, 18, 3, 19)
    still = dict(bleach=0.0, global_sd=0.0, field_sd=0.0, fast_global_sd=0.0, fast_field_sd=0.0, slow_motion_sd_px=(0.0, 0.0))
    none = EventConfig(density_factor=(0.0, 0.0))

    def made(scene, events, seed=3, **kw):
        return virtual_trial(tp, box, scene, events, np.random.default_rng(seed), shared=True, shared_images="depth", **kw)

    a, b = made(SceneConfig(**still), none), made(SceneConfig(depth_prob=1.0, depth_size=(3.0, 3.0), **still), none)
    rel, known = tp.depth()["rel"][2:18, 3:19], tp.depth()["known"][2:18, 3:19]
    ok = np.isfinite(a["truth"]).all(0) & np.isfinite(b["truth"]).all(0) & known
    change = b["truth"][:, ok] / a["truth"][:, ok] - 1  # the same trial but for the depth
    first = np.linalg.svd(change - change.mean(0), full_matrices=False)[2][0]
    assert abs(np.corrcoef(first, rel[ok])[0, 1]) > 0.9 and np.std(change) > 1e-3
    assert np.abs(b["shared"][0].basis[1]).max() > 0
    # the image that the network is given: the scene's own response, or off by up to depth_image_error of the way to the
    # stack's, in the same trial otherwise
    d = tp.depth()
    d["stack"] = d["rel"] + np.nanstd(d["rel"][d["known"]]) * np.random.default_rng(0).standard_normal(d["rel"].shape)
    agree = []
    for error in (0.0, 0.6, 1.0):
        sf = made(SceneConfig(depth_prob=1.0, depth_image_error=error, **still), none)["shared"][0]
        x = sf.basis[1] / np.where(sf.basis[0] > 0, sf.basis[0], 1)
        use = d["known"] & (sf.basis[0] > 0)
        agree.append(np.corrcoef(x[use], d["rel"][use])[0, 1])
    assert agree[0] > 1 - 1e-6 and agree[0] > agree[1] > agree[2], agree
    # the diffuse part belongs to the activity
    dense = dict(density_factor=(3.0, 3.0), sync_prob=1.0, sync_share=(1.0, 1.0))
    plain = made(SceneConfig(**still), EventConfig(**dense))
    more = made(SceneConfig(**still), EventConfig(**dense, diffuse=DiffuseConfig(near=(0.3, 0.3), far=(0.3, 0.3))))
    assert np.nansum(more["activity"]) > 1.2 * np.nansum(plain["activity"]) > 0


def test_train_with_depth(tmp_path, capsys):
    """A run on real, injected and virtual windows with every option of the depth network; the injected fields' images in
    a folder of their own; the checkpoint names its images."""
    from slap2_f0.cli import main
    from slap2_f0.depthimage import SUFFIX
    from test_gfpinject import SESSION, write_field
    from test_mixdata import MODEL, SESSIONS, make_data

    data, reg, lays, _ = make_data(tmp_path, gfp=False)
    for f in sorted(reg.rglob("*_REGSTATS-80Hz.h5")):
        with h5py.File(f, "r+") as h:
            h["maps/sigma8_ph"] = np.full(h["maps/mean"].shape, 2.0, np.float32)
        with_images(f.parent, [f.name[:-len("_REGSTATS-80Hz.h5")]])
    root, store = tmp_path / "gfpreg" / SESSION / "motion_correction", tmp_path / "images" / SESSION
    store.mkdir(parents=True)
    for t in (4, 5):
        write_field(root, stem=f"E1T{t}DMD1", seed=t)
        with_images(root, [f"E1T{t}DMD1"])
        (root / f"E1T{t}DMD1{SUFFIX}").rename(store / f"E1T{t}DMD1{SUFFIX}")
    out = tmp_path / "out"
    args = ["train", str(data), "--out", str(out), "--shares", "real=0.4,gfpinj=0.3,virtual=0.3", "--regstats",
            f"{reg},{tmp_path / 'gfpreg'}", "--layouts", str(lays), "--gfpinj_root", str(tmp_path / "gfpreg"),
            "--gfpinj_holdout", "5", "--gfpinj_discards", "recnegerr", "--val_sessions", SESSIONS[3], "--stats_width", "4",
            "--steps", "3", "--val_every", "3", "--device", "cpu", "--activity_mask", "--mask_synchrony", "--box_radius", "1",
            "--hp_width", "4", "--hp_temporal_dilations", "1", "--hp_spatial_dilations", "1", "--shared_change",
            "--others_maps", "--others_drop", "0.3", "--shared_images", "depth", "--gfpinj_designs", "base,bursts,upstates",
            "--gfpinj_design_weights", "bursts=2", "--diffuse", "--sync_upstates", "--sync_prob", "0.6", "--virtual_depth",
            "0.8", "--virtual_brightness"] + MODEL
    with pytest.raises(SystemExit, match="depth_images"):
        main(args + ["--depth_images", str(tmp_path / "nowhere")])
    main(args + ["--depth_images", str(tmp_path / "images")])
    line = next(x for x in capsys.readouterr().out.splitlines() if x.startswith("depth images:"))
    have, total = (int(v) for v in line.split(":")[1].split(" trials")[0].split(" of "))
    assert have == total > 2 and "none in" not in line
    ck = torch.load(out / "last.pt", weights_only=False)
    assert ck["config"]["shared_images"] == ck["window"]["shared_images"] == "depth"
    assert ck["model"]["head_shared.weight"].abs().max() > 0


def test_statistics_in_use():
    """The report of the depth images counts the trials that the run draws from, not all that were paired."""
    from slap2_f0.train import _statistics_in_use

    found = {k: {"file": f"{k}_stats"} for k in ("a", "b", "v", "g", "h")}
    kd = {"gfp_train": ["g"], "gfp_val": ["h"], "templates": {"b": None, "v": None}}
    use = lambda shares: _statistics_in_use(shares, kd, found, ["a", "b"], ["v"])  # noqa: E731
    assert use(None) == use({"real": 1.0}) == ["v_stats", "a_stats", "b_stats"]
    assert use({"virtual": 1.0}) == ["v_stats", "b_stats"]
    assert use({"gfp": 0.5, "gfpinj": 0.5}) == ["v_stats", "g_stats", "h_stats"]
    assert _statistics_in_use(None, None, None, ["a"], []) == []
