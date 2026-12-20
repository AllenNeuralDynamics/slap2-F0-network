"""Session-level statistics maps: the trials of a path aligned by their mean images and pooled (frame-weighted
means, summed counts, sign-free shared-mode sizes), served as ``sess_<map>`` by ``trialmaps.read_maps``; the model's
session part starts at zero, so a checkpoint without it warm-starts exactly."""

import csv

import h5py
import numpy as np
import pytest
import torch
from scipy import ndimage

from slap2_f0 import sessionmaps as sm
from slap2_f0.model import ModelConfig, SlabBlindSpotNet, make_inputs, make_stats_from_maps
from slap2_f0.regmaps import export_maps
from slap2_f0.trialmaps import ALL_MAPS, read_maps
from slap2_f0.train import load_compatible
from slap2_f0.virtualdata import session_plane

R, C = 48, 60


def texture(seed=0, sigma=1.6):
    g = np.random.default_rng(seed)
    out = ndimage.gaussian_filter(g.standard_normal((R + 40, C + 40)), sigma)
    return out / out.std() * 3 + 50


def write_stats(fn, maps: dict):
    """A statistics file with these (rows, cols) maps (the file holds (channels, cols, rows)); the shared-mode
    maps from ``svd/weight_ph`` and ``svd/n_bins``."""
    fn.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(fn, "w") as f:
        for k, v in maps.items():
            if k.startswith("svd_w"):
                continue
            f.create_dataset(f"maps/{k}", data=np.swapaxes(np.asarray(v, np.float32)[None], 1, 2))
        w = np.stack([maps.get(f"svd_w{j}", np.zeros((R, C))) for j in (1, 2, 3)]) * np.sqrt(100)
        f["svd/weight_ph"] = np.swapaxes(w[None].astype(np.float32), -1, -2)
        f["svd/n_bins"] = np.int64(100)


def shifted(img, s):
    """``img`` on a grid whose content lies ``s`` further on: out(p + s) = img(p) (``shift_of``'s convention),
    cropped to (R, C) from the 20 px margin."""
    return ndimage.shift(img, np.asarray(s), order=3)[20:20 + R, 20:20 + C]


def test_shift_of_without_structure():
    """Mean images without structure (or without overlap) give no shift, not the search's corner."""
    flat = np.full((R, C), 7.0)
    np.testing.assert_array_equal(sm.shift_of(flat, flat), [0.0, 0.0])
    np.testing.assert_array_equal(sm.shift_of(flat, np.full((R, C), np.nan)), [0.0, 0.0])


def test_shift_of_recovers_sub_pixel_shifts():
    base = texture()
    ref = base[20:20 + R, 20:20 + C]
    for s in ((0.0, 0.0), (0.7, -1.3), (-1.6, 0.4), (3.0, 2.2)):
        img = shifted(base, s)
        img[:3] = np.nan  # rows without data
        got = sm.shift_of(ref, img)
        assert np.abs(got - s).max() < 0.08, (s, got)


def test_failed_registrations_left_out(tmp_path):
    """Trials the session's trial table marks as failed to register are not siblings: neither pooled nor the
    reference grid, though their files lie beside the others."""
    giant = pytest.importorskip("giant_python.io.hdf5")
    folder = tmp_path / "sess" / "motion_correction"
    files = [folder / f"E1T{k}DMD1_REGSTATS-80Hz.h5" for k in (1, 2, 3)]
    for k, f in enumerate(files):
        write_stats(f, {"mean": texture(k)[:R, :C], "n_valid": np.ones((R, C))})
    assert sm.siblings(files[2]) == files
    giant.save_struct_h5(tmp_path / "sess" / "trial_table.h5", {
        "filename": np.array([["a.dat", "b.dat", "c.dat"]], dtype=object),
        "motion_correction": {"registration_failed": np.array([[1.0, 0.0, 0.0]])}})
    assert sm.siblings(files[2]) == files[1:]
    assert sm.siblings(files[0]) == files[1:]  # a failed trial's session maps come from the others
    # every trial failed (a one-trial session, say): an error, not the failed registration's maps
    one = tmp_path / "one" / "motion_correction" / "E1T1DMD1_REGSTATS-80Hz.h5"
    write_stats(one, {"mean": texture(0)[:R, :C], "n_valid": np.ones((R, C))})
    giant.save_struct_h5(tmp_path / "one" / "trial_table.h5", {
        "filename": np.array([["a.dat"]], dtype=object),
        "motion_correction": {"registration_failed": np.array([[1.0]])}})
    with pytest.raises(ValueError, match="no trial of this session and path registered"):
        sm.siblings(one)


def test_shifted_trials_keep_their_edges(tmp_path):
    """The session maps are pooled on a canvas around the first trial's grid: a trial shifted by a row keeps its
    first row's data in its own session maps (on the first trial's grid alone that row falls off)."""
    base = texture(0)
    folder = tmp_path / "motion_correction"
    files = []
    for k, s in enumerate(((0.0, 0.0), (1.0, 0.0))):
        files.append(folder / f"E1T{k + 1}DMD1_REGSTATS-80Hz.h5")
        write_stats(files[-1], {"mean": shifted(base, s), "n_valid": np.full((R, C), 100.0)})
    got = sm.session_maps(files[1], ("sess_mean", "sess_n_valid"))
    inner = slice(6, C - 6)
    assert np.isfinite(got["sess_mean"][0, inner]).all()
    assert np.abs(got["sess_mean"][0, inner] - shifted(base, (1.0, 0.0))[0, inner]).max() < 0.05 * np.ptp(base)
    np.testing.assert_allclose(got["sess_n_valid"][0, inner], 100.0, rtol=0.05)  # this trial's frames alone
    np.testing.assert_allclose(got["sess_n_valid"][R // 2, inner], 200.0, rtol=0.05)  # both trials'


def test_pooled_maps(tmp_path):
    """Three trials of path 1 (and one of path 2, not pooled), on grids shifted from each other: the mean-type
    maps are the n_valid-weighted mean, the counts the sum, the shared-mode weights the root of the weighted mean
    of their squares, each on the trial's own grid."""
    base, slow, svd = texture(0), texture(1, sigma=3.0) - 50, texture(2, sigma=3.0) - 50  # maps smooth: two bilinear moves keep them
    shifts = [(0.0, 0.0), (0.6, -0.4), (-0.9, 1.1)]
    nval = [100.0, 300.0, 200.0]
    folder = tmp_path / "motion_correction"
    files = []
    for k, (s, n) in enumerate(zip(shifts, nval)):
        n_fast = np.full((R, C), 10.0 * (k + 1))
        if k:
            n_fast[30:, 40:] = np.nan  # only the first trial has counts there
        maps = {"mean": shifted(base, s), "n_valid": np.full((R, C), n), "slow_rel": (k + 1) * shifted(slow, s),
                "n_fast": n_fast, "svd_w1": (-1) ** k * (k + 1) * shifted(svd, s)}
        files.append(folder / f"E1T{k + 1}DMD1_REGSTATS-80Hz.h5")
        write_stats(files[-1], maps)
    write_stats(folder / "E1T1DMD2_REGSTATS-80Hz.h5", {"mean": base[:R, :C], "n_valid": np.ones((R, C)),
                                                       "slow_rel": np.ones((R, C)), "n_fast": np.ones((R, C))})
    assert sm.siblings(files[1]) == files
    w = np.array(nval) / sum(nval)
    names = ("sess_slow_rel", "sess_n_fast", "sess_svd_w1", "sess_mean")
    for k, f in enumerate(files):
        got = sm.session_maps(f, names)
        inner = (slice(6, R - 6), slice(6, C - 6))
        want_slow = sum(w[j] * (j + 1) for j in range(3)) * shifted(slow, shifts[k])
        assert np.abs(got["sess_slow_rel"][inner] - want_slow[inner]).max() < 0.05 * np.abs(want_slow).max()
        np.testing.assert_allclose(got["sess_n_fast"][6:24, 6:30], 60.0, rtol=1e-6)  # summed over the trials
        assert np.nanmax(np.abs(got["sess_n_fast"][36:R - 6, 46:C - 6] - 10.0)) < 0.5  # one trial's: not three times
        want_svd = np.sqrt(sum(w[j] * (j + 1) ** 2 for j in range(3))) * np.abs(shifted(svd, shifts[k]))
        away = np.abs(want_svd[inner]) > 0.25 * want_svd.max()  # interpolated squares bend at zero crossings
        assert np.abs(got["sess_svd_w1"][inner] - want_svd[inner])[away].max() < 0.06 * want_svd.max()
        assert np.abs(got["sess_mean"][inner] - shifted(base, shifts[k])[inner]).max() < 0.05 * np.ptp(base)
    # served by read_maps (with a box), and scaled into an export's units by export_maps
    box = (5, 25, 10, 40)
    both = read_maps(files[1], ("slow_rel", "sess_slow_rel", "sess_mean"), 0, box)
    np.testing.assert_allclose(both["sess_slow_rel"], sm.session_maps(files[1], ("sess_slow_rel",))["sess_slow_rel"][5:25, 10:40])
    rec = {"file": str(files[1]), "channel": 0, "box": list(box), "scale": 2.0}
    ex = export_maps(rec, ("sess_mean", "slow_rel"))
    np.testing.assert_allclose(ex["sess_mean"], 2.0 * both["sess_mean"], rtol=1e-6)
    np.testing.assert_allclose(ex["slow_rel"], both["slow_rel"], rtol=1e-6)


def model_kw():
    return dict(gap=2, width=4, temporal_dilations=[1, 2], spatial_dilations=[1, 1], window_reach=6, checkpoint=False,
                stats_width=6, campbell_features=True, count_features=True, svd_features=True)


def test_session_part_warm_starts_exactly():
    """The session part has the trial parts' channels; a checkpoint without it loads with the part's weights at
    zero, and the outputs are the checkpoint's whatever the session maps are."""
    cfg = ModelConfig(**model_kw(), session_maps=True)
    parts = dict(cfg.stats_input_parts())
    for g in ("base", "campbell", "counts", "svd"):  # each group of the session's features a part of its own
        assert parts[f"session_{g}"] == parts[g]
    assert "sess_mean" in cfg.needed_maps() and "sess_svd_w3" in cfg.needed_maps()
    assert not any(k.startswith("sess_") for k in ModelConfig(**model_kw()).needed_maps())
    torch.manual_seed(0)
    old = SlabBlindSpotNet(ModelConfig(**model_kw())).double().eval()
    for p in old.parameters():
        torch.nn.init.normal_(p, std=0.2)
    new = SlabBlindSpotNet(cfg).double().eval()
    load_compatible(new, old.state_dict(), old.cfg)
    g = torch.Generator().manual_seed(1)
    H = W = 16
    movie = 20 + torch.rand(1, 30, H, W, generator=g, dtype=torch.float64) * 5
    mean = movie.mean(1)
    scale, gain = torch.tensor([20.0], dtype=torch.float64), torch.tensor([1.0], dtype=torch.float64)
    maps = {k: torch.rand(1, H, W, generator=g, dtype=torch.float64) * 3 + 0.5 for k in cfg.needed_maps()}
    maps["sess_mean"] = mean * 1.1
    x = make_inputs(movie, mean, torch.ones(1, H, W, dtype=torch.float64), scale, movie.var(1), gain)
    region = (slice(None), slice(None), slice(None))
    with torch.no_grad():
        a = old(x, scale, gain, region, stats=make_stats_from_maps(mean, scale, gain, maps, old.cfg))
        b = new(x, scale, gain, region, stats=make_stats_from_maps(mean, scale, gain, maps, cfg))
        maps2 = dict(maps, **{k: v * 5 for k, v in maps.items() if k.startswith("sess_")})
        c = new(x, scale, gain, region, stats=make_stats_from_maps(mean, scale, gain, maps2, cfg))
    for u, v, z in zip(a, b, c):
        torch.testing.assert_close(u, v)
        torch.testing.assert_close(u, z)
    # a session-maps checkpoint warm-starts a model with a group more (its trial and session columns start at 0)
    kw = dict(model_kw(), count_features=False)
    small = SlabBlindSpotNet(ModelConfig(**kw, session_maps=True)).double().eval()
    for p in small.parameters():
        torch.nn.init.normal_(p, std=0.2)
    grown = SlabBlindSpotNet(ModelConfig(**model_kw(), session_maps=True)).double().eval()
    load_compatible(grown, small.state_dict(), small.cfg)
    with torch.no_grad():
        e = small(x, scale, gain, region, stats=make_stats_from_maps(mean, scale, gain, maps, small.cfg))
        f = grown(x, scale, gain, region, stats=make_stats_from_maps(mean, scale, gain, maps, grown.cfg))
    for u_, v_ in zip(e, f):
        torch.testing.assert_close(u_, v_)
    # once trained, the session part counts
    torch.nn.init.normal_(new.stats.inp.weight, std=0.2)
    with torch.no_grad():
        d = new(x, scale, gain, region, stats=make_stats_from_maps(mean, scale, gain, maps2, cfg))
    assert (d[0] - b[0]).abs().max() > 1e-6


def test_virtual_trials_are_their_own_session():
    maps = {"slow_rel": np.array([[1.0, -2.0]]), "svd_w1": np.array([[-0.5, 0.2]]), "mean": np.array([[3.0, 4.0]])}
    np.testing.assert_array_equal(session_plane(maps, "slow_rel"), maps["slow_rel"])
    np.testing.assert_array_equal(session_plane(maps, "sess_slow_rel"), maps["slow_rel"])
    np.testing.assert_array_equal(session_plane(maps, "sess_svd_w1"), [[0.5, 0.2]])
    np.testing.assert_array_equal(session_plane(maps, "sess_mean"), maps["mean"])


@pytest.mark.parametrize("session", ["fixed", "cumulant"])
def test_injected_session_maps(tmp_path, session):
    """The loader's session maps: the original's plus the trial's change (fixed: all of it; cumulant: one over
    the session's trials); counts unchanged; with fixed sources a session's placements repeat across trials."""
    from slap2_f0 import gfpinject as gi
    from slap2_f0.data import WindowConfig
    from test_gfpinject import SESSION, injection, write_field

    root = tmp_path / SESSION / "motion_correction"
    fl, _ = write_field(root, stem="E1T4DMD1", seed=0)
    write_field(root, stem="E1T5DMD1", seed=1)
    names = ("slow_rel", "fast_rel", "var_ph", "n_fast", "sess_fast_rel", "sess_n_fast", "sess_mean")
    cfg = WindowConfig(out_frames=32, out_px=8, t_reach=20, s_reach=4)
    ds = gi.GFPInjectDataset([fl], cfg, gi.InjectConfig(session=session), length=4, map_names=names, rule="recnegerr")
    box = (2, 18, 3, 19)
    tr = ds.render_trial(0, box, injection(size=8.0), np.random.default_rng(3))
    mi, mo = tr["maps_inj"], tr["maps_orig"]
    if session == "fixed":
        share = 1.0
    else:  # this trial's valid frames over those pooled into the map, at each pixel (about a half: two trials
        # of one length), close to its frames over the session's
        from slap2_f0.trialmaps import _crop_box

        w = read_maps(fl.stats, ("n_valid", "sess_n_valid", "fast_rel"), 0, box)
        den = _crop_box(sm.session_maps(fl.stats, ("sess_fast_rel",), 0, weights=True)["sess_fast_rel"], box)
        with np.errstate(invalid="ignore", divide="ignore"):
            share = np.clip(np.nan_to_num(np.where(den > 0, w["n_valid"] / den, 0.0)), 0, 1)
            frames = np.nan_to_num(w["n_valid"] / w["sess_n_valid"])
        assert abs(np.median(share[share > 0]) - 0.5) < 0.01
        here = np.isfinite(w["fast_rel"])  # where the trial's map has a value (elsewhere it changes nothing)
        assert np.abs(share - frames)[here].max() < 0.02
    d = np.nan_to_num(mi["fast_rel"] - mo["fast_rel"])
    assert np.nanmax(np.abs(d)) > 0.1
    np.testing.assert_allclose(np.nan_to_num(mi["sess_fast_rel"] - mo["sess_fast_rel"]), share * d, atol=1e-9)
    np.testing.assert_array_equal(mi["sess_n_fast"], mo["sess_n_fast"])
    assert np.nanmax(mi["sess_mean"] - mo["sess_mean"]) > 0
    if session == "fixed":  # a session's placements: the same tissue in every trial of the session
        f5 = [f for f in gi.find_fields([tmp_path]) if f.trial == 5][0]
        both = gi.GFPInjectDataset([fl, f5], cfg, gi.InjectConfig(session=session, label_factor=1.0, edge_px=1.0),
                                   length=4, map_names=names, rule="recnegerr")
        got = []
        for i in (0, 1):
            _, summ, layout, _, _ = both._field(i)
            _, shift = both._session_candidates(both.fields[i])
            a = both.draw_injection(summ, layout, np.random.default_rng(1), (-50, 80, -50, 80), both.fields[i])
            got.append(a.positions - shift)  # back on the session's reference grid
        assert len(got[0]) and np.allclose(got[0], got[1])
        seen = {tuple(map(tuple, both.draw_injection(summ, layout, np.random.default_rng(s), (-50, 80, -50, 80),
                                                     both.fields[1]).positions)) for s in range(40)}
        assert len(seen) <= both.inject.placements * len(gi.DESIGNS)
        # without session maps the sources are each trial's own
        plain = gi.GFPInjectDataset([fl], cfg, gi.InjectConfig(session=session, label_factor=1.0, edge_px=1.0),
                                    length=4, map_names=("slow_rel",), rule="recnegerr")
        _, summ, layout, _, _ = plain._field(0)
        own = {tuple(map(tuple, plain.draw_injection(summ, layout, np.random.default_rng(s), (-50, 80, -50, 80),
                                                     plain.fields[0]).positions)) for s in range(40)}
        assert len(own) > plain.inject.placements * len(gi.DESIGNS)


def test_cumulant_share_per_map(tmp_path):
    """With session cumulant, a trial's share of a session map is its frames over those pooled into that map: a
    sibling whose map has no value adds no frames (the trial takes all of that map's change) while it still
    halves the change of a map both trials have."""
    from slap2_f0 import gfpinject as gi
    from slap2_f0.data import WindowConfig
    from test_gfpinject import SESSION, injection, write_field

    root = tmp_path / SESSION / "motion_correction"
    fl, _ = write_field(root, stem="E1T4DMD1", seed=0)
    write_field(root, stem="E1T5DMD1", seed=1)
    with h5py.File(root / "E1T5DMD1_REGSTATS-80Hz.h5", "r+") as f:  # the sibling has no slow_rel anywhere
        f["maps"]["slow_rel"][...] = np.nan
    names = ("slow_rel", "fast_rel", "sess_slow_rel", "sess_fast_rel")
    cfg = WindowConfig(out_frames=32, out_px=8, t_reach=20, s_reach=4)
    ds = gi.GFPInjectDataset([fl], cfg, gi.InjectConfig(session="cumulant"), length=4, map_names=names,
                             rule="recnegerr")
    tr = ds.render_trial(0, (2, 18, 3, 19), injection(size=8.0), np.random.default_rng(3))
    mi, mo = tr["maps_inj"], tr["maps_orig"]
    for k, share in (("slow_rel", 1.0), ("fast_rel", 0.5)):
        d = np.nan_to_num(mi[k] - mo[k])
        moved = np.nan_to_num(mi[f"sess_{k}"] - mo[f"sess_{k}"])
        big = np.abs(d) > 0.05 * np.abs(d).max()
        assert big.sum() > 5, k
        assert abs(np.median(moved[big] / d[big]) - share) < 0.02, k
    np.testing.assert_allclose(np.nan_to_num(mi["sess_slow_rel"] - mo["sess_slow_rel"]),
                               np.nan_to_num(mi["slow_rel"] - mo["slow_rel"]), atol=1e-9)


def test_session_only_shared_modes_and_one_alignment(tmp_path, monkeypatch):
    """svd full with only session shared-mode maps asked for: the modes are estimated again on the whole injected
    field (the sources kept over the whole field), as when the trial's map is asked for too. A session is aligned
    once, whatever maps are asked for afterwards, and the pooled maps do not depend on what was asked before."""
    from slap2_f0 import gfpinject as gi
    from slap2_f0.data import WindowConfig
    from test_gfpinject import SESSION, injection, write_field

    root = tmp_path / SESSION / "motion_correction"
    fl, _ = write_field(root, stem="E1T4DMD1", seed=0)
    write_field(root, stem="E1T5DMD1", seed=1)
    cfg = WindowConfig(out_frames=32, out_px=8, t_reach=20, s_reach=4)
    box = (2, 18, 3, 19)
    got = {}
    for label, svd, names in (("session", "full", ("sess_svd_w1",)), ("both", "full", ("svd_w1", "sess_svd_w1")),
                              ("fixed", "fixed", ("sess_svd_w1",))):
        ds = gi.GFPInjectDataset([fl], cfg, gi.InjectConfig(svd=svd), length=2, rule="recnegerr", map_names=names)
        assert ds._full_svd() == (svd == "full")
        got[label] = ds.render_trial(0, box, injection(size=8.0), np.random.default_rng(5))["maps_inj"]["sess_svd_w1"]
        kept = []
        monkeypatch.setattr(ds, "draw_injection", lambda *a, keep_all=False, _d=ds.draw_injection, **k:
                            kept.append(keep_all) or _d(*a, keep_all=keep_all, **k))
        ds[0]
        assert kept == [svd == "full"], label
    np.testing.assert_allclose(got["session"], got["both"], rtol=1e-12, atol=1e-12)
    assert np.nanmax(np.abs(got["session"] - got["fixed"])) > 0
    # the alignment is cached per session and channel: other maps reuse it, and pool alike in any order
    sm._CACHE.clear()
    calls = []
    real = sm.shift_of
    monkeypatch.setattr(sm, "shift_of", lambda *a, **k: calls.append(1) or real(*a, **k))
    files = sm.siblings(fl.stats)
    first = sm.pooled(files, ("mean",), 0)["shifts"]
    a = sm.pooled(files, ("slow_rel", "n_valid"), 0)
    sm.session_maps(fl.stats, ("sess_fast_rel",), 0)
    assert len(calls) == 1  # one sibling aligned to the first, once
    sm._CACHE.clear()
    b = sm.pooled(files, ("n_valid", "slow_rel", "var_ph"), 0)
    for k in ("slow_rel", "n_valid"):
        np.testing.assert_array_equal(a["maps"][k], b["maps"][k])
    assert all(np.array_equal(first[f], b["shifts"][f]) for f in first)


def test_train_with_session_maps(tmp_path, capsys):
    """A run on loader-injected fields with the session part (fields of two trials: the session maps pool them)."""
    from slap2_f0.cli import main
    from test_gfpinject import MODEL, SESSION, write_field

    root = tmp_path / "reg" / SESSION / "motion_correction"
    write_field(root, stem="E1T4DMD1", seed=0)
    write_field(root, stem="E1T5DMD1", seed=1)
    out = tmp_path / "out"
    main(["train", str(tmp_path / "reg"), "--out", str(out), "--shares", "gfpinj=1", "--gfpinj_root",
          str(tmp_path / "reg"), "--gfpinj_holdout", "5", "--stats_width", "4", "--regstats", str(tmp_path / "reg"),
          "--session_maps", "--count_features"] + MODEL)
    rows = list(csv.DictReader(open(out / "metrics.csv")))
    assert all(np.isfinite(float(r["gfpinj_mse_net"])) for r in rows)
    ck = torch.load(out / "best.pt", weights_only=False)
    assert ck["config"]["session_maps"] is True
    assert ck["model"]["stats.inp.weight"].shape[1] == 2 * (10 + 4)


def test_predict_registered_reads_the_session(tmp_path):
    """predict-registered gives a model with the session part the session maps of the statistics files beside
    the movie: another trial's maps change a trial's baseline; the stream engine (--fast) gives the same."""
    from dataclasses import asdict

    from slap2_f0.cli import main
    from slap2_f0.data import WindowConfig
    from slap2_f0.trialmaps import MAPS
    from test_model_stats import activate
    from test_registered import _write_registered
    from test_registered_speed import _alignment

    rng = np.random.default_rng(6)
    T, Rr, Cc = 120, 24, 26
    moco = tmp_path / "motion_correction"
    moco.mkdir()

    def write_maps(stem, seed):
        g = np.random.default_rng(seed)
        with h5py.File(moco / f"{stem}_REGSTATS-80Hz.h5", "w") as f:
            for k in MAPS + ("mean", "n_valid"):  # the file holds (channels, cols, rows)
                a = g.standard_normal((2, Cc, Rr)).astype(np.float32)
                f.create_dataset(f"maps/{k}", data=(np.abs(a) + 1) * (10 if k in ("mean", "n_valid") else 1)
                                 if k in ("var_ph", "mean", "n_valid") else a)

    for k, stem in enumerate(("E1T1DMD1", "E1T2DMD1")):
        act = rng.poisson(5.0 + 5 * rng.random((Rr, Cc)), (T, Rr, Cc)).astype(np.float32)
        _write_registered(moco, stem, act, np.full((T, Rr, Cc), 100, np.float32), "h5")
        _alignment(moco / f"{stem}_ALIGNMENTDATA.h5", T, Rr, Cc, seed=k)
        write_maps(stem, k)
    torch.manual_seed(5)
    cfg = ModelConfig(gap=2, width=4, temporal_dilations=[1, 2], spatial_dilations=[1, 1], full_res_blocks=1,
                      window_reach=6, checkpoint=False, fuse_blocks=1, stats_width=6, session_maps=True)
    model = SlabBlindSpotNet(cfg).eval()
    activate(model)
    torch.nn.init.normal_(model.stats.inp.weight, std=0.3)  # the session part acts
    wcfg = WindowConfig(out_frames=16, out_px=8, t_reach=cfg.gap + 1 + cfg.temporal_reach, s_reach=cfg.spatial_reach)
    ck = tmp_path / "ck.pt"
    torch.save({"model": model.state_dict(), "config": asdict(cfg), "window": asdict(wcfg), "step": 3}, ck)
    common = ["predict-registered", str(moco), "--ckpt", str(ck), "--device", "cpu", "--out_frames", "64",
              "--files", "E1T1DMD1_REGISTERED", "--sd"]
    main(common + ["--out", str(tmp_path / "a")])
    main(common + ["--out", str(tmp_path / "fast"), "--fast", "--stream_frames", "40"])
    sm._CACHE.clear()
    write_maps("E1T2DMD1", 99)  # another trial of the session
    main(common + ["--out", str(tmp_path / "b")])
    got = {}
    for d in ("a", "b", "fast"):
        with h5py.File(tmp_path / d / "E1T1DMD1_BASELINE-80Hz.h5", "r") as f:
            got[d] = f["baseline"][()].astype(np.float32)
    ok = np.isfinite(got["a"])
    assert ok.mean() > 0.8
    assert np.abs(got["a"] - got["b"])[ok].max() > 1e-2  # the other trial's maps are read
    np.testing.assert_allclose(got["fast"][ok], got["a"][ok], rtol=2 ** -10, atol=1e-6)


def test_fractional_shifts_keep_the_corners(tmp_path):
    """Two fully valid trials a fraction of a pixel apart along both axes: every pixel of each trial, its corners
    included, has session maps and a session count (no support cut-off at the canvas's partial pixels)."""
    base = texture(0)
    folder = tmp_path / "motion_correction"
    files = []
    for k, s in enumerate(((0.0, 0.0), (0.4, 0.4))):
        files.append(folder / f"E1T{k + 1}DMD1_REGSTATS-80Hz.h5")
        write_stats(files[-1], {"mean": shifted(base, s), "n_valid": np.full((R, C), 100.0)})
    for f in files:
        got = sm.session_maps(f, ("sess_mean", "sess_n_valid"))
        assert np.isfinite(got["sess_mean"]).all() and np.isfinite(got["sess_n_valid"]).all()
        assert got["sess_n_valid"].min() >= 100.0 - 1e-6  # at least the trial's own frames
        np.testing.assert_allclose(got["sess_n_valid"][R // 2, C // 2], 200.0)


def test_session_part_masked_like_the_trial():
    """The session part has no data where the trial's mean image has none (the loader's rejected pixels), as at
    inference, where every map is masked by the valid pixels: finite session maps there change nothing."""
    cfg = ModelConfig(**model_kw(), session_maps=True)
    g = torch.Generator().manual_seed(2)
    H = W = 8
    mean = 20 + torch.rand(1, H, W, generator=g, dtype=torch.float64)
    mean[0, 2, 3] = float("nan")
    scale, gain = torch.tensor([20.0], dtype=torch.float64), torch.tensor([1.0], dtype=torch.float64)
    maps = {k: torch.rand(1, H, W, generator=g, dtype=torch.float64) * 3 + 0.5 for k in cfg.needed_maps()}
    maps["sess_mean"] = mean.nan_to_num(21.0) * 1.1  # finite where the trial has no data
    masked = {k: (torch.where(torch.isfinite(mean), v, torch.full_like(v, float("nan"))) if k.startswith("sess_")
                  else v) for k, v in maps.items()}
    a = make_stats_from_maps(mean, scale, gain, maps, cfg)
    b = make_stats_from_maps(mean, scale, gain, masked, cfg)
    torch.testing.assert_close(a, b, equal_nan=True)
