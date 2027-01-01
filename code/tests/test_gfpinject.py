"""Events injected by the loader into GFP recordings: the injected window is the original plus the engine's render
of the events, the maps are those of the injected movie, and the items carry both windows."""

import csv
import json

import h5py
import numpy as np
import pytest
import torch

from slap2_f0 import gfpinject as gi, trialmaps
from slap2_f0.data import WindowConfig
from slap2_f0.rawsim import FrameEngine, PhotonModel, read_layout
from slap2_f0.trialmaps import (ALL_MAPS, COUNT_MAPS, GEOMETRY, MAPS, SVD_MAPS, _regression_weights, gain_curves,
                                trial_maps)
from slap2_f0.virtual import render
from test_rawsim import make_layout

N_FRAMES = 640
TERMS = {"var_q": 0.5, "var_qa": 0.05, "slow_q": 0.01, "slow_qa": 0.001, "fast_q": 0.45, "fast_qa": 0.04,
         "fast_q3": 0.3, "fast_q3a": 0.01, "fast_q3b": 0.01}
SESSION = "847983_2026-02-24_08-47-45"


def write_field(folder, seed=0, stem="E1T4DMD1", layout_folder=None):
    """A GFP field's original registration: layout, registered movie (the engine's frames of photon samples of a
    tissue), alignment file and statistics file (moments, gain curves, geometry terms, shared modes)."""
    folder.mkdir(parents=True, exist_ok=True)
    lay = make_layout(seed=seed, holes=0.0, n_frames=N_FRAMES)
    t = np.arange(N_FRAMES)
    lay["frames/motion"] = 0.3 * np.stack([np.sin(t / 7.0), np.cos(t / 11.0)], 1)
    at = lay["attrs"]
    last = int(lay["frames/lines"][-1])
    at["n_cycles"] = (last + at["reach_lines"]) // at["lines_per_cycle"] + 3
    at["total_lines"] = (at["cycle0"] + at["n_cycles"]) * at["lines_per_cycle"]
    at.update(line_period_s=1e-3, align_hz=80.0, num_channels=1)
    lay["photon/burst_counts"] = np.array([[1, 1, 0, 0, 0]])
    lay["photon/burst_examples"] = np.array([[4, 4, 0, 0]])
    lay["photon/burst_1"] = np.full((1, 4, 1), 100, dtype=np.int16)
    lay["photon/burst_2"] = np.full((1, 4, 2), 50, dtype=np.int16)
    lay["photon/burst_3"] = np.zeros((1, 4, 3), dtype=np.int16)
    lay["photon/burst_4"] = np.zeros((1, 4, 4), dtype=np.int16)
    lf = (layout_folder or folder) / f"{stem}_F0LAYOUT.h5"
    lf.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(lf, "w") as f:
        for k, v in at.items():
            f.attrs[k] = v
        for k, v in lay.items():
            if k != "attrs":
                f[k] = v
    layout = read_layout(lf)
    model = PhotonModel.from_layout(layout)
    eng = FrameEngine(layout, upstream=model.reach)
    shape = eng.shape[1:]
    rr, cc = np.mgrid[0:shape[0], 0:shape[1]]
    tissue = 0.4 + 0.3 * np.exp(-((rr - 9.0) ** 2 + (cc - 8.0) ** 2) / 12.0) + 0.2 * (cc < 12)
    tissue = tissue + 1.6 * (np.abs(rr - 10.0) < 1.5)  # a bright dendrite: labeled pixels for the sources
    area = eng.tissue_area()
    pad = max(0, -area[0], -area[2], area[1] - shape[0], area[3] - shape[1])
    grid = np.pad(tissue, pad, mode="edge")[area[0] + pad:area[1] + pad, area[2] + pad:area[3] + pad]
    rng = np.random.default_rng(seed + 1)
    got = render(eng, model, grid[None], (area[0], area[2]), rng=rng, keep_samples=True)
    movie = got["movie"].astype(np.float32)
    mv = folder / f"{stem}_REGISTERED_DOWNSAMPLED-80Hz.h5"
    with h5py.File(mv, "w") as f:  # pages (cols, rows), one chunk per page as GIAnT-Python writes them
        pages = np.ascontiguousarray(movie.transpose(0, 2, 1))
        f.create_dataset("data", data=pages, chunks=(1,) + pages.shape[1:], compression="gzip")
    with h5py.File(folder / f"{stem}_ALIGNMENTDATA.h5", "w") as f:
        f["numChannels"] = np.array([[1.0]])
        f["alignHz"] = np.array([[80.0]])
        f["recNegErr"] = np.zeros((1, N_FRAMES))
        f["motionDSr"], f["motionDSc"] = lay["frames/motion"][:, 0][None], lay["frames/motion"][:, 1][None]
    curves = gain_curves(got["samples"], eng.photon_next)
    geometry = {k: np.full(shape, v) for k, v in TERMS.items()}
    maps = trial_maps(movie, geometry, curves, None, names=MAPS + COUNT_MAPS)
    for k in COUNT_MAPS:
        maps[k] = np.where(maps["n_valid"] > 0, maps[k], np.nan)
    nb = N_FRAMES // 8
    u = np.linalg.qr(np.random.default_rng(seed + 2).standard_normal((nb, 3)))[0]
    w = _regression_weights(gi._bins8(movie), u).T.reshape(3, *shape)
    g = gi.gains_at(curves, np.nan_to_num(maps["mean"]))
    sigma8 = np.sqrt(maps["mean"] * (g["g2"] + 2 * g["c2"] * TERMS["var_qa"] / TERMS["var_q"]) * 0.125)
    st = folder / f"{stem}_REGSTATS-80Hz.h5"
    with h5py.File(st, "w") as f:
        for name in ("mean", "n_valid", "var", "slow_var", "fast_var", "fast_m3", "n_fast", "n_blocks") + MAPS:
            f.create_dataset(f"maps/{name}", data=np.swapaxes(np.asarray(maps[name], np.float32)[None], 1, 2))
        for name, full in list(geometry.items()) + [("sigma8_ph", sigma8)]:
            f.create_dataset(f"maps/{name}", data=np.swapaxes(np.asarray(full, np.float32)[None], 1, 2))
        for k in ("mu", "g2", "g3", "mu_pair", "c2", "c3a", "c3b"):
            f[f"gain/{k}"] = np.asarray(curves[k], np.float64)[None]
        f["gain/n_slots"] = np.ones((1, len(curves["g2"])))
        f["svd/time_courses"] = u.T[None]
        f["svd/n_bins"] = np.int64(nb)
        f["svd/weight"] = np.swapaxes(w[None].astype(np.float32), -1, -2)
        with np.errstate(invalid="ignore", divide="ignore"):
            f["svd/weight_ph"] = np.swapaxes((w / sigma8)[None].astype(np.float32), -1, -2)
    return gi.Field(str(mv), str(folder / f"{stem}_ALIGNMENTDATA.h5"), str(st), str(lf), SESSION, 4, 1), movie


def injection(n=3, seed=0, size=2.0):
    rng = np.random.default_rng(seed)
    pos = np.array([[8.3, 7.6], [11.0, 12.4], [6.0, 14.2]])[:n]
    onsets = np.sort(rng.uniform(100, 8000, (n, 12)), 1)
    return gi.Injection(positions=pos, scale=np.full(n, 1 / 0.59), source=np.repeat(np.arange(n), 12),
                        onset_line=onsets.ravel(), size=np.full(n * 12, size), raw_per_photon=40.0)


def test_events_are_added_to_the_original_and_the_frames_are_linear(tmp_path):
    """Frames are a linear map of the samples, so the original's frames plus the events' frames are the frames of
    both photons together; the injected trial is the original movie plus exactly that render."""
    fl, movie = write_field(tmp_path / SESSION / "orig")
    layout = read_layout(fl.layout)
    eng = FrameEngine(layout, (0, 20, 0, 24))
    rng = np.random.default_rng(3)
    a = rng.poisson(30.0, (eng.photon_slots.size, eng.n_cycles)).astype(np.float32)
    b = rng.poisson(5.0, a.shape).astype(np.float32)
    ok = np.isfinite(eng.frames(a))
    np.testing.assert_allclose(eng.frames(a + b)[ok], (eng.frames(a) + eng.frames(b))[ok], rtol=1e-5, atol=1e-4)
    cfg = WindowConfig(out_frames=32, out_px=8, t_reach=20, s_reach=4)
    ds = gi.GFPInjectDataset([fl], cfg, gi.InjectConfig(), length=4, seed=0, rule="recnegerr", map_names=ALL_MAPS)
    box = (2, 18, 3, 19)
    inj = injection()
    tr = ds.render_trial(0, box, inj, np.random.default_rng(7))
    ev = gi.render_events(fl, layout, box, inj, gi.InjectConfig(), np.random.default_rng(7))
    both = np.isfinite(tr["inj"])
    np.testing.assert_allclose((tr["inj"] - tr["orig"])[both], np.nan_to_num(ev["frames"])[both], atol=1e-3)
    np.testing.assert_array_equal(np.isfinite(tr["inj"]), np.isfinite(tr["orig"]))
    assert np.nanmax(ev["frames"]) > 1.0 and tr["support"].any()
    # the drawn photons have the expectation's mean (Poisson x raw units per photon; the pulse model's events,
    # parts of which spill into the next sample)
    model = PhotonModel.from_layout(layout)
    for photons, mdl in (("tool", None), ("model", model)):
        c = gi.InjectConfig(photons=photons)
        ref = gi.render_events(fl, layout, box, inj, c, np.random.default_rng(0), mdl)
        many = [gi.render_events(fl, layout, box, inj, c, np.random.default_rng(s), mdl)["frames"] for s in range(8)]
        drawn, expected = np.mean(many, 0), ref["mean_frames"]
        sel = np.isfinite(expected) & (expected > 0.2 * np.nanmax(expected))
        assert abs(drawn[sel].sum() / expected[sel].sum() - 1) < 0.03, photons
    with pytest.raises(ValueError, match="PhotonModel"):
        gi.render_events(fl, layout, box, inj, gi.InjectConfig(photons="model"), np.random.default_rng(0))
    # a layout with fewer frames than the movie: no events in the rest, the trial is still made
    short = dict(layout, **{"frames/lines": layout["frames/lines"][:-40], "frames/motion": layout["frames/motion"][:-40]})
    ds._open[0] = (ds._open[0][0], ds._open[0][1], short) + ds._open[0][3:]
    cut = ds.render_trial(0, box, inj, np.random.default_rng(7))
    assert cut["n"] == N_FRAMES and np.nanmax(np.abs(cut["inj"] - cut["orig"])[-40:]) == 0


def test_expected_counts_follow_the_injection_tools_definition(tmp_path):
    """A sample at registered position p on line l gains photon_scale x exp(-|p - p_j|^2 / 2 sigma^2) x a_j(l)
    (0 beyond the radius), with a_j the events' sizes over the frame-peak share times exp(-t / tau)."""
    fl, _ = write_field(tmp_path / SESSION / "orig")
    layout = read_layout(fl.layout)
    eng = FrameEngine(layout, (0, 20, 0, 24))
    cfg = gi.InjectConfig()
    inj = injection(n=1)
    period = float(layout["attrs"]["line_period_s"])
    courses = gi.traces(inj, eng, period, cfg)
    e = gi.expected_counts(eng, inj, courses, cfg.photon_scale)
    lines = np.arange(courses.shape[1]) + eng.cycle0 * eng.p + 1
    direct = np.zeros(courses.shape[1])
    for t0, a in zip(inj.onset_line, inj.size):
        dt = (lines - t0) * period
        direct += np.where(dt >= 0, a / 0.59 * np.exp(-np.maximum(dt, 0) / cfg.tau_s), 0.0)
    np.testing.assert_allclose(courses[0], direct, rtol=1e-6, atol=1e-5)  # the tool's kernel ends below 1e-6 of the peak
    for motion in (eng.line_motion(),  # and a motion of several pixels: slots that reach the footprint part-time
                   eng.line_motion() + np.linspace(-4, 4, courses.shape[1])[:, None] * np.array([[1.0, -0.6]])):
        e = gi.expected_counts(eng, inj, courses, cfg.photon_scale, motion)
        y, x, ln = eng._where(np.arange(eng.photon_slots.size), (0, 0), motion)
        d2 = (y - inj.positions[0, 0]) ** 2 + (x - inj.positions[0, 1]) ** 2
        want = (np.where(d2 > inj.radius_px ** 2, 0, cfg.photon_scale * np.exp(-d2 / (2 * inj.sigma_px ** 2)))
                * courses[0][ln])
        np.testing.assert_allclose(e, want, rtol=1e-5, atol=1e-6)


def test_truth_events_and_drawn_events(tmp_path):
    """A truth file's sources and events of one trial-path (sizes over the frame-peak shares), and events drawn
    as the injection tool draws them: rates, dead time and onsets common to the path."""
    tf = tmp_path / "copy" / "injection_truth.h5"
    tf.parent.mkdir()
    with h5py.File(tf, "w") as f:
        f.attrs["settings"] = json.dumps({"sigma_px": 1.5, "radius_sigmas": 3.0, "size_reference": "frames"})
        g = f.create_group("path2")
        g.attrs["raw_per_photon"] = 130.0
        g["frame_peak"] = np.array([0.5, 0.6])
        d = g.create_group("trials_detail/T4")
        d["positions_rc"] = np.array([[3.0, 4.0], [7.5, 8.5]])
        e = g.create_group("events")
        e["trial"], e["source"] = np.array([4, 4, 5]), np.array([0, 1, 1])
        e["onset_line"], e["size"] = np.array([10.0, 20.0, 30.0]), np.array([1.0, 2.0, 4.0])
    inj = gi.truth_events(tf, 2, 4)
    assert len(inj) == 2 and inj.source.tolist() == [0, 1] and inj.size.tolist() == [1.0, 2.0]
    np.testing.assert_allclose(inj.scale, [2.0, 1 / 0.6])
    assert inj.sigma_px == 1.5 and inj.radius_px == 4.5 and inj.raw_per_photon == 130.0 and inj.design == "copy"
    sub = inj.select(np.array([False, True]))
    assert len(sub) == 1 and sub.source.tolist() == [0] and sub.size.tolist() == [2.0]
    cfg = gi.InjectConfig()
    period = 1e-4
    rng = np.random.default_rng(0)
    src, on, sz = gi.draw_events(40, 1, 300_000, period, {"rate_hz": 2.0, "sizes": (0.5, 1.0)}, cfg, rng)
    secs = (300_000 - 1) * period - 2 * cfg.edge_s
    rate = src.size / 40 / secs
    assert abs(rate - 1 / (0.5 + cfg.min_interval_s)) < 0.15  # renewal with a dead time
    for j in range(40):
        t = on[src == j]
        assert (np.diff(t) >= cfg.min_interval_s / period - 1e-6).all()
    assert set(np.unique(sz)) == {0.5, 1.0}
    src, on, _ = gi.draw_events(5, 1, 300_000, period, {"rate_hz": 2.0, "sizes": (1.0,), "sync_share": 0.5}, cfg,
                                np.random.default_rng(1))
    common = set(np.round(on[src == 0], 6)) & set(np.round(on[src == 1], 6))
    assert len(common) > 0.3 * (src == 0).sum()
    with pytest.raises(ValueError, match="unknown settings"):
        gi.InjectConfig(designs={"x": {"rate": 1.0, "sizes": (1.0,)}})
    assert list(gi.read_designs("small,sync")) == ["small", "sync"] and len(gi.read_designs("")) == 9


@pytest.mark.parametrize("how", ["recompute", "cumulant"])
def test_maps_of_the_injected_movie(tmp_path, how):
    """Without events both ways give the statistics file's maps; with them, recompute gives the maps of the
    injected movie by registration's definitions (shared modes: the file's time courses), and the cumulants
    agree with it up to the events' and the photons' realised cross terms."""
    fl, movie = write_field(tmp_path / SESSION / "orig")
    curves = gi.gain_curves_of(fl.stats)
    box = (2, 18, 3, 19)
    raw = movie[:, 2:18, 3:19]
    zero = np.where(np.isfinite(raw), 0.0, np.nan).astype(np.float32)
    stored = gi.read_maps(fl.stats, ALL_MAPS, 0, box)
    got = gi.injected_maps(fl.stats, 0, box, ALL_MAPS, curves, raw if how == "recompute" else None, zero, how)
    for k in ALL_MAPS:
        np.testing.assert_allclose(got[k], stored[k], rtol=2e-4, atol=2e-4, err_msg=k)
    layout = read_layout(fl.layout)
    ev = gi.render_events(fl, layout, box, injection(size=8.0), gi.InjectConfig(), np.random.default_rng(1))
    events = np.where(np.isfinite(raw), np.nan_to_num(ev["frames"]), np.nan).astype(np.float32)
    got = gi.injected_maps(fl.stats, 0, box, ALL_MAPS, curves, raw if how == "recompute" else None, events, how)
    ref = gi.injected_maps(fl.stats, 0, box, ALL_MAPS, curves, raw, events, "recompute")
    geometry = gi.read_maps(fl.stats, GEOMETRY, 0, box)
    direct = trial_maps(raw + events, geometry, curves, None, names=MAPS)
    for k in MAPS:
        np.testing.assert_allclose(ref[k], direct[k], rtol=1e-5, atol=1e-6, err_msg=k)
    u, _ = gi._svd_time_courses(fl.stats, 0)
    w = _regression_weights(gi._bins8(raw + events), u)
    sig = gi._sigma8(fl.stats, 0, box, direct["mean"], curves)
    np.testing.assert_allclose(ref["svd_w1"], (w[:, 0] / sig.ravel()).reshape(16, 16) / np.sqrt(N_FRAMES // 8),
                               rtol=1e-6, atol=1e-9)
    assert np.nanmax(ref["fast_rel"] - stored["fast_rel"]) > 0.5  # the events show in the maps
    if how == "cumulant":
        # the moments of independent processes add: the mean and the shared-mode weights (a linear regression)
        # exactly; the variance up to the realised cross term 2 cov(original, events), 0 in expectation
        np.testing.assert_allclose(got["mean"], ref["mean"], rtol=1e-6)
        for k in SVD_MAPS:
            np.testing.assert_allclose(got[k], ref[k], rtol=1e-5, atol=1e-8, err_msg=k)  # weights stored as float32
        x, e = raw.astype(np.float64), events.astype(np.float64)
        ok = np.isfinite(x)
        n = ok.sum(0)
        cov = (np.where(ok, x * e, 0).sum(0) / n - np.where(ok, x, 0).sum(0) / n * np.where(ok, e, 0).sum(0) / n)
        var_ph = got["var_ph"] if "var_ph" in got else ref["var_ph"]
        has = np.isfinite(ref["var_rel"]) & (n >= 64)
        np.testing.assert_allclose(((ref["var_rel"] - got["var_rel"]) * var_ph)[has], 2 * cov[has], rtol=1e-4,
                                   atol=1e-4)
        # and it returns the moments and expectations a statistics file stores, as recompute does
        for k in ("var", "slow_var", "fast_var", "fast_m3", "fast_m3_ph", "var_ph", "slow_var_ph", "fast_var_ph",
                  "gain_g2", "gain_c2", "n_valid", "n_fast", "n_blocks"):
            assert k in got and k in ref, k
        np.testing.assert_allclose((ref["var"] - got["var"])[has], 2 * cov[has], rtol=1e-4, atol=1e-4)


def test_items_carry_both_windows(tmp_path):
    """An item's movie is the injected window and its target the original (both prepared as for SILo), with
    the injected trial's maps; the pair fields are the original window with the statistics file's maps; flips
    apply to both alike; consecutive items share the rendered trial."""
    fl, movie = write_field(tmp_path / SESSION / "orig")
    cfg = WindowConfig(out_frames=32, out_px=8, t_reach=20, s_reach=4, edge_frac=0.0)
    designs = {"dense": {"rate_hz": 4.0, "sizes": (4.0, 8.0), "n_sources": 20, "min_separation_px": 2.0}}
    ds = gi.GFPInjectDataset([fl], cfg, gi.InjectConfig(designs=designs, edge_px=1.0, label_factor=1.0), length=8,
                             seed=0, per_trial=4, map_names=ALL_MAPS, rule="recnegerr", flip="both",
                             cache=str(tmp_path / "cache"))
    items = [ds[i] for i in range(8)]
    assert len(list((tmp_path / "cache").glob("*.npz"))) == 1
    keys = set(items[0])
    assert set(gi.pair_keys(ALL_MAPS)) <= keys and {"movie", "target", "noisy", "weight", "mean_image", "var_map",
                                                    "support", "labeled", "scale", "gain"} <= keys
    nt, ns = 32 + 40, 8 + 8
    s = items[0]["scale"]
    for it in items:
        assert it["movie"].shape == (nt, ns, ns) and it["pair_movie"].shape == (nt, ns, ns)
        torch.testing.assert_close(it["target"], torch.nan_to_num(it["pair_movie"] / s))
        torch.testing.assert_close(it["noisy"], it["target"])
        fin = torch.isfinite(it["movie"])
        assert torch.equal(fin, torch.isfinite(it["pair_movie"]))
        assert torch.equal(it["weight"], fin.float())
        assert (it["movie"][fin] - it["pair_movie"][fin]).min() >= -1e-3  # photons only add
        assert it["pair"] == 1.0
    (tr,) = ds._trial(0)
    assert sum(float((it["movie"] - it["pair_movie"]).nan_to_num().sum()) for it in items[:4]) > 0
    # the original's maps are the statistics file's (flipped with the window), the injected ones differ where the
    # events are
    box = None
    for it in items[:4]:
        assert torch.isfinite(it["pair_slow_rel"]).any()
        diff = (it["fast_rel"] - it["pair_fast_rel"]).nan_to_num().abs().max()
        assert diff > 0 or not it["support"].any()
    assert tr["n"] == N_FRAMES and box is None
    # the same seed and index: the same item
    again = gi.GFPInjectDataset([fl], cfg, gi.InjectConfig(designs=designs, edge_px=1.0, label_factor=1.0), length=8,
                                seed=0, per_trial=4, map_names=ALL_MAPS, rule="recnegerr", flip="both",
                                cache=str(tmp_path / "cache"))
    torch.testing.assert_close(again[5]["movie"], items[5]["movie"], equal_nan=True)
    # without pairs: no pair fields
    bare = gi.GFPInjectDataset([fl], cfg, gi.InjectConfig(designs=designs, edge_px=1.0, label_factor=1.0), length=2,
                               seed=0, map_names=MAPS, rule="recnegerr", pairs=False)
    assert "pair_movie" not in bare[0] and not set(SVD_MAPS) & set(bare[0])


def test_fields_holdout_and_designs(tmp_path):
    """Fields: registrations with their alignment and statistics files, the layout beside them or under a layout
    root in a folder of the same session; copies (a truth file) are not fields. Holdout by trial, per session."""
    root = tmp_path / "reg"
    write_field(root / SESSION / "motion_correction", stem="E1T4DMD1")
    write_field(root / SESSION / "motion_correction", stem="E1T5DMD2", layout_folder=tmp_path / "lay" / SESSION / "x")
    copy = root / SESSION / "base"
    write_field(copy / "motion_correction", stem="E1T4DMD1")
    (copy / "injection_truth.h5").write_bytes(b"")
    assert [f.stem for f in gi.find_fields([root])] == ["E1T4DMD1"]
    found = gi.find_fields([root], [tmp_path / "lay"])
    assert [(f.stem, f.trial, f.path, f.session) for f in found] == [("E1T4DMD1", 4, 1, SESSION),
                                                                     ("E1T5DMD2", 5, 2, SESSION)]
    assert gi.parse_holdout("") == {} and gi.parse_holdout("4,5") == {"": {4, 5}}
    h = gi.parse_holdout("847983=4,5;890919_2026-12-15=")
    assert h == {"847983": {4, 5}, "890919_2026-12-15": set()}
    assert [gi.held_out(f, h) for f in found] == [True, True]
    assert not gi.held_out(found[0], gi.parse_holdout("890919=4"))


MODEL = ["--batch", "2", "--width", "4", "--temporal_dilations", "1,2", "--spatial_dilations", "1,1", "--gap", "2",
         "--window_reach", "6", "--out_frames", "16", "--out_px", "8", "--workers", "0", "--val_windows", "2",
         "--log_every", "1", "--steps", "2", "--val_every", "2", "--gfpinj_discards", "recnegerr"]


def test_train_on_injected_gfp_fields(tmp_path, capsys):
    """The gfpinj kind alone trains without sensor trials and is validated (and selected) on its held-out
    trials; with the statistics encoder the windows carry the injected trials' maps."""
    from slap2_f0.cli import main

    root = tmp_path / "reg" / SESSION / "motion_correction"
    write_field(root, stem="E1T4DMD1", seed=0)
    write_field(root, stem="E1T5DMD1", seed=1)
    out = tmp_path / "out"
    main(["train", str(tmp_path / "reg"), "--out", str(out), "--shares", "gfpinj=1", "--gfpinj_root",
          str(tmp_path / "reg"), "--gfpinj_holdout", "5", "--gfpinj_designs", "busy,large"] + MODEL)
    log = capsys.readouterr().out
    assert "gfpinj: 1 training and 1 held-out fields of 1 sessions" in log and "designs busy, large" in log
    assert "training windows: gfpinj 4" in log and "selecting on gfpinj_balanced" in log
    rows = list(csv.DictReader(open(out / "metrics.csv")))
    assert all(np.isfinite(float(r["gfpinj_mse_net"])) and np.isfinite(float(r["tr_mse_net"])) for r in rows)
    cfg = json.loads((out / "config.json").read_text())["kinds"]["gfpinj"]
    assert [f["trial"] for f in cfg["train"]] == [4] and [f["trial"] for f in cfg["val"]] == [5]
    assert cfg["inject"]["photons"] == "tool" and list(cfg["inject"]["designs"]) == ["busy", "large"]
    assert len(list((out / "gfpinj_cache").glob("*.npz"))) == 2
    main(["train", str(tmp_path / "reg"), "--out", str(tmp_path / "out2"), "--shares", "gfpinj=1", "--gfpinj_root",
          str(tmp_path / "reg"), "--gfpinj_maps", "cumulant", "--gfpinj_photons", "model", "--stats_width", "4",
          "--regstats", str(tmp_path / "reg")] + MODEL)
    assert "gfpinj: 2 training and 0 held-out fields" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="--gfpinj_root"):
        main(["train", str(tmp_path / "reg"), "--out", str(tmp_path / "o3"), "--shares", "gfpinj=1"] + MODEL)
    with pytest.raises(SystemExit, match="no registered movie"):  # --exclude keeps the session out of this kind too
        main(["train", str(tmp_path / "reg"), "--out", str(tmp_path / "o5"), "--shares", "gfpinj=1", "--gfpinj_root",
              str(tmp_path / "reg"), "--exclude", SESSION] + MODEL)
    with pytest.raises(SystemExit, match="holds out every GFP field"):
        main(["train", str(tmp_path / "reg"), "--out", str(tmp_path / "o4"), "--shares", "gfpinj=1", "--gfpinj_root",
              str(tmp_path / "reg"), "--gfpinj_holdout", "4,5"] + MODEL)


def test_parity_helpers():
    """tools/inject_parity.py: Gaussian windows on a map centre on the position; paired differences over
    sources with their bootstrap interval."""
    import importlib.util
    import sys
    from pathlib import Path

    tools = Path(__file__).resolve().parents[2] / "tools"
    sys.path.insert(0, str(tools))
    spec = importlib.util.spec_from_file_location("inject_parity", tools / "inject_parity.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    rr, cc = np.mgrid[0:40, 0:50].astype(float)
    ramp = 2.0 * rr + 0.5 * cc
    got = tool.at_windows(ramp, np.array([[10.3, 20.6], [1.0, 2.0], [20.0, 30.0]]), 1.33)
    assert abs(got[0] - (2 * 10.3 + 0.5 * 20.6)) < 0.02 and np.isnan(got[1])
    rng = np.random.default_rng(0)
    x = rng.normal(1.0, 0.2, 200)
    same = tool.paired(x, x + rng.normal(0, 0.01, 200))
    assert same["n"] == 200 and abs(same["ratio"] - 1) < 0.01 and same["diff_ci"][0] < 0 < same["diff_ci"][1]
    off = tool.paired(x, 1.2 * x)
    assert abs(off["ratio"] - 1.2) < 1e-9 and off["diff_ci"][0] > 0
    assert tool.paired(np.array([1.0, np.nan]), np.array([1.0, 2.0])) == {"n": 1}


def test_review_fixes(tmp_path, monkeypatch):
    """Per-frame variance factors as at inference; events within the recording's lines without first/last line
    attributes; the summary's cache key holds the statistics file; the parity tool refuses an empty suffix and
    describes every loader trial-path made so far."""
    import importlib.util
    import sys
    from pathlib import Path

    fl, _ = write_field(tmp_path / SESSION / "orig")
    with h5py.File(fl.adata, "r+") as f:  # a per-frame factor (frames, cols, rows), as registration stores it
        f["slap2/varFacDS"] = np.linspace(1.0, 3.0, N_FRAMES)[:, None, None] * np.ones((N_FRAMES, 24, 20), np.float32)
    cfg = WindowConfig(out_frames=32, out_px=8, t_reach=20, s_reach=4, frame_varfac=True)
    ds = gi.GFPInjectDataset([fl], cfg, gi.InjectConfig(), length=2, rule="recnegerr", map_names=(),
                             cache=str(tmp_path / "cache"), flip="none")
    it = ds[0]
    v = it["varfac"]
    assert v.shape == it["movie"].shape
    frames = torch.isfinite(it["movie"]).flatten(1).any(1)
    per = v.flatten(1).max(1).values
    assert (per[frames] > 0).all() and per[frames].std() > 0  # it changes from frame to frame
    dense = gi.GFPInjectDataset([fl], cfg, gi.InjectConfig(edge_px=1.0, label_factor=1.0), length=2, rule="recnegerr",
                                map_names=(), cache=str(tmp_path / "cache"))
    _, summ, layout, _, _ = dense._field(0)
    inj = dense.draw_injection(summ, layout, np.random.default_rng(0), (0, 20, 0, 24))
    at = layout["attrs"]
    assert "last_line" not in at and inj.onset_line.size
    assert inj.onset_line.max() <= at["total_lines"] - ds.inject.edge_s / at["line_period_s"]
    assert inj.onset_line.min() >= at["cycle0"] * at["lines_per_cycle"] + 1
    assert len(list((tmp_path / "cache").glob("*.npz"))) == 1
    with h5py.File(fl.stats, "r+") as f:  # another statistics file: another summary
        f.attrs["touched"] = 1
    gi.field_summary(fl, rule="recnegerr", cache=tmp_path / "cache")
    assert len(list((tmp_path / "cache").glob("*.npz"))) == 2
    tools = Path(__file__).resolve().parents[2] / "tools"
    sys.path.insert(0, str(tools))
    spec = importlib.util.spec_from_file_location("inject_parity", tools / "inject_parity.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    root = tmp_path / "root"
    (root / "base").mkdir(parents=True)
    (root / "base" / "copy.json").write_text("{}")
    (root / "small_busy").mkdir()
    (root / "small_busy" / "copy.json").write_text("{}")
    with pytest.raises(SystemExit, match="must not be empty"):
        tool.check_suffix(root, ["base"], "")
    with pytest.raises(SystemExit, match="is a stored copy"):
        tool.check_suffix(root, ["small"], "_busy")
    tool.check_suffix(root, ["base"], "_loader")
    (root / "orig").mkdir()
    for bad in ("_loader/../orig", "_x/../../elsewhere", "/../orig", "_a b"):  # paths out of the copies' folder
        with pytest.raises(SystemExit, match="letters, digits"):
            tool.check_suffix(root, ["base"], bad)
    import os

    try:  # a link to the original under a loader copy's name
        os.symlink(root / "orig", root / "base_link", target_is_directory=True)
    except (OSError, NotImplementedError):
        pass  # no symlinks here (Windows without the privilege)
    else:
        with pytest.raises(SystemExit, match="link to another folder"):
            tool.check_suffix(root, ["base"], "_link")
    # a plain loader folder whose motion_correction leads to the original's (a junction, or a link where they
    # cannot be made), or with a file sharing the original's data: refused before anything is written
    (root / "orig" / "motion_correction").mkdir()
    (root / "orig" / "motion_correction" / "E1T4DMD1_ALIGNMENTDATA.h5").write_bytes(b"original")
    (root / "base_junction").mkdir()
    linked = root / "base_junction" / "motion_correction"
    junction = False
    try:
        import _winapi

        _winapi.CreateJunction(str(root / "orig" / "motion_correction"), str(linked))
        junction = True
    except (ImportError, OSError):
        try:
            os.symlink(root / "orig" / "motion_correction", linked, target_is_directory=True)
        except (OSError, NotImplementedError):
            linked = None
    if linked is not None:
        try:  # the link is taken away whatever happens (a junction left behind outlives the test folder)
            with pytest.raises(SystemExit, match="motion_correction is a link"):
                tool.check_suffix(root, ["base"], "_junction")
            with monkeypatch.context() as mp:  # Python before 3.12: no Path.is_junction, the reparse tag instead
                for cls in type(linked).__mro__:
                    if "is_junction" in vars(cls):
                        mp.delattr(cls, "is_junction")
                assert not hasattr(linked, "is_junction")
                assert tool.is_junction(linked) == junction and not tool.is_junction(root / "orig")
                with pytest.raises(SystemExit, match="motion_correction is a link"):
                    tool.check_suffix(root, ["base"], "_junction")
                tool.check_suffix(root, ["base"], "_loader")
        finally:
            os.rmdir(linked) if os.name == "nt" else linked.unlink()  # the link only
        assert (root / "orig" / "motion_correction" / "E1T4DMD1_ALIGNMENTDATA.h5").read_bytes() == b"original"
    (root / "base_hard" / "motion_correction").mkdir(parents=True)
    os.link(root / "orig" / "motion_correction" / "E1T4DMD1_ALIGNMENTDATA.h5",
            root / "base_hard" / "motion_correction" / "E1T4DMD1_ALIGNMENTDATA.h5")
    with pytest.raises(SystemExit, match="shares its data"):
        tool.check_suffix(root, ["base"], "_hard")
    assert tool.own_folder((root / "base_loader").resolve()) is None  # not made yet
    with h5py.File(root / "base" / "injection_truth.h5", "w") as f:
        for t in (4, 5):
            d = f.create_group(f"path1/trials_detail/T{t}")
            d["positions_rc"] = np.array([[1.0, 2.0]]) * t
            d["positions_copy_rc"] = np.array([[1.5, 2.5]]) * t
            d["copy_shift_rc"] = np.array([0.5, 0.5])
    (root / "base_loader" / "motion_correction").mkdir(parents=True)
    # files are written beside their place and moved in: a hard link already there is replaced, not written through
    (root / "keep.h5").write_bytes(b"kept")
    os.link(root / "keep.h5", root / "base_loader" / "injection_truth.h5")
    tool.write_truth(root, "base", "_loader", ["E1T4DMD1", "E1T5DMD1"])
    assert (root / "keep.h5").read_bytes() == b"kept"
    assert not (root / "base_loader" / "injection_truth.part").exists()
    with h5py.File(root / "base_loader" / "injection_truth.h5", "r") as f:
        for t in (4, 5):
            d = f[f"path1/trials_detail/T{t}"]
            np.testing.assert_array_equal(d["positions_copy_rc"][()], d["positions_rc"][()])
            assert not d["copy_shift_rc"][()].any()


def test_truth_kinetics_and_the_cache_key_of_the_trials_paths(tmp_path):
    """A truth file's decay, rise and size unit are rendered (not the config's); a field summary with the
    focal-shift rule, which pools the trial's paths, is made anew when another path's alignment file appears."""
    fl, _ = write_field(tmp_path / SESSION / "orig")
    layout = read_layout(fl.layout)
    eng = FrameEngine(layout, (0, 20, 0, 24))
    cfg = gi.InjectConfig()
    inj = injection(n=1)
    slow = gi.Injection(**{**inj.__dict__, "tau_s": 0.06, "photon_scale": 50.0})
    a = gi.traces(inj, eng, 1e-3, cfg)
    b = gi.traces(slow, eng, 1e-3, cfg)
    t0 = int(np.ceil(inj.onset_line[0])) - (eng.cycle0 * eng.p + 1)
    k = t0 + 40  # 40 ms after the first onset: exp(-40/24) against exp(-40/60)
    assert abs(b[0, k] / a[0, k] - np.exp(40 / 24 - 40 / 60)) < 0.05  # a single event's decay so far
    box = (0, 20, 0, 24)
    e1 = gi.render_events(fl, layout, box, inj, cfg, np.random.default_rng(0))["mean_frames"]
    e2 = gi.render_events(fl, layout, box, gi.Injection(**{**inj.__dict__, "photon_scale": 50.0}), cfg,
                          np.random.default_rng(0))["mean_frames"]
    ok = np.isfinite(e1) & (e1 > 0)
    np.testing.assert_allclose(e2[ok] / e1[ok], 2.0, rtol=1e-5)
    with h5py.File(tmp_path / "t.h5", "w") as f:
        f.attrs["settings"] = json.dumps({"tau_s": 0.05, "rise_s": 0.001, "photon_scale": 30.0})
        g = f.create_group("path1")
        g.create_group("trials_detail/T1")["positions_rc"] = np.zeros((1, 2))
        ev = g.create_group("events")
        for kk in ("trial", "source", "onset_line", "size"):
            ev[kk] = np.array([1.0 if kk != "source" else 0])
    got = gi.truth_events(tmp_path / "t.h5", 1, 1)
    assert (got.tau_s, got.rise_s, got.photon_scale) == (0.05, 0.001, 30.0)
    other = tmp_path / SESSION / "orig" / "E1T4DMD2_ALIGNMENTDATA.h5"
    assert gi.summary_files(fl, "focus") == [fl.movie, fl.adata, fl.stats]
    with h5py.File(other, "w") as f:  # another path of the same trial: its focus loss pools into the discards
        f["numChannels"] = np.array([[1.0]])
    (tmp_path / SESSION / "orig" / "E1T5DMD2_ALIGNMENTDATA.h5").write_bytes(b"")  # another trial: not
    assert gi.summary_files(fl, "focus") == [fl.movie, fl.adata, fl.stats, str(other)]
    assert gi.summary_files(fl, "recnegerr") == [fl.movie, fl.adata, fl.stats]
    # the movie the focus loss may come from (a TIFF first, at any rate) and its sidecar, of any path of the trial
    tif = tmp_path / SESSION / "orig" / "E1T4DMD1_REGISTERED_DOWNSAMPLED-200Hz.tif"
    side = tmp_path / SESSION / "orig" / "E1T4DMD2_FOCUS-200Hz.h5"
    for p in (tif, side):
        p.write_bytes(b"")
    assert set(gi.summary_files(fl, "focus")) == {fl.movie, fl.adata, fl.stats, str(other), str(tif), str(side)}
    assert gi.summary_files(fl, "recnegerr") == [fl.movie, fl.adata, fl.stats]


def test_failed_registrations_and_parity_intervals(tmp_path):
    """Trial-paths the trial table marks as failed to register are not fields; the parity tool's paired
    comparison gives intervals for the injected activity's ratio and the noise ratios' differences."""
    import importlib.util
    import sys
    from pathlib import Path

    giant = pytest.importorskip("giant_python.io.hdf5")
    moco = tmp_path / SESSION / "motion_correction"
    write_field(moco, stem="E1T1DMD1", seed=0)
    write_field(moco, stem="E1T2DMD1", seed=1)
    giant.save_struct_h5(tmp_path / SESSION / "trial_table.h5", {
        "filename": np.array([["a.dat", "b.dat"]], dtype=object),
        "motion_correction": {"registration_failed": np.array([[0.0, 1.0]])}})
    assert gi.failed_registrations(tmp_path / SESSION / "trial_table.h5") == {(1, 2)}
    assert [f.stem for f in gi.find_fields([tmp_path])] == ["E1T1DMD1"]
    tools = Path(__file__).resolve().parents[2] / "tools"
    sys.path.insert(0, str(tools))
    spec = importlib.util.spec_from_file_location("inject_parity", tools / "inject_parity.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    g = np.random.default_rng(0)
    n = 60
    ids = np.array([f"E1T1DMD1:{j}" for j in range(n)], dtype=object)

    def sums(scale):
        inj = g.uniform(1, 3, n)
        return {"src": {"id": ids, "inj": inj * scale, "mo": np.full(n, 100.0), "db": 0.2 * inj * scale,
                        "vc_ev": g.uniform(1.0, 1.2, n), "vo_ev": np.ones(n), "vc_qu": np.ones(n), "vo_qu": np.ones(n)}}

    got = tool.paired_leak(sums(1.0), sums(1.0))
    lo, hi = got["injected %"]["ratio_ci"]
    assert lo < got["injected %"]["ratio"] < hi
    lo, hi = got["noise, event frames"]["diff_ci"]
    assert lo <= got["noise, event frames"]["loader"] - got["noise, event frames"]["stored"] <= hi
    assert got["leak, all"]["diff_ci"][0] < 1e-9 < got["leak, all"]["diff_ci"][1] + 2e-9


def test_full_shared_modes(tmp_path):
    """The shared modes estimated again on a whole movie: finite maps on the pixels with data, weight_ph =
    the length-normalised weights times sqrt(n_bins). (On 847983's original they reproduce the statistics file's
    maps exactly; docs/plan.md, S9 parity.)"""
    fl, movie = write_field(tmp_path / SESSION / "orig")
    got = gi.full_svd_maps(fl.stats, 0, movie, gi.gain_curves_of(fl.stats))
    assert got["svd_weight_ph"].shape == (3,) + movie.shape[1:]
    ok = np.isfinite(got["svd_w1"])
    assert ok.mean() > 0.3  # the small field's pixels with enough bins
    np.testing.assert_allclose(got["svd_weight_ph"][0][ok], got["svd_w1"][ok] * np.sqrt(N_FRAMES // 8), rtol=1e-6)


def test_fields_without_valid_pixels(tmp_path):
    """A field whose pixels are all invalid gives no window: another field is drawn, and with none usable the
    error names the problem instead of a worker crashing on an empty draw."""
    fl, _ = write_field(tmp_path / SESSION / "orig")
    cfg = WindowConfig(out_frames=32, out_px=8, t_reach=20, s_reach=4)
    ds = gi.GFPInjectDataset([fl], cfg, gi.InjectConfig(), length=2, rule="recnegerr", map_names=())
    fl_, summ, layout, model, curves = ds._field(0)
    ds._open[0] = (fl_, dict(summ, valid=np.zeros_like(summ["valid"])), layout, model, curves)
    with pytest.raises(ValueError, match="no GFP field with valid pixels"):
        ds[0]
    # a recording without a valid pixel at all: its summary has no gain to measure (NaN), and the draw moves on
    # instead of the summary failing before the retries
    ds = gi.GFPInjectDataset([fl], cfg, gi.InjectConfig(), length=2, rule="recnegerr", map_names=(), nan_thresh=0.0)
    summ = ds._field(0)[1]
    assert not np.asarray(summ["valid"]).any() and np.isnan(summ["gain"])
    with pytest.raises(ValueError, match="no GFP field with valid pixels"):
        ds[0]


def test_field_blocks_change_nothing(tmp_path, monkeypatch):
    """The whole field formed and read a block of frames at a time gives what the whole movie at once gives: the
    window's events, recording and shared-mode maps, whatever the block's length."""
    fl, movie = write_field(tmp_path / SESSION / "orig")
    layout, curves = read_layout(fl.layout), gi.gain_curves_of(fl.stats)
    box, inj, cfg = (-2, 14, 9, 27), injection(size=8.0), gi.InjectConfig()  # a window that reaches off the grid
    R, C = movie.shape[1:]
    whole = gi.render_events(fl, layout, (0, R, 0, C), inj, cfg, np.random.default_rng(5))
    bins = gi._bins8(np.where(np.isfinite(movie), movie + np.nan_to_num(whole["frames"]), np.nan))
    seen = {}

    def spy(b, *a, _real=trialmaps.shared_modes_from_bins, **k):
        seen["bins"] = b.copy()
        return _real(b, *a, **k)

    monkeypatch.setattr(trialmaps, "shared_modes_from_bins", spy)
    first = None
    for block in (8, 24, 4096):
        monkeypatch.setattr(gi, "FIELD_BLOCK", block)
        (ev,), (raw,), maps = gi.render_field(fl, layout, [box], inj, cfg, np.random.default_rng(5), None, (R, C), 1, curves)
        np.testing.assert_array_equal(raw, gi._crop_frames(movie, box))
        for k in ("frames", "mean_frames"):
            np.testing.assert_array_equal(ev[k], gi._crop_frames(whole[k], box), err_msg=k)
        np.testing.assert_allclose(seen["bins"], bins, rtol=1e-5)  # float32 sums against the float64 definition
        first = first or maps
        for k in SVD_MAPS:
            np.testing.assert_allclose(maps[k], first[k], rtol=1e-6, atol=1e-9, err_msg=k)


def test_shared_modes_of_the_whole_injected_field(tmp_path):
    """svd full: the events rendered over the whole field and the shared modes estimated again on the whole
    injected movie; the window's shared-mode maps are those of full_svd_maps, cut to the window. svd fixed keeps
    the original's modes, and its maps differ where the events are."""
    fl, movie = write_field(tmp_path / SESSION / "orig")
    cfg = WindowConfig(out_frames=32, out_px=8, t_reach=20, s_reach=4)
    box = (2, 18, 3, 19)
    inj = injection(size=8.0)
    got = {}
    for svd in ("full", "fixed"):
        ds = gi.GFPInjectDataset([fl], cfg, gi.InjectConfig(svd=svd), length=2, rule="recnegerr", map_names=ALL_MAPS)
        got[svd] = ds.render_trial(0, box, inj, np.random.default_rng(5))
    layout = read_layout(fl.layout)
    ev = gi.render_events(fl, layout, (0, 20, 0, 24), inj, gi.InjectConfig(), np.random.default_rng(5))["frames"]
    whole = np.where(np.isfinite(movie), movie + np.nan_to_num(ev), np.nan)
    want = gi.full_svd_maps(fl.stats, 0, whole, gi.gain_curves_of(fl.stats))
    for k in SVD_MAPS:
        np.testing.assert_allclose(got["full"]["maps_inj"][k], want[k][2:18, 3:19], rtol=1e-6, atol=1e-9, err_msg=k)
    assert np.array_equal(np.isfinite(got["full"]["inj"]), np.isfinite(got["fixed"]["inj"]))
    d = np.nan_to_num(got["full"]["maps_inj"]["svd_var_share"] - got["fixed"]["maps_inj"]["svd_var_share"])
    assert np.abs(d).max() > 0
    with pytest.raises(ValueError, match="svd must be"):
        gi.InjectConfig(svd="other")


def test_motion_reach_bounds_every_sample():
    """Sources are kept for a window by the largest displacement of any sample (the engine's line motion): with
    online compensation the lines' own offsets move samples further than the frames' motion says."""
    from test_rawsim import compensate

    plain = make_layout(seed=4)
    assert gi.motion_reach(plain) == pytest.approx(np.nanmax(np.abs(plain["frames/motion"])))
    comp = compensate(make_layout(seed=4))
    want = np.abs(FrameEngine(comp, (0, 1, 0, 1)).line_motion()).max()
    assert gi.motion_reach(comp) == pytest.approx(want)
    assert gi.motion_reach(comp) > np.nanmax(np.abs(comp["frames/motion"]))  # the frames' motion alone falls short


def test_loader_copy_statistics_describe_its_movie(tmp_path):
    """A loader copy's statistics file names the movie written beside it (its size, which GIAnT-Python's
    reg-stats checks), and records what was recomputed: the shared-mode weights on the original's modes, and with
    svd full the re-estimated weight_ph. A field summary is made anew when a file is rewritten within a second."""
    import importlib.util
    import os
    import sys
    from pathlib import Path

    tools = Path(__file__).resolve().parents[2] / "tools"
    sys.path.insert(0, str(tools))
    spec = importlib.util.spec_from_file_location("inject_parity", tools / "inject_parity.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    root = tmp_path / SESSION
    fl, _ = write_field(root / "orig" / "motion_correction", stem="E1T4DMD1")
    (root / "base").mkdir()
    (root / "base" / "copy.json").write_text("{}")
    inj = injection(size=8.0)
    with h5py.File(root / "base" / "injection_truth.h5", "w") as f:
        f.attrs["settings"] = json.dumps({"channel": 0, "tau_s": 0.024, "sigma_px": 1.33})
        g = f.create_group("path1")
        g.create_group("trials_detail/T4")["positions_rc"] = inj.positions
        ev = g.create_group("events")
        ev["trial"], ev["source"] = np.full(inj.source.size, 4.0), inj.source
        ev["onset_line"], ev["size"] = inj.onset_line, inj.size
    for svd, suffix in (("fixed", "_loader"), ("full", "_loaderF")):
        tool.make_copy(root, "base", "E1T4DMD1", suffix, gi.InjectConfig(), 0, svd=svd)
        moco = root / f"base{suffix}" / "motion_correction"
        movie = moco / f"E1T4DMD1{gi.MOVIE_SUFFIX}"
        with h5py.File(moco / "E1T4DMD1_REGSTATS-80Hz.h5", "r") as f:
            assert f.attrs["movie"] == movie.name
            assert int(f.attrs["movie_size"]) == movie.stat().st_size != Path(fl.movie).stat().st_size
            done, kept = json.loads(f.attrs["recomputed"]), json.loads(f.attrs["original"])
            assert {"mean", "var", "svd/weight", "svd/weight_ph"} <= set(done)
            assert not set(done) & {k.split("/", 1)[1] if k.startswith("maps/") else k for k in kept}
            assert ("estimated again" in f.attrs["shared_modes"]) == (svd == "full")
        assert not list(moco.glob("*.part"))
    p = Path(fl.stats)
    before = gi._key([p], "")
    st = p.stat()
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns + 1000))  # rewritten within the same second, same size
    assert gi._key([p], "") != before
    # a truth file without settings: the events are in channel 0, as truth_events reads it
    with h5py.File(root / "base" / "injection_truth.h5", "r+") as f:
        del f.attrs["settings"]
    assert tool.make_copy(root, "base", "E1T4DMD1", "_plain", gi.InjectConfig(), 0)["events"] == inj.source.size


def test_synchronous_designs():
    """bursts: a share of the sources at each shared onset, with a spread; upstates: many events while a state lasts."""
    period, cfg = 1e-4, gi.InjectConfig()
    both = gi.read_designs("bursts,upstates")
    assert not set(both) & set(gi.read_designs(""))  # by name only
    src, on, _ = gi.draw_events(40, 1, 600_000, period, both["bursts"], cfg, np.random.default_rng(2))
    t = np.sort(on) * period
    counts = np.histogram(t, np.arange(0, 60, 0.05))[0]
    assert counts.max() >= 15 and np.median(counts) <= 3  # many of the 40 sources within 50 ms
    src, on, _ = gi.draw_events(40, 1, 600_000, period, both["upstates"], cfg, np.random.default_rng(2))
    counts = np.histogram(on * period, np.arange(0, 60, 0.1))[0]
    assert counts.max() > 25 and np.median(counts) < 6 and (on <= 600_000 - cfg.edge_s / period).all()
    assert np.all(np.diff(on[src == 3]) >= 0)
    only = dict(both["upstates"], rate_hz=0.0)  # no events between the states
    src, on, sz = gi.draw_events(40, 1, 600_000, period, only, cfg, np.random.default_rng(2))
    assert src.size == on.size == sz.size > 500 and np.median(np.histogram(on * period, np.arange(0, 60, 0.1))[0]) == 0
    assert not gi.draw_events(40, 1, 600_000, period, dict(only, state_hz=0.0), cfg, np.random.default_rng(2))[0].size


def test_diffuse_activity_comes_from_the_whole_field(tmp_path):
    """The windows get the diffuse activity of sources beyond them, also for a network without shared changes."""
    from slap2_f0.data import WindowConfig
    from slap2_f0.virtual import DiffuseConfig

    fl, _ = write_field(tmp_path / SESSION / "orig")
    cfg = WindowConfig(out_frames=16, out_px=6, t_reach=8, s_reach=3, edge_frac=0.0)
    kept = {}
    for name, d in (("none", None), ("diffuse", DiffuseConfig())):
        ds = gi.GFPInjectDataset([fl], cfg, gi.InjectConfig(edge_px=1.0, label_factor=1.0, diffuse=d), length=2, seed=0,
                                 rule="recnegerr", map_names=("slow_rel", "var_ph"))
        draw = ds.draw_injection

        def seen(*args, keep_all=False, name=name, draw=draw, **kw):
            kept[name] = keep_all
            return draw(*args, keep_all=keep_all, **kw)

        ds.draw_injection = seen
        assert np.isfinite(ds[0]["weight"]).all()
    assert kept == {"none": False, "diffuse": True}


def test_injected_events_with_a_diffuse_part(tmp_path):
    """The tissue around the sources, and the whole field, brighten with them; the truth's sources are the same."""
    from slap2_f0.virtual import DiffuseConfig

    fl, _ = write_field(tmp_path / SESSION / "orig")
    layout, box, inj = read_layout(fl.layout), (0, 20, 0, 24), injection(1)
    got = {}
    for name, d in (("none", None), ("near", DiffuseConfig(near=(0.3, 0.3), far=(0.0, 0.0))),
                    ("far", DiffuseConfig(near=(0.0, 0.0), far=(0.2, 0.2)))):
        got[name] = gi.render_events(fl, layout, box, inj, gi.InjectConfig(diffuse=d), np.random.default_rng(5))["mean_frames"]
    r, c = np.mgrid[0:20, 0:24]
    away = np.hypot(r - 8.3, c - 7.6)
    total = {k: np.nansum(v, 0) for k, v in got.items()}
    ok = np.isfinite(got["none"]).any(0)
    beside, far = ok & (away > 5) & (away < 8), ok & (away > 12)
    assert total["none"][beside].max() < 3e-3 * total["none"].max() and not total["none"][far].any()
    assert (total["near"] - total["none"])[beside].min() > 0 and total["near"][far].max() < 0.1 * total["near"][beside].max()
    assert total["far"][far].min() > 0
    np.testing.assert_array_equal(np.isfinite(got["none"]), np.isfinite(got["far"]))
