"""Events as wide, slow and spread as measured in a sensor's recordings (docs/plan.md, "The extent of iGluSnFR4s events"):
each source's own width, each trial's own decay, the spread of shared onsets, the field's share of diffuse activity,
and a wider mask of real windows. None of it changes anything unless asked for."""
import json
from argparse import Namespace
from dataclasses import replace

import h5py
import numpy as np
import pytest

from slap2_f0 import gfpinject as gi
from slap2_f0.data import WindowConfig
from slap2_f0.io import TrialFile, _dilate_disk
from slap2_f0.rawsim import FrameEngine, read_layout
from slap2_f0.stats import load_stats
from slap2_f0.train import diffuse_config, pair_of
from test_gfpinject import MODEL, SESSION, injection, write_field
from test_window_weights import C, R, T, _trial, _window


def test_each_source_has_its_own_width(tmp_path):
    fl, _ = write_field(tmp_path / SESSION / "orig")
    eng, inj = FrameEngine(read_layout(fl.layout), (0, 20, 0, 24)), injection(3)
    wide = replace(inj, sigma_px=np.array([1.5, 1.7, 2.0]), radius_px=np.array([4.5, 5.1, 6.0]))
    courses = np.ones((3, eng.n_cycles * eng.p))
    got = gi.expected_counts(eng, wide, courses, 1.0)
    want = 0
    for k in range(3):
        one = replace(wide.select(np.arange(3) == k), sigma_px=float(wide.sigma_px[k]), radius_px=float(wide.radius_px[k]))
        want = want + gi.expected_counts(eng, one, courses[:1], 1.0)
    np.testing.assert_allclose(got, want, rtol=1e-5)
    some = wide.select(np.array([True, False, True]))
    assert some.sigma_px.tolist() == [1.5, 2.0] and some.radius_px.tolist() == [4.5, 6.0]
    box = (0, 20, 0, 24)
    masks = [gi.support_mask(replace(wide, positions=wide.positions[k:k + 1], radius_px=wide.radius_px[k:k + 1]), box)
             for k in range(3)]
    np.testing.assert_array_equal(gi.support_mask(wide, box), np.any(masks, 0))
    assert masks[2].sum() > masks[0].sum()


@pytest.mark.parametrize("maps", [("slow_rel",), ("slow_rel", "sess_slow_rel")])
def test_widths_and_decay_of_the_drawn_injections(tmp_path, maps):
    """Sources keep their widths through a session, as their places; the decay is a trial's own, a design's own first."""
    fl, _ = write_field(tmp_path / SESSION / "orig")
    designs = {"base": {"rate_hz": 2.0, "sizes": (1.0,), "n_sources": 8, "min_separation_px": 2.0}}
    cfg = WindowConfig(out_frames=16, out_px=6, t_reach=8, s_reach=3, edge_frac=0.0)

    def drawn(n=12, designs=designs, **kw):
        ds = gi.GFPInjectDataset([fl], cfg, gi.InjectConfig(designs=designs, edge_px=1.0, label_factor=1.0, placements=2, **kw),
                                 rule="recnegerr", map_names=maps)
        _, summ, layout, _, _ = ds._field(0)
        return [ds.draw_injection(summ, layout, np.random.default_rng(k), (0, 20, 0, 24), fl, True) for k in range(n)]

    for inj in drawn(3):
        assert inj.sigma_px == 1.33 and inj.radius_px == pytest.approx(5.32) and inj.tau_s is None
    got = drawn(sigma_range=(1.5, 2.0), radius_sigmas=3.0, tau_range=(0.13, 0.2), min_interval_s=0.0, edge_s=0.0)
    for inj in got:
        assert inj.sigma_px.shape == (len(inj),) and ((inj.sigma_px >= 1.5) & (inj.sigma_px <= 2)).all()
        np.testing.assert_allclose(inj.radius_px, 3 * inj.sigma_px)
        assert np.unique(inj.sigma_px).size == len(inj) > 1 and 0.13 <= inj.tau_s <= 0.2
    assert len({inj.tau_s for inj in got}) == len(got)
    if "sess_slow_rel" in maps:  # two placements, each with its widths
        assert len({tuple(inj.sigma_px) for inj in got}) == 2 == len({(tuple(inj.sigma_px), inj.positions.tobytes()) for inj in got})
    own = drawn(2, designs={"base": {**designs["base"], "tau_s": 0.1, "min_interval_s": 0.0}}, tau_range=(0.13, 0.2))
    assert {inj.tau_s for inj in own} == {0.1}


def test_settings_are_checked():
    for bad in (dict(sigma_range=(2.0, 1.5)), dict(sigma_range=(0.0, 1.0)), dict(tau_range=(0.1, float("nan"))),
                dict(tau_range=(0.01, 0.02), rise_s=0.015),
                dict(tau_s=0.2, tau_range=(0.1, 0.1), designs={"x": {"rate_hz": 1.0, "sizes": (1.0,), "rise_s": 0.1}})):
        with pytest.raises(ValueError):
            gi.InjectConfig(**bad)
    gi.InjectConfig(tau_range=(0.1, 0.1), designs={"x": {"rate_hz": 1.0, "sizes": (1.0,), "rise_s": 0.1, "tau_s": 0.2}})  # its own
    gi.InjectConfig(tau_range=(0.13, 0.2), rise_s=0.03)  # above the 24 ms of tau_s, which no trial takes
    assert gi.InjectConfig(sigma_range=(1.5, 2.0), radius_sigmas=3.0).radius == 6.0
    assert pair_of(Namespace(event_width_px="1.5,2"), "event_width_px") == (1.5, 2.0)
    assert pair_of(Namespace(), "event_width_px") is None and pair_of(Namespace(diffuse_far="0,0.5"), "diffuse_far") == (0, 0.5)
    for bad in ("2,1", "0,1", "1", "a,b", "1,inf"):
        with pytest.raises(SystemExit, match="event_width_px"):
            pair_of(Namespace(event_width_px=bad), "event_width_px")
    assert diffuse_config(Namespace(diffuse=False)) is None and diffuse_config(Namespace(diffuse=True)).far == (0.0, 0.2)
    assert diffuse_config(Namespace(diffuse=True, diffuse_far="0,0.5")).far == (0.0, 0.5)
    with pytest.raises(SystemExit, match="needs --diffuse"):
        diffuse_config(Namespace(diffuse=False, diffuse_far="0,0.5"))


def test_a_trials_own_spread_of_shared_onsets():
    """A pair is drawn log-uniformly for each trial; a number is the spread itself."""
    def spread(design, seed):
        d = {"rate_hz": 0.2, "sizes": (1.0,), "sync_share": 1.0, **design}
        src, on, _ = gi.draw_events(200, 1, 200_000, 1e-4, d, gi.InjectConfig(min_interval_s=3.0, edge_s=1.0), np.random.default_rng(seed))
        on = np.sort(on) * 1e-4
        groups = np.split(on, np.flatnonzero(np.diff(on) > 0.5) + 1)
        return np.median([g.std() for g in groups if g.size > 100])

    fixed = [spread({"sync_spread_s": 0.03}, k) for k in range(4)]
    assert np.allclose(fixed, 0.03, rtol=0.2)
    drawn = [spread({"sync_spread_s": (0.01, 0.15)}, k) for k in range(12)]
    assert min(drawn) < 0.025 and max(drawn) > 0.06 and 0.008 < min(drawn) and max(drawn) < 0.18
    assert list(gi.read_designs("slow_bursts")) == ["slow_bursts"] and "slow_bursts" not in gi.DESIGNS


def test_virtual_sources_width_and_decay(monkeypatch):
    import slap2_f0.virtual as v
    from test_virtual import moving_layout, simple_model, stats_record

    layout, model = moving_layout(n_frames=200), simple_model()
    layout["attrs"].update(n_cycles=2600, total_lines=(2 + 2600) * 7)
    eng = FrameEngine(layout, (3, 17, 3, 21), upstream=model.reach)
    r0, r1, c0, c1 = eng.tissue_area()
    tissue, stats = np.full((r1 - r0, c1 - c0), 0.02), v.EventStats.from_record(stats_record(), labeled_pixels=41 / 0.05)
    tissue[:, : (c1 - c0) // 2] = 0.4  # the left half is labeled
    seen, real = [], v.event_course

    def spy(n_lines, line_period_s, onsets, sizes, rise_s=0.002, decay_s=0.024):
        seen.append(decay_s)
        return real(n_lines, line_period_s, onsets, sizes, rise_s, decay_s)

    monkeypatch.setattr(v, "event_course", spy)
    decays = []
    for k in range(6):
        seen.clear()
        act = v.draw_sources(eng, tissue, (r0, c0), stats, v.EventConfig(width_px=(1.5, 2.0), decay_s=0.153, decay_range=(0.13, 0.2)),
                             1e-3, np.random.default_rng(k))
        assert ((act["width"] >= 1.5) & (act["width"] <= 2)).all() and len(set(seen)) == 1
        decays.append(seen[0])
    assert len(set(decays)) == 6 and 0.13 <= min(decays) and max(decays) <= 0.2
    # the default draws what it drew before the options
    plain = [v.draw_sources(eng, tissue, (r0, c0), stats, v.EventConfig(**kw), 1e-3, np.random.default_rng(1))
             for kw in ({}, dict(width_px=None, decay_range=None))]
    np.testing.assert_array_equal(plain[0]["events"], plain[1]["events"])
    assert np.isin(plain[0]["width"], np.clip(stats.width, 0.5, 3.0)).all()


def test_the_wider_mask_of_real_windows(tmp_path):
    """Every window gets the whole trial's mask, widened in space; the loss leaves out the wider mask and support."""
    fn, m = _trial(tmp_path / "trial_001.h5"), np.zeros((T, R, C), np.uint8)
    m[60:80, 3:8, 3:8] = 1
    with h5py.File(fn, "a") as f:
        f["mask/activity"] = m
        f.attrs["activityMaskTauSeconds"], f.attrs["activityMaskWidenTau"] = 0.024, 2.0
    rr, cc = np.mgrid[0:R, 0:C]
    want = np.zeros((R, C), bool)
    for a, b in zip(*np.nonzero(m[60])):
        want |= (rr - a) ** 2 + (cc - b) ** 2 <= 4
    np.testing.assert_array_equal(_dilate_disk(m[60] > 0, 2.0), want)
    assert _dilate_disk(want, 0) is want
    with TrialFile(fn) as tr:
        full = tr.read(0, T, 0, R, 0, C, activity_mask=True, mask_widen_px=2).activity_mask
        np.testing.assert_array_equal(full[65], want)
        assert full[60:80].any() and not full[:60].any() and not full[80:].any()
        for r, c in ((-4, -4), (8, 2), (1, 9), (9, 9)):  # windows that the widened mask reaches into from beside them
            got = tr.read(60, 4, r, 8, c, 8, activity_mask=True, mask_widen_px=2).activity_mask
            whole = np.zeros((R + 16, C + 16), bool)
            whole[8:8 + R, 8:8 + C] = want
            np.testing.assert_array_equal(got[0], whole[8 + r:16 + r, 8 + c:16 + c])
        np.testing.assert_array_equal(tr.support_within(2), want)
        assert tr.support_within(0) is tr.support and tr.support_within(2) is tr.support_within(2)
        for bad in (-1.0, float("nan"), float("inf")):
            with pytest.raises(ValueError, match="mask_widen_px"):
                tr.read(0, 4, 0, R, 0, C, activity_mask=True, mask_widen_px=bad)
    stats, kw = load_stats([fn]), dict(real_edge_s=0.0, activity_mask=True)
    asis, wide, both = (_window([fn], stats, **kw, **x)["weight"].numpy() > 0 for x in
                        ({}, dict(mask_widen_px=2.0), dict(mask_widen_px=2.0, mask_support=True)))
    ring = want.sum() - 25
    assert (asis & ~wide).sum() == 20 * ring and not (wide & ~asis).any()
    assert not (both & ~wide).any() and (wide & ~both).sum() == (T - 1 - 20) * want.sum()


def test_the_options_reach_the_config(tmp_path, capsys):
    from slap2_f0.cli import main

    root = tmp_path / "reg" / SESSION / "motion_correction"
    write_field(root, stem="E1T4DMD1", seed=0)
    write_field(root, stem="E1T5DMD1", seed=1)
    base = ["train", str(tmp_path / "reg"), "--shares", "gfpinj=1", "--gfpinj_root", str(tmp_path / "reg"), "--gfpinj_holdout", "5"]
    for k, (extra, want) in enumerate((([], (None, None, 4.0, None)),
                                       (["--event_width_px", "1.5,2", "--event_tau_range_s", "0.13,0.2", "--diffuse", "--diffuse_far",
                                         "0,0.5"], ([1.5, 2.0], [0.13, 0.2], 3.0, [0.0, 0.5])))):
        out = tmp_path / f"out{k}"
        main(base + ["--out", str(out)] + extra + MODEL)
        inj = json.loads((out / "config.json").read_text())["kinds"]["gfpinj"]["inject"]
        assert (inj["sigma_range"], inj["tau_range"], inj["radius_sigmas"], inj["diffuse"] and inj["diffuse"]["far"]) == want
    capsys.readouterr()


def test_virtual_windows_take_the_settings_in_training_and_validation(tmp_path, monkeypatch, capsys):
    """Both kinds of windows have the widths and decays asked for; the rise is checked against the shortest decay drawn, not
    against the templates' own; the mask's width must be a width."""
    import slap2_f0.train as tr
    import test_mixdata as tm
    from slap2_f0.cli import main

    data, reg, lays, _ = tm.make_data(tmp_path)
    seen, real = [], tr.VirtualWindowDataset

    class Spy(real):
        def __init__(self, *args, **kw):
            seen.append(kw["events"])
            super().__init__(*args, **kw)

    monkeypatch.setattr(tr, "VirtualWindowDataset", Spy)
    base = ["train", str(data), "--shares", "virtual=1", "--regstats", str(reg), "--layouts", str(lays), "--val_sessions",
            tm.SESSIONS[3], "--steps", "1", "--virtual_rise_s", "0.03"]
    main(base + ["--out", str(tmp_path / "a"), "--event_width_px", "1.5,2", "--event_tau_range_s", "0.13,0.2"] + tm.MODEL)
    assert len(seen) >= 2 and {(e.width_px, e.decay_range) for e in seen} == {((1.5, 2.0), (0.13, 0.2))}
    for extra, what in ((["--event_tau_range_s", "0.02,0.2"], "shortest of --event_tau_range_s"), ([], "--virtual_rise_s 0.03 is not"),
                        (["--mask_widen_px", "-1"], "mask_widen_px must be"), (["--mask_widen_px", "2"], "needs --activity_mask")):
        with pytest.raises(SystemExit, match=what):
            main(base + ["--out", str(tmp_path / "b")] + extra + tm.MODEL)
    capsys.readouterr()
