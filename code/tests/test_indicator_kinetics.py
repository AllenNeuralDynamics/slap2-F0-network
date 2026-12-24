"""Indicator kinetics and metadata (the iGluSnFR4s plan, step 1): opt-in kinetics for the loader's injected events
and the virtual trials, the checkpoint's indicator record and the attributes the baseline files carry, the log of a
changed blind window, and the 4s stored-copy recipes. Every default stays iGluSnFR4f's."""
import json
import sys
from dataclasses import asdict
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

from slap2_f0 import gfpinject as gi
from slap2_f0.checkpoints import baseline_attrs, describe_indicator, indicator_of, indicator_record
from slap2_f0.rawsim import FrameEngine, read_layout

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/, for gfp_copies.py and qc_inject.py
from test_qc_inject import stubbed  # noqa: E402,F401  (the fixture of the stubbed qc_inject runs)


# ------------------------------------------------------------------ loader injection


def test_inject_config_defaults_are_4f_and_kinetics_validated(tmp_path):
    cfg = gi.InjectConfig()
    assert (cfg.tau_s, cfg.rise_s, cfg.min_interval_s, cfg.edge_s, cfg.keep) == (0.024, 0.0, 0.1, 0.25, 0.59)
    assert {"tau_s", "rise_s", "min_interval_s", "edge_s"} <= gi.DESIGN_KEYS
    for bad in (dict(tau_s=0.0), dict(tau_s=0.05, rise_s=0.05), dict(min_interval_s=-1.0), dict(edge_s=-0.1),
                dict(tau_s=float("inf")), dict(rise_s=float("nan")), dict(min_interval_s=float("nan")),
                dict(edge_s=float("inf"))):
        with pytest.raises(ValueError):
            gi.InjectConfig(**bad)
    for bad in ({"tau_s": -1.0}, {"tau_s": float("inf")}, {"edge_s": float("nan")}, {"min_interval_s": float("nan")}):
        with pytest.raises(ValueError, match="design x"):
            gi.InjectConfig(designs={"x": {"rate_hz": 1.0, "sizes": (1.0,), **bad}})
    spec = tmp_path / "designs.json"  # a design file may carry the kinetics
    spec.write_text(json.dumps({"base4s": {"rate_hz": 1.0, "sizes": [1.0], "tau_s": 0.153, "min_interval_s": 0.6,
                                           "edge_s": 0.6}}))
    gi.InjectConfig(designs=gi.read_designs(str(spec)))


def test_slow_events_render_longer_and_keep_their_dead_time_and_edges(tmp_path):
    """tau 153 ms: an event's tail is rendered as far as 6 decades (not cut at 4f's extent), and onsets keep
    min_interval_s apart and edge_s from the trial's ends, from the config or from a design."""
    from test_gfpinject import SESSION, write_field

    fl, _ = write_field(tmp_path / SESSION / "orig")
    layout = read_layout(fl.layout)
    eng = FrameEngine(layout, (0, 20, 0, 24))
    period = 1e-3
    first = eng.cycle0 * eng.p + 1
    onset = first + 100.5
    one = gi.Injection(positions=np.array([[8.0, 8.0]]), scale=np.ones(1), source=np.zeros(1, np.int64),
                       onset_line=np.array([onset]), size=np.ones(1))
    fast = gi.traces(one, eng, period, gi.InjectConfig())[0]
    slow = gi.traces(one, eng, period, gi.InjectConfig(tau_s=0.153))[0]
    k0 = int(np.ceil(onset)) - first
    for ms in (10, 100, 400):
        t = (k0 + ms - (onset - first)) * period
        assert abs(slow[k0 + ms] - np.exp(-t / 0.153)) < 1e-9
        assert abs(fast[k0 + ms] - np.exp(-t / 0.024)) < 1e-6  # 0 past its 6 decades
    assert slow.size - k0 > 2200  # room for the whole tail
    # rendered out to 6 decades: 0.153 x 13.8 s = 2113 lines (4f: 331)
    assert 2100 <= (slow[k0:] > 0).sum() <= 2115 and 320 <= (fast[k0:] > 0).sum() <= 333
    assert slow[:k0].sum() == 0  # nothing before the onset
    # a truth file's tau still wins over the config's
    truthy = gi.Injection(**{**one.__dict__, "tau_s": 0.024})
    np.testing.assert_allclose(gi.traces(truthy, eng, period, gi.InjectConfig(tau_s=0.153))[0], fast)
    # dead time and edges: the config's, and a design's own
    cfg = gi.InjectConfig(tau_s=0.153, min_interval_s=0.6, edge_s=0.6)
    for design, c in (({"rate_hz": 3.0, "sizes": (1.0,)}, cfg),
                      ({"rate_hz": 3.0, "sizes": (1.0,), "min_interval_s": 0.6, "edge_s": 0.6}, gi.InjectConfig())):
        src, on, _ = gi.draw_events(30, 1, 200_000, 1e-4, design, c, np.random.default_rng(3))
        assert src.size > 100
        assert on.min() >= 1 + 0.6 / 1e-4 - 1e-6 and on.max() <= 200_000 - 0.6 / 1e-4 + 1e-6
        for j in range(30):
            assert (np.diff(on[src == j]) >= 0.6 / 1e-4 - 1e-6).all()
    src0, on0, _ = gi.draw_events(30, 1, 200_000, 1e-4, {"rate_hz": 3.0, "sizes": (1.0,)}, gi.InjectConfig(),
                                  np.random.default_rng(3))
    assert min(np.diff(on0[src0 == j]).min() for j in range(30)) < 0.6 / 1e-4  # 4f: 0.1 s dead time only


def test_gfpinj_flags_reach_the_config_and_the_checkpoint_records_the_indicator(tmp_path, capsys):
    """train --gfpinj_tau_s/... set the loader's kinetics (config.json kinds.gfpinj.inject); --indicator and
    --indicator_tau_s are saved with every checkpoint and in config.json; --init logs a changed gap and
    indicator and loads the weights unchanged."""
    from slap2_f0.cli import main
    from test_gfpinject import MODEL, SESSION, write_field

    root = tmp_path / "reg" / SESSION / "motion_correction"
    write_field(root, stem="E1T4DMD1", seed=0)
    write_field(root, stem="E1T5DMD1", seed=1)
    out = tmp_path / "out"
    main(["train", str(tmp_path / "reg"), "--out", str(out), "--shares", "gfpinj=1", "--gfpinj_root",
          str(tmp_path / "reg"), "--gfpinj_holdout", "5", "--gfpinj_designs", "base", "--gfpinj_tau_s", "0.153",
          "--gfpinj_min_interval_s", "0.6", "--gfpinj_edge_s", "0.6", "--indicator", "iGluSnFR4s",
          "--indicator_tau_s", "0.153"] + MODEL)
    capsys.readouterr()
    cfg = json.loads((out / "config.json").read_text())
    inj = cfg["kinds"]["gfpinj"]["inject"]
    assert (inj["tau_s"], inj["rise_s"], inj["min_interval_s"], inj["edge_s"]) == (0.153, 0.0, 0.6, 0.6)
    assert cfg["indicator"] == {"name": "iGluSnFR4s", "tau_s": 0.153, "frame_hz": 80.0, "gap": 2}
    ck = torch.load(out / "best.pt", map_location="cpu", weights_only=True)
    assert ck["indicator"] == cfg["indicator"] and indicator_of(ck)["gap"] == ck["config"]["gap"] == 2
    # warm start into a model with another gap, for 4f: both logged, weights copied as they are
    out2 = tmp_path / "out2"
    model = [a if a != "2" or MODEL[i - 1] != "--gap" else "3" for i, a in enumerate(MODEL)]
    main(["train", str(tmp_path / "reg"), "--out", str(out2), "--shares", "gfpinj=1", "--gfpinj_root",
          str(tmp_path / "reg"), "--gfpinj_holdout", "5", "--init", str(out / "best.pt")] + model)
    log = capsys.readouterr().out
    assert "the checkpoint's blind window is +-2 frames, the new model's +-3" in log and "gap 2 -> 3" in log
    assert "the checkpoint was trained for iGluSnFR4s (tau 153 ms), this run is for iGluSnFR4f (tau 24 ms)" in log
    cfg2 = json.loads((out2 / "config.json").read_text())
    assert cfg2["indicator"] == {"name": "iGluSnFR4f", "tau_s": 0.024, "frame_hz": 80.0, "gap": 3}
    inj2 = cfg2["kinds"]["gfpinj"]["inject"]  # the defaults: iGluSnFR4f's
    assert (inj2["tau_s"], inj2["rise_s"], inj2["min_interval_s"], inj2["edge_s"]) == (0.024, 0.0, 0.1, 0.25)
    assert cfg2["virtual_kinetics"] == {"tau_s": None, "rise_s": None}


# ------------------------------------------------------------------ virtual trials


def test_virtual_tau_override(monkeypatch):
    """EventConfig.decay_s None keeps the recording's decay; a value replaces it in every source's course and
    in the lead of events before the first line."""
    import slap2_f0.virtual as v
    from test_virtual import moving_layout, simple_model, stats_record

    layout = moving_layout(n_frames=200)
    layout["attrs"]["n_cycles"] = 2600
    layout["attrs"]["total_lines"] = (2 + 2600) * 7
    model = simple_model()
    eng = FrameEngine(layout, (3, 17, 3, 21), upstream=model.reach)
    r0, r1, c0, c1 = eng.tissue_area()
    tissue = np.full((r1 - r0, c1 - c0), 0.02)
    tissue[:, : (c1 - c0) // 2] = 0.4  # the left half is labeled
    stats = v.EventStats.from_record(stats_record(), labeled_pixels=41 / 0.05)
    assert v.EventConfig().decay_s is None and stats.decay_s == 0.024
    seen = []
    real = v.event_course

    def spy(n_lines, line_period_s, onsets, sizes, rise_s=0.002, decay_s=0.024):
        seen.append((rise_s, decay_s))
        return real(n_lines, line_period_s, onsets, sizes, rise_s, decay_s)

    monkeypatch.setattr(v, "event_course", spy)
    base = dict(density_factor=(1.0, 1.0), rate_factor=(1.0, 1.0), size_factor=(1.0, 1.0))
    act = v.draw_sources(eng, tissue, (r0, c0), stats, v.EventConfig(**base), 1e-3, np.random.default_rng(2))
    assert seen and set(seen) == {(0.002, 0.024)} and act["events"][:, 1].min() >= -0.24
    seen.clear()
    act = v.draw_sources(eng, tissue, (r0, c0), stats, v.EventConfig(**base, decay_s=0.153, rise_s=0.0), 1e-3,
                         np.random.default_rng(2))
    assert seen and set(seen) == {(0.0, 0.153)}
    assert act["events"][:, 1].min() < -0.24 and act["events"][:, 1].min() >= -1.53


# ------------------------------------------------------------------ checkpoint metadata


def test_indicator_record_round_trip_and_old_checkpoints(tmp_path):
    rec = indicator_record("iGluSnFR4s", 0.153, 46)
    assert rec == {"name": "iGluSnFR4s", "tau_s": 0.153, "frame_hz": 80.0, "gap": 46}
    torch.save({"model": {}, "config": {"gap": 46}, "window": {}, "step": 1, "indicator": rec}, tmp_path / "a.pt")
    ck = torch.load(tmp_path / "a.pt", weights_only=True)  # plain values: loads with weights_only
    assert indicator_of(ck) == rec
    assert baseline_attrs(ck) == {"f0_indicator": "iGluSnFR4s", "f0_tau_s": 0.153, "f0_gap": 46, "f0_frame_hz": 80.0}
    assert "iGluSnFR4s, tau 153 ms, blind window +-46 frames at 80 Hz" in describe_indicator(ck)
    old = {"model": {}, "config": {"gap": 8}, "window": {}, "step": 1}  # every checkpoint before the record
    assert indicator_of(old) == {"name": "iGluSnFR4f", "tau_s": 0.024, "frame_hz": 80.0, "gap": 8}
    assert "no indicator record" in describe_indicator(old)
    assert indicator_of({"config": {"gap": 5}, "indicator": {"name": "x", "gap": 9}})["gap"] == 5  # the model's


def test_averaging_keeps_the_indicator(tmp_path):
    from slap2_f0.cli import main
    from test_predict import _model

    model, wcfg = _model(box=False)
    rec = indicator_record("iGluSnFR4s", 0.153, model.cfg.gap)
    for k in (1, 2):
        torch.save({"model": model.state_dict(), "config": asdict(model.cfg), "window": asdict(wcfg), "step": k,
                    "indicator": rec}, tmp_path / f"s{k}.pt")
    main(["average", str(tmp_path / "avg.pt"), str(tmp_path / "s1.pt"), str(tmp_path / "s2.pt")])
    assert torch.load(tmp_path / "avg.pt", weights_only=False)["indicator"] == rec
    from slap2_f0.train import averaged_checkpoint

    assert averaged_checkpoint(f"{tmp_path / 's1.pt'};{tmp_path / 's2.pt'}")["indicator"] == rec
    # a 4f checkpoint (here one without a record) among them: refused unless its weight is zero
    torch.save({"model": model.state_dict(), "config": asdict(model.cfg), "window": asdict(wcfg), "step": 3},
               tmp_path / "old.pt")
    with pytest.raises(SystemExit, match="different indicators"):
        main(["average", str(tmp_path / "bad.pt"), str(tmp_path / "s1.pt"), str(tmp_path / "old.pt")])
    with pytest.raises(SystemExit, match="different indicators"):
        averaged_checkpoint(f"{tmp_path / 's1.pt'};{tmp_path / 'old.pt'}")
    got = averaged_checkpoint(f"{tmp_path / 'old.pt'}=0;{tmp_path / 's1.pt'}=1")  # the first one has weight 0
    assert got["indicator"] == rec
    main(["average", str(tmp_path / "old2.pt"), str(tmp_path / "old.pt"), str(tmp_path / "old.pt")])
    assert torch.load(tmp_path / "old2.pt", weights_only=False)["indicator"] == indicator_record(gap=model.cfg.gap)


@pytest.mark.parametrize("with_record", [True, False])
def test_baseline_files_carry_the_indicator(tmp_path, capsys, with_record):
    """predict-registered (tile engine and --fast) writes f0_indicator, f0_tau_s, f0_gap, f0_frame_hz on the
    baseline file's root, and prints them; a checkpoint without the record gives iGluSnFR4f's; predict writes
    them on its baseline datasets."""
    from slap2_f0.cli import main
    from test_predict import _model, _trial
    from test_registered import _write_registered
    from test_registered_speed import _alignment

    rng = np.random.default_rng(4)
    T, R, C = 120, 24, 26
    moco = tmp_path / "motion_correction"
    moco.mkdir()
    act = rng.poisson(5.0 + 5 * rng.random((R, C)), (T, R, C)).astype(np.float32)
    _write_registered(moco, "E1T1DMD1", act, np.full((T, R, C), 100, np.float32), "h5")
    _alignment(moco / "E1T1DMD1_ALIGNMENTDATA.h5", T, R, C, seed=0)
    model, wcfg = _model(box=True)
    ck = {"model": model.state_dict(), "config": asdict(model.cfg), "window": asdict(wcfg), "step": 7}
    want = {"f0_indicator": "iGluSnFR4f", "f0_tau_s": 0.024, "f0_gap": int(model.cfg.gap), "f0_frame_hz": 80.0}
    if with_record:
        ck["indicator"] = indicator_record("iGluSnFR4s", 0.153, model.cfg.gap)
        want.update(f0_indicator="iGluSnFR4s", f0_tau_s=0.153)
    torch.save(ck, tmp_path / "ck.pt")
    common = ["predict-registered", str(moco), "--ckpt", str(tmp_path / "ck.pt"), "--device", "cpu"]
    main(common + ["--out", str(tmp_path / "a"), "--out_frames", "64"])
    main(common + ["--out", str(tmp_path / "b"), "--fast", "--stream_frames", "50"])
    log = capsys.readouterr().out
    assert f"indicator {want['f0_indicator']}, tau {1000 * want['f0_tau_s']:g} ms, blind window +-{want['f0_gap']}" \
        in log
    for d in ("a", "b"):
        with h5py.File(tmp_path / d / "E1T1DMD1_BASELINE-80Hz.h5", "r") as f:
            got = {k: f.attrs[k] for k in want}
        assert got["f0_indicator"] == want["f0_indicator"] and int(got["f0_gap"]) == want["f0_gap"]
        assert float(got["f0_tau_s"]) == want["f0_tau_s"] and float(got["f0_frame_hz"]) == 80.0
    data = tmp_path / "data" / "sessA" / "Path1"
    data.mkdir(parents=True)
    _trial(data / "trial_000.h5", 10, sources=True)
    main(["predict", str(tmp_path / "data"), "--ckpt", f"net={tmp_path / 'ck.pt'}", "--out", str(tmp_path / "p"),
          "--out_frames", "32", "--no_silo", "--no_movie"])
    with h5py.File(tmp_path / "p" / "sessA" / "Path1" / "trial_000.h5", "r") as f:
        a = f["baseline/net"].attrs
        assert a["f0_indicator"] == want["f0_indicator"] and int(a["f0_gap"]) == want["f0_gap"]
        assert float(a["f0_tau_s"]) == want["f0_tau_s"]


def test_load_compatible_logs_a_changed_gap(capsys):
    from slap2_f0.model import ModelConfig, SlabBlindSpotNet
    from slap2_f0.train import load_compatible

    kw = dict(width=4, temporal_dilations=[1, 2], spatial_dilations=[1, 1], full_res_blocks=1, window_reach=8)
    a, b = SlabBlindSpotNet(ModelConfig(gap=2, **kw)), SlabBlindSpotNet(ModelConfig(gap=4, **kw))
    msg = load_compatible(b, a.state_dict(), a.cfg)
    assert "blind window is +-2 frames, the new model's +-4" in capsys.readouterr().out and "gap 2 -> 4" in msg
    for k, w in a.state_dict().items():
        assert torch.equal(b.state_dict()[k], w)
    msg = load_compatible(a, a.state_dict(), asdict(a.cfg))
    assert "blind window" not in capsys.readouterr().out and "gap" not in msg


# ------------------------------------------------------------------ evaluation tools


def test_injection_invariance_smoothing_and_peak_classes():
    tools = Path(__file__).resolve().parents[2] / "tools"
    sys.path.insert(0, str(tools))
    import injection_invariance as inv

    assert inv.SMOOTH == 8
    # unit-peak truth events at the frames: one source with an event at 1 s, one without any
    u = inv.unit_courses([np.array([1.0]), np.zeros(0)], [0, 1], 400, 80.0, 0.153)
    assert u.shape == (400, 2) and not u[:, 1].any() and u[:80, 0].sum() == 0 and u[80, 0] == 1.0
    np.testing.assert_allclose(u[80 + 12, 0], np.exp(-12 / 80 / 0.153))
    # averaged over the frames the movies are: an event in discarded frames contributes nothing there
    T = 400
    mo = np.full((T, 2), 100.0)
    mc = mo + 5 * u
    keep = np.ones(T, bool)
    sums = inv.trial_sums(mo, mc, mo, mo, keep, unit=u)
    np.testing.assert_allclose(sums["inj"][0] / sums["unit"][0], 5.0)  # the peak, whatever the frames
    keep[60:] = False  # the event's frames left out: the window holds no event contribution
    sums = inv.trial_sums(mo, mc, mo, mo, keep, unit=u)
    assert sums["unit"][0] == 0 and sums["unit"][1] == 0
    n = 30
    g = np.random.default_rng(0)
    rel = np.repeat([0.004, 0.02], n // 2)  # mean activity 0.4% and 2% of the original
    src = {"inj": rel * 100, "mo": np.full(n, 100.0), "db": 0.1 * rel * 100, "sxy": g.random(n), "sxx": np.ones(n),
           "bo": np.full(n, 100.0), "bc": np.full(n, 100.0),
           "peak_per_mean": np.repeat([1 / (1.0 * 0.153), 1 / (2.0 * 0.024)], n // 2)}
    ctl = {k: v[:3] for k, v in src.items()}
    mean = inv.scores(src, ctl, False)
    assert "leak, injected 0-0.5%" in mean and "leak, injected 2-4%" in mean and not any("peak" in k for k in mean)
    peak = inv.scores(src, ctl, False, "peak")  # 0.4% / (1 Hz x 153 ms): peak 2.6%; 2% / (2 Hz x 24 ms): 41.7%
    assert peak["sources, peak 0-5%"] == n // 2 and peak["sources, peak 40-80%"] == n // 2
    assert inv.scores(src, ctl, False, "peak", (0.0, 10.0, np.inf))["sources, peak > 10%"] == n // 2
    x = g.standard_normal((40, 2))
    ok = np.ones_like(x, bool)
    assert not np.allclose(inv.smooth(x, ok, 8), inv.smooth(x, ok, 30), equal_nan=True)


# ------------------------------------------------------------------ stored copies and QC recipes


def test_4s_copies_and_recipes():
    import gfp_copies as gc
    import qc_inject as qi

    assert gc.KINETICS_4S == {"tau_s": 0.153, "rise_s": 0.0, "min_interval_s": 0.6, "edge_s": 0.6}
    # the 4f copies' options are unchanged; the kinetics become the injection tool's options
    assert gc.inject_args(gc.COPIES["base"], 7) == ["--seed", "7", "--rate-hz", "1.0", "--n-sources", "60",
                                                    "--min-separation-px", "6.0", "--sizes", "0.25", "0.5", "1.0",
                                                    "2.0", "4.0", "8.0"]
    a = gc.inject_args(gc.COPIES_4S["inj847983_4s"], 7)
    assert a[a.index("--seed") + 1] == "20261223" and a[a.index("--tau-s") + 1] == "0.153"
    assert a[a.index("--min-interval-s") + 1] == "0.6" and a[a.index("--edge-s") + 1] == "0.6"
    assert a[a.index("--rise-s") + 1] == "0.0" and a[a.index("--calibration-s") + 1] == "16.0"
    assert "--calibration-s" not in gc.inject_args(gc.COPIES["small_busy"], 7)  # 4f: the tool's default window
    assert set(gc.SPECS) == {"4s"} and list(gc.SPECS["4s"][0]) == ["inj847983_4s"]
    for name, (orig, copy) in {"g890_4s_base": ("g890_orig", "base"), "g890_4s_small_busy": ("g890_orig", "small_busy"),
                               "g895_4s_base": ("g895_orig", "base"),
                               "g895_4s_small_busy": ("g895_orig", "small_busy")}.items():
        r = qi.RECIPES[name]
        four_f = qi.RECIPES[name.replace("_4s", "")]
        assert r["original"] == four_f["original"] == orig
        assert r["cli"][2:] == four_f["cli"][2:] == gc.inject_args(gc.COPIES[copy], 0)[2:]  # all but the seed
        assert r["cli"][1] != four_f["cli"][1]
        assert qi.kinetics_of(r) == {**gc.KINETICS_4S, **gc.CALIBRATION_4S} and qi.kinetics_of(four_f) == {}
    assert qi.kinetics_args(qi.RECIPES["g890_4s_base"]) == ["--tau-s", "0.153", "--rise-s", "0.0",
                                                            "--min-interval-s", "0.6", "--edge-s", "0.6",
                                                            "--calibration-s", "16.0"]
    seeds = [int(r["cli"][1]) for r in qi.RECIPES.values() if r.get("cli") and r["cli"][0] == "--seed"]
    assert len(seeds) == len(set(seeds))


def test_recipe_kinetics_reach_the_injection(stubbed, monkeypatch):  # noqa: F811 (the fixture)
    """A recipe's kinetics go to the injection tool as options after its own, and to the vendored scripts as
    QC_INJ_KINETICS; recipes without them pass neither."""
    import qc_inject as qi
    from gfp_copies import KINETICS_4S

    data, out = stubbed
    monkeypatch.setitem(qi.RECIPES, "gfp_sync_4s", dict(qi.RECIPES["gfp_sync"], **KINETICS_4S))
    monkeypatch.setitem(qi.RECIPES, "gfp_fp_4s", dict(qi.RECIPES["gfp_footprints"], **KINETICS_4S))
    script = qi.SCRIPTS / "inject_fp_847983.py"  # records the variable it is given
    script.write_text(script.read_text().replace(
        'copy(sys.argv[1], {})', 'copy(sys.argv[1], {"kinetics": os.environ.get("QC_INJ_KINETICS")})'))
    monkeypatch.setenv("QC_INJ_KINETICS", '{"tau_s": 9}')  # an outside value is never passed on
    assert qi.main([str(data), str(out), "--recipes", "gfp_sync,gfp_sync_4s,gfp_footprints,gfp_fp_4s",
                    "--device", "cpu"]) == 0
    args = json.loads((out / "gfp_sync_4s" / "injection_truth.h5").read_text())["args"]
    assert args[args.index("--tau-s") + 1] == "0.153" and args[args.index("--edge-s") + 1] == "0.6"
    assert "--tau-s" not in json.loads((out / "gfp_sync" / "injection_truth.h5").read_text())["args"]
    fp = json.loads((out / "gfp_fp_4s" / "injection_truth.h5").read_text())
    assert json.loads(fp["kinetics"]) == KINETICS_4S
    assert json.loads((out / "gfp_footprints" / "injection_truth.h5").read_text())["kinetics"] is None
    assert json.loads((out / "gfp_sync_4s" / "recipe.json").read_text())["recipe"]["tau_s"] == 0.153


def test_parity_tool_kinetics(tmp_path):
    """inject_parity: frame-peak shares reported only where the injection tool measured them; the effective decay
    and rise resolved per copy (truth file first, then the fallback) and recorded in the loader copy's truth file."""
    tools = Path(__file__).resolve().parents[2] / "tools"
    sys.path.insert(0, str(tools))
    import importlib.util

    spec = importlib.util.spec_from_file_location("inject_parity", tools / "inject_parity.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)

    def truth(path, settings, peaks):
        path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(path, "w") as f:
            f.attrs["settings"] = json.dumps(settings)
            f.create_group("path1")["frame_peak"] = np.asarray(peaks)

    truth(tmp_path / "a" / "injection_truth.h5", {"tau_s": 0.153, "size_reference": "frames", "rate_hz": 1.0},
          [0.8, 0.9, 1.0])
    k = tool.truth_kinetics(tmp_path / "a" / "injection_truth.h5")
    assert k["tau_s"] == 0.153 and k["rise_s"] is None and k["keep_median"] == 0.9 and k["keep_measured"]
    for settings in ({"size_reference": "tissue"}, {"rate_hz": 0.0}):  # ones filled in: not measured shares
        truth(tmp_path / "b" / "injection_truth.h5", settings, [1.0, 1.0])
        k0 = tool.truth_kinetics(tmp_path / "b" / "injection_truth.h5")
        assert "keep_median" not in k0 and not k0["keep_measured"]
        assert "no keep" in tool.describe_kinetics(k0)
    # the effective pair: decay from the file, rise from the fallback, checked as a pair (0.05 < 0.153)
    eff = tool.effective_kinetics(k, 0.024, 0.05)
    assert eff == {"tau_s": 0.153, "tau_from": "truth file", "rise_s": 0.05, "rise_from": "--rise_s"}
    gi.InjectConfig(tau_s=eff["tau_s"], rise_s=eff["rise_s"])
    with pytest.raises(ValueError):
        gi.InjectConfig(tau_s=0.024, rise_s=0.05)  # the unused default with that rise would be refused
    # a legacy file without kinetics: the loader copy's truth file records the fallback and where it came from
    truth(tmp_path / "old" / "injection_truth.h5", {"size_reference": "frames"}, [0.6])
    eff = tool.effective_kinetics(tool.truth_kinetics(tmp_path / "old" / "injection_truth.h5"), 0.153, 0.0)
    (tmp_path / "old_loader").mkdir()  # make_copy has made the loader copy's folder by then
    tool.write_truth(tmp_path, "old", "_loader", [], eff)
    lk = tool.truth_kinetics(tmp_path / "old_loader" / "injection_truth.h5")
    assert lk["tau_s"] == 0.153 and lk["from"] == {"tau_s": "--tau_s", "rise_s": "--rise_s"}
    assert "decay 153 ms (--tau_s)" in tool.describe_kinetics(lk)
    stored = tool.truth_kinetics(tmp_path / "old" / "injection_truth.h5")
    assert "decay ?" in tool.describe_kinetics(stored) and "decay 153 ms (--tau_s: not in the truth file)" in \
        tool.describe_kinetics(stored, eff)


def test_realdata_eff_is_4f_only(capsys):
    """realdata_eff stays main's 4f analysis: --tau_s takes only 0.024."""
    tools = Path(__file__).resolve().parents[2] / "tools" / "detection"
    import importlib.util

    spec = importlib.util.spec_from_file_location("realdata_eff", tools / "realdata_eff.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.parse_args(["a.h5", "b.h5"]).files == ["a.h5", "b.h5"]
    assert mod.parse_args(["a.h5", "--tau_s", "0.024"]).tau_s == 0.024
    with pytest.raises(SystemExit):
        mod.parse_args(["a.h5", "--tau_s", "0.153"])
    assert "4f-only analysis; not generalized to other decays" in capsys.readouterr().err
    assert mod.positive_definite(np.array([[1.0, 0.5], [0.5, 1.0]]))
    assert not mod.positive_definite(np.array([[1.0, 1.2], [1.2, 1.0]]))  # a negative eigenvalue
    assert not mod.positive_definite(np.array([[1.0, np.nan], [np.nan, 1.0]]))


def test_peak_classes_end_to_end(tmp_path):
    """injection_invariance --size_by peak on a synthetic copy: windows whose truth events lie only in left-out
    frames (here the first 2 s) get no peak and are not classed; a truth file without onsets is refused."""
    from test_injection_invariance import load_tool, make

    tool = load_tool()
    inj_dir, root, _ = make(tmp_path, (0.0, 0.0))
    truth = inj_dir / "copy" / "injection_truth.h5"
    with h5py.File(truth, "r+") as f:
        ev = f["path1"].create_group("events")
        ev["trial"], ev["source"] = np.ones(6), np.arange(6)
        ev["onset_s"] = np.array([3.0, 3.0, 3.0, 3.0, 3.0, 0.5])  # source 5: within the left-out first 2 s
    out = tool.run([("m", root)], inj_dir, "copy", "orig", dmds=(1,), log=lambda *a: None, size_by="peak",
                   keep_sums=True)
    pooled = out["models"]["m"]["pooled"]
    sums = out["models"]["m"]["sums"]["src"]
    assert np.isnan(sums["peak_per_mean"][5]) and np.isfinite(sums["peak_per_mean"][:5]).all()
    assert sum(v for k, v in pooled.items() if k.startswith("sources, peak")) <= 5
    assert any(k.startswith("leak, peak") for k in pooled) and not any(k.startswith("leak, injected ") for k in pooled)
    with h5py.File(truth, "r+") as f:  # with truth sizes, all equal: the size weighting changes nothing
        f["path1/events"]["size"] = np.full(6, 2.0)
    sized = tool.run([("m", root)], inj_dir, "copy", "orig", dmds=(1,), log=lambda *a: None, size_by="peak",
                     keep_sums=True)["models"]["m"]["sums"]["src"]["peak_per_mean"]
    np.testing.assert_allclose(sized, sums["peak_per_mean"], rtol=1e-12)
    with h5py.File(truth, "r+") as f:
        del f["path1/events/onset_s"]
    with pytest.raises(ValueError, match="event onsets"):
        tool.run([("m", root)], inj_dir, "copy", "orig", dmds=(1,), log=lambda *a: None, size_by="peak")
    plain = tool.run([("m", root)], inj_dir, "copy", "orig", dmds=(1,), log=lambda *a: None)  # mean: no onsets needed
    assert "peak_per_mean" not in str(plain)


def test_review_round_two(tmp_path):
    """Invalid indicator decays, smoothing widths and size bins are refused; the unit-peak courses stop where the
    renderer does; a loader copy's folder with movies of other or unrecorded kinetics is refused; loader shares
    are labelled inherited."""
    for bad in (float("nan"), float("inf"), 0.0, -0.1):
        with pytest.raises(ValueError):
            indicator_record("iGluSnFR4s", bad, 46)
    with pytest.raises(ValueError):
        indicator_record("", 0.153, 46)
    from slap2_f0.cli import main

    with pytest.raises(SystemExit, match="--indicator_tau_s"):  # before any work
        main(["train", str(tmp_path / "nowhere"), "--out", str(tmp_path / "o"), "--indicator_tau_s", "nan"])
    assert not (tmp_path / "o").exists()
    tools = Path(__file__).resolve().parents[2] / "tools"
    sys.path.insert(0, str(tools))
    import importlib.util

    import injection_invariance as inv

    assert inv.check_bins([0, 10, np.inf]) == (0.0, 10.0, np.inf)
    for bad in ([0], [0, 10, 5, 20], [0, 0, 1], [0, np.inf, 5], [0, np.nan]):
        with pytest.raises(ValueError):
            inv.check_bins(bad)
    for bad in (0, -3, 2.5):
        with pytest.raises(ValueError, match="smooth_frames"):
            inv.run([], tmp_path, "copy", "orig", smooth_frames=bad)
    with pytest.raises(ValueError, match="size bins"):
        inv.run([], tmp_path, "copy", "orig", size_by="peak", size_bins=(0, 10, 5))
    ext = gi.render_extent_s(0.024)
    u = inv.unit_courses([np.array([0.0])], [0], 80, 80.0, 0.024)[:, 0]
    t = np.arange(80) / 80.0
    assert (u[t > ext] == 0).all() and (u[t <= ext] > 0).all()
    # parity tool: loader folders
    spec = importlib.util.spec_from_file_location("inject_parity", tools / "inject_parity.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    eff = {"tau_s": 0.153, "tau_from": "--tau_s", "rise_s": 0.0, "rise_from": "--rise_s"}
    folder = tmp_path / "base_loader"
    assert tool.stale_kinetics(folder, eff) == ""
    (folder / "motion_correction").mkdir(parents=True)
    (folder / "motion_correction" / f"E1T1DMD1{gi.MOVIE_SUFFIX}").write_bytes(b"x")
    assert "not recorded" in tool.stale_kinetics(folder, eff)
    (folder / "loader.json").write_text(json.dumps({"effective_kinetics": dict(eff, tau_s=0.024)}))
    assert "decay 0.024" in tool.stale_kinetics(folder, eff)
    (folder / "loader.json").write_text(json.dumps({"effective_kinetics": eff}))
    assert tool.stale_kinetics(folder, eff) == ""
    k = {"tau_s": 0.153, "rise_s": 0.0, "keep_median": 0.6, "keep_iqr": [0.5, 0.7], "sources": 3}
    assert "inherited from the stored copy" in tool.describe_kinetics(k, inherited=True)
    assert "(keep) median 0.600" in tool.describe_kinetics(k)


def test_peak_reference_weighted_by_event_sizes():
    """--size_by peak: events of unequal sizes whose tails cover different shares of the kept frames give the
    arithmetic mean peak (Copilot's example: peaks 10% and 100% with kept areas 9:1 give 55%, not 19%)."""
    tools = Path(__file__).resolve().parents[2] / "tools"
    sys.path.insert(0, str(tools))
    import injection_invariance as inv

    T = 1000
    J = np.ones((T, 1), bool)
    ev = np.zeros((2, T))
    ev[0, :90] = 1.0  # the small event's kept area 9 times the large one's
    ev[1, :10] = 1.0
    sizes = np.array([10.0, 100.0])
    inj = (sizes[:, None] * ev).sum(0).mean()  # the injected mean activity (in % of the original)
    ref = inv.size_weighted_unit([ev], [sizes], J)[0]
    assert abs(inj / ref - 55.0) < 1e-9
    assert abs(inj / ev.sum(0).mean() - 19.0) < 1e-9  # unweighted: what was reported before
    # an event that reaches none of the kept frames neither counts nor shifts the mean size
    ev3 = np.vstack([ev, np.zeros(T)])
    ev3[2, 500:600] = 1.0
    J2 = J.copy()
    J2[400:] = False
    ref2 = inv.size_weighted_unit([ev3], [np.array([10.0, 100.0, 1000.0])], J2)[0]
    inj2 = (np.array([10.0, 100.0, 1000.0])[:, None] * ev3)[:, :400].sum(0).mean()
    assert abs(inj2 / ref2 - 55.0) < 1e-9
    assert inv.size_weighted_unit([np.zeros((0, T))], [np.zeros(0)], J)[0] == 0.0
    # through trial_sums: the same frames as the movies
    mo = np.full((T, 1), 100.0)
    mc = mo + (sizes[:, None] * ev).sum(0)[:, None]
    sums = inv.trial_sums(mo, mc, mo, mo, np.ones(T, bool), unit=[ev], unit_sizes=[sizes])
    assert abs(sums["inj"][0] / sums["unit"][0] - 55.0) < 1e-6


def _dense_event_courses(onsets, sources, T, hz, tau_s, rise_s=0.0):
    """The full-trial computation event_courses replaced (one array of T values per event)."""
    t = np.arange(T) / float(hz)
    extent = gi.render_extent_s(tau_s, rise_s)
    out = []
    for j in sources:
        ev = np.zeros((len(onsets[int(j)]), T))
        for e, t0 in enumerate(onsets[int(j)]):
            u = t - t0
            ev[e] = np.where(u <= extent, gi.time_course(u, tau_s, rise_s), 0.0)
        out.append(ev)
    return out


@pytest.mark.parametrize("tau_s, rise_s", [(0.024, 0.0), (0.153, 0.0), (0.153, 0.01)])
def test_sparse_event_courses_match_the_dense_computation(tau_s, rise_s):
    """Each event's slice holds exactly the full-trial array's values there (zeros elsewhere): the unit courses
    and the size-weighted reference equal the dense computation's, events at the trial's ends included."""
    tools = Path(__file__).resolve().parents[2] / "tools"
    sys.path.insert(0, str(tools))
    import injection_invariance as inv

    g = np.random.default_rng(5)
    T, hz = 700, 80.0
    onsets = [np.sort(g.uniform(-1.0, T / hz + 0.5, 12)) for _ in range(4)] + [np.zeros(0)]
    sizes = [g.choice([0.25, 1.0, 8.0], o.size) for o in onsets]
    sources = [0, 1, 2, 3, 4]
    sparse = inv.event_courses(onsets, sources, T, hz, tau_s, rise_s)
    dense = _dense_event_courses(onsets, sources, T, hz, tau_s, rise_s)
    for evs, ev in zip(sparse, dense):
        rebuilt = np.zeros_like(ev)
        for e, (i0, vals) in enumerate(evs):
            assert vals.size <= int(np.ceil(gi.render_extent_s(tau_s, rise_s) * hz)) + 4  # a slice, not a trial
            rebuilt[e, i0:i0 + vals.size] = vals
        np.testing.assert_array_equal(rebuilt, ev)
    np.testing.assert_allclose(inv.unit_courses(onsets, sources, T, hz, tau_s, rise_s),
                               np.stack([ev.sum(0) for ev in dense], 1), rtol=1e-12, atol=1e-15)
    J = g.random((T, len(sources))) > 0.3
    J[:160] = False
    np.testing.assert_allclose(inv.size_weighted_unit(sparse, sizes, J), inv.size_weighted_unit(dense, sizes, J),
                               rtol=1e-12, atol=1e-15)


def test_gfp_copies_refuses_a_published_recording(tmp_path, capsys):
    """The 4s copy run into a folder holding 4f copies: refused, nothing made or changed."""
    import gfp_copies as gc

    raw = tmp_path / "raw"
    raw.mkdir()
    out = tmp_path / "out"
    (out / "rec" / "base").mkdir(parents=True)
    (out / "rec" / "base" / "copy.json").write_text("{}")
    (out / "rec" / "orig").mkdir()
    (out / "rec" / "orig" / "keep.txt").write_text("4f original")
    args = [str(tmp_path), str(out), "--raw", f"rec={raw}", "--spec", "4s", "--max_trials", "3",
            "--keep_movie_trials", "1,2,3", "--device", "cpu"]
    assert gc.main(args) == 1 and "move it away or give another OUT" in capsys.readouterr().out
    assert (out / "rec" / "orig" / "keep.txt").read_text() == "4f original"
    assert not (out / "rec" / "inj847983_4s").exists()
    assert sorted(p.name for p in out.iterdir()) == ["rec"]


def test_review_round_nine(tmp_path, capsys):
    """Invalid virtual kinetics are refused before any work and before sampling; the detection tools refuse decays
    they cannot use; training and map discovery skip unpublished folders; the loader's inherited shares are marked
    in the JSON record; events are read only for peak scoring and the selected trials."""
    import subprocess

    from slap2_f0.cli import main

    for bad in (["--virtual_tau_s", "inf"], ["--virtual_tau_s", "0"], ["--virtual_rise_s", "nan"],
                ["--virtual_tau_s", "0.05", "--virtual_rise_s", "0.05"],
                ["--virtual_tau_s", "0.001"]):  # the default rise is 2 ms
        with pytest.raises(SystemExit, match="--virtual_"):
            main(["train", str(tmp_path / "nowhere"), "--out", str(tmp_path / "o")] + bad)
    assert not (tmp_path / "o").exists()
    import slap2_f0.virtual as v
    from test_virtual import moving_layout, simple_model, stats_record

    layout = moving_layout(n_frames=60)
    eng = FrameEngine(layout, (3, 17, 3, 21), upstream=simple_model().reach)
    r0, r1, c0, c1 = eng.tissue_area()
    stats = v.EventStats.from_record(stats_record(), labeled_pixels=41 / 0.05)
    for cfg in (v.EventConfig(decay_s=float("inf")), v.EventConfig(rise_s=0.03),  # rise 30 ms > the 24 ms decay
                v.EventConfig(decay_s=0.1, rise_s=0.1)):
        with pytest.raises(ValueError, match="kinetics"):
            v.draw_sources(eng, np.full((r1 - r0, c1 - c0), 0.4), (r0, c0), stats, cfg, 1e-3, np.random.default_rng(0))
    tools = Path(__file__).resolve().parents[2] / "tools"
    for script, bad in (("aggregate_sim.py", ["0"]), ("aggregate_sim.py", ["nan"]), ("aggregate_sim.py", ["2"]),
                        ("poisson_null.py", ["-1"]), ("poisson_null.py", ["inf"]), ("poisson_null.py", ["5.1"])):
        r = subprocess.run([sys.executable, str(tools / "detection" / script), "--tau_s"] + bad, capture_output=True,
                           text=True, timeout=120)
        assert r.returncode == 2 and "--tau_s" in r.stderr, (script, bad, r.stderr[-300:])
    # discovery: a publication in progress or a failed attempt is never read
    from slap2_f0.io import list_trials, unpublished
    from slap2_f0.regmaps import index_statistics
    from test_gfpinject import write_field

    assert unpublished(tmp_path / "_staging" / "rec" / "base" / "f0_export" / "trial_001.h5", tmp_path)
    assert unpublished(tmp_path / "_failed" / "rec_1" / "x.h5", tmp_path)
    assert unpublished(tmp_path / "_work" / "rec" / "orig" / "x.h5", tmp_path)
    assert not unpublished(tmp_path / "rec" / "b.h5", tmp_path)
    assert not unpublished(tmp_path / "base.staging" / "b.h5", tmp_path)  # only gfp_copies' own folders
    for folder in ("rec", "_staging/rec", "_work/rec_x", "_failed/rec_20261223T1"):
        write_field(tmp_path / "gfp" / folder / "base" / "motion_correction", stem="E1T4DMD1")
    stats = index_statistics([tmp_path / "gfp"])
    assert [p.parents[2].name for p in stats["E1T4DMD1"]] == ["rec"] and stats["E1T4DMD1"][0].parents[3].name == "gfp"
    assert [f.movie for f in gi.find_fields([tmp_path / "gfp"])] == [
        str(tmp_path / "gfp" / "rec" / "base" / "motion_correction" / f"E1T4DMD1{gi.MOVIE_SUFFIX}")]
    from test_predict import _trial

    for folder in ("rec", "_staging/rec", "_work/rec_x", "_failed/rec_x"):
        (tmp_path / "exp" / folder / "base" / "Path1").mkdir(parents=True)
        _trial(tmp_path / "exp" / folder / "base" / "Path1" / "trial_001.h5", 1)
    assert [p.relative_to(tmp_path / "exp").parts[0] for p in list_trials(tmp_path / "exp")] == ["rec"]
    # parity: the loader's shares inherited, in the JSON record too
    spec = __import__("importlib.util").util.spec_from_file_location("inject_parity", tools / "inject_parity.py")
    sys.path.insert(0, str(tools))
    tool = __import__("importlib.util").util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    k = tool.inherited({"tau_s": 0.153, "keep_measured": True, "keep_median": 0.6, "keep_iqr": [0.5, 0.7],
                        "sources": 3})
    assert k["keep_measured"] is False and k["keep_inherited"] is True
    # events read only when asked, for the selected trials
    import injection_invariance as inv

    truth = tmp_path / "copy" / "injection_truth.h5"
    truth.parent.mkdir()
    import h5py

    with h5py.File(truth, "w") as f:
        f.attrs["settings"] = json.dumps({"tau_s": 0.153})
        g = f.create_group("path1")
        g["trials"] = np.array([4, 5])
        for t in (4, 5):
            d = g.create_group(f"trials_detail/T{t}")
            d["positions_rc"] = d["positions_copy_rc"] = np.zeros((3, 2))
            d["copy_shift_rc"] = np.zeros(2)
        ev = g.create_group("events")
        ev["trial"] = np.array([4, 4, 5, 4, 5])
        ev["source"] = np.array([2, 0, 1, 2, 1])
        ev["onset_s"] = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        ev["size"] = np.array([0.5, 1.0, 2.0, 4.0, 8.0])
    plain = inv.read_truth(truth.parent, 1)
    assert plain["onsets"] == {} and plain["sizes"] == {} and plain["trials"] == [4, 5]
    got = inv.read_truth(truth.parent, 1, events=True, trials=[4])
    assert list(got["onsets"]) == [4]
    assert [list(x) for x in got["onsets"][4]] == [[2.0], [], [1.0, 4.0]]  # by source, in file order
    assert [list(x) for x in got["sizes"][4]] == [[1.0], [], [0.5, 4.0]]


def test_peak_reference_at_the_registered_frames(tmp_path):
    """--size_by peak samples the reference events where the copy's frames were formed: at DSframes, each frame
    the registration's kernel-weighted mean (exp(-|dt| / dtk) out to 3 dtk) of the course, in the truth onsets'
    time base; an event just after a frame line still shows in that frame, one just before it nearly at full
    height. Without DSframes, frames at k / hz, said so."""
    import h5py

    tools = Path(__file__).resolve().parents[2] / "tools"
    sys.path.insert(0, str(tools))
    import injection_invariance as inv

    period, hz, first = 1e-4, 80.0, 1001.0
    dtk = int(np.ceil((1 / period) / hz))  # 125 lines
    ds = first + 50 + np.arange(40) * dtk  # frame lines, one-based
    copy = tmp_path / "copy"
    (copy / "motion_correction").mkdir(parents=True)
    with h5py.File(copy / "motion_correction" / "E1T1DMD1_ALIGNMENTDATA.h5", "w") as f:
        f["DSframes"] = ds[None]
    frame_t, kern, note = inv.frame_clock(copy, "E1T1DMD1", 40, hz, (first, period))
    assert "DSframes" in note and kern == {"dtk": dtk, "line_s": period}
    np.testing.assert_allclose(frame_t, (ds - first) * period)
    k, got_at = 10, {}
    for t0, label in ((frame_t[k] + 0.2 * dtk * period, "after"), (frame_t[k] - 0.2 * dtk * period, "before"),
                      (frame_t[k] + 1.0 * period, "a line after"), (frame_t[k] + 0.4 * period, "between lines")):
        (i0, vals), = inv.event_courses([np.array([t0])], [0], 40, hz, 0.153, 0.0, frame_t, kern)[0]
        # brute force: the kernel over every line within 3 dtk of the frame line
        lines = np.arange(-3 * dtk, 3 * dtk + 1)
        u = lines * period - (t0 - frame_t[k])
        c = np.where(u >= 0, np.exp(-np.clip(u, 0, None) / 0.153), 0.0)
        w = np.exp(-np.abs(lines) / dtk)
        want = (c * w).sum() / w.sum()
        got = vals[k - i0]
        assert abs(got - want) < 1e-9, (label, got, want)
        got_at[label] = got
    # point sampling at the frame line would give 0 (after) and 0.97 (before): the kernel gives 0.38 and 0.55
    assert 0.3 < got_at["after"] < got_at["before"] < 0.7
    t_old, kern_old, note_old = inv.frame_clock(tmp_path / "none", "E1T1DMD1", 40, hz, (first, period))
    assert kern_old is None and "no DSframes" in note_old and np.allclose(t_old, np.arange(40) / hz)
    old = inv.unit_courses([np.array([0.1])], [0], 40, hz, 0.153)  # the k / hz sampling, as before
    np.testing.assert_allclose(inv.unit_courses([np.array([0.1])], [0], 40, hz, 0.153, 0.0, t_old, None), old,
                               atol=1e-12)


@pytest.mark.parametrize("tau_s,tail", [("0.024", 0), ("0.153", 62)])
def test_aggregate_sim_scores_no_filter_edge(tau_s, tail, monkeypatch):
    """The trial's last 5 decays, where the filter runs out of samples, are not scored (at 24 ms they are, as in the
    reference results), and SiLo's denominator counts the frames scored."""
    src = (Path(__file__).resolve().parents[2] / "tools" / "detection" / "aggregate_sim.py").read_text(encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["aggregate_sim.py", "--tau_s", tau_s])
    g = {"__name__": "aggregate_sim", "__doc__": "x"}
    exec(src.split("\nu0 = make(")[0].replace("N = 2240, 80, 4000", "N = 2240, 80, 200"), g)  # without its table
    u = g["make"](0, 0, False)
    assert u.shape == (200, 2240 - tail)
    if tail:
        assert u[:, -20:].var() == pytest.approx(1.0, abs=0.15)  # unit null variance to the end
    peaks = np.where((u[:, 1:-1] > u[:, :-2]) & (u[:, 1:-1] >= u[:, 2:]), u[:, 1:-1] ** 2, 0).sum(1)
    np.testing.assert_allclose(g["scores"](u, 1.0, 1.0)["silo"], peaks / (300 + 2240 - tail), rtol=1e-6)


def test_crowded_sources_get_no_peak():
    """A bright neighbour's activity in a dim source's window keeps the source out of the peak classes; a neighbour
    of its own size at the recipes' smallest distance does not, nor a far bright one."""
    from test_injection_invariance import load_tool

    inv = load_tool()
    pos = np.array([[20.0, 20.0], [20.0, 26.0], [50.0, 20.0], [50.0, 60.0], [80.0, 20.0], [80.0, 27.0]])
    srcs, clear = np.array([0, 1, 2, 3, 4]), inv.clearance(4 * 1.33, 1.33)
    # 6 px: 0.6% of the neighbour's (exp(-36 / (4 x 1.33^2))); source 5 has no window: its activity is not known
    alike = inv.crowded(pos, srcs, np.array([1.0, 1.0, 1.0, 100.0, 1.0]), 1.33, 1.33, clear)
    assert alike.tolist() == [False, False, False, False, True]
    bright = inv.crowded(pos, srcs, np.array([1.0, 20.0, 1.0, 1.0, np.nan]), 1.33, 1.33, clear)
    assert bright.tolist() == [True, False, False, False, True]


def test_neighbours_count_on_the_windows_own_frames():
    """A neighbour whose events fall in frames missing only from its own window: they count in the target's window,
    and where the neighbour's activity was not measured at all the target gets no peak."""
    from test_injection_invariance import load_tool

    inv = load_tool()
    T = 100
    courses = [[(10, np.ones(10))], [(20, np.ones(10)), (60, np.ones(10))]]  # target; neighbour: two events
    J = np.ones((T, 2), bool)
    J[60:70, 1] = False  # the second is missing from the neighbour's own window
    inj = np.array([0.1, 10.0 / 90])  # peaks of 1, each on its own frames
    on = inv.on_frames_of(inj, courses, None, J)
    np.testing.assert_allclose(on, [[0.1, 0.2], [10 / 90, 10 / 90]])
    sized = inv.on_frames_of(inj, courses, [np.array([2.0]), np.array([1.0, 5.0])], J)
    np.testing.assert_allclose(sized[0], [0.1, 0.6])  # the missing event five times the measured one
    pos, clear = np.array([[20.0, 20.0], [20.0, 24.5]]), inv.clearance(4 * 1.33, 1.33)
    # 4.5 px: 5.7% of the neighbour's; on its own frames alone too much, on none of the target's nothing
    assert inv.crowded(pos, np.arange(2), inj, 1.33, 1.33, clear, on).tolist() == [True, True]
    J[20:30], J[60:70] = False, False  # neither event on the target's frames
    J[20:30, 1] = True
    on = inv.on_frames_of(inj, courses, None, J)
    assert on[0, 1] == 0 and not inv.crowded(pos, np.arange(2), inj, 1.33, 1.33, clear, on)[0]
    J[60:70, 0], J[20:30, 1] = True, False  # active on the target's frames, never measured on its own
    on = inv.on_frames_of(inj, courses, None, J)
    assert np.isnan(on[0, 1]) and inv.crowded(pos, np.arange(2), inj, 1.33, 1.33, clear, on)[0]


def test_registered_sessions_leave_out_unpublished_builds(tmp_path):
    """predict_registered's session search: a build under OUT/_staging or OUT/_work is no session."""
    import predict_registered as pr

    for folder in ("rec/orig", "_staging/rec/base", "_work/rec_x/orig", "_failed/rec_1/orig"):
        (tmp_path / folder / "motion_correction").mkdir(parents=True)
        (tmp_path / folder / "trial_table.h5").write_text("x")
        (tmp_path / folder / "motion_correction" / "E1T1DMD1_ALIGNMENTDATA.h5").write_text("x")
    assert [str(p.relative_to(tmp_path).as_posix()) for _, p in pr.find_sessions(tmp_path)] == ["rec/orig"]


def test_virtual_rise_against_the_templates_decay(tmp_path):
    """--virtual_rise_s without --virtual_tau_s is checked against the template recordings' decay before any
    window is drawn and before config.json is written."""
    from slap2_f0.cli import main
    import test_mixdata as tm

    data, reg, lays, gfp = tm.make_data(tmp_path)
    out = tmp_path / "out"
    with pytest.raises(SystemExit, match="--virtual_rise_s 0.03 is not shorter than the decay"):
        main(["train", str(data), "--out", str(out), "--shares", "virtual=1", "--regstats", str(reg), "--layouts",
              str(lays), "--val_sessions", tm.SESSIONS[3], "--steps", "1", "--virtual_rise_s", "0.03"] + tm.MODEL)
    assert not (out / "config.json").exists()
