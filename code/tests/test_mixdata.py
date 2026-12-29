"""Kinds of training windows in fixed shares: the layout of the batches, sessions with equal shares, the
templates of exported trials, and a training run on all three kinds."""

import argparse
import csv
import json

import h5py
import numpy as np
import pytest
import torch

from slap2_f0.cli import main
from slap2_f0.data import SessionShares, WindowConfig, WindowDataset
from slap2_f0.mixdata import MixedWindows, layout, parse_shares
from slap2_f0.regmaps import find_statistics
from slap2_f0.stats import load_stats
from slap2_f0.trialmaps import MAPS
from slap2_f0.virtualdata import VirtualWindowDataset, find_templates
from test_virtualdata import write_files

BOX = (2, 20, 2, 24)  # an export's box on the 20 x 24 grid of ``write_files``: its imaged part
SOURCE = {"rc": [5.0, 5.0], "width": 1.2, "snr": 8.0, "kineticScore": 1.0, "events": 50, "ratePerMin": 600.0,
          "sizeDff": {"q10": 0.5, "q25": 0.7, "q50": 1.0, "q75": 1.5, "q90": 2.5, "mean": 1.2}}


class Part:
    """A dataset whose items name their index."""

    def __init__(self, per_trial=1, extra=False):
        self.per_trial, self.extra = per_trial, extra

    def __getitem__(self, i):
        item = {"i": torch.tensor(i)}
        if self.extra:
            item["more"] = torch.tensor(1.0)
        return item


def test_fast_brightness_option():
    """The virtual trials' fast shared brightness: on unless --no-virtual_fast."""
    from slap2_f0 import train as train_mod
    parser = argparse.ArgumentParser()
    train_mod.add_arguments(parser)
    sizes = lambda *a: (lambda c: (c.fast_global_sd, c.fast_field_sd))(  # noqa: E731
        train_mod.scene_config(parser.parse_args(["data", "--out", "x", *a])))
    assert sizes() == sizes("--virtual_fast") == (0.03, 0.05) and sizes("--no-virtual_fast") == (0.0, 0.0)


def test_shares_and_batches():
    shares = parse_shares("real=0.4, virtual=0.5,gfp=0.1,none=0")
    assert shares == {"real": 0.4, "virtual": 0.5, "gfp": 0.1} and parse_shares("virtual") == {"virtual": 1.0}
    for bad in ("real=-1", "real=x", "real=1,real=2", "real=0", ""):
        with pytest.raises(ValueError):
            parse_shares(bad)
    # every batch is full, and over any stretch from the start a kind is within an item of its share
    counts = layout([0.4, 0.5, 0.1], 500, 4)
    assert (counts.sum(1) == 4).all() and (counts >= 0).all()
    owed = np.cumsum(counts, 0) - 4 * np.arange(1, 501)[:, None] * np.array([0.4, 0.5, 0.1])
    assert np.abs(owed).max() <= 1.0
    assert (layout([1, 1], 3, 1).sum(0) == [2, 1]).all()  # the first of equals
    # the mixer: the kinds' own numbering, the kind of an item, its fields
    parts = {"real": Part(), "virtual": Part(per_trial=3, extra=True), "gfp": Part()}
    mix = MixedWindows(parts, shares, 4000, batch=4, lanes=8, keys=("i",))
    assert len(mix) == 4000 and mix.names == ["real", "virtual", "gfp"]
    assert mix.counts() == {"real": 1600, "virtual": 2000, "gfp": 400}
    items = [mix[i] for i in range(4000)]
    kind = np.array([int(it["kind"]) for it in items])
    index = np.array([int(it["i"]) for it in items])
    assert all(set(it) == {"i", "kind"} for it in items[:8])
    for k in (0, 2):  # plain kinds: 0, 1, 2, ... in order
        assert (index[kind == k] == np.arange((kind == k).sum())).all()
    # the grouped kind: every index once, a group's items in one lane (one worker) and consecutive there
    v = index[kind == 1]
    lane = (np.arange(4000) // 4 % 8)[kind == 1]
    assert np.unique(v).size == v.size
    group = v // 3
    for g in np.unique(group)[:200]:
        mine = group == g
        assert np.unique(lane[mine]).size == 1
        in_lane = np.flatnonzero(lane == lane[mine][0])
        where = np.searchsorted(in_lane, np.flatnonzero(mine))
        assert (np.diff(where) == 1).all() and (v[mine] % 3 == np.arange(mine.sum())).all()
    sizes = np.bincount(group)
    assert (sizes[sizes > 0] == 3).mean() > 0.98  # but for the last group of each lane
    # one lane: the grouped kind is numbered like the others
    one = MixedWindows(parts, shares, 40, batch=4, lanes=1)
    idx = np.array([int(one[i]["i"]) for i in range(40)])
    kinds = np.array([int(one[i]["kind"]) for i in range(40)])
    assert (idx[kinds == 1] == np.arange(20)).all() and "more" in one[int(np.flatnonzero(kinds == 1)[0])]
    with pytest.raises(KeyError, match="kind real lack more"):
        [MixedWindows(parts, shares, 8, keys=("i", "more"))[i] for i in range(8)]
    with pytest.raises(ValueError, match="no dataset for gfp"):
        MixedWindows({"real": Part()}, {"real": 1, "gfp": 1}, 8)
    assert MixedWindows(parts, {"real": 0.0, "gfp": 2.0}, 8).names == ["gfp"]


def test_session_shares():
    rng = np.random.default_rng(0)
    eq = SessionShares({"a": list(range(9)), "b": [9], "empty": []})
    assert eq.names == ["a", "b"] and np.allclose(eq.shares, 0.5)
    draws = np.array([eq.draw(rng) for _ in range(4000)])
    assert abs((draws == 9).mean() - 0.5) < 0.03 and np.unique(draws).size == 10
    w = SessionShares({"a": [0], "b": [1], "c": [2]}, {"a": 3, "b": 1})  # c has no share
    draws = np.array([w.draw(rng) for _ in range(4000)])
    assert abs((draws == 0).mean() - 0.75) < 0.03 and (draws != 2).all()
    for groups, weights in (({}, None), ({"a": []}, None), ({"a": [1]}, {"a": 0}), ({"a": [1]}, {"a": -1})):
        with pytest.raises(ValueError):
            SessionShares(groups, weights)


def write_trial(fn, image, level=1.0, seed=0, frames=160, **attrs):
    """An exported trial cut from the registered image of ``write_files`` (its imaged part), ``level`` times
    as bright, with one event and its mask."""
    fn.parent.mkdir(parents=True, exist_ok=True)
    r0, r1, c0, c1 = BOX
    rng = np.random.default_rng(seed)
    mean = level * image[r0:r1, c0:c1]
    movie = (rng.poisson(4 * np.broadcast_to(mean, (frames,) + mean.shape)) / 4).astype(np.float32)[None]
    act = np.zeros_like(movie)
    act[0, 50:55, 6:9, 6:9] = 4.0
    movie += act
    lab = np.zeros(mean.shape, np.uint8)
    lab[3:12, 3:10] = 1
    sup = np.zeros(mean.shape, np.uint8)
    sup[5:10, 5:10] = 1
    am = np.zeros((frames,) + mean.shape, np.uint8)
    am[48:60, 5:10, 5:10] = 1
    with h5py.File(fn, "w") as f:
        f["movie"] = movie
        f["activity"] = act
        f["mean_image"] = (movie - act).mean(1)
        f["varfac"] = np.ones(mean.shape, np.float32)
        f["mask/valid"] = np.ones(mean.shape, np.uint8)
        f["mask/labeled"] = lab
        f["mask/footprint_support"] = sup
        f["frame/discard"] = np.zeros(frames, np.uint8)
        f.attrs["nSources"] = 1
        f.attrs["alignHz"] = 20.0
        f.attrs["cropOriginRC"] = np.array([float(r0), float(c0)])
        f.attrs["channels"] = np.array([1.0])
        f.attrs["path"] = 1.0
        for k, v in attrs.items():
            f.attrs[k] = v
        if attrs.get("kind") != "gfp_injected":
            f["mask/activity"] = am
    return fn


def registered(folder, stem, seed=0, mean=40.0):
    """A registered trial: its layout file and its statistics file (with the maps), and the registered image."""
    folder.mkdir(parents=True, exist_ok=True)
    lay, stats, shape = write_files(folder, seed=seed, mean=mean, stem=stem)
    with h5py.File(stats, "r+") as f:
        image = np.asarray(f["maps/mean"][0]).T
        for k, name in enumerate(MAPS):
            f.create_dataset(f"maps/{name}", data=np.full((1,) + shape[::-1], 0.1 * (k + 1), np.float32))
    return lay, stats, np.nan_to_num(image)


def test_real_share(tmp_path):
    """--real_share: the named sessions' share of the real windows, the rest shared by the others."""
    from slap2_f0.train import real_weights

    names = ["780125_a", "837963_b", "837963_c", "832049_d", "800000_e"]
    assert real_weights("", names) is None
    w = real_weights("837963, 832049=0.375", names)
    np.testing.assert_allclose([w[n] for n in names], [0.3125, 0.125, 0.125, 0.125, 0.3125])
    draw = SessionShares({n: [n] for n in names}, w)
    rng = np.random.default_rng(0)
    got = [draw.draw(rng)[:6] for _ in range(4000)]
    assert abs(np.mean([g in ("837963", "832049") for g in got]) - 0.375) < 0.03
    for bad in ("837963", "837963=1", "=0.5", "837963=x", "999=0.5", "7,8=0.5"):
        with pytest.raises(SystemExit, match="real_share"):
            real_weights(bad, names)
    # not ignored where it could have no effect: without --shares, without the kind real, with sessions by their trials
    for more in ([], ["--shares", "virtual=1"], ["--shares", "real=1", "--session_shares", "trials"]):
        with pytest.raises(SystemExit, match="--real_share needs"):
            main(["train", str(tmp_path), "--out", str(tmp_path / "out"), "--real_share", "837963=0.5"] + more)


def test_window_datasets_by_session(tmp_path):
    """With groups a session's share of the windows does not depend on its number of trials."""
    files, levels = [], {}
    image = registered(tmp_path / "reg", "E1T1DMD1")[2]
    for k, (label, level) in enumerate([("a", 1.0), ("a", 1.0), ("a", 1.0), ("b", 3.0)]):
        fn = write_trial(tmp_path / label / "Path1" / f"trial_{k:03d}.h5", image, level, seed=k)
        files.append(fn)
        levels[str(fn)] = label
    stats = load_stats(files)
    cfg = WindowConfig(out_frames=16, out_px=8, t_reach=2, s_reach=1, real_edge_s=0.0)
    groups = {"a": files[:3], "b": files[3:]}
    scale_b = WindowDataset(files[3:], cfg, stats, length=1)[0]["scale"].item()

    def share_b(**kw):
        ds = WindowDataset(files, cfg, stats, length=200, seed=2, **kw)
        return np.mean([abs(ds[i]["scale"].item() - scale_b) < 1e-3 for i in range(200)])

    assert abs(share_b() - 0.25) < 0.08 and abs(share_b(groups=groups) - 0.5) < 0.08
    assert abs(share_b(groups=groups, group_weights={"a": 1, "b": 9}) - 0.9) < 0.06
    with pytest.raises(ValueError, match="every trial file once"):
        WindowDataset(files, cfg, stats, groups={"a": files[:3]})
    # a session most of whose crops are refused keeps its share: an item's session is drawn once. Session b is
    # masked in its first 120 of 160 frames, so about a quarter of its crops have half of their loss left
    with h5py.File(files[3], "r+") as f:
        f["mask/activity"][:120] = 1
    masked = WindowConfig(out_frames=16, out_px=8, t_reach=2, s_reach=1, real_edge_s=0.0, activity_mask=True,
                          min_valid_fraction=0.5)
    ds = WindowDataset(files, masked, stats, length=200, seed=4, groups=groups)
    items = [ds[i] for i in range(200)]
    assert all(it["weight"].numpy()[2:18, 1:9, 1:9].mean() >= 0.5 for it in items)
    assert abs(np.mean([abs(it["scale"].item() - scale_b) < 1e-3 for it in items]) - 0.5) < 0.09
    # virtual trials: templates of two sessions, three of one and one of the other
    tpl = [registered(tmp_path / "v", f"E1T{k}DMD1", seed=k)[:2] for k in range(1, 5)]
    vcfg = WindowConfig(out_frames=16, out_px=4, t_reach=2, s_reach=1)
    vd = VirtualWindowDataset(tpl, vcfg, length=90, seed=1, per_trial=3, flip="none", groups={"a": [0, 1, 2], "b": [3]})
    names = [vd._trial(g)[0].name for g in range(30)]
    assert 9 <= sum(n.startswith("E1T4") for n in names) <= 21 and len(set(names)) == 4
    plain = VirtualWindowDataset(tpl, vcfg, length=90, seed=1, per_trial=3, flip="none")
    assert sum(plain._trial(g)[0].name.startswith("E1T4") for g in range(30)) <= 12
    with pytest.raises(ValueError, match="every template's index once"):
        VirtualWindowDataset(tpl, vcfg, groups={"a": [0, 1]})


def export_events(folder, paths=(1,)):
    (folder / "event_statistics.json").write_text(json.dumps(
        {"paths": [{"path": p, "tau_s": 0.024, "sources": [SOURCE] * 6} for p in paths]}))
    (folder / "export_summary.json").write_text(json.dumps(
        {"trials": [{"path": p, "trial": 1, "labeledPixels": 30} for p in paths]}))


def test_find_templates(tmp_path):
    """The layout file of a trial's statistics file, and the event statistics of its path."""
    reg, lay_root = tmp_path / "reg", tmp_path / "lay"
    lay, stats, image = registered(reg / "motion_correction", "E1T1DMD1")
    exp = tmp_path / "exp" / "f0_export"
    fn = write_trial(exp / "Path1" / "trial_001.h5", image, baselineFile="E1T1DMD1_BASELINE-80Hz.h5")
    found, report = find_statistics([fn], [reg])
    assert not report
    # no event statistics: a template without activity; the layout file sits beside the statistics file
    tpl, report = find_templates(found, [reg])
    assert not report and tpl[str(fn)] == (str(lay), str(stats), None, 0)
    export_events(exp)
    tpl, report = find_templates(found, [reg])
    ev = tpl[str(fn)][2]
    assert not report and len(ev.size_q) == 6 and abs(ev.density - 0.2) < 1e-9
    assert find_templates(found, [reg], events=False)[0][str(fn)][2] is None
    # a path that the statistics do not hold: reported once, no activity
    two = write_trial(exp / "Path2" / "trial_001.h5", image, baselineFile="E1T1DMD1_BASELINE-80Hz.h5", path=2.0)
    both, _ = find_statistics([fn, two], [reg])
    tpl, report = find_templates(both, [reg])
    assert tpl[str(two)][2] is None and tpl[str(fn)][2] is not None
    assert len(report) == 1 and "path 2: no event statistics" in report[0]
    # the check reads the pulse counts only; it says what building the model would
    from slap2_f0.rawsim import PhotonModel, read_layout
    from slap2_f0.virtualdata import _no_photon_model
    assert _no_photon_model(lay, 0) is None and PhotonModel.from_layout(read_layout(lay), 0) is not None
    assert _no_photon_model(lay, 7) is not None and _no_photon_model(tmp_path / "none.h5", 0) is not None
    # a layout file without any measured pulses gives no photon model: no template, and the reason
    kept = lay.read_bytes()
    with h5py.File(lay, "r+") as f:
        for name in list(f["photon"]):
            f["photon"][name][...] = 0
        for name, bins in (("height_single", 64), ("height_split", 64), ("split_fraction", 20)):
            if name not in f["photon"]:  # the histograms of a layout file, empty as well
                f["photon"].create_dataset(name, data=np.zeros((1, bins)))
    tpl, report = find_templates(found, [reg])
    assert not tpl and len(report) == 1
    assert "no photon model in E1T1DMD1_F0LAYOUT.h5, channel 1 (no pulses were measured)" in report[0]
    with pytest.raises(ValueError, match="template .*E1T1DMD1_F0LAYOUT.h5: no pulses were measured"):
        VirtualWindowDataset([(str(lay), str(stats))], WindowConfig(out_frames=16, out_px=4, t_reach=2, s_reach=1),
                             length=3, seed=1, per_trial=3, flip="none")[0]
    with pytest.raises(ValueError, match="no pulses were measured"):
        PhotonModel.from_layout(read_layout(lay), 0)
    # a burst library whose counts have no examples is none either
    with h5py.File(lay, "r+") as f:
        f["photon/burst_counts"][...] = 5
    assert _no_photon_model(lay, 0) == "no pulses were measured"
    with pytest.raises(ValueError, match="no pulses were measured"):
        PhotonModel.from_layout(read_layout(lay), 0)
    lay.write_bytes(kept)
    assert find_templates(found, [reg])[0][str(fn)][0] == str(lay)
    # layout files elsewhere: a second copy leaves the choice open unless one is beside the statistics file
    lay_root.mkdir()
    other = lay_root / lay.name
    other.write_bytes(lay.read_bytes())
    assert find_templates(found, [reg, lay_root])[0][str(fn)][0] == str(lay)
    # the file beside the statistics file counts whether the roots hold it or not
    (tmp_path / "empty").mkdir()
    assert find_templates(found, [lay_root])[0][str(fn)][0] == str(lay)
    assert find_templates(found, [tmp_path / "empty"])[0][str(fn)][0] == str(lay)
    lay.unlink()
    assert find_templates(found, [reg, lay_root])[0][str(fn)][0] == str(other)
    (lay_root / "again").mkdir()
    (lay_root / "again" / lay.name).write_bytes(other.read_bytes())
    tpl, report = find_templates(found, [lay_root])
    assert not tpl and "2 layout files for E1T1DMD1_REGSTATS-80Hz.h5" in report[0]
    (lay_root / "again" / lay.name).unlink()
    # a layout of another grid is not this trial's
    with h5py.File(other, "r+") as f:
        f.attrs["window_rows"] = int(f.attrs["window_rows"]) + 1
    tpl, report = find_templates(found, [lay_root])
    assert not tpl and "no layout file for E1T1DMD1_REGSTATS-80Hz.h5" in report[0]


def test_templates_from_the_nearest_first(tmp_path, monkeypatch):
    """A stem is every session's: a trial's layout is looked for among its own session's files first, and the
    other sessions' files are opened only if none of those is the trial's."""
    from slap2_f0 import virtualdata
    tokens = ["111111_2025-01-01_10-00-00", "222222_2025-02-02_11-00-00", "333333_2025-03-03_12-00-00"]
    lays, trials = {}, {}
    for k, s in enumerate(tokens):  # as on Code Ocean: a session's export, registration and layouts in three folders
        lay, stats, image = registered(tmp_path / f"giantreg_{s}" / "motion_correction", "E1T1DMD1", seed=k)
        lays[s] = tmp_path / f"f0layout_{s}" / lay.name
        lays[s].parent.mkdir()
        lay.rename(lays[s])
        trials[s] = write_trial(tmp_path / f"f0v3_{s}" / "f0_export" / "Path1" / "trial_001.h5", image,
                                baselineFile="E1T1DMD1_BASELINE-80Hz.h5")
    found, report = find_statistics(list(trials.values()), [tmp_path])
    assert not report
    calls = []
    check = virtualdata._same_trial
    monkeypatch.setattr(virtualdata, "_same_trial", lambda lay, st: calls.append(lay) or check(lay, st))
    tpl, report = find_templates(found, [tmp_path])
    assert not report and {s: tpl[str(trials[s])][0] for s in tokens} == {s: str(lays[s]) for s in tokens}
    assert len(calls) == 3  # one check per trial, not one per trial and session
    # without its own session's layout the others are tried: two that could be the trial's leave it open
    one = {str(trials[tokens[0]]): found[str(trials[tokens[0]])]}
    lays[tokens[0]].unlink()
    calls.clear()
    tpl, report = find_templates(one, [tmp_path])
    assert not tpl and "2 layout files for E1T1DMD1_REGSTATS-80Hz.h5" in report[0] and len(calls) == 2
    lays[tokens[1]].unlink()
    tpl, report = find_templates(one, [tmp_path])
    assert not report and tpl[str(trials[tokens[0]])][0] == str(lays[tokens[2]])


SESSIONS = ["111111_2025-01-01_10-00-00", "111111_2025-01-01_10-00-00", "222222_2025-02-02_11-00-00",
            "333333_2025-03-03_12-00-00"]
GFP = "847983_2025-04-04_13-00-00"


def make_data(tmp_path, sessions=SESSIONS, gfp=True):
    """Exports of sensor sessions (one trial each, the first session two) with their registrations' statistics
    and layout files, and a GFP recording with injected events."""
    data, reg, lays = tmp_path / "data", tmp_path / "reg", tmp_path / "lay"
    for k, token in enumerate(sessions):
        stem = f"E1T{k + 1}DMD1"
        lay, _, image = registered(reg / f"giantreg_{token}_300s" / "motion_correction", stem, seed=k)
        (lays / f"f0layout_{token}_300s").mkdir(parents=True, exist_ok=True)
        lay.rename(lays / f"f0layout_{token}_300s" / lay.name)
        exp = data / f"f0v3_{token}" / "f0_export"
        write_trial(exp / "Path1" / f"trial_{k + 1:03d}.h5", image, seed=k, label=token,
                    baselineFile=f"{stem}_BASELINE-80Hz.h5")
        if k != 2:  # the third session has no event statistics: its virtual trials have no activity
            export_events(exp)
    for t in range(1, 6 if gfp else 1):  # the GFP recording: five trials, the injected events known
        _, _, image = registered(reg / f"giantreg_{GFP}_inj" / "motion_correction", f"E1T{t}DMD1", seed=10 + t)
        write_trial(tmp_path / "gfp" / f"f0inj_{GFP}" / "f0_export" / "Path1" / f"trial_{t:03d}.h5", image,
                    seed=20 + t, label=GFP, kind="gfp_injected", originalTrial=t)
    return data, reg, lays, tmp_path / "gfp"


MODEL = ["--batch", "4", "--width", "4", "--temporal_dilations", "1,2", "--spatial_dilations", "1,1", "--gap", "2",
         "--window_reach", "6", "--out_frames", "16", "--out_px", "8", "--workers", "0", "--val_windows", "4",
         "--log_every", "1", "--real_edge_s", "0.5"]


def test_train_on_kinds(tmp_path, capsys):
    """A run on masked sensor windows, GFP recordings with injected events and virtual trials, with the maps:
    the kinds' shares, the validation sets, the record; trials without statistics are left out."""
    data, reg, lays, gfp = make_data(tmp_path)
    # a sensor trial without a statistics file
    with h5py.File(data / f"f0v3_{SESSIONS[0]}" / "f0_export" / "Path1" / "trial_001.h5", "r") as f:
        image = np.zeros((20, 24))
        image[BOX[0]:BOX[1], BOX[2]:BOX[3]] = f["mean_image"][0]
    extra = write_trial(data / f"f0v3_{SESSIONS[0]}" / "f0_export" / "Path1" / "trial_009.h5", image, seed=9,
                        label=SESSIONS[0], baselineFile="E1T9DMD1_BASELINE-80Hz.h5")
    with h5py.File(extra, "r+") as f:  # and without an activity mask: it is left out before the masks are checked
        del f["mask/activity"]
    out = tmp_path / "out"
    args = ["--shares", "real=0.25,gfp=0.25,virtual=0.5", "--regstats", str(reg), "--layouts", str(lays),
            "--gfp_root", str(gfp), "--activity_mask", "--val_sessions", SESSIONS[3], "--steps", "3",
            "--val_every", "3"] + MODEL
    main(["train", str(data), "--out", str(out), "--real_share", f"{SESSIONS[0]}=0.6"] + args)
    log = capsys.readouterr().out
    assert f"real training windows by session: {SESSIONS[0]} 60.0%, " in log
    assert "registration's statistics files for 9 of 10 trials; the other 1 are left out" in log
    assert "no maps: " in log and "trial_009.h5: no statistics file (stem E1T9DMD1)" in log
    assert "virtual trials: templates for 3 of 3 training trials and 1 of 1 validation trials; 1 without event" in log
    assert "training windows: real 3, gfp 3, virtual 6 (every session alike)" in log
    assert "training on the kinds real 0.25, gfp 0.25, virtual 0.5, selecting on real_balanced" in log
    assert "; real " in log and " gfp " in log and " virtual " in log  # the kinds' losses in the step lines
    assert "activity masks: 3 training files" in log  # the real kind is trained with its masks: the kept trials'
    cfg = json.loads((out / "config.json").read_text())
    kinds = cfg["kinds"]
    assert kinds["shares"] == {"real": 0.25, "gfp": 0.25, "virtual": 0.5} and kinds["session_shares"] == "equal"
    assert len(kinds["gfp_train"]) == 3 and len(kinds["gfp_val"]) == 2 and len(kinds["templates"]) == 4
    assert len(cfg["regstats"]) == 9 and len(cfg["train_files"]) == 3 and len(cfg["val_files"]) == 1
    assert sum(t[2] for t in kinds["templates"].values()) == 3  # with event statistics
    rows = list(csv.DictReader(open(out / "metrics.csv")))
    assert [r["step"] for r in rows] == ["0", "3"]
    for name in ("real", "sim", "gfp", "virtual", "tr"):
        assert all(np.isfinite(float(r[f"{name}_mse_net"])) for r in rows), name
    assert (out / "best.pt").exists()
    # sessions by their trials; the virtual kind alone, selected on its own validation set; a named set
    main(["train", str(data), "--out", str(tmp_path / "out2"), "--session_shares", "trials", "--select_on", "gfp"]
         + args[:1] + ["virtual=0.5,gfp=0.5"] + args[2:])
    log = capsys.readouterr().out
    assert "training windows: virtual 6, gfp 6 (sessions by their trials)" in log and "selecting on gfp_balanced" in log
    main(["train", str(data), "--out", str(tmp_path / "out3")] + args[:1] + ["virtual=1"] + args[2:])
    assert "selecting on virtual_balanced" in capsys.readouterr().out
    # refusals
    with pytest.raises(SystemExit, match="no such kind sim"):
        main(["train", str(data), "--out", str(tmp_path / "o3"), "--shares", "real=1,sim=1"] + args[2:])
    with pytest.raises(SystemExit, match="--shares virtual: virtual trials are rendered from"):
        main(["train", str(data), "--out", str(tmp_path / "o4"), "--shares", "virtual=1"] + args[6:])
    with pytest.raises(SystemExit, match="no training trial has a layout file"):
        main(["train", str(data), "--out", str(tmp_path / "o5")] + args[:4] + ["--layouts", str(gfp)] + args[6:])
    with pytest.raises(SystemExit, match="--shares gfp: no GFP recording"):
        main(["train", str(data), "--out", str(tmp_path / "o6")] + args[:6] + args[8:])
    with pytest.raises(SystemExit, match="--shares gfp: no GFP recording"):  # --exclude keeps a GFP session out too
        main(["train", str(data), "--out", str(tmp_path / "o8"), "--exclude", GFP] + args)
    with pytest.raises(SystemExit, match="--subtract_frac does not apply"):
        main(["train", str(data), "--out", str(tmp_path / "o7"), "--subtract_frac", "0.5"] + args)


def test_kinds_without_sensor_validation(tmp_path, capsys):
    """The GFP kind alone needs no sensor trials and is selected on its held-out trials; the virtual kind
    without a validation session is selected on the training windows."""
    data, reg, lays, gfp = make_data(tmp_path, sessions=SESSIONS[:1])
    run = ["--steps", "2", "--val_every", "2"] + MODEL
    main(["train", str(gfp), "--out", str(tmp_path / "out"), "--shares", "gfp=1"] + run)
    log = capsys.readouterr().out
    assert "split no sensor trials: 0 train, 0 validation" in log and "selecting on gfp_balanced" in log
    assert "training windows: gfp 8" in log
    rows = list(csv.DictReader(open(tmp_path / "out" / "metrics.csv")))
    assert all(np.isfinite(float(r["gfp_mse_net"])) and np.isfinite(float(r["tr_mse_net"])) for r in rows)
    # one sensor trial: nothing to validate on
    main(["train", str(data), "--out", str(tmp_path / "out3"), "--shares", "virtual=1", "--regstats", str(reg),
          "--layouts", str(lays)] + run)
    log = capsys.readouterr().out
    assert "1 train, 0 validation" in log and "selecting on tr_balanced" in log
    with pytest.raises(SystemExit, match="no trial files under"):  # the other kinds need sensor trials
        main(["train", str(gfp), "--out", str(tmp_path / "o2"), "--shares", "gfp=1,real=1"] + run)
    # sensor trials under the root that all drop out (no unlabeled pixel: no noise statistics) do not stop it
    only = data / f"f0v3_{SESSIONS[0]}" / "f0_export" / "Path1" / "trial_001.h5"
    with h5py.File(only, "r+") as f:
        f["mask/labeled"][...] = 1
    main(["train", str(data), "--out", str(tmp_path / "out4"), "--shares", "gfp=1", "--gfp_root", str(gfp)] + run)
    log = capsys.readouterr().out
    assert "left out 1 trial file(s) without finite noise statistics" in log and "training windows: gfp 8" in log
    with pytest.raises(SystemExit, match="no training files left"):
        main(["train", str(data), "--out", str(tmp_path / "o5"), "--shares", "gfp=1,real=1", "--gfp_root", str(gfp)]
             + run)


def test_real_kind_keeps_the_training_options(tmp_path, monkeypatch):
    """With --shares the real kind's training windows have the activity mask and --subtract_frac, as without
    it; the validation windows and the GFP kind have neither."""
    from slap2_f0 import train

    data, reg, lays, gfp = make_data(tmp_path)
    made = []
    real_dataset = train.WindowDataset

    def spy(files, cfg, stats, **kw):
        made.append((cfg, kw))
        return real_dataset(files, cfg, stats, **kw)

    monkeypatch.setattr(train, "WindowDataset", spy)
    run = ["--gfp_root", str(gfp), "--val_sessions", SESSIONS[3], "--steps", "2", "--val_every", "2"] + MODEL
    n_train = 2 * 4
    main(["train", str(data), "--out", str(tmp_path / "out"), "--shares", "real=0.5,gfp=0.5", "--activity_mask"] + run)
    train_sets = [(c, k) for c, k in made if k["length"] == n_train]
    assert len(train_sets) == 2 and all(c.activity_mask for c, _ in train_sets)  # the GFP kind ignores it (data)
    assert not any(c.activity_mask for c, k in made if k["length"] != n_train)
    made.clear()
    main(["train", str(data), "--out", str(tmp_path / "out2"), "--shares", "real=0.5,gfp=0.5", "--subtract_frac", "1"]
         + run)
    train_sets = [k for _, k in made if k["length"] == n_train]
    assert sorted(k.get("subtract_frac", 0.0) for k in train_sets) == [0.0, 1.0]  # the real kind only
    assert all(k.get("subtract_frac", 0.0) == 0.0 for _, k in made if k["length"] != n_train)


def test_pairing_cache_reuses_stage1_pairing(tmp_path, monkeypatch, capsys):
    """--pairing_cache writes stats and layout pairing in stage 1 and reuses it in stage 2 without reopening
    statistics or layout HDF5 files."""
    from slap2_f0 import train as train_mod

    data, reg, lays, gfp = make_data(tmp_path)
    p_cache = tmp_path / "pairing.json"
    common = ["--regstats", str(reg), "--layouts", str(lays), "--gfp_root", str(gfp), "--val_sessions", SESSIONS[3],
              "--steps", "1", "--val_every", "1", "--pairing_cache", str(p_cache)] + MODEL
    main(["train", str(data), "--out", str(tmp_path / "s1"), "--shares", "gfp=0.5,virtual=0.5"] + common)
    log1 = capsys.readouterr().out
    assert "statistics files paired in " in log1 and "templates found in " in log1 and p_cache.exists()

    def forbidden(*_a, **_kw):
        raise AssertionError("stage 2 should load from --pairing_cache")

    monkeypatch.setattr(train_mod, "find_statistics", forbidden)
    monkeypatch.setattr(train_mod, "find_templates", forbidden)
    main(["train", str(data), "--out", str(tmp_path / "s2"), "--shares", "real=0.5,virtual=0.25,gfp=0.25",
          "--activity_mask", "--init", str(tmp_path / "s1" / "best.pt"),
          "--stats_cache", str(tmp_path / "s1" / "stats")] + common)
    log2 = capsys.readouterr().out
    assert "statistics files paired from cache" in log2 and "templates found from cache" in log2

    # Changing --regstats invalidates cached templates even if a non-virtual run runs in between
    monkeypatch.undo()
    reg2 = tmp_path / "reg2"
    import shutil
    shutil.copytree(reg, reg2)
    main(["train", str(data), "--out", str(tmp_path / "s3"), "--shares", "real=1", "--activity_mask",
          "--regstats", str(reg2), "--val_sessions", SESSIONS[3], "--steps", "1", "--val_every", "1",
          "--pairing_cache", str(p_cache), "--stats_cache", str(tmp_path / "s1" / "stats")] + MODEL)
    capsys.readouterr()
    saved_after = json.loads(p_cache.read_text())
    assert "checked_templates" not in saved_after and "templates" not in saved_after

    # Modifying one trial file in-place retries only that trial while reusing the cached rest
    import os
    one_trial = next(data.rglob("trial_*.h5"))
    st_now = one_trial.stat()
    os.utime(one_trial, ns=(st_now.st_atime_ns, st_now.st_mtime_ns + 10_000_000))
    main(["train", str(data), "--out", str(tmp_path / "s4"), "--shares", "real=1", "--activity_mask",
          "--regstats", str(reg2), "--val_sessions", SESSIONS[3], "--steps", "1", "--val_every", "1",
          "--pairing_cache", str(p_cache), "--stats_cache", str(tmp_path / "s1" / "stats")] + MODEL)
    log4 = capsys.readouterr().out
    assert "from cache (1 retried)" in log4

    # Previously unmatched statistics and layout files are retried and picked up once restored
    shutil.rmtree(reg2)
    p_cache2 = tmp_path / "pairing_retry.json"
    tr3 = data / f"f0v3_{SESSIONS[2]}" / "f0_export" / "Path1" / "trial_003.h5"
    with h5py.File(tr3, "r+") as f:
        f.attrs["baselineFile"] = "E1T9DMD1_BASELINE-80Hz.h5"
    one_stats = (reg / f"giantreg_{SESSIONS[2]}_300s" / "motion_correction" / "E1T3DMD1_REGSTATS-80Hz.h5")
    one_lay = sorted((lays / f"f0layout_{SESSIONS[0]}_300s").rglob("*.h5"))[1]
    bak_stats = tmp_path / "hidden_stats.tmp"
    bak_lay = tmp_path / "hidden_lay.tmp"
    one_stats.rename(bak_stats)
    one_lay.rename(bak_lay)
    main(["train", str(data), "--out", str(tmp_path / "s5"), "--shares", "gfp=0.5,virtual=0.5",
          "--regstats", str(reg), "--layouts", str(lays), "--gfp_root", str(gfp), "--val_sessions", SESSIONS[3],
          "--steps", "1", "--val_every", "1", "--pairing_cache", str(p_cache2),
          "--stats_cache", str(tmp_path / "s1" / "stats")] + MODEL)
    log5 = capsys.readouterr().out
    assert "the other 1 are left out" in log5 and "templates for 1 of 2 training trials" in log5
    restored_stats = one_stats.with_name("E1T9DMD1_REGSTATS-80Hz.h5")
    bak_stats.rename(restored_stats)
    lay3 = next((lays / f"f0layout_{SESSIONS[2]}_300s").glob("*.h5"))
    lay3.rename(lay3.with_name(lay3.name.replace("E1T3", "E1T9")))
    bak_lay.rename(one_lay)
    main(["train", str(data), "--out", str(tmp_path / "s6"), "--shares", "gfp=0.5,virtual=0.5",
          "--regstats", str(reg), "--layouts", str(lays), "--gfp_root", str(gfp), "--val_sessions", SESSIONS[3],
          "--steps", "1", "--val_every", "1", "--pairing_cache", str(p_cache2),
          "--stats_cache", str(tmp_path / "s1" / "stats")] + MODEL)
    log6 = capsys.readouterr().out
    assert "the other" not in log6 and "templates for 3 of 3 training trials" in log6

    # Sub-threshold and synchrony augmentations apply only to training virtual windows, not held-out validation
    made_v = []
    orig_vds = train_mod.VirtualWindowDataset
    monkeypatch.setattr(train_mod, "VirtualWindowDataset",
                        lambda *a, **kw: (made_v.append(kw), orig_vds(*a, **kw))[1])
    main(["train", str(data), "--out", str(tmp_path / "s7"), "--shares", "virtual=1",
          "--sub_rate_factor", "0.5,0.5", "--sync_prob", "0.2", "--virtual_bright", "0.5",
          "--regstats", str(reg), "--layouts", str(lays), "--val_sessions", SESSIONS[3],
          "--steps", "1", "--val_every", "1", "--pairing_cache", str(p_cache2),
          "--stats_cache", str(tmp_path / "s1" / "stats")] + MODEL)
    capsys.readouterr()
    assert made_v[0]["events"].sub_rate_factor == (0.5, 0.5) and made_v[0]["events"].sync_prob == 0.2
    assert all(kv["events"].sub_rate_factor == (0.0, 0.0) and kv["events"].sync_prob == 0.0 for kv in made_v[1:])
    assert made_v[0]["scene"].bright_prob == 0.5 and all(kv["scene"].bright_prob == 0 for kv in made_v[1:])
    assert all(kv["events"].rate_factor == (0.5, 2.0) for kv in made_v)  # the default is EventConfig's
    # the events' rates (--virtual_rate_factor) are the validation windows' too
    n_before = len(made_v)
    rated = ["--shares", "virtual=1", "--regstats", str(reg), "--layouts", str(lays), "--steps", "1", "--val_every", "1",
             "--pairing_cache", str(p_cache2), "--stats_cache", str(tmp_path / "s1" / "stats")] + MODEL
    main(["train", str(data), "--out", str(tmp_path / "s8"), "--virtual_rate_factor", "1,30", "--val_sessions",
          SESSIONS[3]] + rated)
    assert len(made_v) > n_before + 1 and all(kv["events"].rate_factor == (1.0, 30.0) for kv in made_v[n_before:])
    for bad in ("0,2", "3,2", "1", "a,b", "1,inf"):
        with pytest.raises(SystemExit, match="virtual_rate_factor"):
            main(["train", str(data), "--out", str(tmp_path / "s9"), "--virtual_rate_factor", bad] + rated)
    # the fast brightness changes are part of what a recording looks like: on by default, in the validation windows too
    assert len(made_v) > 1 and all((kv["scene"].fast_global_sd, kv["scene"].fast_field_sd) == (0.03, 0.05) for kv in made_v)
