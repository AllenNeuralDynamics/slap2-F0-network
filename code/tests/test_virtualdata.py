"""Training windows from virtual trials: the template, a trial at a window's pixels, the dataset's items."""

import h5py
import numpy as np
import pytest
import torch

from slap2_f0.data import WindowConfig
from slap2_f0.trialmaps import ALL_MAPS
from slap2_f0.virtual import EventConfig, EventStats, SceneConfig
from slap2_f0.virtualdata import (MAPS, VirtualTemplate, VirtualWindowDataset, _crop, fill_missing, find_templates,
                                  virtual_trial)
from test_rawsim import make_layout

N_FRAMES = 600
TERMS = {"var_q": 0.5, "var_qa": 0.05, "slow_q": 0.01, "slow_qa": 0.001, "fast_q": 0.45, "fast_qa": 0.04,
         "fast_q3": 0.3, "fast_q3a": 0.01, "fast_q3b": 0.01}


def write_files(folder, seed=0, mean=40.0, stem="E1T1DMD1"):
    """A small trial's layout file and statistics file: 600 frames, events of 100 raw units (half of them split
    with the next sample), a mean image of ``mean`` with a dim half and a border that was not imaged."""
    layout = make_layout(seed=seed, holes=0.0, n_frames=N_FRAMES)
    t = np.arange(N_FRAMES)
    layout["frames/motion"] = 0.4 * np.stack([np.sin(t / 7.0), np.cos(t / 11.0)], 1)  # the raster stays in place
    last = int(layout["frames/lines"][-1])
    at = layout["attrs"]
    at["n_cycles"] = (last + at["reach_lines"]) // at["lines_per_cycle"] + 3
    at["total_lines"] = (at["cycle0"] + at["n_cycles"]) * at["lines_per_cycle"]
    at.update(line_period_s=1e-3, align_hz=116.0, num_channels=1)
    layout["photon/burst_counts"] = np.array([[1, 1, 0, 0, 0]])
    layout["photon/burst_examples"] = np.array([[4, 4, 0, 0]])
    layout["photon/burst_1"] = np.full((1, 4, 1), 100, dtype=np.int16)
    layout["photon/burst_2"] = np.full((1, 4, 2), 50, dtype=np.int16)
    layout["photon/burst_3"] = np.zeros((1, 4, 3), dtype=np.int16)
    layout["photon/burst_4"] = np.zeros((1, 4, 4), dtype=np.int16)
    lay = folder / f"{stem}_F0LAYOUT.h5"
    with h5py.File(lay, "w") as f:
        for k, v in at.items():
            f.attrs[k] = v
        for k, v in layout.items():
            if k != "attrs":
                f[k] = v
    shape = (at["window_rows"] + 2 * at["margin"], at["window_cols"] + 2 * at["margin"])  # 20 x 24
    image = np.full(shape, mean)
    image[:, 14:] = 0.1 * mean  # the right part is dim
    image[:2] = np.nan  # not imaged
    image[:, :2] = np.nan
    n_valid = np.where(np.isfinite(image), N_FRAMES, 0.0)
    n_valid[5, 5] = 100  # data in a sixth of the frames only
    stats = folder / f"{stem}_REGSTATS-80Hz.h5"
    with h5py.File(stats, "w") as f:
        for name, full in [("mean", image), ("n_valid", n_valid)] + [(k, np.full(shape, v)) for k, v in TERMS.items()]:
            # the file holds (channels, cols, rows)
            f.create_dataset(f"maps/{name}", data=np.swapaxes(full[None].astype(np.float32), 1, 2))
    return lay, stats, shape


def events_record():
    source = {"rc": [5.0, 5.0], "width": 1.2, "snr": 8.0, "kineticScore": 1.0, "events": 50, "ratePerMin": 600.0,
              "sizeDff": {"q10": 0.5, "q25": 0.7, "q50": 1.0, "q75": 1.5, "q90": 2.5, "mean": 1.2}}
    return EventStats.from_record({"path": 1, "tau_s": 0.024, "sources": [source] * 6}, labeled_pixels=6 / 0.2)


def test_fill_and_crop():
    a = np.arange(12.0).reshape(3, 4)
    a[1, 1] = np.nan
    filled = fill_missing(a)
    assert np.isfinite(filled).all() and abs(filled[1, 1] - np.nanmean(a[0:3, 0:3])) < 1e-9
    assert fill_missing(np.full((2, 2), np.nan)).max() == 0
    part = _crop(a, (-1, 2, 2, 6))
    assert part.shape == (3, 4) and np.isnan(part[0]).all() and np.isnan(part[:, 2:]).all()
    np.testing.assert_array_equal(part[1:, :2], a[0:2, 2:4])
    assert not _crop(np.ones((3, 4), bool), (5, 7, 0, 2), False).any()


def test_template(tmp_path):
    """The mean image becomes the tissue; valid pixels have data in most frames; scale, gain and the variance
    factor follow their definitions."""
    lay, stats, shape = write_files(tmp_path)
    tp = VirtualTemplate.load(lay, stats)
    assert tp.mean.shape == shape and tp.n_frames == N_FRAMES and tp.frame_hz == 116.0 and tp.line_period_s == 1e-3
    assert not tp.valid[:2].any() and not tp.valid[:, :2].any() and not tp.valid[5, 5] and tp.valid[6, 6]
    assert tp.scale == 40.0 and tp.events is None and tp.name == "E1T1DMD1_F0LAYOUT.h5"
    # events of 100, or of 50 + 50: variance 75 per raw unit of mean, covariance with the next sample 12.5
    assert abs(tp.gain - (75 * 0.5 + 2 * 12.5 * 0.05)) < 1e-6
    assert np.allclose(tp.varfac[tp.valid], 1.0) and np.isfinite(tp.tissue).all()
    assert abs(tp.tissue[6, 6] - 0.4) < 1e-9 and abs(tp.tissue[6, 20] - 0.04) < 1e-9
    assert tp.tissue[0, 0] > 0  # filled from its neighbours
    assert tp.labeled[6, 6] and not tp.labeled[6, 20] and not tp.labeled[0, 6]  # the dim part is not labeled
    # the variance factor's reference does not depend on a pixel having a gain: pixels without photons (mean 0,
    # no gain in a model without background) with another variance factor still count
    with h5py.File(stats, "r+") as f:
        mean = f["maps/mean"][...]
        var_q = f["maps/var_q"][...]
        dark = np.isfinite(mean)  # most of the valid pixels: columns 10 and up (the file holds cols, rows)
        dark[:, :10] = False
        mean[dark] = 0.0
        var_q[dark] = 2.0
        f["maps/mean"][...] = mean
        f["maps/var_q"][...] = var_q
    tp2 = VirtualTemplate.load(lay, stats)
    dark2 = tp2.valid & (tp2.mean == 0)
    assert dark2.sum() > 20 and tp2.model.background is None
    assert np.isnan(tp2.model.gains(np.array([0.0]))["g2"][0])
    want = np.median(np.where(dark2, 2.0, 0.5)[tp2.valid])
    assert want == 2.0 and dark2[:, 10:].sum() == dark2.sum()  # the dark pixels set the reference
    np.testing.assert_allclose(tp2.varfac[tp2.valid & ~dark2], 0.5 / want, rtol=1e-6)
    np.testing.assert_allclose(tp2.varfac[dark2], 2.0 / want, rtol=1e-6)
    assert abs(tp2.gain - 38.75) < 1e-6  # the gain is still that of the pixels with photons
    with h5py.File(stats, "r+") as f:
        f["maps/n_valid"][...] = 0
    with pytest.raises(ValueError, match="no pixel"):
        VirtualTemplate.load(lay, stats)


@pytest.mark.filterwarnings("ignore:Mean of empty slice")
def test_virtual_trial_at_a_window(tmp_path):
    """A box that reaches beyond the grid: NaN there; the trial's maps on the box; activity and footprints only
    with event statistics."""
    lay, stats, shape = write_files(tmp_path)
    plain = VirtualTemplate.load(lay, stats)
    rng = np.random.default_rng(0)
    box = (-3, 9, 4, 16)
    trial = virtual_trial(plain, box, SceneConfig(), EventConfig(), rng)
    assert trial["movie"].shape == (N_FRAMES, 12, 12) and trial["sources"] == 0
    assert np.isnan(trial["movie"][:, :3]).all() and np.isfinite(trial["movie"][:, 6:, 2:8]).any()
    assert not trial["valid"][:5].any() and trial["valid"][6, 3] and not trial["support"].any()
    assert np.nanmax(np.abs(trial["activity"])) == 0
    inside = trial["valid"] & np.isfinite(trial["maps"]["mean"])
    assert inside.sum() > 20
    truth, quiet = np.nanmean(trial["truth"], 0), np.nanmean(trial["quiet"], 0)
    assert abs(np.mean(quiet[inside]) / np.mean(truth[inside]) - 1) < 0.03
    np.testing.assert_allclose(trial["maps"]["mean"][inside], np.nanmean(trial["movie"], 0)[inside], rtol=1e-5)
    # the maps need most of a trial's frames: pixels that the motion leaves without data often have none
    whole = inside & (np.isfinite(trial["movie"]).mean(0) > 0.95)
    assert whole.sum() > 10
    for k in MAPS:
        assert np.isfinite(trial["maps"][k][whole]).all(), k
    assert np.isnan(trial["maps"]["mean"][:3]).all() and np.allclose(trial["varfac"][inside], 1.0)
    # as an exported trial, a virtual one shows its valid pixels only: (5, 5) has data in a sixth of the
    # recording's frames, and the layout's raster would show it in most
    off = ~trial["valid"]
    assert np.isnan(trial["movie"][:, off]).all() and np.isnan(trial["truth"][:, off]).all()
    assert np.isnan(trial["maps"]["mean"][off]).all() and np.isnan(trial["mean_act"][off]).all()
    assert not trial["valid"][5 - box[0], 5 - box[2]] and trial["valid"][5 - box[0], 6 - box[2]]
    assert np.isfinite(trial["movie"][:, 5 - box[0], 6 - box[2]]).mean() > 0.9
    # wholly beyond the grid, or on its unimaged margin where no raster pixel shows: nothing but NaN
    for where in ((40, 46, 0, 6), (0, 2, 0, 2)):
        none = virtual_trial(plain, where, SceneConfig(), EventConfig(), rng)
        assert np.isnan(none["movie"]).all() and np.isnan(none["maps"]["mean"]).all()
        assert none["movie"].shape[0] == N_FRAMES and np.isnan(none["mean_act"]).all() and none["sources"] == 0
    # a box inside the grid: the render itself, without padding
    exact = virtual_trial(plain, (4, 14, 4, 16), SceneConfig(), EventConfig(), np.random.default_rng(5))
    assert np.isfinite(exact["movie"]).any() and exact["movie"].dtype == np.float32
    assert exact["movie"].shape == (N_FRAMES, 10, 12) and np.nanmax(np.abs(exact["mean_act"])) == 0
    assert exact["mean_act"].shape == (10, 12) and set(exact["maps"]) == set(MAPS) | {"mean", "var"}
    # with event statistics: sources on the labeled part, their footprints, their activity
    active = VirtualTemplate.load(lay, stats, events=events_record())
    trial = virtual_trial(active, (2, 16, 2, 22), SceneConfig(), EventConfig(density_factor=(1.0, 1.0)), rng)
    assert trial["sources"] > 0 and trial["support"].any() and not trial["support"][:, 14:].any()
    assert np.nanmax(trial["activity"]) > 0
    surplus = np.nanmean(trial["movie"] - trial["quiet"], 0)
    assert np.nanmean(surplus[trial["support"]]) > 5 * abs(np.nanmean(surplus[~trial["support"] & trial["valid"]]))
    # the mean of the activity over the frames with data, once per trial
    has = np.isfinite(trial["movie"])
    want = np.where(has, trial["activity"], 0).sum(0) / np.maximum(has.sum(0), 1)
    seen = has.any(0)
    np.testing.assert_allclose(trial["mean_act"][seen], want[seen], rtol=1e-5, atol=1e-7)
    assert np.isnan(trial["mean_act"][~seen]).all() and np.nanmax(trial["mean_act"]) > 0


def test_diffuse_activity_of_the_whole_field(tmp_path):
    """A window far from every source still gets their diffuse activity: the sources are those of the whole field."""
    from slap2_f0.virtual import DiffuseConfig

    lay, stats, _ = write_files(tmp_path)
    active = VirtualTemplate.load(lay, stats, events=events_record())
    box, got = (12, 16, 4, 8), {}
    for name, d in (("none", None), ("diffuse", DiffuseConfig(near=(0.0, 0.0), far=(0.2, 0.2)))):
        got[name] = [virtual_trial(active, box, SceneConfig(), EventConfig(density_factor=(1.0, 1.0), diffuse=d),
                                   np.random.default_rng(k)) for k in range(4)]
    few, all_ = (np.mean([t["sources"] for t in got[k]]) for k in ("none", "diffuse"))
    assert all_ > 1.5 * few
    for t in got["diffuse"]:
        assert np.nanmin(np.nanmax(t["activity"], 0)[t["valid"]]) > 0


def reference_keys():
    return {"movie", "mean_image", "varfac", "var_map", "mean_act", "scale", "gain", "target", "noisy", "weight",
            "support", "labeled"}  # the fields of data.WindowDataset's items


@pytest.mark.filterwarnings("ignore:Mean of empty slice")
def test_dataset_items(tmp_path):
    """Items have the fields of real windows plus the maps; consecutive items share a virtual trial; an item
    depends on the seed and its index only."""
    files = [write_files(tmp_path, seed=s, stem=f"E1T{s + 1}DMD1")[:2] for s in range(2)]
    cfg = WindowConfig(out_frames=32, out_px=6, t_reach=8, s_reach=3, min_valid_fraction=0.05)
    stats = events_record()
    ds = VirtualWindowDataset([f + (stats,) for f in files], cfg, length=12, seed=3, per_trial=3, flip="none",
                              events=EventConfig(density_factor=(1.0, 1.0)))
    assert len(ds) == 12
    items = [ds[i] for i in range(6)]
    a = items[0]
    assert set(a) == reference_keys() | set(MAPS)
    assert a["movie"].shape == (48, 12, 12) and a["target"].shape == (48, 12, 12) and a["weight"].shape == (48, 12, 12)
    for k in ("mean_image", "var_map", "varfac", "mean_act", "support", "labeled") + MAPS:
        assert a[k].shape == (12, 12), k
    assert a["scale"].item() == 40.0 and abs(a["gain"].item() - 38.75) < 1e-4 and a["support"].dtype == torch.uint8
    # weight: where the movie has data; target and noisy in units of the scale, 0 where there is no data
    w = a["weight"].numpy()
    assert set(np.unique(w)) <= {0.0, 1.0} and ((w > 0) == np.isfinite(a["movie"].numpy())).all()
    assert 0.05 < w[8:40, 3:9, 3:9].mean() and (a["target"].numpy()[w == 0] == 0).all()
    assert abs((a["noisy"].numpy() - a["target"].numpy())[w > 0].mean()) < 0.1
    assert 0.02 < a["target"].numpy()[w > 0].mean() < 1.5
    # three items of one trial: the same maps, other frames; the fourth is another trial
    for other in items[1:3]:
        np.testing.assert_array_equal(other["mean_image"].numpy(), a["mean_image"].numpy())
        np.testing.assert_array_equal(other["slow_rel"].numpy(), a["slow_rel"].numpy())
    assert not np.array_equal(items[1]["movie"].numpy(), a["movie"].numpy(), equal_nan=True)
    assert not np.array_equal(items[3]["mean_image"].numpy(), a["mean_image"].numpy(), equal_nan=True)
    # the same item again, from this dataset and from a new one
    again = VirtualWindowDataset([f + (stats,) for f in files], cfg, length=12, seed=3, per_trial=3, flip="none",
                                 events=EventConfig(density_factor=(1.0, 1.0)))[4]
    for k in again:
        np.testing.assert_array_equal(again[k].numpy(), items[4][k].numpy(), err_msg=k)
        np.testing.assert_array_equal(ds[4][k].numpy(), items[4][k].numpy(), err_msg=k)
    other_seed = VirtualWindowDataset([f + (stats,) for f in files], cfg, length=12, seed=4, per_trial=3,
                                      flip="none")[4]
    assert not np.array_equal(other_seed["movie"].numpy(), items[4]["movie"].numpy(), equal_nan=True)
    # windows at the trial's ends run past them: frames without data
    edge = VirtualWindowDataset(files, WindowConfig(out_frames=32, out_px=6, t_reach=8, s_reach=3, edge_frac=1.0,
                                                    edge_frames=4), length=6, seed=1, flip="none")
    ends = [edge[i]["weight"].numpy().any((1, 2)) for i in range(6)]
    assert any(not e[0] or not e[-1] for e in ends) and edge[0]["support"].sum() == 0  # no event statistics
    # events weigh less with sim_event_weight; flips keep maps and movie together
    light = VirtualWindowDataset([f + (stats,) for f in files], WindowConfig(out_frames=32, out_px=6, t_reach=8,
                                 s_reach=3, sim_event_weight=0.25, event_margin=2), length=12, seed=3, per_trial=3,
                                 flip="none", events=EventConfig(density_factor=(1.0, 1.0)))
    lw = np.unique(np.concatenate([light[i]["weight"].numpy().ravel() for i in range(6)]))
    assert set(lw) <= {0.0, 0.25, 1.0} and 0.25 in lw
    # events without loss: a cut that they leave without its share of loss is not accepted. Events fill the
    # first half of a trial here, so the cuts come from the second half; without the events they come from both
    strict = WindowConfig(out_frames=32, out_px=6, t_reach=8, s_reach=3, sim_event_weight=0.0, event_margin=2,
                          min_valid_fraction=0.4)
    loose = WindowConfig(out_frames=32, out_px=6, t_reach=8, s_reach=3, sim_event_weight=1.0, min_valid_fraction=0.4)
    quiet = VirtualWindowDataset(files, strict, length=12, seed=7, per_trial=12, flip="none")
    free = VirtualWindowDataset(files, loose, length=12, seed=7, per_trial=12, flip="none")
    (trial,) = quiet._trial(0)[1]
    assert np.isfinite(trial["movie"][:][:, 3:9, 3:9]).mean() > 0.9  # a box with data
    trial["activity"].values[:N_FRAMES // 2] = 1e6
    trial["activity"].values[N_FRAMES // 2:] = 0
    kept, moved = [], []
    for i in range(12):
        a, b = quiet[i], free[i]
        kept.append(a["weight"].numpy()[8:40, 3:9, 3:9].mean())
        moved.append(not np.array_equal(a["movie"].numpy(), b["movie"].numpy(), equal_nan=True))
        assert set(np.unique(a["weight"].numpy())) <= {0.0, 1.0}
    assert min(kept) >= 0.4 and any(moved) and not all(moved)
    flipped = VirtualWindowDataset([f + (stats,) for f in files], cfg, length=12, seed=3, per_trial=3, flip="both",
                                   events=EventConfig(density_factor=(1.0, 1.0)))
    for i in range(6):
        f = flipped[i]
        m = np.nanmean(np.where(f["weight"].numpy() > 0, f["movie"].numpy(), np.nan), 0)
        ok = np.isfinite(m) & np.isfinite(f["mean_image"].numpy()) & (f["weight"].numpy().sum(0) > 20)
        assert ok.sum() > 5 and np.corrcoef(m[ok], f["mean_image"].numpy()[ok])[0, 1] > 0.8
    with pytest.raises(ValueError, match="flip"):
        VirtualWindowDataset(files, cfg, flip="left")
    with pytest.raises(ValueError, match="no templates"):
        VirtualWindowDataset([], cfg)


@pytest.mark.filterwarnings("ignore:Mean of empty slice")
def test_virtual_extended_maps_and_parallel_templates(tmp_path):
    """VirtualWindowDataset produces finite count and SVD maps when requested, and multi-threaded
    find_templates matches sequential pairing in deterministic order."""
    from test_regmaps import write_trial

    found = {}
    lays_dir = tmp_path / "lays"
    lays_dir.mkdir()
    for s in range(4):
        stem = f"E1T{s + 1}DMD1"
        lay, st_fn, shape = write_files(lays_dir, seed=s, stem=stem)
        with h5py.File(st_fn, "r+") as f:
            mean = np.swapaxes(f["maps/mean"][0], 0, 1)
            s8 = np.sqrt(np.maximum(mean, 0.0) * 75.0 * 0.12)
            for name, arr in (("sigma8_ph", s8), ("gain_g2", np.full(shape, 75.0)), ("gain_c2", np.full(shape, 12.5))):
                f.create_dataset(f"maps/{name}", data=np.swapaxes(arr[None].astype(np.float32), 1, 2))
            f.attrs["spatial_factor"] = 1.25
            f.attrs["pair_bin_factor"] = 0.05
        if s == 3:  # one layout without measured pulses: must be reported in exact order
            with h5py.File(lay, "r+") as f:
                f["photon/burst_counts"][...] = 0
                f["photon"].create_dataset("height_single", data=np.zeros((1, 64)))
        tr_fn = write_trial(tmp_path / "exp" / "Path1" / f"trial_{s + 1:03d}.h5", np.ones((30, 40)))
        found[str(tr_fn)] = {"file": str(st_fn), "channel": 0, "box": [0, 20, 0, 24], "r": 1.0, "scale": 1.0}

    seq_t, seq_r = find_templates(found, [lays_dir], events=False, workers=1)
    par_t, par_r = find_templates(found, [lays_dir], events=False, workers=4)
    assert list(par_t.keys()) == list(seq_t.keys()) and par_t == seq_t
    assert par_r == seq_r and len(par_r) == 1 and "no photon model" in par_r[0]

    cfg = WindowConfig(out_frames=32, out_px=6, t_reach=8, s_reach=3, min_valid_fraction=0.05)
    ds = VirtualWindowDataset(list(par_t.values()), cfg, length=3, seed=2, per_trial=3, flip="none",
                              map_names=ALL_MAPS)
    item = ds[0]
    assert set(ALL_MAPS) <= set(item)
    ok = np.isfinite(item["slow_rel"].numpy()) & (item["n_fast"].numpy() >= 64)
    assert ok.any() and np.isfinite(item["svd_var_share"].numpy()[ok]).all()

    # Non-SVD virtual windows skip shared_modes_maps
    import slap2_f0.trialmaps as tm
    orig_svd = tm.shared_modes_maps
    called = []
    tm.shared_modes_maps = lambda *a, **kw: called.append(1) or orig_svd(*a, **kw)
    try:
        ds_base = VirtualWindowDataset(list(par_t.values()), cfg, length=1, seed=2, per_trial=1, flip="none")
        _ = ds_base[0]
    finally:
        tm.shared_modes_maps = orig_svd
    assert not called

    # Full-field SVD support: overlapping crops with the same seed get identical SVD maps
    tp = VirtualTemplate.load(par_t[next(iter(par_t))][0], par_t[next(iter(par_t))][1])
    t_a = virtual_trial(tp, (2, 14, 4, 18), SceneConfig(), EventConfig(), np.random.default_rng(12), ALL_MAPS)
    t_b = virtual_trial(tp, (4, 18, 6, 22), SceneConfig(), EventConfig(), np.random.default_rng(12), ALL_MAPS)
    for k in ("svd_var_share", "svd_w1", "svd_w2", "svd_w3"):
        np.testing.assert_allclose(t_a["maps"][k][2:12, 2:14], t_b["maps"][k][:10, :12], equal_nan=True, err_msg=k)
    assert t_a["movie"].base is None and t_a["maps"]["svd_w1"].base is None  # cropped copies release full-field buffers


@pytest.mark.filterwarnings("ignore:Mean of empty slice")
def test_bright_objects(tmp_path):
    """--virtual_bright: a share of the virtual trials gets a very bright object, in the movie, the target and the
    maps alike, with a bounded loss weight; the other trials and the default stay as they were."""
    files = [write_files(tmp_path, seed=s, stem=f"E1T{s + 1}DMD1")[:2] for s in range(2)]
    cfg = WindowConfig(out_frames=32, out_px=6, t_reach=8, s_reach=3, min_valid_fraction=0.05)
    stats = events_record()

    def make(**scene):
        return VirtualWindowDataset([f + (stats,) for f in files], cfg, length=24, seed=3, per_trial=1, flip="rows",
                                    events=EventConfig(density_factor=(1.0, 1.0)), scene=SceneConfig(**scene))

    plain, off = make(), make(bright_prob=0.0)
    peak = {"bright_peak": (100.0, 300.0), "bright_px": (3.0, 5.0)}
    some, every = make(bright_prob=0.5, **peak), make(bright_prob=1.0, **peak)
    changed = 0
    for i in range(12):
        a, b, c = plain[i], off[i], some[i]
        for k in a:
            np.testing.assert_array_equal(a[k].numpy(), b[k].numpy(), err_msg=k)
        if some._last[1][1][0]["bright"]:
            changed += 1
            assert c["mean_image"].nan_to_num().max() > a["mean_image"].nan_to_num().max()
        else:
            for k in a:
                np.testing.assert_array_equal(a[k].numpy(), c[k].numpy(), err_msg=k)
    assert 2 <= changed <= 10

    def noise(x, lo):
        """Photon variance per unit mean (units of the scale) at the pixels above ``lo`` times the scale, and the mean
        error: the movie without events against the noise-free target."""
        mean, seen = x["mean_image"].numpy() / float(x["scale"]), x["weight"].numpy() > 0
        px = np.isfinite(mean) & (np.nan_to_num(mean) > lo) & (seen.sum(0) > 24)
        level = np.where(seen, x["target"].numpy(), np.nan)[:, px]
        r = np.where(seen, x["noisy"].numpy() - x["target"].numpy(), np.nan)[:, px]
        return (np.nanvar(r, 0) / np.nanmean(level, 0), np.nanmean(r) / np.nanmean(level)) if px.any() else ([], 0.0)

    top, dim_noise, bright_noise = [], [], []
    for i in range(12):
        x = every[i]
        dim_noise.extend(noise(plain[i], 0.5)[0])
        ratio, error = noise(x, 50)
        bright_noise.extend(ratio)
        assert abs(error) < 0.01
        s, mean, w = float(x["scale"]), x["mean_image"].numpy(), x["weight"].numpy()
        top.append(np.nanmax(mean) / s)
        seen = w > 0
        assert s == 40.0  # the network still gets the template's scale
        bright = np.isfinite(mean) & (np.nan_to_num(mean) > 50 * s)
        assert x["labeled"].numpy()[bright & seen.any(0)].all()
        cap = np.minimum(1.0, 30.0 * s / np.maximum(np.nan_to_num(mean), 1e-6))
        np.testing.assert_allclose(w[seen], np.broadcast_to(cap, w.shape)[seen], rtol=1e-5)
    assert max(top) > 60 and len(bright_noise) > 30
    # photon noise: the same variance per unit mean at 50-300 times the scale as at the template's own brightness
    assert 0.85 < np.median(bright_noise) / np.median(dim_noise) < 1.15


def test_scene_from_the_arguments():
    from types import SimpleNamespace as Args

    from slap2_f0.train import scene_config

    assert scene_config(Args(virtual_fast=True)) == SceneConfig()
    assert scene_config(Args(virtual_fast=True, virtual_bright=0.0, virtual_bright_peak="x")) == SceneConfig()
    assert scene_config(Args(virtual_growth=0.5)) == SceneConfig(growth_prob=0.5)
    assert scene_config(Args(virtual_depth=0.8, virtual_depth_error=0.6)) == SceneConfig(depth_prob=0.8, depth_image_error=0.6)
    with pytest.raises(SystemExit, match="virtual_depth_error"):
        scene_config(Args(virtual_depth_error=1.5))
    with pytest.raises(SystemExit, match="virtual_growth"):
        scene_config(Args(virtual_growth=2))
    s = scene_config(Args(virtual_fast=False, virtual_bright=0.25, virtual_bright_peak="50,500"))
    assert s.fast_global_sd == 0 and s.bright_prob == 0.25 and s.bright_peak == (50.0, 500.0)
    for bad in ({"virtual_bright": 1.5}, {"virtual_bright": 0.2, "virtual_bright_peak": "500,50"},
                {"virtual_bright": 0.2, "virtual_bright_peak": "5"}, {"virtual_bright": float("nan")}):
        with pytest.raises(SystemExit):
            scene_config(Args(**{"virtual_bright_peak": "30,1000", **bad}))
