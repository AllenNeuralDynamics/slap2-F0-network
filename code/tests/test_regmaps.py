"""Registration's maps on real windows: which statistics file belongs to an exported trial, its maps on the
export's grid, and the windows that carry them; GFP recordings with injected events as exact targets."""

from pathlib import Path

import h5py
import numpy as np
import pytest

from slap2_f0.data import WindowConfig, WindowDataset
from slap2_f0.regmaps import export_maps, find_statistics, index_statistics, trial_stem
from slap2_f0.simulate import SimConfig
from slap2_f0.stats import load_stats
from slap2_f0.trialmaps import ALL_MAPS, MAPS

ROWS, COLS, T = 30, 40, 120
BOX = (4, 24, 6, 34)  # the export's box on the registered grid
FACTORS = {"slow_rel": 2.0, "fast_rel": 3.0, "fast_skew_rel": -1.0, "var_ph": 5.0}
SESSION = "111111_2025-01-01_10-00-00"


def code(noise=0.0, seed=0):
    """An image whose value names its pixel on the registered grid."""
    rr, cc = np.mgrid[0:ROWS, 0:COLS]
    return 10.0 + rr + cc / 100.0 + noise * np.random.default_rng(seed).standard_normal((ROWS, COLS))


def write_stats(fn, image, second=None):
    """A statistics file: channel 0 holds ``image`` as the mean and its multiples as the maps; channel 1 holds
    ``second`` (default: noise). The file holds (channels, cols, rows)."""
    fn.parent.mkdir(parents=True, exist_ok=True)
    other = np.random.default_rng(9).random((ROWS, COLS)) if second is None else second
    with h5py.File(fn, "w") as f:
        for name, k in [("mean", 1.0)] + list(FACTORS.items()):
            full = np.stack([k * image, k * other]).astype(np.float32)
            f.create_dataset(f"maps/{name}", data=np.swapaxes(full, 1, 2))
    return fn


def write_trial(fn, image, scale=1.0, box=BOX, seed=0, **attrs):
    """An exported trial cut from ``image`` (registered grid): a movie around ``scale`` x the image, one event."""
    fn.parent.mkdir(parents=True, exist_ok=True)
    r0, r1, c0, c1 = box
    rng = np.random.default_rng(seed)
    mean = scale * image[r0:r1, c0:c1]
    movie = (mean[None] + 0.01 * rng.standard_normal((T,) + mean.shape)).astype(np.float32)[None]
    act = np.zeros_like(movie)
    act[0, 40:46, 3:6, 3:6] = 4.0
    movie += act
    sup = np.zeros(mean.shape, np.uint8)
    sup[3:6, 3:6] = 1
    with h5py.File(fn, "w") as f:
        f["movie"] = movie
        f["activity"] = act
        f["mean_image"] = (movie - act)[0].mean(0)[None]
        f["varfac"] = np.ones(mean.shape, np.float32)
        f["mask/valid"] = np.ones(mean.shape, np.uint8)
        f["mask/labeled"] = sup
        f["mask/footprint_support"] = sup
        f["frame/discard"] = np.zeros(T, np.uint8)
        f.attrs["nSources"] = np.array([1.0])
        f.attrs["alignHz"] = np.array([10.0])  # the 2 s edges are 20 frames
        f.attrs["cropOriginRC"] = np.array([float(r0), float(c0)])
        f.attrs["channels"] = np.array([1.0])
        for k, v in attrs.items():
            f.attrs[k] = v
    return fn


def test_pairing_by_stem_and_session(tmp_path):
    """The baseline file names the stem; of two sessions with that stem the one that shares the trial's
    session token is taken, and the pairing is checked on the mean image."""
    image = code()
    reg = tmp_path / "reg"
    mine = write_stats(reg / f"giantreg_{SESSION}_300s" / "motion_correction" / "E1T2DMD1_REGSTATS-80Hz.h5", image)
    write_stats(reg / "giantreg_222222_2025-02-02_11-00-00_300s" / "motion_correction" / "E1T2DMD1_REGSTATS-80Hz.h5",
                image)  # the same image in another session: only the token tells them apart
    write_stats(reg / f"giantreg_{SESSION}_300s" / "motion_correction" / "E1T3DMD1_REGSTATS-80Hz.h5", code(0.5, 3))
    assert sorted(index_statistics([reg])) == ["E1T2DMD1", "E1T3DMD1"]
    assert trial_stem({"baselineFile": "E1T2DMD1_BASELINE-80Hz.h5"}) == "E1T2DMD1"
    assert trial_stem({"baselineFile": ""}) is None and trial_stem({"registrationStem": "E9T1DMD2"}) == "E9T1DMD2"
    fn = write_trial(tmp_path / f"f0v3_{SESSION}" / "f0_export" / "Path1" / "trial_002.h5", image, scale=2.0,
                     baselineFile="E1T2DMD1_BASELINE-80Hz.h5", path=1.0)
    found, report = find_statistics([fn], [reg])
    assert not report
    rec = found[str(fn)]
    assert rec["file"] == str(mine) and rec["channel"] == 0 and rec["box"] == list(BOX)
    assert rec["r"] > 0.9999 and abs(rec["scale"] - 2.0) < 1e-3
    # the maps on the export's grid; the photon variance in the export's units
    maps = export_maps(rec)
    part = image[BOX[0]:BOX[1], BOX[2]:BOX[3]]
    assert set(maps) == set(MAPS) and maps["slow_rel"].dtype == np.float32
    for k in ("slow_rel", "fast_rel", "fast_skew_rel"):
        np.testing.assert_allclose(maps[k], FACTORS[k] * part, rtol=1e-6)
    np.testing.assert_allclose(maps["var_ph"], 5.0 * part * rec["scale"] ** 2, rtol=1e-5)
    # the session's own file is of another registration (another image): the matching copy elsewhere is found
    write_stats(reg / f"giantreg_{SESSION}_300s" / "motion_correction" / "E1T2DMD1_REGSTATS-80Hz.h5", code(0.5, 5))
    moved, report = find_statistics([fn], [reg])
    assert not report and "222222_2025-02-02" in moved[str(fn)]["file"] and moved[str(fn)]["r"] > 0.9999
    write_stats(mine, image)
    # a trial of a session without statistics falls back on the stem alone, and is still checked on the data
    far = write_trial(tmp_path / "f0v3_333333_2025-03-03_12-00-00" / "f0_export" / "Path1" / "trial_002.h5", image,
                      baselineFile="E1T2DMD1_BASELINE-80Hz.h5")
    assert str(far) in find_statistics([far], [reg])[0]
    # the second channel of the recording
    two = write_trial(tmp_path / "two" / "Path1" / "trial_002.h5", image, baselineFile="E1T2DMD1_BASELINE-80Hz.h5",
                      channels=np.array([2.0]))
    found2, report2 = find_statistics([two], [reg])
    assert not found2 and "agrees with the mean image by r" in report2[0]  # channel 2 holds noise
    write_stats(reg / "other" / "E1T2DMD1_REGSTATS-80Hz.h5", code(0.5, 4), second=image)
    assert find_statistics([two], [reg])[0][str(two)]["channel"] == 1


def test_the_nearest_folder_first(tmp_path, monkeypatch):
    """A session with several registrations of the same stems (the copies of a GFP recording): a copy's trial
    takes the statistics file of its own copy, and the others are not read; a farther one is taken only if the
    nearer do not pass."""
    import slap2_f0.regmaps as rm

    image = code()
    root = tmp_path / "f0gfp" / SESSION
    files = {c: write_stats(root / c / "motion_correction" / "E1T2DMD1_REGSTATS-80Hz.h5", image)
             for c in ("orig", "base", "small")}  # the same mean image in all three: only the folder tells
    fn = write_trial(root / "small" / "f0_export" / "Path1" / "trial_002.h5", image, registrationStem="E1T2DMD1")
    read = []
    agreement = rm.agreement
    monkeypatch.setattr(rm, "agreement", lambda tr, p: (read.append(Path(p)), agreement(tr, p))[1])
    found, report = find_statistics([fn], [tmp_path / "f0gfp"])
    assert not report and found[str(fn)]["file"] == str(files["small"]) and read == [files["small"]]
    # its own copy's file is of another registration: the others of the session are tried, the best taken
    write_stats(files["small"], code(0.5, 5))
    read.clear()
    found, report = find_statistics([fn], [tmp_path / "f0gfp"])
    assert not report and found[str(fn)]["file"] in (str(files["orig"]), str(files["base"]))
    assert read[0] == files["small"] and len(read) == 3
    # the trial file by a relative path, the statistics under an absolute root: compared as they lie
    write_stats(files["small"], image)
    monkeypatch.chdir(tmp_path)
    rel = fn.relative_to(tmp_path)
    read.clear()
    found, report = find_statistics([rel], [tmp_path / "f0gfp"])
    assert not report and found[str(rel)]["file"] == str(files["small"]) and read == [files["small"]]
    # a sensor trial, whose export and registration are different assets: every candidate of the session is as
    # near as the other, and the best is taken as before
    reg = tmp_path / "reg"
    a = write_stats(reg / f"giantreg_{SESSION}_300s" / "motion_correction" / "E1T2DMD1_REGSTATS-80Hz.h5", image)
    write_stats(reg / f"other_{SESSION}" / "E1T2DMD1_REGSTATS-80Hz.h5", code(0.5, 6))
    sensor = write_trial(reg / f"f0v3_{SESSION}" / "f0_export" / "Path1" / "trial_002.h5", image,
                         registrationStem="E1T2DMD1")
    read.clear()
    assert find_statistics([sensor], [reg])[0][str(sensor)]["file"] == str(a) and len(read) == 2


def test_pairing_without_a_stem_and_refusals(tmp_path):
    """Without a stem the trial is found among the statistics files of its path by its mean image; trials
    with no file, with a file on another grid or with another image are reported."""
    reg = tmp_path / "reg" / "motion_correction"
    base = code()
    images = {t: base + 0.3 * np.random.default_rng(t).standard_normal(base.shape) for t in (1, 2, 3)}
    for t, im in images.items():
        write_stats(reg / f"E1T{t}DMD1_REGSTATS-80Hz.h5", im)
    write_stats(reg / "E1T2DMD2_REGSTATS-80Hz.h5", images[2])  # another path with the same image
    fn = write_trial(tmp_path / "exp" / "Path1" / "trial_007.h5", images[2])  # the path from the folder name
    found, report = find_statistics([fn], [tmp_path / "reg"])
    assert not report and found[str(fn)]["file"].endswith("E1T2DMD1_REGSTATS-80Hz.h5") and found[str(fn)]["r"] > 0.999
    by_attr = write_trial(tmp_path / "exp" / "x" / "trial_003.h5", images[3], path=1.0)
    assert find_statistics([by_attr], [tmp_path / "reg"])[0][str(by_attr)]["file"].endswith("E1T3DMD1_REGSTATS-80Hz.h5")
    # refusals
    none = write_trial(tmp_path / "exp" / "Path3" / "trial_001.h5", images[1])
    other = write_trial(tmp_path / "exp" / "Path1" / "trial_008.h5", code(3.0, 8))
    beyond = write_trial(tmp_path / "exp" / "Path1" / "trial_009.h5", images[1], box=(28, 48, 38, 66))
    no_box = write_trial(tmp_path / "exp" / "Path1" / "trial_010.h5", images[1])
    with h5py.File(no_box, "r+") as f:
        del f.attrs["cropOriginRC"]
    found, report = find_statistics([none, other, beyond, no_box], [tmp_path / "reg"])
    assert not found and len(report) == 4
    assert "no statistics file (path 3)" in report[0] and "agrees with the mean image by r" in report[1]
    assert "none on the export's grid" in report[2] and "none on the export's grid" in report[3]
    assert find_statistics([other], [tmp_path / "reg"], min_r=0.0)[0]  # the threshold is the caller's
    # keys are the entries as given; another trial of the path (r about 0.999 here) is refused by default
    as_text = fn.as_posix()
    assert list(find_statistics([as_text], [tmp_path / "reg"])[0]) == [as_text]
    near = write_trial(tmp_path / "exp" / "Path1" / "trial_011.h5", base + 0.4 * code(1.0, 11) / 40)
    got, why = find_statistics([near], [tmp_path / "reg"])
    assert not got and "agrees with the mean image by r = 0.99" in why[0]
    assert find_statistics([near], [tmp_path / "reg"], min_r=0.98)[0]


def test_windows_carry_the_maps(tmp_path):
    """A real window's maps are those of its pixels, flips included; the older simulator's windows have none;
    every trial needs its statistics file."""
    image = code()
    write_stats(tmp_path / "reg" / "E1T1DMD1_REGSTATS-80Hz.h5", image)
    fn = write_trial(tmp_path / "exp" / "Path1" / "trial_001.h5", image, baselineFile="E1T1DMD1_BASELINE-80Hz.h5")
    stats = load_stats([fn])
    found, _ = find_statistics([fn], [tmp_path / "reg"])
    cfg = WindowConfig(out_frames=16, out_px=8, t_reach=4, s_reach=2, real_edge_s=0.0)
    ds = WindowDataset([fn], cfg, stats, length=8, seed=1, flip="both", regstats=found)
    plain = WindowDataset([fn], cfg, stats, length=8, seed=1, flip="both")
    seen = 0
    for i in range(8):
        item, ref = ds[i], plain[i]
        assert set(item) == set(ref) | set(MAPS)
        for k in ref:  # the other fields are as without the maps
            np.testing.assert_array_equal(item[k].numpy(), ref[k].numpy(), err_msg=k)
        mean = item["mean_image"].numpy()
        inside = np.isfinite(mean)
        seen += int(inside.sum())
        for k in MAPS:
            m = item[k].numpy()
            assert m.shape == (12, 12) and m.dtype == np.float32
            assert np.isnan(m[~inside]).all()
            # the mean image names the pixel (to the movie's noise), and so do the maps
            np.testing.assert_allclose(m[inside], FACTORS[k] * mean[inside], rtol=2e-3, err_msg=k)
    assert seen > 500
    with pytest.raises(ValueError, match="no statistics file"):
        WindowDataset([fn, str(tmp_path / "exp" / "Path1" / "trial_002.h5")], cfg, stats, regstats=found)
    with pytest.raises(ValueError, match="subtract_frac"):
        WindowDataset([fn], cfg, stats, regstats=found, subtract_frac=0.5)
    sim = WindowDataset([fn], cfg, stats, length=2, seed=1, sim=SimConfig(), regstats=found)[0]
    assert all(np.isnan(sim[k].numpy()).all() for k in MAPS)


def test_gfp_injected_trials_are_exact(tmp_path):
    """A GFP recording with injected events: the target is movie - activity whatever the mask setting, every
    sample of the trial has loss (edges included), and windows may sit at the trial's ends."""
    image = code()
    fn = write_trial(tmp_path / "gfp" / "Path1" / "trial_001.h5", image, kind="gfp_injected")
    sensor = write_trial(tmp_path / "sensor" / "Path1" / "trial_001.h5", image)
    stats = load_stats([fn, sensor])
    # a loss region twice the trial's size in every axis holds the whole trial wherever it is placed
    cfg = WindowConfig(out_frames=2 * T, out_px=64, t_reach=0, s_reach=0, activity_mask=True, event_mask=0.5,
                       w_unfitted=0.0, real_edge_s=2.0)
    item = WindowDataset([fn], cfg, stats, length=1, seed=0, flip="none")[0]
    movie, w = item["movie"].numpy(), item["weight"].numpy()
    inside = np.isfinite(movie)
    assert inside.sum() == T * 20 * 28 and (w[inside] == 1).all() and (w[~inside] == 0).all()
    s = item["scale"].item()
    with h5py.File(fn, "r") as f:
        truth = (f["movie"][0] - f["activity"][0]).ravel()  # the recording itself
    np.testing.assert_allclose(item["target"].numpy()[inside] * s, truth, rtol=1e-4)
    np.testing.assert_array_equal(item["noisy"].numpy(), item["target"].numpy())
    assert (np.abs(movie[inside] / s - item["target"].numpy()[inside]) > 0.1).sum() == 6 * 9  # the event: input only
    # the same file as a sensor recording: it would need its activity mask
    with pytest.raises(KeyError, match="mask/activity"):
        WindowDataset([sensor], cfg, stats, length=1, seed=0, flip="none")[0]
    unmasked = WindowConfig(out_frames=2 * T, out_px=64, t_reach=0, s_reach=0, real_edge_s=2.0)
    ws = WindowDataset([sensor], unmasked, stats, length=1, seed=0, flip="none")[0]["weight"].numpy()
    assert ws.max((1, 2)).sum() == T - 40  # no loss within 2 s of its ends
    # windows at the trial's ends: for the exact trial only
    edge = WindowConfig(out_frames=16, out_px=8, t_reach=4, s_reach=2, edge_frac=1.0, edge_frames=2, real_edge_s=2.0,
                        min_valid_fraction=0.0)
    starts = []
    for files in ([fn], [sensor]):
        ds = WindowDataset(files, edge, stats, length=12, seed=3, flip="none")
        firsts = [np.flatnonzero(np.isfinite(ds[i]["movie"].numpy()).any((1, 2))) for i in range(12)]
        # the trial's first or last frame lies within the loss region's ends
        starts.append(np.mean([f.size < 24 or f[0] > 0 or f[-1] < 23 for f in firsts]))
    assert starts[0] > 0.5 > starts[1]


def test_extended_maps_and_parallel_pairing(tmp_path):
    """Extended count and SVD maps round-trip through export_maps and WindowDataset, and multi-threaded
    find_statistics matches sequential pairing in both records and report order."""
    reg = tmp_path / "reg" / "motion_correction"
    trials = []
    for t in range(1, 6):
        im = code(0.05, t)
        st_fn = write_stats(reg / f"E1T{t}DMD1_REGSTATS-80Hz.h5", im)
        with h5py.File(st_fn, "r+") as f:
            for name, k in (("n_fast", 80.0), ("n_blocks", 12.0)):
                full = np.stack([k * np.ones_like(im), np.ones_like(im)]).astype(np.float32)
                f.create_dataset(f"maps/{name}", data=np.swapaxes(full, 1, 2))
            w = np.stack([0.5 * im, -0.25 * im, 0.1 * im])[None].repeat(2, 0).astype(np.float32)
            f.create_dataset("svd/weight_ph", data=np.swapaxes(w, -1, -2))
            f.create_dataset("svd/n_bins", data=np.int64(100))
        trials.append(write_trial(tmp_path / "exp" / "Path1" / f"trial_{t:03d}.h5", im))
    trials.append(write_trial(tmp_path / "exp" / "Path3" / "trial_099.h5", code(0.1, 99)))  # missing path

    seq_found, seq_rep = find_statistics(trials, [tmp_path / "reg"], workers=1)
    par_found, par_rep = find_statistics(trials, [tmp_path / "reg"], workers=4)
    assert list(par_found.keys()) == list(seq_found.keys()) and par_found == seq_found
    assert par_rep == seq_rep and len(par_rep) == 1

    rec = par_found[str(trials[0])]
    ext = export_maps(rec, ALL_MAPS)
    assert set(ext) == set(ALL_MAPS)
    part = code(0.05, 1)[BOX[0]:BOX[1], BOX[2]:BOX[3]]
    np.testing.assert_allclose(ext["svd_w1"], 0.05 * part, rtol=1e-5)
    np.testing.assert_allclose(ext["svd_var_share"], (0.05 ** 2 + 0.025 ** 2 + 0.01 ** 2) * part ** 2, rtol=1e-5)

    stats = load_stats(trials[:2])
    cfg = WindowConfig(out_frames=16, out_px=8, t_reach=4, s_reach=2, real_edge_s=0.0)
    ds = WindowDataset(trials[:2], cfg, stats, length=4, seed=2, flip="both", regstats=par_found, map_names=ALL_MAPS)
    item = ds[0]
    assert set(ALL_MAPS) <= set(item)
    assert all(item[k].shape == (12, 12) for k in ALL_MAPS)


def test_mask_support_zeros_real_support_only(tmp_path):
    """WindowConfig.mask_support with activity_mask zeros loss weight on footprint_support in real sensor
    windows while keeping background/unfitted pixels and leaving exact GFP-injected windows at weight 1."""
    image = code()
    sensor = write_trial(tmp_path / "sensor" / "Path1" / "trial_001.h5", image)
    with h5py.File(sensor, "r+") as f:
        act_m = np.zeros((T, 20, 28), np.uint8)
        act_m[40:46, 3:6, 3:6] = 1
        f["mask/activity"] = act_m
        f["mask/labeled"][10:14, 10:14] = 1  # labeled outside footprint_support
    gfp = write_trial(tmp_path / "gfp" / "Path1" / "trial_001.h5", image, kind="gfp_injected")
    stats = load_stats([sensor, gfp])
    cfg_keep = WindowConfig(out_frames=2 * T, out_px=64, t_reach=0, s_reach=0, activity_mask=True, mask_support=False,
                            real_edge_s=0.0)
    cfg_drop = WindowConfig(out_frames=2 * T, out_px=64, t_reach=0, s_reach=0, activity_mask=True, mask_support=True,
                            real_edge_s=0.0)
    it_keep = WindowDataset([sensor], cfg_keep, stats, length=1, seed=0, flip="none")[0]
    it_drop = WindowDataset([sensor], cfg_drop, stats, length=1, seed=0, flip="none")[0]
    sup = it_drop["support"].numpy().astype(bool)
    lab_out = it_drop["labeled"].numpy().astype(bool) & ~sup
    inside_s = np.isfinite(it_drop["movie"].numpy())
    assert sup.any() and lab_out.any()
    assert it_keep["weight"].numpy()[:, sup].sum() > 0  # quiet frames on support had weight without mask_support
    assert it_drop["weight"].numpy()[:, sup].sum() == 0  # zeroed everywhere on footprint_support
    assert (it_drop["weight"].numpy()[inside_s & lab_out[None]] == 1).all()  # labeled outside support kept

    it_gfp = WindowDataset([gfp], cfg_drop, stats, length=1, seed=0, flip="none")[0]
    inside = np.isfinite(it_gfp["movie"].numpy())
    assert (it_gfp["weight"].numpy()[inside] == 1).all()  # exact GFP-injected trials keep support loss
