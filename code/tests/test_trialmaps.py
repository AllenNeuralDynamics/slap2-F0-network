"""Registration's summary maps for a movie: moments by their definitions, gains, normalised maps."""

import h5py
import numpy as np
import pytest

from slap2_f0.rawsim import FrameEngine, PhotonModel
from slap2_f0.trialmaps import (GEOMETRY, SVD_MAPS, gain_curves, gains_at, moments, read_geometry, read_maps,
                                read_svd_geometry, stored_svd_geometry, svd_geometry_from_engine, trial_maps)


def direct_moments(x):
    """The definitions, one pixel at a time."""
    out = {k: np.full(x.shape[1:], np.nan) for k in ("mean", "var", "zero_share", "slow_var", "fast_var", "fast_m3")}
    counts = {k: np.zeros(x.shape[1:]) for k in ("n_valid", "n_blocks", "n_fast")}
    n_t = x.shape[0]
    for i in np.ndindex(x.shape[1:]):
        v = x[(slice(None),) + i].astype(np.float64)
        ok = np.isfinite(v)
        counts["n_valid"][i] = ok.sum()
        if ok.any():
            out["mean"][i] = v[ok].mean()
            out["zero_share"][i] = (v[ok] == 0).mean()
        if ok.sum() >= 64:
            out["var"][i] = (v[ok] ** 2).mean() - v[ok].mean() ** 2
        blocks = [v[a:a + 64] for a in range(0, n_t - n_t % 64, 64)]
        means = [b[np.isfinite(b)].mean() for b in blocks if np.isfinite(b).sum() >= 48]
        counts["n_blocks"][i] = len(means)
        if len(means) >= 8:
            out["slow_var"][i] = np.var(means, ddof=1)
        z = []
        for t in range(32, n_t - 32):
            w = v[t - 32:t + 33]
            if ok[t] and np.isfinite(w).sum() >= 49:
                z.append(v[t] - w[np.isfinite(w)].mean())
        counts["n_fast"][i] = len(z)
        if len(z) >= 64:
            z = np.array(z)
            out["fast_var"][i] = z.var()
            out["fast_m3"][i] = ((z - z.mean()) ** 3).mean()
    out.update(counts)
    return out


def test_moments_follow_the_definitions():
    """Against a direct evaluation, with missing values: a pixel without
    data, one with too few frames, blocks and windows short of valid
    frames, a trailing partial block."""
    rng = np.random.default_rng(0)
    x = rng.poisson(3.0, (700, 3, 4)).astype(np.float32)  # 10 whole blocks and 60 more frames
    x[:, 0, 0] = np.nan  # no data
    x[40:, 0, 1] = np.nan  # too few frames
    x[rng.random(700) < 0.3, 1, 1] = np.nan  # some blocks and windows short of valid frames
    x[128:256, 2, 2] = np.nan  # two blocks without data
    x[:, 1, 2] = 0.0
    got, want = moments(x), direct_moments(x)
    for k in want:
        np.testing.assert_allclose(got[k], want[k], rtol=1e-9, atol=1e-9, equal_nan=True, err_msg=k)
    assert np.isnan(got["var"][0, 0]) and np.isnan(got["var"][0, 1]) and got["n_valid"][0, 1] == 40
    assert got["n_blocks"][2, 2] == 8 and got["n_blocks"][0, 2] == 10 and got["zero_share"][1, 2] == 1.0
    assert got["n_blocks"][1, 1] < 10 and got["n_fast"][1, 1] < 700 - 64
    short = moments(rng.random((30, 2, 2)))  # shorter than the fast window and a block
    assert np.isnan(short["fast_var"]).all() and np.isnan(short["slow_var"]).all() and (short["n_fast"] == 0).all()


def burst_model():
    """Events of one sample (100) or of two that share 140, and a background
    of 60."""
    two = np.array([[90.0, 50.0], [50.0, 90.0], [70.0, 70.0], [100.0, 40.0]])
    return PhotonModel([np.full((4, 1), 100.0), two], [1, 1], (0.004, [np.full((4, 1), 60.0)], [1]))


def test_gains_of_the_model_and_of_its_samples():
    """The model's gains are the moments of its samples per unit mean; the
    curves measured on the samples as registration measures them agree with
    them where the groups are bright, and interpolate in log(mean)."""
    model = burst_model()
    rng = np.random.default_rng(1)
    n_runs, per_run = 48, 40
    nxt = np.arange(1, n_runs * per_run + 1)
    nxt[per_run - 1::per_run] = -1
    level = np.repeat(np.geomspace(0.01, 1.0, n_runs), per_run)  # events per sample, one level per run
    x = model.draw(np.repeat(level[:, None], 3000, 1).astype(np.float32), nxt, rng)
    inner = np.flatnonzero((np.arange(level.size) % per_run >= 2) & (nxt >= 0))  # slots that get every part
    mean = model.expected(level, nxt)
    g = model.gains(mean)
    xi, xn = x[inner].astype(np.float64), x[nxt[inner]].astype(np.float64)
    di, dn = xi - xi.mean(1, keepdims=True), xn - xn.mean(1, keepdims=True)
    for lo, hi in ((0.01, 0.05), (0.2, 1.0)):
        sel = (level[inner] >= lo) & (level[inner] <= hi)
        m = xi[sel].mean()
        got = [(di[sel] ** 2).mean() / m, (di[sel] * dn[sel]).mean() / m, (di[sel] ** 3).mean() / m,
               (di[sel] ** 2 * dn[sel]).mean() / m, (di[sel] * dn[sel] ** 2).mean() / m]
        want = [np.average(g[k][inner][sel], weights=mean[inner][sel]) for k in ("g2", "c2", "g3", "c3a", "c3b")]
        np.testing.assert_allclose(got, want, rtol=0.06)
    # the dimmest samples have a larger share of background, which lowers the gains
    assert g["g2"][inner][0] < g["g2"][inner][-1] and abs(g["g2"][inner][-1] / (10325 / 120) - 1) < 0.01
    assert abs(model.gains(np.array([0.0]))["g2"][0] - 60.0) < 1e-9  # below the background: its own
    plain = PhotonModel([np.full((4, 1), 100.0)], [1])
    assert plain.gains(np.array([5.0]))["g2"][0] == 100.0 and plain.gains(np.array([5.0]))["c2"][0] == 0.0
    # measured as registration measures them
    curves = gain_curves(x, nxt)
    assert curves["mu"].size == 16 and (np.diff(curves["mu"]) > 0).all() and curves["mu_pair"].size == 16
    bright = curves["mu"] > 20
    np.testing.assert_allclose(curves["g2"][bright], model.gains(curves["mu"][bright])["g2"], rtol=0.03)
    np.testing.assert_allclose(curves["g3"][bright], model.gains(curves["mu"][bright])["g3"], rtol=0.15)
    pb = curves["mu_pair"] > 20
    np.testing.assert_allclose(curves["c2"][pb], model.gains(curves["mu_pair"][pb])["c2"], rtol=0.08)
    at = gains_at(curves, np.array([1e-6, curves["mu"][3], np.sqrt(curves["mu"][3] * curves["mu"][4]), 1e9]))
    assert at["g2"][0] == curves["g2"][0] and at["g2"][-1] == curves["g2"][-1] and at["g2"][1] == curves["g2"][3]
    assert abs(at["g2"][2] - 0.5 * (curves["g2"][3] + curves["g2"][4])) < 1e-9
    # without pairs, without cycles
    alone = gain_curves(x[:64])
    assert alone["c2"].size == 0 and gains_at(alone, np.array([3.0]))["c2"][0] == 0.0
    assert gain_curves(x[:, :2])["mu"].size == 0 and gain_curves(np.zeros((0, 10)))["mu"].size == 0


def test_normalised_maps_read_zero_under_photon_noise(tmp_path):
    """Frames that are one sample each have known expectations per unit
    gain; with them the normalised maps of photon noise are 0, and a slow
    drift, events and extra fast noise each raise their own map."""
    rng = np.random.default_rng(2)
    n_t, shape = 3200, (8, 9)
    j = n_t // 64
    geo = {"var_q": 1 - 1 / n_t, "var_qa": 0.0, "slow_q": 1 / 64, "slow_qa": 0.0, "fast_q": 1 - 1 / 65,
           "fast_qa": 0.0, "fast_q3": (1 - 1 / 65) * (1 - 2 / 65), "fast_q3a": 0.0, "fast_q3b": 0.0}
    geo = {k: np.full(shape, v) for k, v in geo.items()}
    model = PhotonModel([np.full((4, 1), 100.0)], [1])
    rate = np.full((n_t,) + shape, 0.4)
    quiet = (rng.poisson(rate) * 100.0).astype(np.float32)
    maps = trial_maps(quiet, geo, model.gains)
    assert j == 50 and abs(np.mean(maps["mean"]) / 40.0 - 1) < 0.01
    for k, tol in (("var_rel", 0.01), ("slow_rel", 0.06), ("fast_rel", 0.01), ("fast_skew_rel", 0.03)):
        assert abs(np.mean(maps[k])) < tol, (k, np.mean(maps[k]))
    np.testing.assert_allclose(maps["gain_g2"], 100.0)
    np.testing.assert_allclose(maps["var_ph"], maps["mean"] * 100 * (1 - 1 / n_t))
    # the same with gains measured on the samples (here a frame is a sample)
    curves = gain_curves(quiet.reshape(n_t, -1).T)
    measured = trial_maps(quiet, geo, curves)
    assert abs(np.mean(measured["var_rel"])) < 0.02 and abs(np.mean(measured["fast_rel"])) < 0.02
    # a slow drift: the slow map only
    drift = 1 + 0.2 * np.sin(np.arange(n_t) / 300.0)[:, None, None]
    slow = trial_maps((rng.poisson(rate * drift) * 100.0).astype(np.float32), geo, model.gains)
    # block means: drift variance (40 x 0.2)^2 / 2 = 32 against photon noise 100 x 40 / 64 = 62.5
    assert abs(np.mean(slow["slow_rel"]) - 0.5) < 0.15 and abs(np.mean(slow["fast_rel"])) < 0.02
    assert abs(np.mean(slow["fast_skew_rel"])) < 0.05
    # brief events on some pixels: fast variance and skew there
    events = np.zeros((n_t,) + shape)
    events[::40, :4] = 3.0
    active = trial_maps((rng.poisson(rate + events) * 100.0).astype(np.float32), geo, model.gains)
    assert np.mean(active["fast_skew_rel"][:4]) > 1 and np.mean(active["fast_rel"][:4]) > 0.3
    assert abs(np.mean(active["fast_skew_rel"][4:])) < 0.05 and abs(np.mean(active["fast_rel"][4:])) < 0.02
    # a pixel without data, and a statistics file's maps
    quiet[:, 0, 0] = np.nan
    gap = trial_maps(quiet, geo, model.gains)
    assert np.isnan(gap["var_rel"][0, 0]) and np.isnan(gap["gain_g2"][0, 0]) and np.isfinite(gap["var_rel"][1, 1])
    path = tmp_path / "E1T1DMD1_REGSTATS-80Hz.h5"
    with h5py.File(path, "w") as f:
        for i, name in enumerate(GEOMETRY + ("mean",)):
            full = np.arange(2 * 5 * 7, dtype=np.float32).reshape(2, 5, 7) + 100 * i  # (channels, rows, cols)
            f.create_dataset(f"maps/{name}", data=np.swapaxes(full, 1, 2))  # the file holds (channels, cols, rows)
    whole = read_geometry(path, 1)
    assert set(whole) == set(GEOMETRY) and whole["var_q"].shape == (5, 7)
    np.testing.assert_array_equal(whole["var_qa"], np.arange(35, 70).reshape(5, 7) + 100)
    part = read_maps(path, ["mean"], 0, (3, 7, -2, 4))["mean"]
    assert part.shape == (4, 6) and np.isnan(part[2:]).all() and np.isnan(part[:, :2]).all()
    np.testing.assert_array_equal(part[:2, 2:], (np.arange(35).reshape(5, 7) + 900)[3:5, 0:4])
    # boxes wholly beyond the grid, on every side: nothing but NaN
    for box in ((-8, -2, 0, 4), (0, 4, -9, -3), (5, 9, 0, 4), (0, 4, 7, 12), (-8, -2, -9, -3)):
        beyond = read_maps(path, ["mean"], 0, box)["mean"]
        assert beyond.shape == (box[1] - box[0], box[3] - box[2]) and np.isnan(beyond).all()
    with pytest.raises(KeyError):
        read_maps(path, ["nothing"])


def test_shared_modes_match_giant_svd_and_length_normalise(tmp_path):
    """Shared-mode maps match GIAnT-Python's registration SVD (divided by
    sqrt(n_bins)), round-trip through _REGSTATS-80Hz.h5, and stay length-invariant."""
    import torch
    svd_mod = pytest.importorskip("giant_python.registration.stats.svd")
    shared_modes = svd_mod.shared_modes

    rng = np.random.default_rng(7)
    n_bins, h, w = 80, 8, 10
    n_t = n_bins * 8
    t = np.arange(n_t)
    rr, cc = np.mgrid[0:h, 0:w]
    base = 20.0 + 3.0 * rr + 2.0 * cc
    mode1 = (0.30 * np.sin(2 * np.pi * t / n_t))[:, None, None] * (rr < h // 2)[None]
    mode2 = (0.20 * np.cos(6 * np.pi * t / n_t))[:, None, None] * (cc >= w // 2)[None]
    movie = (base[None] * (1.0 + mode1 + mode2) + rng.normal(0.0, 2.0, (n_t, h, w))).astype(np.float32)
    movie[:, 0, 0] = np.nan  # unimaged pixel
    movie[40 * 8:, 1, 1] = np.nan  # fewer than 64 valid 8-frame bins
    movie[0::8, 2, :] = np.nan  # 7 valid frames per bin on row 2
    movie[1::16, 3, :] = np.nan  # alternating 7 and 8 valid frames per bin on row 3

    geo = {k: np.full((h, w), v) for k, v in (
        ("var_q", 0.8), ("var_qa", 0.08), ("slow_q", 0.02), ("slow_qa", 0.002),
        ("fast_q", 0.78), ("fast_qa", 0.07), ("fast_q3", 0.5), ("fast_q3a", 0.02), ("fast_q3b", 0.02))}
    gains_fn = lambda m: {k: np.full_like(m, v, dtype=np.float64)  # noqa: E731
                          for k, v in (("g2", 100.0), ("c2", 15.0), ("g3", 8000.0), ("c3a", 500.0), ("c3b", 500.0))}
    v8_q = np.full((h, w), 0.14)
    v8_q[2, :] = 0.16  # unequal valid-frame count raises own variance
    v8_qa = np.full((h, w), 0.025)  # distinct from r * v8_q (0.1 * 0.14 = 0.014)
    kappa, lam = 1.35, 0.09
    mu = np.nanmean(movie.astype(np.float64), 0)
    sigma8 = np.sqrt(mu * (100.0 * v8_q + 2.0 * 15.0 * v8_qa))
    bin_var = mu * v8_q * (100.0 * kappa + 2.0 * 15.0 * lam)

    part = movie.reshape(n_bins, 8, h * w)
    cnt = np.isfinite(part).sum(1)
    bins_full = np.where(cnt >= 6, np.where(np.isfinite(part), part, 0.0).sum(1) / np.maximum(cnt, 1), np.nan)
    idx = np.flatnonzero((cnt >= 6).any(0) & np.isfinite(mu.ravel()) & (mu.ravel() > 0))
    ref = shared_modes([torch.from_numpy(bins_full[:, idx][None])], idx, (h, w),
                       sigma8.ravel()[idx][None], bin_var.ravel()[idx][None])

    stats_file = tmp_path / "E1T1DMD1_REGSTATS-80Hz.h5"
    dense_w = np.full((1, 3, h * w), np.nan, dtype=np.float32)
    dense_w[0][:, idx] = ref["weight_ph"][0].T.astype(np.float32)
    dense_w = dense_w.reshape(1, 3, h, w)
    with h5py.File(stats_file, "w") as f:
        f.attrs["spatial_factor"] = kappa
        f.attrs["pair_bin_factor"] = lam
        for name, arr in [("mean", mu), ("sigma8_ph", sigma8), ("v8_q", v8_q), ("v8_qa", v8_qa),
                          ("gain_g2", np.full((h, w), 100.0)),
                          ("gain_c2", np.full((h, w), 15.0))] + list(geo.items()):
            f.create_dataset(f"maps/{name}", data=np.swapaxes(arr[None].astype(np.float32), -1, -2))
        f.create_dataset("svd/weight_ph", data=np.swapaxes(dense_w, -1, -2))
        f.create_dataset("svd/n_bins", data=np.int64(n_bins))

    svd_geo = read_svd_geometry(stats_file)
    got = trial_maps(movie, geo, gains_fn, svd_geo)
    disk = read_maps(stats_file, SVD_MAPS)
    for k in SVD_MAPS:
        np.testing.assert_allclose(got[k], disk[k], rtol=1e-4, atol=1e-5, equal_nan=True, err_msg=k)
    # a file without the separate 8-frame maps: the same noise scale from its sigma8_ph, so the same maps
    assert stored_svd_geometry(stats_file).keys() == svd_geo.keys()
    old = tmp_path / "old_REGSTATS-80Hz.h5"
    old.write_bytes(stats_file.read_bytes())
    with h5py.File(old, "r+") as f:
        del f["maps/v8_q"], f["maps/v8_qa"]
    assert read_svd_geometry(old) == {}
    again = trial_maps(movie, geo, gains_fn, stored_svd_geometry(old))
    for k in ("svd_w1", "svd_w2"):
        ok = np.isfinite(disk[k])
        assert np.corrcoef(again[k][ok], disk[k][ok])[0, 1] > 0.999
        assert abs(np.linalg.norm(again[k][ok]) / np.linalg.norm(disk[k][ok]) - 1) < 0.01
    with h5py.File(old, "r+") as f:
        del f["maps/sigma8_ph"]
    assert stored_svd_geometry(old) == {}
    assert np.isnan(got["svd_var_share"][0, 0]) and np.isnan(got["svd_var_share"][1, 1])
    active_share = float(np.nanmean(got["svd_var_share"][:h // 2, 2:]))
    quiet_share = float(np.nanmean(got["svd_var_share"][h // 2:, :w // 2]))
    assert active_share > 0.1 and active_share > 10 * quiet_share

    # Recompute separate v8_q and v8_qa from FrameEngine with unequal valid-frame counts
    from test_rawsim import make_layout
    lay = make_layout(seed=3, holes=0.0, n_frames=160)
    at = lay["attrs"]
    full_shape = (at["window_rows"] + 2 * at["margin"], at["window_cols"] + 2 * at["margin"])
    eng = FrameEngine(lay, (0, full_shape[0], 0, full_shape[1]), upstream=1)
    vm = np.ones((160,) + full_shape, dtype=bool)
    vm[0::8, 6, :] = False  # 7 valid frames per bin on row 6 vs 8 elsewhere
    eg_full = svd_geometry_from_engine(eng, np.ones((160,) + full_shape, dtype=bool))
    eg = svd_geometry_from_engine(eng, vm)
    assert np.isfinite(eg["v8_q"][5:10, 5:10]).all() and np.isfinite(eg["v8_qa"][5:10, 5:10]).all()
    assert (eg["v8_q"][6, 5:10] > eg_full["v8_q"][6, 5:10]).all()  # fewer valid frames -> larger 8-frame variance

    # Cropping and rank-deficient (< 3 modes) weight_ph on disk
    crop = read_maps(stats_file, SVD_MAPS, 0, (-1, 4, 2, 12))
    np.testing.assert_allclose(crop["svd_w1"][1:, :8], disk["svd_w1"][:4, 2:10], equal_nan=True)
    assert np.isnan(crop["svd_w1"][0]).all() and np.isnan(crop["svd_w1"][:, 8:]).all()
    with h5py.File(stats_file, "r+") as f:
        w_low = f["svd/weight_ph"][...]
        w_low[:, 2] = np.nan  # rank-2 trial: mode 3 absent
        f["svd/weight_ph"][...] = w_low
    low = read_maps(stats_file, SVD_MAPS)
    ok = np.isfinite(disk["svd_w1"])
    assert (low["svd_w3"][ok] == 0.0).all() and np.isnan(low["svd_w3"][~ok]).all()
    np.testing.assert_allclose(low["svd_var_share"][ok], low["svd_w1"][ok] ** 2 + low["svd_w2"][ok] ** 2)

    # Length invariance: repeating a deterministic movie doubles n_bins while keeping w / sqrt(n_bins) fixed
    clean = (base[None] * (1.0 + mode1 + mode2)).astype(np.float32)
    a = trial_maps(clean, geo, gains_fn, svd_geo)
    b = trial_maps(np.concatenate([clean, clean], 0), geo, gains_fn, svd_geo)
    np.testing.assert_allclose(a["svd_var_share"], b["svd_var_share"], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(a["svd_w1"], b["svd_w1"], rtol=1e-5, atol=1e-6)
