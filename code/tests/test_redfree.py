"""The other channel's bleed-through taken out before prediction (redfree, predict-registered --unmix_alpha)."""
import json
import warnings

import h5py
import numpy as np
import pytest

from slap2_f0 import redfree
from slap2_f0.registered import load_registered, prepare_unit

ALPHA, HZ = 0.25, 80.0


def _movies(seed=0, T=1600, R=14, C=18, mean=4.0):
    """Photon counts: green at a constant level, red with transients of the whole left half, and green with the
    red's bleed-through; a strip never imaged, and pixels imaged in part of the frames."""
    rng = np.random.default_rng(seed)
    course = np.zeros(T)
    for t0 in range(200, T, 400):
        course[t0:] += np.exp(-np.arange(T - t0) / 40.0)
    red_mean = 6.0 * (1 + 2.0 * course[:, None, None] * (np.arange(C) < C // 2))
    red = rng.poisson(np.broadcast_to(red_mean, (T, R, C))).astype(np.float32)
    own = rng.poisson(mean, (T, R, C)).astype(np.float32)
    act = own + rng.poisson(ALPHA * red_mean, (T, R, C)).astype(np.float32)
    for m in (red, act, own):
        m[:, :, 0] = np.nan
        m[::3, 3, 3] = np.nan
    return act, red, own, course


def _checkpoint(folder):
    """A small untrained network the stream engine takes."""
    import torch
    from dataclasses import asdict

    from test_registered import _model

    model, wcfg = _model(box=True)
    path = folder / "ck.pt"
    torch.save({"model": model.state_dict(), "config": asdict(model.cfg), "window": asdict(wcfg), "step": 3}, path)
    return path


def _registered(folder, act, red, stem="E1T1DMD1", channels=2):
    pages = np.empty((channels * act.shape[0], act.shape[2], act.shape[1]), np.float32)
    for k, m in enumerate((act, red)[:channels]):
        pages[k::channels] = m.transpose(0, 2, 1)
    path = folder / f"{stem}_REGISTERED_DOWNSAMPLED-80Hz.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("data", data=pages, chunks=(1,) + pages.shape[1:], compression="gzip", compression_opts=1)
    adata = folder / f"{stem}_ALIGNMENTDATA.h5"
    with h5py.File(adata, "w") as f:
        f["numChannels"] = np.array([[float(channels)]])
        f["alignHz"] = np.array([[HZ]])
        f["recNegErr"] = (-0.5 + 1e-4 * np.random.default_rng(1).standard_normal(act.shape[0]))[None]
    return path, adata


def test_transients_go_and_the_level_stays():
    act, red, _, course = _movies()
    raw = act.copy()
    var = redfree.clean(act, red, ALPHA, np.zeros(len(act), bool), HZ)
    assert np.array_equal(np.isnan(act), np.isnan(raw))
    left = slice(1, 9)
    peak, quiet = course > 0.5, course < 0.02
    mean = lambda m, t, px: np.nanmean(m[t][:, :, px])  # noqa: E731
    before = mean(raw, peak, left) - mean(raw, quiet, left)
    after = mean(act, peak, left) - mean(act, quiet, left)
    assert before > 2.0 and abs(after) < 0.05 * before
    # between transients, and where there are none, the level is the recording's
    assert mean(act, quiet, left) == pytest.approx(mean(raw, quiet, left), rel=0.01)
    assert act[:, :, 9:].mean() == pytest.approx(raw[:, :, 9:].mean(), rel=0.01)
    # the added noise: alpha^2 times the red's photon noise
    assert np.isnan(var[:, 0]).all() and np.isfinite(var[:, 1:]).all()
    assert np.median(var[:, 9:]) == pytest.approx(ALPHA**2 * 6.0, rel=0.1)
    gained = np.nanvar(act[:, :, 10:], 0).mean() - np.nanvar(raw[:, :, 10:], 0).mean()
    # the bleed-through and the red share no photons here: the whole variance is added
    assert gained == pytest.approx(np.mean(var[:, 10:]), rel=0.35)


def test_the_port_gives_giant_pythons_values():
    """Movie, noise variance and /sd factor exactly as GIAnT-Python's (merged as its #175)."""
    theirs = pytest.importorskip("giant_python.numerics.unmixing")
    if not hasattr(theirs, "subtracted_noise_var_80hz"):
        pytest.skip("GIAnT-Python before #175")
    for seed, mean, T in ((1, 4.0, 1600), (2, 0.05, 900), (3, 1.0, 30)):
        act, red, _, _ = _movies(seed, T=T, mean=mean)
        red[:, 8:, :] = np.nan  # imaged in the activity channel alone
        bad = np.zeros(T, bool)
        bad[T // 3:T // 3 + 5] = True
        movie = theirs.preclean_activity_movie_80hz(act, red, ALPHA, bad, HZ)
        var = theirs.subtracted_noise_var_80hz(red, ALPHA, bad, HZ, act_movie=movie)
        ours = redfree.clean(act, red, ALPHA, bad, HZ)
        np.testing.assert_array_equal(act, movie)
        np.testing.assert_array_equal(ours, var)
        assert np.nanmax(ours) > 0
    m = np.array([1.0, 2.0, 0.0, np.nan, 1.0])
    a = np.array([0.1, 9.0, 0.1, 0.1, np.nan])
    np.testing.assert_array_equal(redfree.deflation(m, a), theirs._deflation(m, a))


def test_quantiles_are_numpys():
    x = np.random.default_rng(4).normal(size=(37, 60))
    x[np.random.default_rng(5).random(x.shape) < 0.4] = np.nan
    x[:, 7] = np.nan
    x[1:, 8] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        want = np.nanquantile(x, [0.1, 0.25, 0.5], axis=0)
    np.testing.assert_allclose(redfree._nanquantiles(x, 0.1, 0.25, 0.5), want, rtol=1e-12)


def test_load_registered_cleans_either_channel(tmp_path):
    act, red, _, _ = _movies(6)
    kw = dict(rule="recnegerr", unmix_alpha=ALPHA)
    a = load_registered(*_registered(tmp_path, act, red), channel=0, **kw)
    (tmp_path / "b").mkdir()
    b = load_registered(*_registered(tmp_path / "b", red, act), channel=1, fast_read=True, **kw)
    np.testing.assert_array_equal(a[0], b[0])
    info = {}
    path, adata = _registered(tmp_path, act, red)
    raw = load_registered(path, adata, rule="recnegerr", info=info)[0]
    assert "added_var" not in info and not np.array_equal(raw, a[0], equal_nan=True)
    want = act.copy()
    var = redfree.clean(want, red, ALPHA, a[2], HZ)
    np.testing.assert_array_equal(a[0][~a[2]][:, a[1]], want[~a[2]][:, a[1]])
    np.testing.assert_array_equal(prepare_unit(path, adata, rule="recnegerr", unmix_alpha=ALPHA)["added_var"], var)
    assert prepare_unit(path, adata, rule="recnegerr")["added_var"] is None


def test_one_channel_and_cuts_are_refused(tmp_path):
    act, red, _, _ = _movies(7, T=400)
    path, adata = _registered(tmp_path, act, red, channels=1)
    with pytest.raises(ValueError, match="two channels"):
        load_registered(path, adata, rule="recnegerr", unmix_alpha=ALPHA)
    with pytest.raises(ValueError, match="as recorded"):
        prepare_unit(path, adata, rule="recnegerr", unmix_alpha=ALPHA, cuts=("t.h5", 8))
    with pytest.raises(ValueError, match="differ in shape"):
        redfree.clean(act, red[:-1], ALPHA, np.zeros(len(act), bool), HZ)


@pytest.mark.parametrize("engine", ["tiles", "stream"])
def test_the_command_predicts_from_the_cleaned_movie(tmp_path, engine):
    """The baseline of a movie cleaned beforehand, with the added noise out of /sd, and the attributes; without
    the option the file is as before."""
    from slap2_f0.cli import main

    act, red, _, _ = _movies(8, T=420)
    moco, done = tmp_path / "moco", tmp_path / "done"
    moco.mkdir()
    done.mkdir()
    _registered(moco, act, red)
    cleaned = act.copy()
    var = redfree.clean(cleaned, red, ALPHA, load_registered(*_registered(moco, act, red), rule="recnegerr")[2], HZ)
    _registered(done, cleaned, red)
    ck = _checkpoint(tmp_path)
    common = ["--ckpt", str(ck), "--device", "cpu", "--motion_discards", "recnegerr", "--engine", engine]
    report = tmp_path / "r.jsonl"
    main(["predict-registered", str(moco), "--out", str(tmp_path / "a"), "--unmix_alpha", str(ALPHA), "--report",
          str(report), *common])
    main(["predict-registered", str(done), "--out", str(tmp_path / "b"), *common])
    name = "E1T1DMD1_BASELINE-80Hz.h5"
    with h5py.File(tmp_path / "a" / name) as a, h5py.File(tmp_path / "b" / name) as b:
        assert a.attrs["unmix_alpha"] == ALPHA and b.attrs["unmix_alpha"] == 0
        np.testing.assert_allclose(a["baseline"][()], b["baseline"][()], rtol=2e-3)
        sa, sb = a["sd"][()].astype(float), b["sd"][()].astype(float)
    ok = np.isfinite(sb).all(0) & (sb.mean(0) > 0)
    f = redfree.deflation(np.where(ok, (sb**2).mean(0), np.nan), var.T)
    assert (f[ok] < 1).any()
    np.testing.assert_allclose(sa[:, ok], (sb * f)[:, ok], rtol=4e-3)
    assert json.loads(report.read_text().splitlines()[0])["unmix_alpha"] == ALPHA
    with pytest.raises(SystemExit, match="through_cuts"):
        main(["predict-registered", str(moco), "--out", str(tmp_path / "c"), "--unmix_alpha", "0.2", "--through_cuts",
              *common])


def test_a_noiseless_other_channel_adds_no_noise_and_no_warning():
    """An estimate of zero is an estimate: the warning is for a channel whose noise cannot be measured."""
    sec = np.full((400, 42), 50.0, np.float32)
    act = np.full_like(sec, 10.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        var = redfree.added_variance(act, sec, 0.2, np.ones(400, bool), 80.0)
    assert np.nanmax(var) == 0.0
