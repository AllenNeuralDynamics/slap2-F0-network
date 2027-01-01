"""Likelihoods are minimized at the true mean and variance; the reader pads windows."""

import h5py
import torch
import numpy as np
import torch

from slap2_f0.io import TrialFile
from slap2_f0.losses import beta_nll, student_t_nll


def test_nll_minimum_at_truth():
    torch.manual_seed(0)
    y = 2.0 + 0.5 * torch.randn(200_000)
    w = torch.ones_like(y)
    for f in (lambda m, v: beta_nll(y, m, v, w, beta=0.0), lambda m, v: student_t_nll(y, m, v, w, nu=30.0)):
        best = min(((f(torch.full_like(y, m), torch.full_like(y, v)).item(), m, v)
                    for m in (1.8, 2.0, 2.2) for v in (0.15, 0.25, 0.35)))
        assert best[1:] == (2.0, 0.25)


def _write_trial(fn, T=20, R=6, C=7):
    rng = np.random.default_rng(0)
    movie = rng.poisson(5.0, (1, T, R, C)).astype(np.float32)
    movie[:, :, 0, 0] = np.nan
    with h5py.File(fn, "w") as f:
        f["movie"] = movie
        f["activity"] = np.ones_like(movie)
        f["mean_image"] = np.nanmean(movie, 1)
        f["varfac"] = np.ones((R, C), np.float32)
        valid = np.ones((R, C), np.uint8)
        valid[0, 0] = 0
        f["mask/valid"] = valid
        f["mask/labeled"] = valid
        f["mask/footprint_support"] = np.zeros((R, C), np.uint8)
        disc = np.zeros(T, np.uint8)
        disc[3] = 1
        f["frame/discard"] = disc
        f.attrs["nSources"] = 0


def test_list_trials_skips_other_files(tmp_path):
    from slap2_f0.io import list_trials
    (tmp_path / "s" / "Path1").mkdir(parents=True)
    (tmp_path / "s" / "giant").mkdir(parents=True)
    _write_trial(tmp_path / "s" / "Path1" / "trial_001.h5")
    with h5py.File(tmp_path / "s" / "giant" / "trial_table.h5", "w") as f:  # GIAnT's table, no movie
        f["filename"] = np.zeros(2)
    with h5py.File(tmp_path / "s" / "Path1" / "trial_002.h5", "w") as f:  # a trial file without a movie
        f["x"] = np.zeros(2)
    assert [p.name for p in list_trials(tmp_path)] == ["trial_001.h5"]


def test_read_pads_outside_trial(tmp_path):
    fn = tmp_path / "trial_001.h5"
    _write_trial(fn)
    with TrialFile(fn) as tr:
        p = tr.read(-2, 8, -1, 4, 5, 4)  # starts before the trial, ends past its columns
        assert p.movie.shape == (8, 4, 4)
        assert np.isnan(p.movie[:2]).all()  # before the first frame
        assert np.isnan(p.movie[:, 0]).all()  # row -1
        assert np.isnan(p.movie[:, :, 2:]).all()  # columns 7, 8
        assert np.isnan(p.movie[5]).all()  # frame 3 is discarded
        assert np.isfinite(p.movie[2, 1:, :2]).all()
        assert p.activity[0].sum() == 0 and p.activity[2, 1:, :2].sum() == 6


def test_varfac_relative_to_trial_median(tmp_path):
    """TrialFile.varfac is relative to its median over the valid pixels, and a
    trial saved from it (a simulation) reads back the same."""
    fn = tmp_path / "trial_001.h5"
    _write_trial(fn)
    with h5py.File(fn, "a") as f:
        vf = np.full((6, 7), 0.25, np.float32)
        vf[1, :] = 0.5
        vf[0, 0] = 0.0  # the unimaged pixel
        del f["varfac"]
        f["varfac"] = vf
    with TrialFile(fn) as tr:
        assert tr.varfac_ref == 0.25 and tr.varfac[1, 3] == 2.0 and tr.varfac[3, 3] == 1.0
        p = tr.read(0, 4, 0, 6, 0, 7)
        assert np.allclose(p.varfac, tr.varfac)
        again = tr.varfac.copy()
    with h5py.File(fn, "a") as f:
        f["varfac"][...] = again
    with TrialFile(fn) as tr:
        assert tr.varfac_ref == 1.0 and np.allclose(tr.varfac, again)


def test_silo_baseline_matches_numpy():
    """Moving mean (MATLAB's even-window convention: k/2 before, k/2-1 after)
    then a NaN-aware moving median, on the loss region."""
    from slap2_f0.train import silo_baseline
    rng = np.random.default_rng(3)
    B, T, H, W, k, win = 2, 60, 5, 6, 4, 7
    movie = rng.poisson(10.0, (B, T, H, W)).astype(np.float32)
    movie[0, 20:23, 1, 2] = np.nan
    scale = np.array([2.0, 4.0], np.float32)
    region = (slice(20, 40), slice(1, 4), slice(2, 6))
    got = silo_baseline(torch.from_numpy(movie), torch.from_numpy(scale), region, smooth=k, window=win).numpy()
    m = movie / scale[:, None, None, None]
    ref = np.zeros_like(got)
    for t_out, t in enumerate(range(20, 40)):
        meds = []
        for u in range(t - win // 2, t + win // 2 + 1):
            meds.append(np.nanmean(m[:, u - k // 2: u + k - k // 2, 1:4, 2:6], axis=1))
        ref[:, t_out] = np.nanmedian(np.stack(meds, 1), axis=1)
    assert np.allclose(got, ref, atol=1e-5)


def test_synchronous_frames(tmp_path, monkeypatch):
    """The frames in which many footprints are active at once, with a margin; kept in the shared cache; the windows give
    the whole field no loss there."""
    import h5py

    from slap2_f0 import io
    from slap2_f0.data import WindowConfig, WindowDataset
    from slap2_f0.stats import load_stats
    from test_mixdata import write_trial

    rng = np.random.default_rng(0)
    fn = write_trial(tmp_path / "s" / "Path1" / "trial_001.h5", np.full((20, 24), 40.0))
    with h5py.File(fn, "r+") as f:
        am, sup = np.zeros_like(f["mask/activity"][()]), np.zeros(f["mask/footprint_support"].shape, np.uint8)
        sup[3:12, 2:12] = 1
        am[:, 3:12, 2:12] = rng.random((len(am), 9, 10)) < 0.02  # sources alone
        am[60:63, 3:12, 2:8] = 1  # most of them together
        f["mask/activity"][...], f["mask/footprint_support"][...] = am, sup
    monkeypatch.setenv("SLAP2_F0_CACHE", str(tmp_path / "cache"))
    with io.TrialFile(fn) as tr:
        on = tr.synchronous()
    assert np.flatnonzero(on).tolist() == list(range(60 - io.SYNC_MARGIN, 63 + io.SYNC_MARGIN))
    assert len(list((tmp_path / "cache" / "synchrony").glob("*.npy"))) == 1
    with io.TrialFile(fn) as tr:
        np.testing.assert_array_equal(tr.synchronous(), on)
    kw = dict(out_frames=48, out_px=8, t_reach=8, s_reach=2, edge_frac=0.0, activity_mask=True)
    st = load_stats([fn])
    a, b = (WindowDataset([fn], WindowConfig(**kw, mask_synchrony=m), st, length=20, seed=0) for m in (False, True))
    some = 0
    for i in range(20):
        wa, wb = a[i]["weight"].numpy(), b[i]["weight"].numpy()
        gone = (wa > 0).any((1, 2)) & ~(wb > 0).any((1, 2))
        some += gone.sum()
        np.testing.assert_array_equal(wa[~gone], wb[~gone])
        assert gone.sum() <= on.sum()
    assert some > 0
