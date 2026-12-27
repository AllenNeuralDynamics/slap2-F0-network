"""The network on blocks of frames (``ModelConfig.rate``): blind spot, block means, the predictors."""

from dataclasses import asdict, replace

import numpy as np
import pytest
import torch

from slap2_f0 import lowrate
from slap2_f0.checkpoints import indicator_of
from slap2_f0.model import ModelConfig, SlabBlindSpotNet
from test_sparse import _masked_model, _run, trial  # noqa: F401
from test_stream import _active

K = 4


def _net(gap=3):
    torch.manual_seed(0)
    cfg = ModelConfig(gap=gap, width=8, temporal_dilations=[1, 1, 2], spatial_dilations=[1, 2, 1], window_reach=6, rate=K)
    m = SlabBlindSpotNet(cfg).double()
    for h in (m.head_mu, m.head_mix, m.head_var):
        torch.nn.init.normal_(h.weight, std=0.5)
    for b in m.modules():
        if hasattr(b, "alpha"):
            b.alpha.data.fill_(0.5)
    return m


@pytest.mark.parametrize("gap", [2, 3])
def test_blind_spot_in_frames(gap):
    """No output frame reads a frame within hidden_frames; at some phase the next one is read."""
    m = _net(gap)
    T, hidden, nearest = 96, lowrate.hidden_frames(gap, K), []
    for t in range(44, 44 + K):
        x = torch.randn(1, 5, T, 6, 6, dtype=torch.float64)
        x[:, 1], x[:, 2] = 1, x[:, 2].abs() + 1
        x.requires_grad_(True)
        for out in m(x):
            g, = torch.autograd.grad(out[0, t, 3, 3], x, retain_graph=True)
            seen = torch.nonzero(g[0, 0].abs().sum((1, 2)))[:, 0]
            assert (seen - t).abs().min() > hidden
            nearest.append(int((seen - t).abs().min()))
    assert min(nearest) == hidden + 1
    assert lowrate.hidden_frames(3, 4) == 10 and lowrate.hidden_frames(8, 1) == 8


def test_region_matches_the_full_output():
    m = _net().eval()
    x = torch.randn(2, 5, 90, 6, 8, dtype=torch.float64)
    x[:, 1], x[:, 2] = (x[:, 1] > -1).double(), x[:, 2].abs() + 1
    region = (slice(37, 58), slice(1, 5), slice(2, 7))
    full, part = m(x), m(x, region=region, aux=True)
    for a, b in zip(full, part):
        assert torch.allclose(a[(slice(None),) + region], b)
    assert part[2]["window_mean"].shape == part[0].shape


def test_blocks_and_interpolation():
    rng = np.random.default_rng(0)
    movie = rng.normal(5, 1, (22, 3, 4)).astype(np.float32)
    movie[4:8, 0, 0] = np.nan  # a block without data
    movie[9, 1, 1] = np.nan
    low = lowrate.block_movie(movie, K)
    assert low.shape == (8, 3, 4) and np.isnan(low[[0, -1]]).all() and np.isnan(low[2, 0, 0])
    np.testing.assert_allclose(low[3, 1, 1], np.nanmean(movie[8:12, 1, 1]), rtol=1e-6)
    np.testing.assert_allclose(low[6], movie[20:].mean(0), rtol=1e-6)
    x = torch.from_numpy(np.stack([np.nan_to_num(movie), np.isfinite(movie), np.ones_like(movie)]))[None].float()
    b = lowrate.block_inputs(x, K)
    np.testing.assert_allclose(b[0, 0].numpy(), np.nan_to_num(low[1:-1]), rtol=1e-6)
    assert (b[0, 1].numpy() == np.isfinite(low[1:-1])).all()
    ramp = (np.arange(6) * K + (K - 1) / 2)[:, None].astype(np.float32)  # the blocks' centres
    got = lowrate.interpolate_np(ramp, 0, 24, K)[:, 0]
    np.testing.assert_allclose(got, np.clip(np.arange(24), 1.5, 21.5), rtol=1e-6)
    np.testing.assert_allclose(lowrate.interpolate(torch.from_numpy(ramp[1:4]), 1, 7, 12, K, 6, dim=0)[:, 0], got[7:12])


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("kind", ["box", "s8"])
def test_predictors_agree(trial, kind, sparse):  # noqa: F811
    """The stream engine on the whole trial gives the training windows' values (predict_trial)."""
    base, wcfg = _masked_model(kind)
    cfg = ModelConfig(**{**asdict(base.cfg), "rate": K, "gap": 3, "window_reach": 5})
    model, _ = _active(cfg)
    wcfg = replace(wcfg, t_reach=cfg.window_frames, s_reach=cfg.spatial_reach)
    mu_a, var_a = _run(trial, model, wcfg, reference=True)
    assert np.std(mu_a / mu_a.mean(0)) > 1e-3
    mu_b, var_b, _ = _run(trial, model, wcfg, sparse=sparse, chunk=7)
    assert mu_b.shape == mu_a.shape
    np.testing.assert_allclose(mu_b, mu_a, rtol=3e-5, atol=3e-5)
    np.testing.assert_allclose(var_b, var_a, rtol=3e-5, atol=3e-5)


def test_the_record_gives_full_rate_frames():
    assert indicator_of({"config": {"gap": 3, "rate": 4}})["gap"] == 10
    assert indicator_of({"config": {"gap": 8}})["gap"] == 8
