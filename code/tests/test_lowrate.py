"""Past and future branches on blocks of frames (``ModelConfig.arm_rate``): blind spot, block means, predictors."""

from dataclasses import asdict, replace

import numpy as np
import pytest
import torch

from slap2_f0 import lowrate
from slap2_f0.io import TrialFile
from slap2_f0.model import ModelConfig, SlabBlindSpotNet
from slap2_f0.predict import predict_trial, valid_index
from slap2_f0.stats import load_stats
from test_sparse import _masked_model, _run, trial  # noqa: F401
from test_stream import _active, _synth_maps

K = 4


def _net(gap=8, k=K):
    torch.manual_seed(0)
    cfg = ModelConfig(gap=gap, width=8, temporal_dilations=[1, 1, 2], spatial_dilations=[1, 2, 1], window_reach=6, arm_rate=k)
    m = SlabBlindSpotNet(cfg).double()
    for h in (m.head_mu, m.head_mix, m.head_var):
        torch.nn.init.normal_(h.weight, std=0.5)
    for b in m.modules():
        if hasattr(b, "alpha"):
            b.alpha.data.fill_(0.5)
    return m


@pytest.mark.parametrize("gap, k", [(8, 2), (8, 4), (5, 4), (3, 2)])
def test_blind_spot_in_frames(gap, k):
    """No output reads a frame within ``gap`` frames of it, and its branches come as close as the blocks allow."""
    m = _net(gap, k)
    T, seen_by = 100, {"all": [], "branches": []}
    for t in range(48, 48 + k):
        x = torch.randn(1, 5, T, 6, 6, dtype=torch.float64)
        x[:, 1], x[:, 2] = 1, x[:, 2].abs() + 1
        x.requires_grad_(True)
        p = m.parts(x)
        for what, outs in (("all", m(x)), ("branches", (p["hp"][:, 0], p["hf"][:, 0]))):
            for out in outs:
                g, = torch.autograd.grad(out[0, t, 3, 3], x, retain_graph=True)
                seen = torch.nonzero(g[0, 0].abs().sum((1, 2)))[:, 0]
                seen_by[what].append(int((seen - t).abs().min()))
    assert min(seen_by["all"]) == gap + 1
    assert min(seen_by["branches"]) == k * m.cfg.arm_gap - k // 2 + 1 > gap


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
    x = torch.from_numpy(np.stack([np.nan_to_num(movie), np.isfinite(movie), np.ones_like(movie)]))[None].float()
    b = lowrate.block_inputs(x, K)
    assert b.shape == (1, 3, 6, 3, 4) and b[0, 0, 1, 0, 0] == b[0, 1, 1, 0, 0] == 0 and b[0, 1].sum() == 6 * 12 - 1
    np.testing.assert_allclose(b[0, 0, 2, 1, 1], np.nanmean(movie[8:12, 1, 1]), rtol=1e-6)
    np.testing.assert_allclose(b[0, 0, 5], movie[20:].mean(0), rtol=1e-6)
    ramp = torch.arange(6)[:, None] * K + (K - 1) / 2  # the blocks' centres
    got = lowrate.interpolate(ramp, 0, 0, 24, K, 6, dim=0)[:, 0]
    np.testing.assert_allclose(got, np.clip(np.arange(24), 1.5, 21.5), rtol=1e-6)
    assert lowrate.blocks_for(7, 12, K, 6) == (1, 4)
    np.testing.assert_allclose(lowrate.interpolate(ramp[1:4], 1, 7, 12, K, 6, dim=0)[:, 0], got[7:12])


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("kind, change", [("box", {}), ("s8", {}), ("s8", {"hp_full_res_blocks": 0}),
                                          ("s8", {"hp_full_res_blocks": 0, "arm_rate": 1}), ("s8", {"arm_rate": 2}),
                                          ("fit", {"arm_rate": 2})])
def test_predictors_agree(trial, kind, change, sparse):  # noqa: F811
    """The stream engine on the whole trial gives the training windows' values (predict_trial), also with all of the
    half-plane branches at half resolution."""
    base, wcfg = _masked_model(kind)
    cfg = ModelConfig(**{**asdict(base.cfg), "arm_rate": K, "window_reach": 5, **change})
    model, _ = _active(cfg)
    wcfg = replace(wcfg, t_reach=cfg.window_frames, s_reach=cfg.spatial_reach)
    mu_a, var_a = _run(trial, model, wcfg, reference=True)
    assert np.std(mu_a / mu_a.mean(0)) > 1e-3
    if cfg.arm_rate > 1 and not sparse:
        with pytest.raises(ValueError, match="arm_rate"):
            _run(trial, model, wcfg, sparse=False)
        return
    mu_b, var_b, _ = _run(trial, model, wcfg, sparse=sparse, chunk=7)
    assert mu_b.shape == mu_a.shape
    tol = 1e-4 if kind == "fit" else 3e-5
    np.testing.assert_allclose(mu_b, mu_a, rtol=tol, atol=tol)
    np.testing.assert_allclose(var_b, var_a, rtol=tol, atol=tol)


def test_tiles_start_on_the_trials_blocks(trial):  # noqa: F811
    """The baselines do not depend on the tiles' length, odd ones included, nor on tiles split for memory."""
    base, wcfg = _masked_model("s8")
    cfg = ModelConfig(**{**asdict(base.cfg), "arm_rate": K, "window_reach": 5})
    model, _ = _active(cfg)
    wcfg = replace(wcfg, t_reach=cfg.window_frames, s_reach=cfg.spatial_reach)
    st, maps = load_stats([trial])[str(trial)], _synth_maps(40, 58)
    forward = model.forward

    def short(x, *a, **kw):  # tiles of more than 40 output frames do not fit
        if x.shape[2] > 40 + 2 * wcfg.t_reach:
            raise torch.OutOfMemoryError("out of memory")
        return forward(x, *a, **kw)
    with TrialFile(trial) as tr:
        rows, cols = valid_index(tr)
        run = lambda n: predict_trial(model, wcfg, tr, st, torch.device("cpu"), out_frames=n, rows=rows, cols=cols,  # noqa: E731
                                      maps=maps)[0]
        whole = run(80)
        np.testing.assert_allclose(run(23), whole, rtol=1e-5)
        model.forward = short
        np.testing.assert_allclose(run(70), whole, rtol=1e-5)
        with pytest.raises(ValueError, match="multiple of arm_rate"):
            predict_trial(model, replace(wcfg, t_reach=wcfg.t_reach + 1), tr, st, torch.device("cpu"), out_frames=40,
                          rows=rows, cols=cols, maps=maps)
