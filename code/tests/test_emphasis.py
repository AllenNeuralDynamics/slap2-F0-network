"""What training emphasizes: frames at motion steps, false-source places, errors that many voxels share; and a warm
start without the first half-plane blocks."""

from dataclasses import asdict, replace

import numpy as np
import pytest
import torch

from slap2_f0 import gfpinject as gi
from slap2_f0 import train as tn
from slap2_f0.data import WindowConfig, frame_emphasis
from slap2_f0.io import motion_steps
from slap2_f0.model import ModelConfig, SlabBlindSpotNet
from test_gfpinject import MODEL, N_FRAMES, SESSION, write_field


def test_motion_steps_and_their_weight():
    r = np.zeros(20)
    r[8:] = 0.6  # a step into frame 8
    r[15] = np.nan
    s = motion_steps(r, np.zeros(20))
    np.testing.assert_allclose(s[6:12], [0, 0.6, 0.6, 0.6, 0.6, 0], atol=1e-6)
    assert np.isfinite(s).all() and s[13:].max() == 0
    w = frame_emphasis(s, -2, 12, 2.0)  # frames -2..9
    np.testing.assert_allclose(w, [1] * 9 + [1 + 2 * 0.75] * 3, rtol=1e-6)
    assert (frame_emphasis(s * 10, 0, 20, 2.0).max(), frame_emphasis(s, 0, 20, 0.0).max()) == (5.0, 1.0)


def test_pooled_loss():
    """Photon noise alone gives 1 at every size, an error shared by n voxels adds n x its share, windows of other
    kinds do not count, and the minimum is the mean."""
    rng = torch.Generator().manual_seed(0)
    T, P, mean = 64, 24, 9.0
    b = {"scale": torch.ones(2), "gain": torch.ones(2), "mean_image": torch.full((2, P, P), mean - 1.0),
         "weight": torch.ones(2, T, P, P)}  # _ref_var = gain x mean + 1 = mean
    b["target"] = torch.poisson(torch.full((2, T, P, P), mean), generator=rng)
    region, sizes = (slice(0, T), slice(0, P), slice(0, P)), [(1, 24), (8, 3), (1, 1)]
    use, first = torch.ones(3, 2, dtype=torch.bool), torch.tensor([[True, False]] * 3)
    flat = torch.full((2, T, P, P), mean)
    for v in tn._pooled_losses(sizes, b, flat, region, use):
        assert abs(float(v) - 1) < 0.2
    got = tn._pooled_losses(sizes, b, flat + 0.3, region, use)
    for (t, p), v in zip(sizes, got):
        assert float(v) == pytest.approx(1 + t * p * p * 0.3 ** 2 / mean, rel=0.15)
    b["target"][1] += 100
    assert abs(float(tn._pooled_losses(sizes, b, flat, region, first)[0]) - 1) < 0.3
    b["weight"][0, :, :, 12:] = 0  # half the block without data
    assert abs(float(tn._pooled_losses(sizes, b, flat, region, first)[0]) - 1) < 0.4
    assert tn.parse_pooled("1x48=0.02, 8x3=0.2") == [((1, 48), 0.02), ((8, 3), 0.2)] and tn.parse_pooled("") == []
    for bad in ("48=1", "1x48", "0x3=1", "1x3=-1"):
        with pytest.raises(SystemExit):
            tn.parse_pooled(bad)


def test_pooled_blocks_with_photon_noise_are_blind_to_each_other():
    """The blocks that count for targets with photon noise: no output of one reads another voxel of it, nor one within
    the noise's reach. Larger ones could be cancelled by copying the noise, and count for noise-free targets only."""
    torch.manual_seed(0)
    cfg = ModelConfig(width=4, gap=8, temporal_dilations=[1, 2], spatial_dilations=[1, 1], window_reach=4, box_radius=4,
                      hp_width=3, hp_temporal_dilations=[1, 2], hp_spatial_dilations=[1, 1], hp_full_res_blocks=0,
                      arm_rate=2, pool_scales=[8, 0])
    assert tn.pooled_kinds((4, 3), cfg) == ("virtual", "gfpinj", "gfp")
    for size in ((1, 4), (1, 48), (5, 3), (8, 3)):
        assert tn.pooled_kinds(size, cfg) == ("virtual",)
    net = SlabBlindSpotNet(cfg).double()
    for p in net.parameters():
        torch.nn.init.normal_(p, std=0.3)
    x = torch.randn(1, 5, 60, 24, 24, dtype=torch.float64)
    x[:, 1], x[:, 2] = 1, x[:, 2].abs() + 1
    x.requires_grad_()
    mu = net(x)[0]
    t, c, m, n = 30, 12, tn.NOISE_FRAMES, tn.NOISE_PX  # the block's first voxel: the block and the noise's reach after it
    g = torch.autograd.grad(mu[0, t, c, c], x)[0][0, 0]
    assert g[t - 3 - m:t + 4 + m, c - 2 - n:c + 3 + n, c - 2 - n:c + 3 + n].abs().max() == 0
    assert g[t, c, c + 5:].abs().max() > 0  # but other pixels of its own frame, beyond the box


def test_warm_start_without_half_plane_blocks():
    """Where the skipped blocks did nothing the outputs are the same; every other weight is the checkpoint's."""
    torch.manual_seed(0)
    cfg = ModelConfig(width=6, gap=2, temporal_dilations=[1, 2], spatial_dilations=[1, 1], window_reach=5, box_radius=1,
                      hp_width=4, hp_temporal_dilations=[1, 1, 2], hp_spatial_dilations=[1, 1, 1], hp_full_res_blocks=2,
                      stats_width=5, branch_mlp=1)
    src = SlabBlindSpotNet(cfg).eval()
    for n, p in src.named_parameters():
        torch.nn.init.normal_(p, std=0.2)
    for br in src.hp_views if src.hp_views is not None else [src.hp]:
        for i, blk in enumerate(br.full):
            blk.alpha.data.zero_()
            for m in blk.mlp:
                m.alpha.data.zero_()
            br.mod.layers[i].weight.data.zero_(), br.mod.layers[i].bias.data.zero_()
    new = SlabBlindSpotNet(replace(cfg, hp_temporal_dilations=[2], hp_spatial_dilations=[1], hp_full_res_blocks=0)).eval()
    state = tn.skip_half_plane_blocks(src.state_dict(), cfg, 2)
    print(tn.load_compatible(new, state, asdict(cfg)))
    x = torch.randn(1, 5, 30, 12, 12)
    x[:, 1], x[:, 2] = 1, x[:, 2].abs() + 1
    st = torch.randn(1, cfg.stats_inputs, 12, 12)
    with torch.no_grad():
        for a, b in zip(src(x, stats=st), new(x, stats=st)):
            torch.testing.assert_close(a, b)
    with pytest.raises(SystemExit, match="full-resolution"):
        tn.skip_half_plane_blocks(src.state_dict(), cfg, 3)


def test_windows_near_false_sources(tmp_path):
    """With spots the trials' boxes lie around them and the loss weighs more near them, at the same movies."""
    fl, _ = write_field(tmp_path / SESSION / "orig")
    cfg = WindowConfig(out_frames=32, out_px=8, t_reach=20, s_reach=4, edge_frac=0.0)
    kw = dict(length=8, seed=0, per_trial=2, rule="recnegerr", flip="none", cache=str(tmp_path / "cache"))
    inj = gi.InjectConfig(edge_px=1.0, label_factor=1.0)
    assert gi.parse_spots("847:1=9/10,3/4.5;x_y:2=1/2")[("847", 1)].tolist() == [[9, 10], [3, 4.5]]
    for bad in ("847=1/2", "847:1=1", "847:a=1/2"):
        with pytest.raises(ValueError, match="gfpinj_spots"):
            gi.parse_spots(bad)
    spots = gi.parse_spots(f"{SESSION}:1=9/10;other:1=1/1")
    ds = gi.GFPInjectDataset([fl], cfg, inj, spots=spots, spot_frac=1.0, spot_weight=5.0, **kw)
    assert ds._spots_of(0).tolist() == [[9, 10]]
    seen = 0
    for i in range(8):
        w = ds[i]["weight"]
        assert set(np.unique(w)) <= {0.0, 1.0, 5.0}
        seen += int((w == 5).any())
        near = (w == 5).any(0)
        if near.any():
            r, c = np.nonzero(near.numpy())
            assert np.ptp(r) <= 8 and np.ptp(c) <= 8
    assert seen
    plain = gi.GFPInjectDataset([fl], cfg, inj, **kw)
    off = gi.GFPInjectDataset([fl], cfg, inj, spots=spots, spot_frac=0.0, spot_weight=1.0, **kw)
    assert set(np.unique(plain[0]["weight"])) <= {0.0, 1.0} and off[0]["weight"].max() == 1
    steps = gi.GFPInjectDataset([fl], replace(cfg, step_weight=3.0), inj, **kw)
    a, b = plain[1]["weight"], steps[1]["weight"]
    assert torch.equal(a > 0, b > 0) and (b >= a).all() and len(steps._trial(0)[0]["steps"]) == N_FRAMES


def test_training_with_every_emphasis(tmp_path, capsys):
    from slap2_f0.cli import main

    root = tmp_path / "reg" / SESSION / "motion_correction"
    write_field(root, stem="E1T4DMD1", seed=0)
    write_field(root, stem="E1T5DMD1", seed=1)
    reg = str(tmp_path / "reg")
    size = MODEL + ["--box_radius", "1", "--hp_width", "3"]
    data = ["--shares", "gfpinj=1", "--gfpinj_root", reg, "--gfpinj_holdout", "5"]
    main(["train", reg, "--out", str(tmp_path / "a"), "--hp_temporal_dilations", "1,1,1", "--hp_spatial_dilations",
          "1,1,1"] + data + size)
    capsys.readouterr()
    main(["train", reg, "--out", str(tmp_path / "b"), "--init", str(tmp_path / "a" / "best.pt"), "--init_skip_hp", "2",
          "--hp_temporal_dilations", "1", "--hp_spatial_dilations", "1", "--hp_full_res_blocks", "0", "--arm_rate", "2",
          "--step_weight", "2", "--pooled_loss", "1x1=0.1", "--gfpinj_spots", f"{SESSION}:1=9/10"] + data + size)
    log = capsys.readouterr().out
    assert "first 2 blocks" in log and "pooled gfpinj" in log and "1 spots of 1 session paths" in log
    ck = torch.load(tmp_path / "b" / "last.pt", map_location="cpu", weights_only=True)
    assert ck["config"]["arm_rate"] == 2 and ck["indicator"]["gap"] == 2
    old = torch.load(tmp_path / "a" / "best.pt", map_location="cpu", weights_only=True)
    del old["config"]["hp_temporal_dilations"]  # as checkpoints from before the half-plane branches
    torch.save(old, tmp_path / "old.pt")
    main(["train", reg, "--out", str(tmp_path / "f"), "--init", str(tmp_path / "old.pt"), "--hp_temporal_dilations",
          "1,1,1", "--hp_spatial_dilations", "1,1,1"] + data + size)
    with pytest.raises(SystemExit, match="within the blind spot"):
        main(["train", reg, "--out", str(tmp_path / "d"), "--pooled_loss", "1x8=0.1"] + data + size)
    with pytest.raises(SystemExit, match="no training field"):  # also with sessions by their trials
        main(["train", reg, "--out", str(tmp_path / "e"), "--gfpinj_spots", "other:1=1/1", "--session_shares", "trials"]
             + data + size)
    with pytest.raises(SystemExit, match="no training field"):
        main(["train", reg, "--out", str(tmp_path / "c"), "--gfpinj_spots", "other:1=1/1"] + data + size)
