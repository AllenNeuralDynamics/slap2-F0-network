"""The statistics encoder: its input, the identity at the start (exact warm start), the blind spot with the
context in use, and the region output."""

import pytest
import torch

from slap2_f0.model import (N_STATS, STATS_REACH, ModelConfig, Modulation, SlabBlindSpotNet, StatsEncoder,
                            make_stats)
from slap2_f0.train import load_compatible

KW = dict(gap=2, width=6, temporal_dilations=[1, 2, 4], spatial_dilations=[1, 2, 1], window_reach=6, full_res_blocks=1,
          fuse_blocks=2, branch_mlp=1, pointwise_init="zero_out")
BOX = dict(box_radius=2, hp_width=4, hp_temporal_dilations=[1, 2, 1], hp_spatial_dilations=[1, 1, 2],
           hp_full_res_blocks=1, pool_scales=[3, 0])


def activate(model, stats=True):
    """Every zero-started part away from zero, so that each path carries signal."""
    for m in model.modules():
        if type(m).__name__ in ("CausalBlock", "HalfPlaneBlock", "PointwiseBlock"):
            m.alpha.data.fill_(0.5)
        if type(m).__name__ == "PointwiseBlock":
            torch.nn.init.normal_(m.w2.weight, std=0.3)
        if stats and isinstance(m, Modulation):
            for layer in m.layers:
                torch.nn.init.normal_(layer.weight, std=0.3)
                torch.nn.init.normal_(layer.bias, std=0.3)
    for head in (model.head_mu, model.head_mix, model.head_var):
        torch.nn.init.normal_(head.weight, std=0.3)
    torch.nn.init.normal_(model.fuse[0].weight, std=0.3)


def inputs(T=30, H=15, W=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(1, 5, T, H, W, dtype=torch.float64, generator=g)
    x[:, 1] = (torch.rand(1, T, H, W, generator=g) > 0.1).double()
    x[:, 0] = x[:, 0] * x[:, 1]
    x[:, 2] = x[:, 2].abs() + 1
    stats = torch.randn(1, N_STATS, H, W, dtype=torch.float64, generator=g)
    return x, stats


def test_make_stats():
    mean = torch.tensor([[[10.0, 20.0, float("nan")], [5.0, 0.0, 40.0]]])
    slow = torch.tensor([[[0.0, 3.0, 1.0], [float("nan"), 1.0, -0.5]]])
    fast = torch.zeros(1, 2, 3)
    skew = torch.full((1, 2, 3), float("nan"))
    var_ph = torch.tensor([[[20.0, 80.0, 1.0], [10.0, 3.0, float("nan")]]])
    s = make_stats(mean, torch.tensor([10.0]), torch.tensor([2.0]), slow, fast, skew, var_ph)
    assert s.shape == (1, N_STATS, 2, 3) and torch.isfinite(s).all()
    # slow: asinh where the pixel and the map exist, with its flag
    assert torch.allclose(s[0, 0], torch.asinh(torch.tensor([[0.0, 3.0, 0.0], [0.0, 1.0, -0.5]])))
    assert s[0, 5].tolist() == [[1, 1, 0], [0, 1, 1]] and s[0, 6].tolist() == [[1, 1, 0], [1, 1, 1]]
    assert s[0, 2].abs().sum() == 0 and s[0, 7].sum() == 0  # no skewness anywhere
    # the photon variance against gain x mean image: 1, 2, -, 1, - (no mean), - (no map)
    assert torch.allclose(s[0, 3], torch.log(torch.tensor([[1.0, 2.0, 1.0], [1.0, 1.0, 1.0]])))
    assert s[0, 8].tolist() == [[1, 1, 0], [1, 0, 0]]
    # the mean image in scale units; a pixel with a mean of 0 is inside, at the clamp
    assert torch.allclose(s[0, 4, 0, :2], torch.log(torch.tensor([1.0, 2.0]))) and s[0, 4, 1, 1] == -7
    assert s[0, 9].tolist() == [[1, 1, 0], [1, 1, 1]] and s[0, 4, 0, 2] == 0
    assert make_stats(mean, torch.tensor([10.0]), torch.tensor([2.0]), 1e6 * slow, fast, skew, var_ph)[0, 0].max() == 8


def test_encoder_and_modulation_start():
    enc = StatsEncoder(N_STATS, 8)
    ctx = enc(torch.randn(2, N_STATS, 9, 11))  # odd sizes
    assert ctx.shape == (2, 8, 9, 11)
    mod = Modulation(8, 5, 3)
    h = torch.randn(2, 5, 4, 9, 11)
    assert torch.equal(mod(1, h.clone().requires_grad_(True), ctx), h)  # the identity at the start
    with torch.no_grad():
        assert torch.equal(mod(2, h.clone(), ctx), h)


@pytest.mark.parametrize("box", [False, True])
def test_warm_start_is_exact_and_the_context_is_used(box):
    """A model without the encoder warm-starts one with it exactly, whatever the maps say; once the modulation
    and the fusion's new columns leave zero, the maps change the output; the region output matches the full
    one."""
    torch.manual_seed(3)
    kw = dict(KW, **(BOX if box else {}))
    old = SlabBlindSpotNet(ModelConfig(**kw)).double().eval()
    activate(old)
    new = SlabBlindSpotNet(ModelConfig(**kw, stats_width=8)).double().eval()
    msg = load_compatible(new, old.state_dict(), old.cfg)
    assert "fuse.0.weight" in msg and "new" in msg
    x, stats = inputs()
    a, b = old(x), new(x, stats=stats)
    assert torch.allclose(a[0], b[0], atol=1e-12) and torch.allclose(a[1], b[1], atol=1e-12)
    assert torch.equal(old(x, stats=stats)[0], a[0])  # a model without the encoder ignores the maps
    with pytest.raises(ValueError, match="pass stats"):
        new(x)
    # in training mode (checkpointed blocks) too
    new.train()
    c = new(x.clone().requires_grad_(True), stats=stats)
    assert torch.allclose(a[0], c[0], atol=1e-12)
    new.eval()
    activate(new)
    other = inputs(seed=1)[1]
    m1, m2 = new(x, stats=stats), new(x, stats=other)
    assert (m1[0] - m2[0]).abs().max() > 1e-3 and (m1[1] - m2[1]).abs().max() > 1e-6
    region = (slice(8, 20), slice(3, 11), slice(2, 12))
    mu_r, var_r = new(x, region=region, stats=stats)
    sel = (slice(None),) + region
    assert torch.allclose(m1[0][sel], mu_r, atol=1e-10) and torch.allclose(m1[1][sel], var_r, atol=1e-10)
    # training mode gives the same numbers, and gradients reach the encoder and every modulation layer
    new.train()
    xg = x.clone().requires_grad_(True)
    mu_t, var_t = new(xg, region=region, stats=stats)
    assert torch.allclose(mu_t, mu_r, atol=1e-10)
    (mu_t.sum() + var_t.sum()).backward()
    assert new.stats.inp.weight.grad.abs().sum() > 0
    for name, m in new.named_modules():
        if isinstance(m, Modulation):
            for layer in m.layers:
                assert layer.weight.grad is not None and layer.weight.grad.abs().sum() > 0, name


@pytest.mark.parametrize("which", [0, 1])  # mu, var
@pytest.mark.parametrize("box", [False, True])
def test_blind_spot_with_the_context(box, which):
    """With the encoder in use nothing inside the gap (and the box) reaches the output, and the output reads
    the maps."""
    torch.manual_seed(5)
    kw = dict(KW, **(BOX if box else {}))
    model = SlabBlindSpotNet(ModelConfig(**kw, stats_width=8)).double().eval()
    activate(model)
    x, stats = inputs(T=36, H=17, W=18)
    x.requires_grad_(True)
    stats.requires_grad_(True)
    t0, r0, c0 = 18, 8, 9
    model(x, stats=stats)[which][0, t0, r0, c0].backward()
    g = x.grad[0, :2].abs().sum(0)  # (T, H, W): the movie and its validity
    gap = model.cfg.gap
    if box:
        rho = model.cfg.box_radius
        assert torch.count_nonzero(g[t0 - gap: t0 + gap + 1, r0 - rho: r0 + rho + 1, c0 - rho: c0 + rho + 1]) == 0
        assert g[t0, r0 + rho + 1, c0] > 0
    else:
        assert torch.count_nonzero(g[t0 - gap: t0 + gap + 1]) == 0
    assert g[t0 - gap - 1, r0, c0] > 0 and g[t0 + gap + 1, r0, c0] > 0
    gs = stats.grad[0].abs().sum(0)  # the maps: the pixel's own and its neighbours' within the encoder's reach
    assert gs[r0, c0] > 0 and gs[r0, c0 + 3] > 0


@pytest.mark.parametrize("box", [False, True])
def test_window_halo_covers_the_encoder(box):
    """The spatial reach includes the encoder's: an output computed from a window that carries exactly that
    halo equals the one from a larger window, so it does not depend on the window's border; the maps' influence
    spreads beyond the encoder's own reach (the branches mix the modulated features), up to the halo."""
    torch.manual_seed(21)
    # no pooling over the whole window; in the box model the slab branches reach further than the half-planes
    # (as in the trained models: the half-planes' stated reach is a pixel short at some rows of their
    # half-resolution path, which only shows when it sets the halo)
    kw = dict(KW, **(dict(BOX, pool_scales=[3], spatial_dilations=[1, 2, 4]) if box else {}))
    cfg = ModelConfig(**kw, stats_width=8)
    R = cfg.spatial_reach
    old_cfg = ModelConfig(**kw)
    # the encoder's reach, as whole half-resolution cells: 3 px -> 4
    assert cfg.stats_halo == 4 and R == old_cfg.spatial_reach + 4 and old_cfg.stats_halo == 0
    assert ModelConfig(**dict(kw, downsample=1, box_radius=-1), stats_width=8).stats_halo == STATS_REACH
    assert ModelConfig(**dict(kw, downsample=4), stats_width=8).stats_halo == 4
    model = SlabBlindSpotNet(cfg).double().eval()
    activate(model)
    x, stats = inputs(T=24, H=2 * R + 20, W=2 * R + 22)
    region = (slice(8, 16), slice(R + 4, R + 12), slice(R + 6, R + 14))  # even corners: the half-resolution grids
    wide = model(x, region=region, stats=stats)
    crop = (slice(None), slice(None), slice(None), slice(4, 2 * R + 12), slice(6, 2 * R + 14))
    inner = (region[0], slice(R, R + 8), slice(R, R + 8))
    tight = model(x[crop], region=inner, stats=stats[crop[:2] + crop[3:]])
    assert torch.allclose(wide[0], tight[0], atol=1e-10) and torch.allclose(wide[1], tight[1], atol=1e-10)
    # which maps an output reads: beyond the encoder's own reach, within the halo
    sg = stats.clone().requires_grad_(True)
    r0, c0 = R + 8, R + 10
    model(x, stats=sg)[0][0, 12, r0, c0].backward()
    g = sg.grad[0].abs().sum(0)
    rows = torch.nonzero(g.sum(1)).flatten()
    cols = torch.nonzero(g.sum(0)).flatten()
    far = max(r0 - int(rows[0]), int(rows[-1]) - r0, c0 - int(cols[0]), int(cols[-1]) - c0)
    assert STATS_REACH < far <= R
    # a checkpoint without the encoder gives the same outputs in the wider window around the same pixels: the
    # half-resolution cells group the same pixels (the halo grew by whole cells)
    old = SlabBlindSpotNet(old_cfg).double().eval()
    activate(old, stats=False)
    new = SlabBlindSpotNet(cfg).double().eval()
    load_compatible(new, old.state_dict(), old_cfg)
    Ro = old_cfg.spatial_reach
    r1, c1 = R + 4, R + 6  # the region's corner in the large window
    small = (slice(None), slice(None), slice(None), slice(r1 - Ro, r1 + 8 + Ro), slice(c1 - Ro, c1 + 8 + Ro))
    a = old(x[small], region=(region[0], slice(Ro, Ro + 8), slice(Ro, Ro + 8)))
    b = new(x[crop], region=inner, stats=stats[crop[:2] + crop[3:]])
    tol = 1e-5 if box else 1e-10  # the pooled features are computed in single precision
    assert torch.allclose(a[0], b[0], atol=tol) and torch.allclose(a[1], b[1], atol=tol)


def test_training_with_the_encoder(tmp_path, capsys):
    """A run with the statistics encoder on kinds with the maps; a checkpoint without the encoder starts one
    with it at the same validation scores; without the maps the encoder is refused; the probe runs with it."""
    import csv

    from slap2_f0.cli import main
    from test_mixdata import MODEL, SESSIONS, make_data

    data, reg, lays, gfp = make_data(tmp_path)
    run = ["--shares", "real=0.5,virtual=0.25,gfp=0.25", "--regstats", str(reg), "--layouts", str(lays),
           "--gfp_root", str(gfp), "--val_sessions", SESSIONS[3], "--val_every", "2", "--fuse_blocks", "2",
           "--branch_mlp", "1"] + MODEL
    main(["train", str(data), "--out", str(tmp_path / "plain"), "--steps", "2"] + run)
    capsys.readouterr()
    main(["train", str(data), "--out", str(tmp_path / "enc"), "--steps", "2", "--stats_width", "8", "--init",
          str(tmp_path / "plain" / "last.pt")] + run)
    log = capsys.readouterr().out
    assert "1 widened (fuse.0.weight)" in log and " new" in log
    last = list(csv.DictReader(open(tmp_path / "plain" / "metrics.csv")))[-1]
    first = list(csv.DictReader(open(tmp_path / "enc" / "metrics.csv")))[0]
    # the same model at the start, on the recorded windows: their loss regions are the same pixels with the wider
    # halo of the encoder (the simulated and virtual windows are other draws at another window size)
    for k in ("real_mse_net", "gfp_mse_net", "real_loss", "gfp_loss"):
        assert abs(float(first[k]) / float(last[k]) - 1) < 1e-4, k
    rows = list(csv.DictReader(open(tmp_path / "enc" / "metrics.csv")))
    assert len(rows) == 2 and all(float(r["real_mse_net"]) > 0 for r in rows)
    with pytest.raises(SystemExit, match="--stats_width: the statistics encoder reads the trials' maps"):
        main(["train", str(data), "--out", str(tmp_path / "o3"), "--steps", "1", "--stats_width", "8"] + MODEL)
    main(["probe", "--out", str(tmp_path / "probe"), "--batches", "1", "--widths", "4", "--full_res_list", "1",
          "--max_dilations", "2", "--box_radii", "2", "--hp_width", "4", "--out_frames", "8", "--out_px", "8",
          "--fuse_blocks", "1", "--branch_mlp", "1", "--stats_width", "8"])
    row = list(csv.DictReader(open(tmp_path / "probe" / "probe.csv")))[0]
    assert row["status"] == "ok" and row["stats_width"] == "8"
