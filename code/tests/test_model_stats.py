"""The statistics encoder: its input, the identity at the start (exact warm start), the blind spot with the
context in use, and the region output."""

import numpy as np
import pytest
import torch

from slap2_f0.model import STATS_REACH
from slap2_f0.model import (N_STATS, ModelConfig, Modulation, SlabBlindSpotNet, StatsEncoder, make_stats,
                            normalised_channels, pooled_features, pooled_frames)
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


def test_normalised_channels():
    """The same numbers at a dim and a bright pixel: an excess of two photon-noise SDs reads 2 at both; no data
    reads 0."""
    gs, vf = 0.5, torch.tensor([1.0, 4.0])  # variance factors of the two pixels
    mi = torch.tensor([0.2, 8.0])
    sd = torch.sqrt(gs * mi * vf)
    x = torch.zeros(1, 5, 3, 1, 2)
    x[0, 0, 0] = mi + 2 * sd  # frame 0: two SDs above the mean image
    x[0, 0, 1] = 0.5 * mi  # frame 1: half the mean image
    x[0, 1, :2] = 1  # frame 2 has no data
    x[0, 2] = mi
    x[0, 3] = torch.log(vf)
    c = normalised_channels(x, torch.tensor([gs]))
    assert c.shape == (1, 2, 3, 1, 2)
    assert torch.allclose(c[0, 1, 0, 0], torch.tensor([2.0, 2.0]), atol=1e-5)
    assert torch.allclose(c[0, 0, 1, 0], torch.tensor([-0.5, -0.5]), atol=1e-6)
    assert c[0, :, 2].abs().sum() == 0
    x[0, 0, 0, 0, 0], x[0, 2, :, 0, 0] = 5.0, 0.0  # a pixel without a mean image: floored, clamped
    assert normalised_channels(x, torch.tensor([gs]))[0, 0, 0, 0, 0] == 20
    # a frame at its mean reads 0 however dim the pixel: the floor is in the denominators only
    dim = torch.zeros(1, 5, 1, 1, 2)
    dim[0, 0, 0, 0], dim[0, 1], dim[0, 2, 0, 0] = torch.tensor([0.005, 0.0075]), 1, torch.tensor([0.005, 0.005])
    c = normalised_channels(dim, torch.tensor([gs]))
    assert c[0, :, 0, 0, 0].abs().max() == 0 and abs(c[0, 0, 0, 0, 1] - 0.25) < 1e-6  # 0.0025 over the floor 0.01


@pytest.mark.parametrize("which", [0, 1])  # mu, var
@pytest.mark.parametrize("box", [False, True])
def test_normalised_channels_in_the_model(box, which):
    """A model without the channels warm-starts one with them exactly; with the first layers' new columns in
    use the output changes and the blind spot holds; with the encoder too."""
    torch.manual_seed(11)
    kw = dict(KW, **(BOX if box else {}))
    old = SlabBlindSpotNet(ModelConfig(**kw)).double().eval()
    activate(old)
    new = SlabBlindSpotNet(ModelConfig(**kw, norm_channels=True, stats_width=8)).double().eval()
    msg = load_compatible(new, old.state_dict(), old.cfg)
    assert "past.inp.weight" in msg and "future.inp.weight" in msg
    x, stats = inputs(T=36, H=17, W=18)
    scale, gain = torch.tensor([2.0], dtype=torch.float64), torch.tensor([3.0], dtype=torch.float64)
    a, b = old(x, scale, gain), new(x, scale, gain, stats=stats)
    assert torch.allclose(a[which], b[which], atol=1e-12)
    activate(new)
    for branch in [new.past, new.future] + list(new.hp_views or []):
        torch.nn.init.normal_(branch.inp.weight[:, 5:], std=0.3)
    c = new(x, scale, gain, stats=stats)
    ref = SlabBlindSpotNet(ModelConfig(**kw, norm_channels=True, stats_width=8)).double().eval()
    ref.load_state_dict(new.state_dict())
    for branch in [ref.past, ref.future] + list(ref.hp_views or []):
        torch.nn.init.zeros_(branch.inp.weight[:, 5:])
    assert (c[which] - ref(x, scale, gain, stats=stats)[which]).abs().max() > 1e-4  # the channels are read
    region = (slice(10, 26), slice(4, 13), slice(3, 14))
    part = new(x, scale, gain, region, stats=stats)[which]
    assert torch.allclose(c[which][(slice(None),) + region], part, atol=1e-10)
    xg = x.clone().requires_grad_(True)
    t0, r0, c0 = 18, 8, 9
    new(xg, scale, gain, stats=stats)[which][0, t0, r0, c0].backward()
    g = xg.grad[0, :2].abs().sum(0)
    gap = new.cfg.gap
    if box:
        rho = new.cfg.box_radius
        assert torch.count_nonzero(g[t0 - gap: t0 + gap + 1, r0 - rho: r0 + rho + 1, c0 - rho: c0 + rho + 1]) == 0
        assert g[t0, r0 + rho + 1, c0] > 0
    else:
        assert torch.count_nonzero(g[t0 - gap: t0 + gap + 1]) == 0
    assert g[t0 - gap - 1, r0, c0] > 0 and g[t0 + gap + 1, r0, c0] > 0


def test_weighted_pooling_matches_brute_force():
    """Weights of 1 give the unweighted features once per weighting; other weights give sum(w (movie - mean
    image)) / sum(w mean image) over the square minus the box."""
    torch.manual_seed(2)
    x, _ = inputs(T=12, H=11, W=13)
    radius, scales = 1, [3, 0]
    plain = pooled_features(x, 2, 9, radius, scales)
    ones = pooled_features(x, 2, 9, radius, scales, weights=torch.ones(1, 3, 11, 13, dtype=torch.float64))
    assert ones.shape == (1, 3 * 4, 7, 11, 13)
    for k in range(3):
        assert torch.allclose(ones[:, 4 * k: 4 * k + 4], plain)
    w = torch.rand(1, 2, 11, 13, dtype=torch.float64) + 0.1
    got = pooled_features(x, 2, 9, radius, scales, weights=w)
    t, r, c = 5, 6, 4
    m, v, mi = x[0, 0].float(), x[0, 1].float(), x[0, 2].float()
    for k in range(2):
        wk = w[0, k].float()
        for j, half in enumerate((3, 99)):
            rr = slice(max(r - half, 0), r + half + 1)
            cc = slice(max(c - half, 0), c + half + 1)
            keep = torch.ones(11, 13)
            keep[r - radius: r + radius + 1, c - radius: c + radius + 1] = 0  # the box
            num = (keep * wk * v[t] * (m[t] - mi[t]))[rr, cc].sum()
            den = (keep * wk * v[t] * mi[t].clamp_min(0))[rr, cc].sum()
            assert abs(got[0, 4 * k + 2 * j, t - 2, r, c] - (num / den).clamp(-1, 1)) < 1e-5, (k, j)


@pytest.mark.parametrize("which", [0, 1])  # mu, var
def test_weighted_pooling_in_the_model(which):
    """A box model without the weighted pooling warm-starts one with it exactly; in use, the output reads the
    weighted features and the blind spot holds; it needs the box and the encoder."""
    torch.manual_seed(13)
    kw = dict(KW, **BOX)
    old = SlabBlindSpotNet(ModelConfig(**kw, stats_width=8)).double().eval()
    activate(old)
    new = SlabBlindSpotNet(ModelConfig(**kw, stats_width=8, pool_weights=3)).double().eval()
    msg = load_compatible(new, old.state_dict(), old.cfg)
    assert "fuse.0.weight" in msg and new.cfg.n_pool_weighted == 12
    x, stats = inputs(T=36, H=17, W=18)
    a, b = old(x, stats=stats), new(x, stats=stats)
    assert torch.allclose(a[which], b[which], atol=1e-12)
    cols = slice(new.fuse[0].weight.shape[1] - 12, None)  # the weighted features' fusion columns
    torch.nn.init.normal_(new.fuse[0].weight[:, cols], std=0.5)
    c = new(x, stats=stats)
    assert (c[which] - b[which]).abs().max() > 1e-5  # the weighted features are read
    torch.nn.init.normal_(new.pool_w.weight, std=1.0)
    d = new(x, stats=stats)
    assert (d[which] - c[which]).abs().max() > 1e-6  # and the weights matter
    region = (slice(10, 26), slice(4, 13), slice(3, 14))
    # the pooled features are computed in single precision: the two agree to that, not to double precision
    assert torch.allclose(d[which][(slice(None),) + region], new(x, region=region, stats=stats)[which], atol=1e-5)
    xg = x.clone().requires_grad_(True)
    t0, r0, c0 = 18, 8, 9
    new(xg, stats=stats)[which][0, t0, r0, c0].backward()
    g = xg.grad[0, :2].abs().sum(0)
    gap, rho = new.cfg.gap, new.cfg.box_radius
    assert torch.count_nonzero(g[t0 - gap: t0 + gap + 1, r0 - rho: r0 + rho + 1, c0 - rho: c0 + rho + 1]) == 0
    assert g[t0, r0 + rho + 1, c0] > 0
    for bad in (dict(KW, stats_width=8, pool_weights=2), dict(kw, pool_weights=2)):
        with pytest.raises(ValueError, match="pool_weights needs"):
            SlabBlindSpotNet(ModelConfig(**bad))


def test_weightings_diverge_in_training():
    """After a warm start the K weightings are not copies of one another: they start near 1 but each with its
    own layer, and a few training steps move their fusion columns and their layers apart."""
    torch.manual_seed(19)
    kw = dict(KW, **BOX, stats_width=8)
    old = SlabBlindSpotNet(ModelConfig(**kw)).double()
    activate(old)
    new = SlabBlindSpotNet(ModelConfig(**kw, pool_weights=3)).double()
    load_compatible(new, old.state_dict(), old.cfg)
    x, stats = inputs(T=30, H=17, W=18)
    w0 = torch.nn.functional.softplus(new.pool_w(new.stats(stats)) + 0.5413248546129181)
    assert (w0 - 1).abs().max() < 0.2 and (w0[:, 0] - w0[:, 1]).abs().max() > 1e-4  # near 1, not alike
    n = new.cfg.n_pool
    cols = [slice(new.fuse[0].weight.shape[1] - (3 - k) * n, new.fuse[0].weight.shape[1] - (2 - k) * n)
            for k in range(3)]
    assert all(new.fuse[0].weight[:, c].abs().max() == 0 for c in cols)
    start = new.pool_w.weight.detach().clone()
    opt = torch.optim.SGD(new.parameters(), lr=0.05)
    new.train()
    target = torch.rand(1, 10, 17, 18, dtype=torch.float64)
    for _ in range(4):
        mu, _ = new(x, region=(slice(10, 20), slice(None), slice(None)), stats=stats)
        loss = ((mu - target) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    blocks = [new.fuse[0].weight[:, c].detach() for c in cols]
    assert all(b.abs().max() > 0 for b in blocks)
    assert (blocks[0] - blocks[1]).abs().max() > 1e-9 and (blocks[1] - blocks[2]).abs().max() > 1e-9
    moved = new.pool_w.weight.detach() - start
    assert moved.abs().max() > 0 and (moved[0] - moved[1]).abs().max() > 1e-12  # each weighting its own way


def test_options_added_in_any_order_keep_their_columns():
    """A checkpoint that already reads pooled inputs keeps their first-layer columns when the normalised
    channels (which sit before them) or the weightings are added: the same outputs."""
    torch.manual_seed(23)
    kw = dict(KW, **BOX, stats_width=8)
    x, stats = inputs(T=30, H=17, W=18)
    old = SlabBlindSpotNet(ModelConfig(**kw, pool_to_arms=True, arm_scales=[3, 0])).double().eval()
    activate(old)
    for branch in (old.past, old.future):
        torch.nn.init.normal_(branch.inp.weight, std=0.5)  # the pooled inputs are in use
    ref = old(x, stats=stats)
    more = SlabBlindSpotNet(ModelConfig(**kw, pool_to_arms=True, arm_scales=[3, 0], norm_channels=True)).double().eval()
    msg = load_compatible(more, old.state_dict(), old.cfg)
    assert "past.inp.weight" in msg
    assert torch.equal(more.past.inp.weight[:, 7:], old.past.inp.weight[:, 5:])  # after the two new channels
    assert more.past.inp.weight[:, 5:7].abs().max() == 0
    out = more(x, stats=stats)
    assert torch.allclose(out[0], ref[0], atol=1e-12) and torch.allclose(out[1], ref[1], atol=1e-12)
    # then the weightings: their pooled inputs come after the unweighted ones
    most = SlabBlindSpotNet(ModelConfig(**kw, pool_to_arms=True, arm_scales=[3, 0], norm_channels=True,
                                        pool_weights=2)).double().eval()
    load_compatible(most, more.state_dict(), more.cfg)
    assert most.past.inp.weight.shape[1] == 7 + 2 + 4 and most.past.inp.weight[:, 9:].abs().max() == 0
    out = most(x, stats=stats)
    assert torch.allclose(out[0], ref[0], atol=1e-12) and torch.allclose(out[1], ref[1], atol=1e-12)
    # a checkpoint with other scales for the pooled inputs does not fit
    other = SlabBlindSpotNet(ModelConfig(**kw, pool_to_arms=True, arm_scales=[3])).double()
    with pytest.raises(SystemExit, match="branch input pooled"):
        load_compatible(other, old.state_dict(), old.cfg)


def test_pooled_frames_match_the_pooled_features():
    """Every frame's pooled deviation is the single-frame feature of that frame, unweighted and weighted, and
    does not depend on how the frames are chunked."""
    torch.manual_seed(4)
    x, _ = inputs(T=14, H=11, W=13)
    w = torch.rand(1, 2, 11, 13, dtype=torch.float64) + 0.1
    radius, scales = 1, [3, 0]
    every = pooled_frames(x, radius, scales, w, chunk=5)
    assert every.shape == (1, 3 * 2, 14, 11, 13)
    assert torch.allclose(every, pooled_frames(x, radius, scales, w, chunk=100))
    plain = pooled_features(x, 0, 14, radius, scales)  # per scale: the single frame, the 8-frame mean
    weighted = pooled_features(x, 0, 14, radius, scales, weights=w)
    for j in range(2):
        assert torch.allclose(every[:, j], plain[:, 2 * j], atol=1e-6)
        for k in range(2):
            assert torch.allclose(every[:, 2 * (k + 1) + j], weighted[:, 4 * k + 2 * j], atol=1e-6)
    assert torch.allclose(pooled_frames(x, radius, scales)[:, 1], plain[:, 2], atol=1e-6)


@pytest.mark.parametrize("which", [0, 1])  # mu, var
@pytest.mark.parametrize("weights", [0, 2])
def test_same_frame_estimate_in_the_temporal_branches(which, weights):
    """A box model without the pooled inputs warm-starts one with them exactly; in use the output reads them
    and the blind spot holds (gap and box); they need the box model."""
    torch.manual_seed(17)
    kw = dict(KW, **BOX, stats_width=8, pool_weights=weights, norm_channels=True)
    old = SlabBlindSpotNet(ModelConfig(**kw)).double().eval()
    activate(old)
    new = SlabBlindSpotNet(ModelConfig(**kw, pool_to_arms=True, arm_scales=[3, 0])).double().eval()
    msg = load_compatible(new, old.state_dict(), old.cfg)
    n = (1 + weights) * 2
    assert "past.inp.weight" in msg and new.past.inp.weight.shape[1] == 7 + n
    assert all(v.inp.weight.shape[1] == 7 for v in new.hp_views)  # the half-plane branches do not get them
    x, stats = inputs(T=36, H=17, W=18)
    # a movie around its mean image, as recorded ones are: the pooled deviations are then small, not at their clamp
    x[:, 0] = x[:, 1] * x[:, 2] * (1 + 0.2 * torch.randn_like(x[:, 0]))
    a, b = old(x, stats=stats), new(x, stats=stats)
    assert torch.allclose(a[which], b[which], atol=1e-12)
    for branch in (new.past, new.future):
        torch.nn.init.normal_(branch.inp.weight[:, 7:], std=1.0)
    if weights:
        torch.nn.init.normal_(new.pool_w.weight, std=1.0)
        cols = slice(new.fuse[0].weight.shape[1] - new.cfg.n_pool_weighted, None)
        torch.nn.init.normal_(new.fuse[0].weight[:, cols], std=0.5)
    c = new(x, stats=stats)
    assert (c[which] - b[which]).abs().max() > 1e-5
    region = (slice(10, 26), slice(4, 13), slice(3, 14))
    assert torch.allclose(c[which][(slice(None),) + region], new(x, region=region, stats=stats)[which], atol=1e-5)
    xg = x.clone().requires_grad_(True)
    t0, r0, c0 = 18, 8, 9
    new(xg, stats=stats)[which][0, t0, r0, c0].backward()
    g = xg.grad[0, :2].abs().sum(0)
    gap, rho = new.cfg.gap, new.cfg.box_radius
    assert torch.count_nonzero(g[t0 - gap: t0 + gap + 1, r0 - rho: r0 + rho + 1, c0 - rho: c0 + rho + 1]) == 0
    assert g[t0, r0 + rho + 1, c0] > 0 and g[t0 - gap - 1, r0, c0] > 0 and g[t0 + gap + 1, r0, c0] > 0
    # the pooled inputs are computed without gradient, so the gradient cannot show a leak through them: change
    # the hidden samples themselves (movie and validity within the gap and the box) and compare the output.
    # The pooled sums subtract the box in single precision, so "unchanged" is to that precision; a visible
    # sample changes the output by orders of magnitude more
    target = (which, 0, t0, r0, c0)

    def out_at(xx):
        with torch.no_grad():
            res = new(xx, stats=stats)
        return res[target[0]][target[1:]]

    ref = out_at(x)
    hidden = (slice(t0 - gap, t0 + gap + 1), slice(r0 - rho, r0 + rho + 1), slice(c0 - rho, c0 + rho + 1))
    xh = x.clone()
    xh[0, 1][hidden] = 1 - xh[0, 1][hidden]  # data where there was none, and none where there was
    xh[0, 0][hidden] = 3 * torch.randn(xh[0, 0][hidden].shape, dtype=torch.float64) * xh[0, 1][hidden]
    assert (out_at(xh) - ref).abs() < 1e-6 * ref.abs().clamp_min(1.0)
    seen = []
    # a far column in a frame beyond the gap: out of the past branch's own reach in space, of the half-plane
    # branches' reach in time and of the fusion's 8-frame pooling
    far = (t0 - 5, slice(None), 0)
    slab = ModelConfig(**KW).spatial_reach
    assert abs(far[2] - c0) > slab and t0 - far[0] > max(new.cfg.hp_temporal_reach, 4, gap)
    for t, r, c in ((t0 - gap - 1, r0, c0), (t0 + gap + 1, r0, c0), far, (t0, r0 + rho + 1, c0)):
        xv = x.clone()
        xv[0, 0, t, r, c] += 3.0
        xv[0, 1, t, r, c] = 1.0
        seen.append((out_at(xv) - ref).abs().item())
    assert min(seen) > 1e-4, seen  # the pixel's own trace beyond the gap, the far column, the box's rim
    # the far column reaches the output only through the pooled inputs (the whole window's deviation in its
    # frame): without them (their first-layer columns at zero) it does not
    blind = SlabBlindSpotNet(new.cfg).double().eval()
    blind.load_state_dict(new.state_dict())
    for branch in (blind.past, blind.future):
        torch.nn.init.zeros_(branch.inp.weight[:, 7:])
    xv = x.clone()
    xv[(0, 0) + far] += 3.0
    xv[(0, 1) + far] = 1.0
    with torch.no_grad():
        a, b = blind(x, stats=stats)[which][0, t0, r0, c0], blind(xv, stats=stats)[which][0, t0, r0, c0]
    assert (a - b).abs() < 1e-6 * a.abs().clamp_min(1.0)
    if weights and which == 0:  # the weights learn through the fusion's features
        new.zero_grad()
        new(x, stats=stats)[0].sum().backward()
        assert new.pool_w.weight.grad.abs().sum() > 0
    with pytest.raises(ValueError, match="pool_to_arms needs the box model"):
        SlabBlindSpotNet(ModelConfig(**KW, pool_to_arms=True))


@pytest.mark.parametrize("box", [False, True])
def test_tiles_with_the_maps(tmp_path, box):
    """predict_trial gives a model with the encoder the trial's maps: small tiles and one tile over the whole
    trial give the same baseline and variance (the halo covers the encoder at every tile), and the maps are
    read; without them it stops."""
    from slap2_f0.data import WindowConfig
    from slap2_f0.io import TrialFile
    from slap2_f0.predict import predict_trial
    from slap2_f0.stats import load_stats
    from slap2_f0.trialmaps import MAPS
    from test_predict import _trial

    torch.manual_seed(3)
    kw = dict(gap=2, width=4, temporal_dilations=[1, 2], spatial_dilations=[1, 1], full_res_blocks=1, window_reach=6,
              checkpoint=False, fuse_blocks=1, stats_width=6)
    if box:  # pooled scales within the reach, the slab branches reaching further than the half-planes
        kw.update(box_radius=1, hp_width=4, hp_temporal_dilations=[1, 1], hp_spatial_dilations=[1, 1],
                  hp_full_res_blocks=1, pool_scales=[2], spatial_dilations=[2, 2], pool_weights=2,
                  norm_channels=True)
    cfg = ModelConfig(**kw)
    model = SlabBlindSpotNet(cfg).eval()
    activate(model)
    wcfg = WindowConfig(out_frames=16, out_px=8, t_reach=cfg.gap + 1 + cfg.temporal_reach, s_reach=cfg.spatial_reach)
    fn = tmp_path / "s" / "Path1" / "trial_000.h5"
    fn.parent.mkdir(parents=True)
    _trial(fn, 1)
    st = load_stats([fn])[str(fn)]
    cpu = torch.device("cpu")
    rng = np.random.default_rng(0)
    with TrialFile(fn) as tr:
        shape = (tr.n_rows, tr.n_cols)
        maps = {k: rng.standard_normal(shape).astype(np.float32) for k in MAPS}
        maps["var_ph"] = np.abs(maps["var_ph"]) + 1
        maps["slow_rel"][3:6, 4:9] = np.nan  # pixels without a slow map
        mu_a, var_a = predict_trial(model, wcfg, tr, st, cpu, out_frames=16, out_px=8, batch=3, maps=maps)
        mu_b, var_b = predict_trial(model, wcfg, tr, st, cpu, out_frames=160, out_px=26, batch=1, maps=maps)
        other = {k: v[::-1].copy() for k, v in maps.items()}
        mu_c, _ = predict_trial(model, wcfg, tr, st, cpu, out_frames=160, out_px=26, batch=1, maps=other)
        with pytest.raises(ValueError, match="pass maps"):
            predict_trial(model, wcfg, tr, st, cpu, out_frames=160, out_px=26)
    assert np.isfinite(mu_a).all() and np.isfinite(var_a).all()
    assert np.allclose(mu_a, mu_b, rtol=1e-4, atol=1e-4) and np.allclose(var_a, var_b, rtol=1e-4, atol=1e-4)
    assert np.abs(mu_c - mu_b).max() > 1e-2  # the maps are read


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the tile sizing probes run on a GPU only")
def test_gpu_tile_sizing_with_the_encoder(tmp_path):
    """On a GPU the tile length is sized by probing the model: a checkpoint with the encoder is probed with
    maps, and predict_trial with the default tile length (0) then runs and agrees with the CPU."""
    from slap2_f0.data import WindowConfig
    from slap2_f0.io import TrialFile
    from slap2_f0.predict import predict_trial, tile_frames
    from slap2_f0.stats import load_stats
    from slap2_f0.trialmaps import MAPS
    from test_predict import _trial

    torch.manual_seed(3)
    cfg = ModelConfig(gap=2, width=4, temporal_dilations=[1, 2], spatial_dilations=[1, 1], full_res_blocks=1,
                      window_reach=6, checkpoint=False, fuse_blocks=1, stats_width=6)
    model = SlabBlindSpotNet(cfg).eval()
    activate(model)
    wcfg = WindowConfig(out_frames=16, out_px=8, t_reach=cfg.gap + 1 + cfg.temporal_reach, s_reach=cfg.spatial_reach)
    fn = tmp_path / "s" / "Path1" / "trial_000.h5"
    fn.parent.mkdir(parents=True)
    _trial(fn, 1)
    st = load_stats([fn])[str(fn)]
    rng = np.random.default_rng(0)
    gpu = torch.device("cuda")
    with TrialFile(fn) as tr:
        maps = {k: rng.standard_normal((tr.n_rows, tr.n_cols)).astype(np.float32) for k in MAPS}
        maps["var_ph"] = np.abs(maps["var_ph"]) + 1
        cpu_mu, _ = predict_trial(model, wcfg, tr, st, torch.device("cpu"), out_frames=160, maps=maps)
        model = model.to(gpu)
        assert tile_frames(model, wcfg, tr.n_frames, gpu) == tr.n_frames  # this small trial fits in one tile
        gpu_mu, _ = predict_trial(model, wcfg, tr, st, gpu, maps=maps)  # out_frames 0: sized by the probes
    assert np.allclose(cpu_mu, gpu_mu, rtol=1e-3, atol=1e-3)


def test_training_with_the_encoder(tmp_path, capsys):
    """A run with the statistics encoder on kinds with the maps; a checkpoint without the encoder starts one
    with it at the same validation scores; without the maps the encoder is refused; the probe runs with it."""
    import csv

    from slap2_f0.cli import main
    from test_mixdata import GFP, MODEL, SESSIONS, make_data

    data, reg, lays, gfp = make_data(tmp_path)
    run = ["--shares", "real=0.5,virtual=0.25,gfp=0.25", "--regstats", str(reg), "--layouts", str(lays),
           "--gfp_root", str(gfp), "--val_sessions", SESSIONS[3], "--val_every", "2", "--fuse_blocks", "2",
           "--branch_mlp", "1"] + MODEL
    main(["train", str(data), "--out", str(tmp_path / "plain"), "--steps", "2"] + run)
    capsys.readouterr()
    main(["train", str(data), "--out", str(tmp_path / "enc"), "--steps", "2", "--stats_width", "8",
          "--norm_channels", "--init", str(tmp_path / "plain" / "last.pt")] + run)
    log = capsys.readouterr().out
    assert "3 widened (past.inp.weight, future.inp.weight, fuse.0.weight)" in log and " new" in log
    last = list(csv.DictReader(open(tmp_path / "plain" / "metrics.csv")))[-1]
    first = list(csv.DictReader(open(tmp_path / "enc" / "metrics.csv")))[0]
    # the same model at the start, on the recorded windows: their loss regions are the same pixels with the wider
    # halo of the encoder (the simulated and virtual windows are other draws at another window size)
    for k in ("real_mse_net", "gfp_mse_net", "real_loss", "gfp_loss"):
        assert abs(float(first[k]) / float(last[k]) - 1) < 1e-4, k
    rows = list(csv.DictReader(open(tmp_path / "enc" / "metrics.csv")))
    assert len(rows) == 2 and all(float(r["real_mse_net"]) > 0 for r in rows)
    # the box model with every option, warm-started from one without them: the same scores at the start
    box = ["--box_radius", "2", "--hp_width", "4", "--hp_temporal_dilations", "1,2", "--hp_spatial_dilations", "1,1",
           "--pool_scales", "3,0"]
    main(["train", str(data), "--out", str(tmp_path / "box"), "--steps", "2"] + run + box)
    capsys.readouterr()
    main(["train", str(data), "--out", str(tmp_path / "all"), "--steps", "2", "--stats_width", "8", "--norm_channels",
          "--pool_weights", "2", "--pool_to_arms", "--init", str(tmp_path / "box" / "last.pt")] + run + box)
    log = capsys.readouterr().out  # the first layers of all branches and the fusion have new columns
    assert " widened (past.inp.weight, future.inp.weight, hp_views.0.inp.weight" in log and "fuse.0.weight)" in log
    last = list(csv.DictReader(open(tmp_path / "box" / "metrics.csv")))[-1]
    rows = list(csv.DictReader(open(tmp_path / "all" / "metrics.csv")))
    for k in ("real_mse_net", "gfp_mse_net", "real_loss"):
        assert abs(float(rows[0][k]) / float(last[k]) - 1) < 1e-4, k
    assert len(rows) == 2 and all(float(r["virtual_mse_net"]) > 0 for r in rows)
    # the evaluate command scores a checkpoint with the encoder when its windows carry the maps: the held-out
    # session's first windows are the training validation's, with the same scores
    ev = tmp_path / "eval"
    main(["evaluate", str(data), "--ckpt", f"enc={tmp_path / 'enc' / 'last.pt'}", "--out", str(ev), "--windows", "4",
          "--workers", "0", "--kinds", "real", "--regstats", str(reg), "--real_edge_s", "0.5", "--batch", "4"])
    scored = {r["session"]: r for r in csv.DictReader(open(ev / "eval.csv"))}
    assert set(scored) == set(SESSIONS)
    final = list(csv.DictReader(open(tmp_path / "enc" / "metrics.csv")))[-1]
    for k in ("mse8_net", "mse8_mean_image", "bias_net"):
        assert float(scored[SESSIONS[3]][k]) == pytest.approx(float(final[f"real_{k}"]), rel=1e-5, abs=1e-7), k
    # on the quiet samples: the movie as target outside the activity masks (enough windows to meet the events)
    both = {}
    for name, extra in (("quiet", ["--activity_mask"]), ("fitted", [])):
        main(["evaluate", str(data), "--ckpt", f"enc={tmp_path / 'enc' / 'last.pt'}", "--out", str(tmp_path / name),
              "--windows", "32", "--workers", "0", "--kinds", "real", "--regstats", str(reg), "--real_edge_s", "0.5",
              "--batch", "4"] + extra)
        log = capsys.readouterr().out
        assert ("activity masks: 4 files" in log) == bool(extra)
        both[name] = {r["session"]: r for r in csv.DictReader(open(tmp_path / name / "eval.csv"))}
    for sess in SESSIONS:
        assert np.isfinite(float(both["quiet"][sess]["z_mean"])) and float(both["quiet"][sess]["z_var"]) > 0
    # where a window holds an event, it is in the target now and its samples have no weight: other scores than
    # against movie - activity
    assert any(float(both["quiet"][sess]["mse_net"]) != float(both["fitted"][sess]["mse_net"]) for sess in SESSIONS)
    # and the predict command writes its baseline, given the statistics files
    pred = tmp_path / "pred"
    main(["predict", str(data), "--ckpt", f"enc={tmp_path / 'enc' / 'last.pt'}", "--out", str(pred), "--regstats",
          str(reg), "--no_silo", "--no_movie", "--files", "trial_004", "--out_frames", "32"])
    done = list(pred.rglob("trial_004.h5"))
    assert len(done) == 1
    import h5py
    with h5py.File(done[0], "r") as f:
        assert np.isfinite(f["baseline/enc"][...]).all()
    with pytest.raises(SystemExit, match="give --regstats"):
        main(["predict", str(data), "--ckpt", f"enc={tmp_path / 'enc' / 'last.pt'}", "--out", str(tmp_path / "p2"),
              "--no_silo", "--no_movie", "--files", "trial_004"])
    with pytest.raises(SystemExit, match="the windows need the trials' maps"):
        main(["evaluate", str(data), "--ckpt", f"enc={tmp_path / 'enc' / 'last.pt'}", "--out", str(tmp_path / "ev2"),
              "--windows", "4", "--workers", "0", "--kinds", "real", "--real_edge_s", "0.5"])
    with pytest.raises(SystemExit, match="--stats_width: the statistics encoder reads the trials' maps"):
        main(["train", str(data), "--out", str(tmp_path / "o3"), "--steps", "1", "--stats_width", "8"] + MODEL)
    main(["probe", "--out", str(tmp_path / "probe"), "--batches", "1", "--widths", "4", "--full_res_list", "1",
          "--max_dilations", "2", "--box_radii", "2", "--hp_width", "4", "--out_frames", "8", "--out_px", "8",
          "--fuse_blocks", "1", "--branch_mlp", "1", "--stats_width", "8", "--norm_channels", "--pool_weights", "2",
          "--pool_to_arms"])
    row = list(csv.DictReader(open(tmp_path / "probe" / "probe.csv")))[0]
    assert row["status"] == "ok" and row["stats_width"] == "8"
    # GFP recordings with injected events have no masks and need none: scored with the sensor sessions
    main(["evaluate", str(tmp_path), "--ckpt", f"enc={tmp_path / 'enc' / 'last.pt'}", "--out", str(tmp_path / "mixed"),
          "--windows", "2", "--workers", "0", "--kinds", "real", "--regstats", str(reg), "--batch", "2",
          "--real_edge_s", "0.5", "--activity_mask"])
    log = capsys.readouterr().out
    assert "activity masks: 4 files" in log and "5 files of GFP recordings with injected events need none" in log
    sessions = {r["session"] for r in csv.DictReader(open(tmp_path / "mixed" / "eval.csv"))}
    assert sessions == set(SESSIONS) | {GFP}
    # the masks are read by real windows only: without one, the simulated kinds are still scored
    with h5py.File(data / f"f0v3_{SESSIONS[0]}" / "f0_export" / "Path1" / "trial_001.h5", "r+") as f:
        del f["mask/activity"]
    common = ["evaluate", str(data), "--ckpt", f"enc={tmp_path / 'enc' / 'last.pt'}", "--windows", "2",
              "--workers", "0", "--regstats", str(reg), "--batch", "2", "--activity_mask"]
    main(common + ["--out", str(tmp_path / "simonly"), "--kinds", "sim"])
    assert "activity masks:" not in capsys.readouterr().out
    assert len(list(csv.DictReader(open(tmp_path / "simonly" / "eval.csv")))) == len(set(SESSIONS))
    with pytest.raises(SystemExit, match="no mask/activity"):
        main(common + ["--out", str(tmp_path / "realtoo"), "--kinds", "sim,real"])


def test_campbell_count_and_svd_stats_and_warm_start(tmp_path):
    """Campbell cumulant channels separate small dense events from large sparse events and stay zero on
    symmetric motion; count and SVD channels handle NaNs; load_compatible matches stats.inp.weight by named
    part and predict_trial agrees across tile sizes."""
    from slap2_f0.data import WindowConfig
    from slap2_f0.io import TrialFile
    from slap2_f0.model import make_stats_from_maps
    from slap2_f0.predict import predict_trial
    from slap2_f0.stats import load_stats
    from slap2_f0.trialmaps import ALL_MAPS
    from test_predict import _trial

    cfg_all = ModelConfig(**KW, **BOX, stats_width=8, campbell_features=True, count_features=True, svd_features=True)
    assert cfg_all.stats_inputs == 21 and cfg_all.needed_maps() == ALL_MAPS

    # 4 pixels: [0] pure photon noise, [1] symmetric motion (fast_rel > 0, skew <= 0),
    # [2] small frequent events (r2 = 1.0, r3 = 0.4), [3] large sparse events (r2 = 1.0, r3 = 6.0)
    mean = torch.tensor([[[100.0, 100.0], [100.0, 100.0]]])
    maps = {
        "slow_rel": torch.zeros(1, 2, 2),
        "fast_rel": torch.tensor([[[0.0, 2.0], [1.0, 1.0]]]),
        "fast_skew_rel": torch.tensor([[[0.0, -0.3], [0.4, 6.0]]]),
        "var_ph": torch.full((1, 2, 2), 100.0),
        "n_fast": torch.tensor([[[2000.0, float("nan")], [500.0, 2000.0]]]),
        "n_blocks": torch.tensor([[[32.0, 16.0], [float("nan"), 32.0]]]),
        "svd_var_share": torch.tensor([[[0.01, float("nan")], [0.5, 0.2]]]),
        "svd_w1": torch.tensor([[[0.1, 0.2], [0.6, -0.4]]]),
        "svd_w2": torch.zeros(1, 2, 2),
        "svd_w3": torch.zeros(1, 2, 2),
    }
    s = make_stats_from_maps(mean, torch.tensor([50.0]), torch.tensor([1.0]), maps, cfg_all)
    assert s.shape == (1, 21, 2, 2) and torch.isfinite(s).all()
    amp, frac = s[0, 10], s[0, 11]
    assert amp[0, 0] == 0 and frac[0, 0] == 0  # photon noise -> 0
    assert amp[0, 1] == 0 and frac[0, 1] == 0  # symmetric motion (r3 <= 0) -> never mistaken for events
    assert amp[1, 0] < amp[1, 1]  # small events have smaller Campbell size proxy than large events
    assert frac[1, 0] > frac[1, 1]  # small dense events have larger mean-activity share at equal fast_rel
    # Count and SVD validity flags
    assert s[0, 14].tolist() == [[1, 0], [1, 1]] and s[0, 15].tolist() == [[1, 1], [0, 1]]
    assert s[0, 20].tolist() == [[1, 0], [1, 1]] and s[0, 16, 0, 1] == 0

    # Named-part warm start: base(10) + svd(5) -> base(10) + campbell(2) + counts(4) + svd(5)
    torch.manual_seed(9)
    cfg_svd = ModelConfig(**KW, **BOX, stats_width=8, svd_features=True)
    m_svd = SlabBlindSpotNet(cfg_svd).double().eval()
    activate(m_svd)
    m_all = SlabBlindSpotNet(cfg_all).double().eval()
    msg = load_compatible(m_all, m_svd.state_dict(), m_svd.cfg)
    assert "stats.inp.weight" in msg
    x, _ = inputs(T=24, H=15, W=16)
    maps_rand = {k: torch.randn(1, 15, 16, dtype=torch.float64).abs() + 0.5 for k in ALL_MAPS}
    s_svd = make_stats_from_maps(x[:, 2, 0], torch.tensor([1.0], dtype=torch.float64),
                                 torch.tensor([2.0], dtype=torch.float64), maps_rand, cfg_svd)
    s_all = make_stats_from_maps(x[:, 2, 0], torch.tensor([1.0], dtype=torch.float64),
                                 torch.tensor([2.0], dtype=torch.float64), maps_rand, cfg_all)
    out_svd = m_svd(x, stats=s_svd)
    out_all = m_all(x, stats=s_all)
    assert torch.allclose(out_svd[0], out_all[0], atol=1e-12) and torch.allclose(out_svd[1], out_all[1], atol=1e-12)

    # Tiled predict_trial with all extended map groups
    fn = tmp_path / "s" / "Path1" / "trial_000.h5"
    fn.parent.mkdir(parents=True)
    _trial(fn, 1)
    st = load_stats([fn])[str(fn)]
    m_f32 = SlabBlindSpotNet(ModelConfig(gap=2, width=4, temporal_dilations=[1, 2], spatial_dilations=[1, 1],
                                         full_res_blocks=1, window_reach=6, checkpoint=False, fuse_blocks=1,
                                         stats_width=6, campbell_features=True, count_features=True,
                                         svd_features=True)).eval()
    activate(m_f32)
    wcfg = WindowConfig(out_frames=16, out_px=8, t_reach=m_f32.cfg.gap + 1 + m_f32.cfg.temporal_reach,
                        s_reach=m_f32.cfg.spatial_reach)
    rng = np.random.default_rng(4)
    with TrialFile(fn) as tr:
        tmaps = {k: np.abs(rng.standard_normal((tr.n_rows, tr.n_cols)).astype(np.float32)) + 1.0 for k in ALL_MAPS}
        mu1, var1 = predict_trial(m_f32, wcfg, tr, st, torch.device("cpu"), out_frames=16, out_px=8, maps=tmaps)
        mu2, var2 = predict_trial(m_f32, wcfg, tr, st, torch.device("cpu"), out_frames=160, out_px=26, maps=tmaps)
    assert np.allclose(mu1, mu2, rtol=1e-4, atol=1e-4) and np.allclose(var1, var2, rtol=1e-4, atol=1e-4)


def test_mask_branch_inputs_hp_mod_in_and_quiet_pool():
    """mask_branch_inputs zeroes static maps on invalid frames before feeding branches; hp_mod_in and
    quiet_pool_weight warm-start identically, preserve the box blind spot and window halo, and downweight
    active surround pixels."""
    from slap2_f0.model import quiet_pool_weights

    torch.manual_seed(17)
    x, stats = inputs(T=36, H=17, W=18)
    x[:, 1, :6] = 0.0  # first 6 frames invalid
    x[:, 0, :6] = 0.0
    x_pert = x.clone()
    x_pert[:, 2:, :6] = 9.0  # perturb static channels (mi, vf, vr) on invalid frames only

    unmasked = SlabBlindSpotNet(ModelConfig(**KW, **BOX, mask_branch_inputs=False)).double().eval()
    activate(unmasked, stats=False)
    masked = SlabBlindSpotNet(ModelConfig(**KW, **BOX, mask_branch_inputs=True)).double().eval()
    masked.load_state_dict(unmasked.state_dict())
    assert (unmasked(x)[0][:, 6:] - unmasked(x_pert)[0][:, 6:]).abs().max() > 1e-4
    assert torch.allclose(masked(x)[0][:, 6:], masked(x_pert)[0][:, 6:], atol=1e-12)

    # quiet_pool_weights: 1 under photon noise (or missing maps), small on high-excess synaptic pixels
    st_q = torch.zeros(1, N_STATS, 2, 2)
    st_q[0, 6:8] = 1.0  # fast_rel and fast_skew_rel flags valid
    st_q[0, 1, 0, 1] = torch.asinh(torch.tensor(3.0))
    st_q[0, 2, 0, 1] = torch.asinh(torch.tensor(6.0))
    st_q[0, 6, 1, 0] = 0.0  # missing fast_rel flag -> treated as 0 excess
    st_q[0, 1, 1, 0] = 5.0
    wq = quiet_pool_weights(st_q)
    assert wq.shape == (1, 1, 2, 2)
    assert abs(float(wq[0, 0, 0, 0]) - 1.0) < 1e-6 and abs(float(wq[0, 0, 1, 0]) - 1.0) < 1e-6
    assert abs(float(wq[0, 0, 0, 1]) - 0.1) < 1e-6  # 1 / (1 + 3 + 6)

    # Warm-start from box + stats_width (without hp_mod_in / quiet_pool_weight) -> with both + pool_to_arms
    base_cfg = ModelConfig(**KW, **BOX, stats_width=8, pool_weights=2, pool_to_arms=True)
    m_old = SlabBlindSpotNet(base_cfg).double().eval()
    activate(m_old)
    ext_cfg = ModelConfig(**KW, **BOX, stats_width=8, pool_weights=2, pool_to_arms=True,
                          hp_mod_in=True, quiet_pool_weight=True)
    m_new = SlabBlindSpotNet(ext_cfg).double().eval()
    msg = load_compatible(m_new, m_old.state_dict(), m_old.cfg)
    assert "fuse.0.weight" in msg and "past.inp.weight" in msg
    a, b = m_old(x, stats=stats), m_new(x, stats=stats)
    assert torch.allclose(a[0], b[0], atol=1e-12) and torch.allclose(a[1], b[1], atol=1e-12)

    # Activate new paths and verify blind-spot exactness + gradients to hp_views.*.mod_in
    activate(m_new)
    xg = x.clone().requires_grad_(True)
    sg = stats.clone().requires_grad_(True)
    t0, r0, c0 = 18, 8, 9
    mu, var = m_new(xg, stats=sg)
    (mu[0, t0, r0, c0] + var[0, t0, r0, c0]).backward()
    g = xg.grad[0, :2].abs().sum(0)
    gap, rho = ext_cfg.gap, ext_cfg.box_radius
    assert torch.count_nonzero(g[t0 - gap: t0 + gap + 1, r0 - rho: r0 + rho + 1, c0 - rho: c0 + rho + 1]) == 0
    assert all(v.mod_in.layers[0].weight.grad.abs().sum() > 0 for v in m_new.hp_views)

    # Window halo covers hp_mod_in with zero border dependence
    halo_cfg = ModelConfig(**{**KW, **BOX, "pool_scales": [3], "spatial_dilations": [1, 2, 4]},
                           stats_width=8, hp_mod_in=True, quiet_pool_weight=True, mask_branch_inputs=True)
    R = halo_cfg.spatial_reach
    m_halo = SlabBlindSpotNet(halo_cfg).double().eval()
    activate(m_halo)
    xw, sw = inputs(T=24, H=2 * R + 20, W=2 * R + 22)
    region = (slice(8, 16), slice(R + 4, R + 12), slice(R + 6, R + 14))
    wide = m_halo(xw, region=region, stats=sw)
    crop = (slice(None), slice(None), slice(None), slice(4, 2 * R + 12), slice(6, 2 * R + 14))
    inner = (region[0], slice(R, R + 8), slice(R, R + 8))
    tight = m_halo(xw[crop], region=inner, stats=sw[crop[:2] + crop[3:]])
    assert torch.allclose(wide[0], tight[0], atol=1e-6) and torch.allclose(wide[1], tight[1], atol=1e-6)
