"""The paired injection-invariance loss: f(injected) - stopgrad(f(original)) on the baseline and the log variance.
The original's outputs are computed without gradients; that path keeps the blind spot exactly."""

import csv

import numpy as np
import pytest
import torch

from slap2_f0.data import WindowConfig, loss_region
from slap2_f0.mixdata import MixedWindows, fill_pairs
from slap2_f0.model import ModelConfig, SlabBlindSpotNet
from slap2_f0.train import _forward, _pair_losses, _ref_var, pair_batch
from test_blindspot import _activate

CFG = dict(gap=3, width=8, temporal_dilations=[1, 2, 4], spatial_dilations=[1, 2, 1], window_reach=10,
           checkpoint=False)


def batch(n=3, T=48, H=14, W=15, seed=0, paired=(1, 0, 1)):
    """Items with an injected window (movie) and its original (pair_movie): the events add to a few pixels."""
    g = torch.Generator().manual_seed(seed)
    base = 20 + 5 * torch.rand(n, 1, H, W, generator=g, dtype=torch.float64)
    orig = torch.poisson(base.expand(n, T, H, W).contiguous(), generator=g)
    ev = torch.zeros_like(orig)
    ev[:, 20:26, 5:8, 6:9] = 15.0
    movie = orig + ev
    mean_o, mean_i = orig.mean(1), movie.mean(1)
    b = {"movie": movie, "mean_image": mean_i, "var_map": movie.var(1), "varfac": torch.ones(n, H, W, dtype=torch.float64),
         "scale": mean_o.flatten(1).median(1).values, "gain": torch.full((n,), 1.0, dtype=torch.float64),
         "weight": torch.ones(n, T, H, W, dtype=torch.float64), "pair": torch.tensor(paired, dtype=torch.float64),
         "pair_movie": orig, "pair_mean_image": mean_o, "pair_var_map": orig.var(1)}
    b["target"] = b["noisy"] = orig / b["scale"].view(-1, 1, 1, 1)
    return b


def model():
    torch.manual_seed(0)
    m = SlabBlindSpotNet(ModelConfig(**CFG)).double()
    _activate(m)
    return m


def test_original_path_keeps_the_blind_spot():
    """The original's baseline at a voxel does not move when the original's samples hidden from it change, and
    does when a visible sample changes; the injected window's outputs do not depend on the original window."""
    net = model()
    region = (slice(None), slice(None), slice(None))
    dev = torch.device("cpu")
    b = batch()
    ob, sel = pair_batch(b)
    assert sel.tolist() == [True, False, True] and ob["movie"].shape[0] == 2
    assert torch.equal(ob["movie"], b["pair_movie"][sel]) and torch.equal(ob["mean_image"], b["pair_mean_image"][sel])
    assert torch.equal(ob["varfac"], b["varfac"][sel]) and "pair" not in ob
    with torch.no_grad():
        _, mu0, var0 = _forward(net, ob, dev, None, region)
    t0, r0, c0, gap = 24, 7, 7, net.cfg.gap
    hidden = dict(ob)
    hidden["movie"] = ob["movie"].clone()
    hidden["movie"][:, t0 - gap:t0 + gap + 1] += 50.0  # every pixel of the frames hidden from frame t0
    with torch.no_grad():
        _, mu1, var1 = _forward(net, hidden, dev, None, region)
    # the whole frame t0, to the outputs' float32 rounding (the window statistics' cumulative sums take the hidden
    # frames in and out again: exact in arithmetic, not bit for bit; the gradients below are exactly 0)
    torch.testing.assert_close(mu1[:, t0], mu0[:, t0], rtol=0, atol=2e-6)
    torch.testing.assert_close(var1[:, t0], var0[:, t0], rtol=0, atol=2e-6)
    # the same path with gradients: exactly 0 at every hidden sample of the original window
    for which in (1, 2):  # mu, var
        x = ob["movie"].clone().requires_grad_(True)
        _, *outs = _forward(net, dict(ob, movie=x), dev, None, region)
        outs[which - 1][:, t0, r0, c0].sum().backward()
        g = x.grad.abs().sum((0, 2, 3))
        assert torch.count_nonzero(g[t0 - gap:t0 + gap + 1]) == 0 and g[t0 - gap - 1] > 0 and g[t0 + gap + 1] > 0
    seen = dict(ob)
    seen["movie"] = ob["movie"].clone()
    seen["movie"][:, t0 + gap + 1, r0, c0] += 50.0  # the nearest visible frame
    with torch.no_grad():
        _, mu2, _ = _forward(net, seen, dev, None, region)
    assert (mu2[:, t0, r0, c0] - mu0[:, t0, r0, c0]).abs().min() > 1e-2
    # the injected window's outputs ignore the original window
    _, mu_a, _ = _forward(net, b, dev, None, region)
    other = dict(b, pair_movie=b["pair_movie"] + 99.0)
    _, mu_b, _ = _forward(net, other, dev, None, region)
    assert torch.equal(mu_a, mu_b)


def test_pair_loss_definition_and_gradients():
    """The terms are the weighted mean of (mu_inj - mu_orig)^2 / photon variance and of the squared log-variance
    difference over the paired items' loss voxels; only the injected outputs get gradients; no paired item: 0."""
    net = model()
    cfg = WindowConfig(out_frames=16, out_px=6, t_reach=16, s_reach=4)
    region = loss_region(cfg)
    dev = torch.device("cpu")
    b = batch()
    b, mu, var = _forward(net, b, dev, None, region)
    full_mu, full_var, _ = _pair_losses(net, b, mu, var, dev, None, region)
    rows = region[1]
    b["weight"][0, :, rows.start:rows.start + 3] = 0  # voxels without weight inside the loss region
    p_mu, p_var, n = _pair_losses(net, b, mu, var, dev, None, region)
    assert n == 2 and (p_mu != full_mu) and (p_var != full_var)  # the weights count
    ob, sel = pair_batch(b)
    with torch.no_grad():
        ob, mu_o, var_o = _forward(net, ob, dev, None, region)
    w = b["weight"][(sel,) + region]
    want_mu = (w * (mu[sel] - mu_o) ** 2 / _ref_var(b, region)[sel]).sum() / w.sum()  # the baseline loss's weight
    want_var = (w * (var[sel].log() - var_o.log()) ** 2).sum() / w.sum()
    torch.testing.assert_close(p_mu, want_mu)
    torch.testing.assert_close(p_var, want_var)
    assert p_mu > 0 and p_var > 0
    pm = b["pair_movie"].clone().requires_grad_(True)
    b2 = dict(b, pair_movie=pm)
    _, mu2, var2 = _forward(net, b2, dev, None, region)
    loss_mu, loss_var, _ = _pair_losses(net, b2, mu2, var2, dev, None, region)
    (loss_mu + loss_var).backward()
    assert pm.grad is None  # the original's outputs are a constant
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in net.parameters())
    z_mu, z_var, z_n = _pair_losses(net, dict(b, pair=torch.zeros(3, dtype=torch.float64)), mu, var, dev, None, region)
    assert z_n == 0 and float(z_mu) == 0 and float(z_var) == 0
    assert pair_batch({"movie": b["movie"]}) == (None, None)


def test_mixed_batches_fill_the_pair_fields():
    """Kinds without an original window get pair 0 and zeros, so they share batches with paired items."""

    class Kind(torch.utils.data.Dataset):
        def __init__(self, paired):
            self.paired = paired

        def __len__(self):
            return 100

        def __getitem__(self, i):
            item = {"movie": torch.full((4, 3, 3), float(i)), "mean_image": torch.ones(3, 3), "slow_rel": torch.ones(3, 3)}
            if self.paired:
                item.update(pair=torch.tensor(1.0), pair_movie=torch.zeros(4, 3, 3), pair_mean_image=torch.ones(3, 3),
                            pair_slow_rel=torch.ones(3, 3))
            return item

    keys = ("movie", "mean_image", "slow_rel", "pair", "pair_movie", "pair_mean_image", "pair_slow_rel")
    mw = MixedWindows({"real": Kind(False), "gfpinj": Kind(True)}, {"real": 0.5, "gfpinj": 0.5}, 8, batch=4, keys=keys)
    loader = torch.utils.data.DataLoader(mw, batch_size=4)
    for b in loader:
        assert set(b) == set(keys) | {"kind"}
        real = b["kind"] == 0
        assert (b["pair"][real] == 0).all() and (b["pair"][~real] == 1).all()
        assert (b["pair_movie"][real] == 0).all()
    assert fill_pairs({"movie": torch.ones(2)}, ["pair", "pair_movie", "pair_var_map", "other"]).keys() == {
        "pair", "pair_movie"}
    with pytest.raises(KeyError, match="lack other"):
        MixedWindows({"real": Kind(False)}, {"real": 1}, 2, keys=("movie", "other"))[0]


def test_train_with_the_paired_loss(tmp_path, capsys):
    """A run on loader-injected GFP fields with the paired loss: its terms in the step lines, the pair metrics of
    the validation set; without the gfpinj kind the loss is refused."""
    from slap2_f0.cli import main
    from test_gfpinject import MODEL, SESSION, write_field

    root = tmp_path / "reg" / SESSION / "motion_correction"
    write_field(root, stem="E1T4DMD1", seed=0)
    write_field(root, stem="E1T5DMD1", seed=1)
    out = tmp_path / "out"
    main(["train", str(tmp_path / "reg"), "--out", str(out), "--shares", "gfpinj=1", "--gfpinj_root",
          str(tmp_path / "reg"), "--gfpinj_holdout", "5", "--gfpinj_designs", "busy,large", "--pair_w_mu", "1",
          "--pair_w_var", "0.5"] + MODEL)
    log = capsys.readouterr().out
    assert "; pair mu " in log
    rows = list(csv.DictReader(open(out / "metrics.csv")))
    for k in ("gfpinj_pair_mu", "gfpinj_pair_var", "gfpinj_pair_leak", "gfpinj_pair_vratio"):
        assert all(np.isfinite(float(r[k])) for r in rows), k
    with pytest.raises(SystemExit, match="the paired loss needs"):
        main(["train", str(tmp_path / "reg"), "--out", str(tmp_path / "o2"), "--shares", "virtual=1",
              "--pair_w_mu", "1"] + MODEL)
    with pytest.raises(SystemExit, match="must be a weight"):
        main(["train", str(tmp_path / "reg"), "--out", str(tmp_path / "o3"), "--shares", "gfpinj=1",
              "--gfpinj_root", str(tmp_path / "reg"), "--pair_w_var", "-1"] + MODEL)


def test_mixed_kinds_without_statistics_files(tmp_path, capsys):
    """Sensor windows and loader-injected GFP windows in one run without --regstats (no statistics encoder): the
    batches carry no maps, with and without the paired loss."""
    from slap2_f0.cli import main
    from test_gfpinject import MODEL, SESSION, write_field
    from test_mixdata import SESSIONS, make_data

    data, _, _, _ = make_data(tmp_path, sessions=SESSIONS[:3], gfp=False)
    root = tmp_path / "gfpreg" / SESSION / "motion_correction"
    write_field(root, stem="E1T4DMD1", seed=0)
    run = ["--shares", "real=0.5,gfpinj=0.5", "--gfpinj_root", str(tmp_path / "gfpreg"), "--val_sessions", SESSIONS[2],
           "--real_edge_s", "0.5"] + MODEL
    main(["train", str(data), "--out", str(tmp_path / "out")] + run)
    main(["train", str(data), "--out", str(tmp_path / "out2"), "--pair_w_mu", "1"] + run)
    assert "; pair mu " in capsys.readouterr().out
