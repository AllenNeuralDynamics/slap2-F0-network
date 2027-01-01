"""The branches at the pixels that carry data only (sparse) give predict_trial's baselines."""

import argparse
import json
from dataclasses import asdict

import h5py
import numpy as np
import pytest
import torch

from slap2_f0 import sparse, stream
from slap2_f0.cli import main
from slap2_f0.data import WindowConfig
from slap2_f0.fieldfit import ValidMovie
from slap2_f0.io import TrialFile
from slap2_f0.model import ModelConfig, SlabBlindSpotNet
from slap2_f0.predict import predict_trial, valid_index
from slap2_f0.registered import check_speed_args, sparse_branches
from slap2_f0.stats import load_stats
from slap2_f0.stream import StreamPredictor
from test_stream import _active, _model, _synth_maps, _trial

CPU = torch.device("cpu")


def _masked_model(kind: str) -> tuple[SlabBlindSpotNet, WindowConfig]:
    """test_stream's models with the inputs masked at pixels that are not valid."""
    base = "stats_all" if kind.startswith("stats") else "edge_motion" if kind == "edge_motion" else "box"
    model, wcfg = _model(base)
    cfg = ModelConfig(**{**asdict(model.cfg), "mask_branch_inputs": True, "pool_to_arms": False})
    if kind in ("s8", "s8_radius_0"):  # s8_ft's kind: no normalised channels, no learned pooling weights, no edge or motion features
        cfg = ModelConfig(**{**asdict(_model("stats_all")[0].cfg), "pool_to_arms": False, "norm_channels": False,
                             "pool_weights": 0, "edge_features": False, "motion_features": False,
                             "subpixel_features": True, **({"box_radius": 0} if kind == "s8_radius_0" else {})})
    elif kind == "slab":
        cfg = ModelConfig(**{**asdict(_model("slab")[0].cfg), "mask_branch_inputs": True})
    elif kind == "shared":
        cfg = ModelConfig(**{**asdict(cfg), "hp_shared": True})
    elif kind in ("field", "field_only", "field_depth"):  # the changes that the whole field shares; the maps of the other trials
        cfg = ModelConfig(**{**asdict(_model("box" if kind == "field_only" else "stats_all")[0].cfg), "pool_to_arms": False,
                             "mask_branch_inputs": True, "shared_change": True, "others_maps": kind != "field_only",
                             "shared_images": "depth" if kind == "field_depth" else "modes"})
    elif kind == "fit":  # the field's changes fitted before the network, which then has no box
        cfg = ModelConfig(**{**asdict(_model("stats_all")[0].cfg), "pool_to_arms": False, "mask_branch_inputs": True,
                             "field_fit": True, "others_maps": True, "box_radius": -1, "pool_weights": 0, "hp_mod_in": False,
                             "quiet_pool_weight": False, "motion_features": False, "edge_features": False})
    elif kind == "full_resolution":
        cfg = ModelConfig(**{**asdict(cfg), "full_res_blocks": 3, "hp_full_res_blocks": 2, "downsample": 1})
    elif kind == "wide":  # several layers per resolution with growing dilations, as the released networks
        cfg = ModelConfig(**{**asdict(cfg), "temporal_dilations": [1, 2, 4, 2], "spatial_dilations": [1, 1, 1, 2],
                             "full_res_blocks": 2, "hp_temporal_dilations": [1, 2, 1], "hp_spatial_dilations": [1, 1, 2],
                             "hp_full_res_blocks": 2})
    return _active(cfg)


KINDS = ["slab", "box", "shared", "wide", "full_resolution", "edge_motion", "stats_all", "s8", "s8_radius_0", "field",
         "field_only", "field_depth", "fit"]


@pytest.fixture
def trial(tmp_path):
    fn = tmp_path / "s" / "Path1" / "trial_000.h5"
    fn.parent.mkdir(parents=True)
    _trial(fn, 2)
    return fn


def _run(fn, model, wcfg, sparse=True, **kw):
    st = load_stats([fn])[str(fn)]
    maps = _synth_maps(40, 58) if model.cfg.reads_maps else None
    with TrialFile(fn) as tr:
        rows, cols = valid_index(tr)
        if kw.pop("reference", False):
            return predict_trial(model, wcfg, tr, st, CPU, out_frames=40, rows=rows, cols=cols, maps=maps)
        sp = StreamPredictor(model, wcfg, CPU, None, pixel_block=50, layout="cl", sparse=sparse, **kw)
        return *sp.predict(tr, st, rows, cols, maps=maps), sp


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("kind", KINDS)
def test_sparse_matches_predict_trial(trial, monkeypatch, kind, fused):
    """Baselines and variances of the reference tiling, and more closely those of the rectangles (float32, CPU),
    for chunks shorter than the dilations, rectangles split into bands, one chunk for the whole trial, and
    convolutions in small blocks of rows."""
    model, wcfg = _masked_model(kind)
    mu_a, var_a = _run(trial, model, wcfg, reference=True)
    assert np.std(mu_a / mu_a.mean(0)) > 1e-3  # the network varies in time
    monkeypatch.setattr(stream, "FUSED", fused)
    tol = 1e-4 if kind == "fit" else 2e-5  # as large as the effect of rounding the movie at the trial's last frames
    for chunk, max_px, rows in ((5, 0, 1_000_000), (40, 600, 1000), (400, 0, 1_000_000)):
        monkeypatch.setattr(sparse, "GATHER_ROWS", rows)
        mu_b, var_b, _ = _run(trial, model, wcfg, chunk=chunk, max_px=max_px)
        for got, ref in ((mu_b, mu_a), (var_b, var_a)):
            np.testing.assert_allclose(got, ref, rtol=tol, atol=tol)
        if model.cfg.shared_change or model.cfg.field_fit:  # the rectangles do not take these inputs
            with pytest.raises(ValueError, match="shared_change|field_fit"):
                _run(trial, model, wcfg, sparse=False, chunk=chunk, max_px=max_px)
            continue
        mu_r, var_r, _ = _run(trial, model, wcfg, sparse=False, chunk=chunk, max_px=max_px)
        for got, rects in ((mu_b, mu_r), (var_b, var_r)):
            np.testing.assert_allclose(got, rects, rtol=3e-6, atol=3e-6)


def test_valid_pixels_in_place_of_the_movie(trial):
    """A network that fits the field first takes the valid pixels alone, and a fit made before, with the same result; frames
    that are discarded but still hold data do not enter, and the caller's values stay."""
    model, wcfg = _masked_model("fit")
    st, maps = load_stats([trial])[str(trial)], _synth_maps(40, 58)
    with TrialFile(trial) as tr:
        tr.discard = tr.discard.copy()
        tr.discard[60:64] = True
        rows, cols = valid_index(tr)
        movie = tr._f["movie"][tr.channel].astype(np.float32)
        movie[60:64] = 1e3
        sp = StreamPredictor(model, wcfg, CPU, None, chunk=40, pixel_block=50, layout="cl", sparse=True)
        want = sp.predict(tr, st, rows, cols, maps=maps, movie=movie)
        fit = sp.change
        raw = ValidMovie(movie, tr.valid)
        for more in ({"movie": raw}, {"movie": raw.without(tr.discard), "masked": True, "change": fit}):
            for a, b in zip(sp.predict(tr, st, rows, cols, maps=maps, **more), want):
                np.testing.assert_array_equal(a, b)
        assert (raw.values[60:64] == 1e3).all() and np.isfinite(want[0]).all()
        assert raw.without(np.zeros(len(movie), bool)) is raw


def test_per_frame_variance_factor(trial):
    """A checkpoint that reads the variance factor of every frame."""
    model, wcfg = _masked_model("box")
    model.cfg.frame_varfac = True
    with h5py.File(trial, "r+") as f:
        T, R, C = f["movie"].shape[1:]
        del f["varfac"]
        f["varfac"] = np.random.default_rng(3).uniform(0.2, 0.9, (T, R, C)).astype(np.float32)
    st = load_stats([trial])[str(trial)]
    out = []
    with TrialFile(trial) as tr:
        if not getattr(tr, "has_frame_varfac", False):
            pytest.skip("trial files here hold no per-frame variance factor")
        rows, cols = valid_index(tr)
        for sp in (False, True):
            out.append(StreamPredictor(model, wcfg, CPU, None, chunk=30, layout="cl", sparse=sp).predict(
                tr, st, rows, cols))
    for a, b in zip(*out):
        np.testing.assert_allclose(b, a, rtol=3e-5, atol=3e-5)


def test_only_pixels_near_data_are_computed(trial):
    """Far fewer pixels than the rectangles hold, and every output pixel among them."""
    model, wcfg = _masked_model("wide")
    _, _, sp = _run(trial, model, wcfg, chunk=64)
    with TrialFile(trial) as tr:
        n = int(tr.valid.sum())
    active, area = sum(sp.timings["active_px"]), sum(sp.timings["rect_px"])
    assert n <= active < 1.8 * n < area


def test_active_pixels_reach_and_need():
    """One valid pixel read by itself through two layers: the pixels the first layer reaches and the second
    still needs; a valid pixel out of reach of every output is left out."""
    valid, out = torch.zeros((2, 21, 21), dtype=torch.bool)
    valid[10, 10] = out[10, 10] = True
    valid[1, 1] = True
    cross = [(r, c) for r in (-1, 0, 1) for c in (-1, 0, 1)]
    act, low = sparse.active_pixels(valid, out, None, [cross, cross], [], 1)
    want = torch.zeros_like(valid)
    want[9:12, 9:12] = True
    assert low is None and torch.equal(act, want)


def test_out_of_memory_retries_give_the_same_output(trial, monkeypatch):
    """Running out of memory in the branches restarts the rectangle with half the chunk."""
    model, wcfg = _masked_model("s8")
    ref, _, _ = _run(trial, model, wcfg, chunk=64)
    step, calls = sparse.SparseCausal.step, []

    def failing(self, x):
        calls.append(x.shape[0])
        if x.shape[0] > 32 and len(calls) > 3:
            raise torch.OutOfMemoryError("CUDA out of memory (test)")
        return step(self, x)

    monkeypatch.setattr(sparse.SparseCausal, "step", failing)
    mu, _, sp = _run(trial, model, wcfg, chunk=64)
    assert sp.timings["oom_retries"] >= 1 and max(calls[-3:]) <= 32
    for k in ("active_px", "chunks_used"):  # the pass that ran out of memory is not in the report
        assert len(sp.timings[k]) == len(sp.timings["chunks"])
    np.testing.assert_allclose(mu, ref, rtol=3e-5, atol=3e-5)


@pytest.mark.parametrize("room, big", [(4 * 200 * sparse.STATE_BYTES, 1), (10 ** 12, 10 ** 9)])
def test_rectangles_split_to_fit(trial, monkeypatch, room, big):
    """Where the states of a rectangle's valid pixels, or the maps of all of its area, would not fit, it is halved;
    the tiles stay the same."""
    model, wcfg = _masked_model("box")
    sp = StreamPredictor(model, wcfg, CPU, None, layout="cl", sparse=True)
    with TrialFile(trial) as tr:
        sp._valid = np.asarray(tr.valid, bool)
    rects = stream.plan_rects(sp._valid, wcfg.out_px, wcfg.s_reach)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: (room, 0))
    monkeypatch.setattr(sparse, "AREA_BYTES", big)
    split = sp._split_by_valid(rects)
    assert len(split) > len(rects)
    assert sorted(t for r in split for t in r.tiles) == sorted(t for r in rects for t in r.tiles)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="float16 products run on a GPU")
def test_large_parts_that_cancel_do_not_overflow():
    """The part of a convolution that varies in time may be beyond float16 where its sum with the constant part is
    not: the two are added before rounding, as the dense convolution does."""
    conv = torch.nn.Conv3d(1, 1, (1, 1, 3), padding=(0, 0, 1)).cuda().half().requires_grad_(False)
    conv.bias.zero_()
    here = torch.zeros((1, 3), dtype=torch.bool, device="cuda")
    here[0, 1:] = True  # the pixel on the left is constant
    px = sparse.PixelList(here)
    # weights, constant pixel, the two others: active -80000 + constant 40000; active -40000 + constant 80000
    for w, still, (a, b), total in (([200, 200, -200], 200, (-200, 200), -40000),
                                    ([400, 200, 0], 200, (-200, 0), 40000)):
        conv.weight.copy_(torch.tensor(w, dtype=torch.float32).view(1, 1, 1, 1, 3))
        const = torch.full((1, 3, 1), float(still), device="cuda")
        f = sparse._ListConv(conv, px, px, sparse._offsets(conv), const, sparse._const_conv(conv), 4)
        x = torch.tensor([a, b], device="cuda").half().view(1, 1, 2, 1).repeat(5, 1, 1, 1)
        want = conv(torch.tensor([still, a, b], device="cuda").half().view(1, 1, 1, 1, 3))[0, 0, 0, 0, 1:]
        assert want[0] == total and torch.equal(f(x)[:, 0, 0, 0], want[:1].expand(5))


def test_stored_frames_at_some_pixels():
    """Frames are read at the pixels asked for, with the fill outside the trial."""
    plan = object.__new__(sparse.SparsePlan)
    plan.engine, plan.T = argparse.Namespace(device=CPU), 6
    a = torch.arange(24.0).view(6, 4)
    got = plan._frames(a, -1, 3, -5.0, {"cpu": torch.tensor([3, 0])})
    assert got.tolist() == [[-5, -5], [3, 0], [7, 4], [11, 8]]
    assert torch.equal(plan._frames(a, 4, 6, 0.0), a[4:])


def test_sparse_needs_the_stream_engine():
    def ns(**k):
        return argparse.Namespace(**{"fast": False, "engine": "tiles", "sparse": True, **k})
    with pytest.raises(SystemExit, match="--sparse needs --engine stream"):
        check_speed_args(ns())
    for ok in (ns(fast=True), ns(engine="stream"), ns(sparse=None), ns(sparse=False)):
        check_speed_args(ok)


def test_checkpoints_that_do_not_allow_it():
    """Inputs that are not masked, or pooled over neighbours: refused by the engine and by --sparse, and --fast
    leaves them on the rectangles."""
    ok, plain, arms = _masked_model("s8")[0].cfg, _model("box")[0].cfg, _model("stats_all")[0].cfg
    assert sparse.supported(ok) and not sparse.supported(plain) and not sparse.supported(arms)
    for kind in ("box", "stats_all"):
        with pytest.raises(ValueError, match="mask_branch_inputs"):
            StreamPredictor(*_model(kind), CPU, None, layout="cl", sparse=True)
    with pytest.raises(ValueError, match="layout"):
        StreamPredictor(*_masked_model("s8"), CPU, None, layout="ncdhw", sparse=True)

    def ns(**k):
        return argparse.Namespace(**{"fast": False, "sparse": None, "stream_layout": "cl", **k})
    assert sparse_branches(ns(fast=True), ok) and sparse_branches(ns(sparse=True), ok)
    assert not sparse_branches(ns(), ok) and not sparse_branches(ns(fast=True, sparse=False), ok)
    assert not sparse_branches(ns(fast=True), plain) and not sparse_branches(ns(fast=True, stream_layout="ncdhw"), ok)
    for bad, cfg in ((ns(sparse=True), plain), (ns(sparse=True, stream_layout="ncdhw"), ok)):
        with pytest.raises(SystemExit, match="--sparse needs"):
            sparse_branches(bad, cfg)


def test_fast_prediction_of_registered_movies(tmp_path):
    """--fast computes a masked checkpoint's branches at the pixels that carry data, --no-sparse does not; the
    files are the same to a float16 step, and the report says which ran."""
    from test_registered_speed import _alignment, _write_registered

    rng = np.random.default_rng(4)
    T, R, C = 200, 30, 34
    moco = tmp_path / "motion_correction"
    moco.mkdir()
    movie = rng.poisson(5.0 + 5 * rng.random((R, C)), (T, R, C)).astype(np.float32)
    movie[:, :6, :], movie[:, :, 20:28] = np.nan, np.nan
    _write_registered(moco, "E1T1DMD1", movie, np.full((T, R, C), 100, np.float32), "h5")
    _alignment(moco / "E1T1DMD1_ALIGNMENTDATA.h5", T, R, C, seed=1)
    model, wcfg = _masked_model("wide")
    ck = tmp_path / "ck.pt"
    torch.save({"model": model.state_dict(), "config": asdict(model.cfg), "window": asdict(wcfg), "step": 7}, ck)
    got = {}
    for name, extra in (("tiles", []), ("fast", ["--fast"]), ("rects", ["--fast", "--no-sparse"])):
        report = tmp_path / f"{name}.jsonl"
        main(["predict-registered", str(moco), "--ckpt", str(ck), "--device", "cpu", "--out", str(tmp_path / name),
              "--report", str(report)] + extra)
        with h5py.File(tmp_path / name / "E1T1DMD1_BASELINE-80Hz.h5", "r") as f:
            got[name] = [f[k][()].astype(np.float32) for k in ("baseline", "sd")]
        assert json.loads(report.read_text())["sparse"] == (name == "fast")
    for name in ("fast", "rects"):
        for a, b in zip(got["tiles"], got[name]):
            assert np.array_equal(np.isnan(a), np.isnan(b))
            np.testing.assert_allclose(b[np.isfinite(b)], a[np.isfinite(a)], rtol=2 ** -10, atol=1e-6)
