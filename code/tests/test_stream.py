"""Streaming inference (stream.StreamPredictor) gives predict_trial's baselines."""

from dataclasses import asdict

import h5py
import numpy as np
import pytest
import torch

from slap2_f0.data import WindowConfig
from slap2_f0.io import TrialFile
from slap2_f0.model import ModelConfig, SlabBlindSpotNet
from slap2_f0.predict import predict_trial, tile_origins, valid_index
from slap2_f0.stats import load_stats
from slap2_f0.stream import StreamPredictor, plan_rects
from test_blindspot import _activate_box


def _trial(fn, seed, T=150, R=40, C=58):
    """A trial with two imaged regions apart (two rectangles), an unimaged
    corner, discarded frames and one event."""
    rng = np.random.default_rng(seed)
    base = 5.0 + rng.random((R, C)).astype(np.float32) * 5
    drift = 1 + 0.1 * np.sin(np.arange(T) / 9.0)[:, None, None]
    movie = rng.poisson(base * drift).astype(np.float32)[None]
    act = np.zeros_like(movie)
    act[0, 30:36, 8:12, 8:12] = 6.0
    movie += act
    valid = np.zeros((R, C), np.uint8)
    valid[2:20, 1:15] = 1
    valid[5:9, 3:6] = 0
    valid[22:39, 40:57] = 1
    discard = np.zeros(T, np.uint8)
    discard[[40, 41, 99]] = 1
    sup = np.zeros((R, C), np.uint8)
    sup[7:13, 7:13] = 1
    with h5py.File(fn, "w") as f:
        f["movie"] = movie
        f["activity"] = act
        f["mean_image"] = movie.mean(1)
        vf = (0.2 + 0.4 * rng.random((R, C))).astype(np.float32)
        f["varfac"] = vf
        f["mask/valid"] = valid
        f["mask/labeled"] = sup
        f["mask/footprint_support"] = sup
        f["frame/discard"] = discard
        f.attrs["nSources"] = 1


def _model(kind: str) -> tuple[SlabBlindSpotNet, WindowConfig]:
    """Small models of each kind; pooled scales beyond the reach and the whole
    window (0), so the pooled features depend on the tile's window as in the
    released checkpoints."""
    torch.manual_seed(5)
    cfg = ModelConfig(gap=2, width=4, temporal_dilations=[1, 2, 4], spatial_dilations=[1, 1, 2], full_res_blocks=1,
                      window_reach=6, checkpoint=False, branch_mlp=1, fuse_blocks=2, pointwise_init="zero_out")
    if kind != "slab":
        cfg = ModelConfig(**{**asdict(cfg), "box_radius": 1, "hp_width": 4, "hp_temporal_dilations": [1, 2],
                             "hp_spatial_dilations": [1, 1], "hp_full_res_blocks": 1, "pool_scales": [2, 9, 0]})
    if kind == "shared":
        cfg = ModelConfig(**{**asdict(cfg), "hp_shared": True})
    if kind == "edge_motion":
        cfg = ModelConfig(**{**asdict(cfg), "edge_features": True, "motion_features": True})
    if kind in ("stats_all", "stats_session"):
        cfg = ModelConfig(**{
            **asdict(cfg), "edge_features": True, "motion_features": True,
            "stats_width": 6, "campbell_features": True, "count_features": True, "svd_features": True,
            "mask_branch_inputs": True, "hp_mod_in": True, "norm_channels": True,
            "pool_weights": 2, "quiet_pool_weight": True, "pool_to_arms": True, "arm_scales": [2],
            "session_maps": kind == "stats_session",
        })
    return _active(cfg)


def _active(cfg: ModelConfig) -> tuple[SlabBlindSpotNet, WindowConfig]:
    """A small model of this configuration whose layers all act, and its windows."""
    torch.manual_seed(5)
    model = SlabBlindSpotNet(cfg).eval()
    _activate_box(model)
    for m in model.modules():  # zero_out / Modulation start at the identity: make them act
        if type(m).__name__ == "PointwiseBlock":
            torch.nn.init.normal_(m.w2.weight, std=0.3)
        elif type(m).__name__ == "Modulation":
            for layer in m.layers:
                torch.nn.init.normal_(layer.weight, std=0.2)
                torch.nn.init.normal_(layer.bias, std=0.1)
    for head in [model.head_mu, model.head_var, model.head_mix] + ([model.head_edge] if model.head_edge else []) + (
            [model.head_shared] if model.head_shared else []) + ([model.head_fit] if model.head_fit else []):
        torch.nn.init.normal_(head.weight, std=0.3)
    s_reach = max(cfg.spatial_reach, 14) if cfg.stats_width else cfg.spatial_reach
    wcfg = WindowConfig(out_frames=16, out_px=8, t_reach=cfg.gap + 1 + cfg.temporal_reach, s_reach=s_reach)
    return model, wcfg


def _synth_maps(R: int, C: int, seed: int = 9) -> dict[str, np.ndarray]:
    """Synthetic trial maps covering ALL_MAPS (and the session's, ``sess_<map>`` and ``sess_mean``, and the other
    trials', ``others_<map>``) for StatsEncoder parity tests."""
    from slap2_f0.othertrials import NAMES
    from slap2_f0.trialmaps import ALL_MAPS
    g = np.random.default_rng(seed)
    out = {}
    for k in ALL_MAPS + tuple(f"sess_{k}" for k in ALL_MAPS) + ("sess_mean",):
        a = g.standard_normal((R, C)).astype(np.float32)
        if k in ("var_ph", "n_fast", "n_blocks", "sess_var_ph", "sess_n_fast", "sess_n_blocks", "sess_mean"):
            a = np.abs(a) * 20.0 + 2.0
        elif k in ("excess_var_ratio", "fast_skew", "svd_var_share"):
            a = np.abs(a) * 0.5
        out[k] = a
    for k in NAMES:
        out[k] = g.standard_normal((R, C)).astype(np.float32) * (0.3 if k.endswith("skew_rel") else 1.0)
    out["others_svd_var_share"] = np.abs(out["others_svd_var_share"]) * 0.1
    out["others_n"] = np.where(g.random((R, C)) < 0.9, 7.0, 0.0).astype(np.float32)
    for k in NAMES[:-1]:
        out[k][out["others_n"] == 0] = np.nan
    out["depth_rel"] = np.where(out["others_n"] > 0, 0.2 * g.standard_normal((R, C)), np.nan).astype(np.float32)
    out["depth_n"] = out["others_n"]
    out["sync_rel"] = np.where(out["others_n"] > 0, np.clip(0.5 + 0.2 * g.standard_normal((R, C)), 0, None), np.nan).astype(np.float32)
    return out


def test_rectangles_hold_every_tile_window():
    """Each tile is in one rectangle that contains its whole window, corners
    at the windows' parity and sizes even."""
    want = np.zeros((60, 90), bool)
    want[3:20, 2:30] = True
    want[40:58, 70:88] = True
    want[25:30, 5:8] = True
    op, sR = 8, 5
    tiles = {(r0, c0) for r0, cs in tile_origins(want, op) for c0 in cs}
    for max_px in (0, 900):
        rects = plan_rects(want, op, sR, max_px)
        seen = [t for r in rects for t in r.tiles]
        assert sorted(seen) == sorted(tiles)
        for r in rects:
            assert (r.r1 - r.r0) % 2 == 0 and (r.c1 - r.c0) % 2 == 0
            for r0, c0 in r.tiles:
                assert r.r0 <= r0 - sR and r0 + op + sR <= r.r1 and r.c0 <= c0 - sR and c0 + op + sR <= r.c1
                assert (r.r0 - (r0 - sR)) % 2 == 0 and (r.c0 - (c0 - sR)) % 2 == 0
    assert len(plan_rects(want, op, sR, 900)) > len(plan_rects(want, op, sR, 0))


@pytest.mark.parametrize("kind", ["slab", "box", "shared", "edge_motion", "stats_all", "stats_session"])
@pytest.mark.parametrize("chunk,max_px,layout", [(7, 0, "ncdhw"), (5, 0, "cl"), (40, 600, "cl"), (400, 0, "cl")])
def test_stream_matches_predict_trial(tmp_path, kind, chunk, max_px, layout):
    """Same baselines and variances as the reference tiling (float32, CPU), for
    chunks shorter than the dilations, rectangles split into bands, one chunk
    for the whole trial, and both layouts (the reference's and channels-last)."""
    fn = tmp_path / "s" / "Path1" / "trial_000.h5"
    fn.parent.mkdir(parents=True)
    _trial(fn, 2)
    model, wcfg = _model(kind)
    st = load_stats([fn])[str(fn)]
    maps = _synth_maps(40, 58) if model.cfg.stats_width else None
    cpu = torch.device("cpu")
    with TrialFile(fn) as tr:
        rows, cols = valid_index(tr)
        mu_a, var_a = predict_trial(model, wcfg, tr, st, cpu, out_frames=40, rows=rows, cols=cols, maps=maps)
        sp = StreamPredictor(model, wcfg, cpu, None, chunk=chunk, max_px=max_px, pixel_block=50, layout=layout)
        mu_b, var_b = sp.predict(tr, st, rows, cols, maps=maps)
    assert np.isfinite(mu_b).all() and np.isfinite(var_b).all()
    assert np.std(mu_a / mu_a.mean(0)) > 1e-3  # the activated network varies in time
    np.testing.assert_allclose(mu_b, mu_a, rtol=2e-5, atol=2e-5)
    np.testing.assert_allclose(var_b, var_a, rtol=2e-5, atol=2e-5)


def test_pooled_features_at_equal_the_full_map():
    """pooled_features_at gives the full map's values at the chosen pixels, bit for bit."""
    from slap2_f0.model import make_inputs, pooled_features
    from slap2_f0.stream import pooled_features_at

    rng = np.random.default_rng(6)
    movie = torch.from_numpy(rng.poisson(8.0, (1, 30, 20, 22)).astype(np.float32))
    movie[:, :, :3, :4] = float("nan")
    mi = movie.nanmean(1)
    one = torch.ones(1)
    x = make_inputs(movie, mi, torch.ones_like(mi), one, mi * 1.5, one * 2)
    r, c = torch.arange(5, 15), torch.arange(4, 18)
    full = pooled_features(x, 3, 27, 1, [2, 6, 0])
    got = pooled_features_at(x, 3, 27, 1, [2, 6, 0], r, c)
    assert torch.equal(got, full[:, :, :, 5:15, 4:18])
    weights = torch.from_numpy(rng.uniform(0.2, 2.0, (1, 3, 20, 22)).astype(np.float32))
    full_w = pooled_features(x, 3, 27, 1, [2, 6, 0], weights=weights)
    got_w = pooled_features_at(x, 3, 27, 1, [2, 6, 0], r, c, weights=weights)
    assert torch.equal(got_w, full_w[:, :, :, 5:15, 4:18])


def test_unsupported_checkpoints_are_refused():
    """Geometries the rectangles or streams cannot reproduce raise before any work."""
    from dataclasses import replace
    from slap2_f0.stream import check_supported

    model, wcfg = _model("box")
    check_supported(model.cfg, wcfg)
    for change, match in ((dict(varfac_norm="window"), "varfac_norm"), (dict(downsample=4), "spatial downsampling"),
                          (dict(hp_temporal_dilations=[64, 64]), "temporal reach")):
        cfg = ModelConfig(**{**asdict(model.cfg), **change})
        with pytest.raises(ValueError, match=match):
            check_supported(cfg, wcfg)
    with pytest.raises(ValueError, match="even tile"):
        check_supported(model.cfg, replace(wcfg, out_px=7))
    # stats_width, norm_channels, pool_weights, and bounded pool_to_arms are supported when s_reach covers them
    ok_stats, ok_wcfg = _model("stats_all")
    check_supported(ok_stats.cfg, ok_wcfg)
    with pytest.raises(ValueError, match="s_reach"):
        check_supported(ok_stats.cfg, replace(ok_wcfg, s_reach=ok_stats.cfg.spatial_reach - 1))
    for bad_scales in ([2, 0], [-1]):
        with pytest.raises(ValueError, match="whole-window arm_scales"):
            check_supported(ModelConfig(**{**asdict(ok_stats.cfg), "arm_scales": bad_scales}), ok_wcfg)
    with pytest.raises(ValueError, match="pool_to_arms reach"):
        check_supported(ModelConfig(**{**asdict(ok_stats.cfg), "arm_scales": [16]}), ok_wcfg)
    with pytest.raises(ValueError, match="window statistics"):
        check_supported(ModelConfig(**{**asdict(model.cfg), "window_reach": wcfg.t_reach}), wcfg)


def test_speed_arguments_are_checked():
    """A batch of 0 tiles (all-NaN output) and other impossible sizes are refused."""
    from argparse import Namespace

    from slap2_f0.registered import check_speed_args

    ok = dict(batch=1, stream_frames=256, prefetch=0, stream_px=0, out_frames=0)
    check_speed_args(Namespace(**ok))
    for name, bad in (("batch", 0), ("batch", -2), ("stream_frames", 0), ("prefetch", -1), ("out_frames", -5)):
        with pytest.raises(SystemExit):
            check_speed_args(Namespace(**{**ok, name: bad}))


@pytest.mark.parametrize("layout,where", [("ncdhw", "causal"), ("cl", "causal"), ("cl", "stats"), ("cl", "pooled")])
def test_out_of_memory_retries_give_the_same_output(tmp_path, monkeypatch, layout, where):
    """Running out of memory part way through a rectangle restarts it with half
    the chunk (and, channels-last, smaller statistics and pooled passes): the
    output equals an uninterrupted run, and the retry is counted."""
    import slap2_f0.stream as sm

    fn = tmp_path / "s" / "Path1" / "trial_000.h5"
    fn.parent.mkdir(parents=True)
    _trial(fn, 3)
    model, wcfg = _model("box")
    st = load_stats([fn])[str(fn)]
    cpu = torch.device("cpu")
    with TrialFile(fn) as tr:
        rows, cols = valid_index(tr)
        ref, _ = StreamPredictor(model, wcfg, cpu, None, chunk=64, layout=layout).predict(tr, st, rows, cols)
        calls = []
        if where == "causal":  # in the network's chunks, part way through each rectangle
            cls = sm._CausalStateCL if layout == "cl" else sm._CausalState
            orig = cls.step

            def failing(self, x):
                n = x.shape[0] if layout == "cl" else x.shape[2]
                calls.append(n)
                if n > 32 and len(calls) > 3:
                    raise torch.OutOfMemoryError("CUDA out of memory (test)")
                return orig(self, x)

            monkeypatch.setattr(cls, "step", failing)
        elif where == "stats":  # in the statistics pass, on its full pixel block
            orig_s = sm.blind_window_stats

            def failing(m, v, *a):
                calls.append(m.shape[2])
                if m.shape[2] > 64:  # blocks of the test's pixel_block (100); 64 after a retry
                    raise torch.OutOfMemoryError("CUDA out of memory (test)")
                return orig_s(m, v, *a)

            monkeypatch.setattr(sm, "blind_window_stats", failing)
        else:  # in the pooled pass, on its longest chunks
            orig_p = sm.pooled_features_at

            def failing(x, *a, **k):
                calls.append(x.shape[2])
                if x.shape[2] > 140:  # the whole trial (150 + 7 frames); 128 + 7 after two retries
                    raise torch.OutOfMemoryError("CUDA out of memory (test)")
                return orig_p(x, *a, **k)

            monkeypatch.setattr(sm, "pooled_features_at", failing)
        sp = StreamPredictor(model, wcfg, cpu, None, chunk=64, layout=layout, pixel_block=100)
        mu, _ = sp.predict(tr, st, rows, cols)
    assert calls and sp.timings["oom_retries"] >= 1 and min(sp.timings["chunks"]) <= 32
    if layout == "cl":  # the passes that do not follow the chunk shrank as well
        assert sp.timings["pooled_frames"] < 512 and sp.timings["stats_block"] < sp.pixel_block
    np.testing.assert_allclose(mu, ref, rtol=2e-5, atol=2e-5)


def test_linear_in_row_blocks_gives_the_same_output(tmp_path, monkeypatch):
    """A pointwise layer with more rows than ``LIN_MAX_ROWS`` runs in blocks
    of rows (cuBLASLt refuses 9-12 M rows on an A10G): the same baselines as
    one linear per call, for a block size that splits every layer's rows."""
    import slap2_f0.stream as sm

    fn = tmp_path / "s" / "Path1" / "trial_000.h5"
    fn.parent.mkdir(parents=True)
    _trial(fn, 2)
    model, wcfg = _model("stats_all")
    st = load_stats([fn])[str(fn)]
    maps = _synth_maps(40, 58)
    cpu = torch.device("cpu")
    with TrialFile(fn) as tr:
        rows, cols = valid_index(tr)
        ref = StreamPredictor(model, wcfg, cpu, None, chunk=40, layout="cl").predict(tr, st, rows, cols, maps=maps)
        blocks = []
        orig = sm.F.linear

        def counted(x, *a):
            blocks.append(x.numel() // x.shape[-1])
            return orig(x, *a)

        monkeypatch.setattr(sm, "LIN_MAX_ROWS", 97)
        monkeypatch.setattr(sm.F, "linear", counted)
        got = StreamPredictor(model, wcfg, cpu, None, chunk=40, layout="cl").predict(tr, st, rows, cols, maps=maps)
    assert blocks and max(blocks) <= 97 and blocks.count(97) > 10  # the rows were split
    for a, b in zip(got, ref):
        np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-6)


def test_linux_cgroup_memory_caps_host_memory_gb(tmp_path):
    """_linux_memory_gb caps /proc/meminfo totals and available RAM using
    cgroup v2 (memory.max / memory.current) and cgroup v1 limits."""
    from slap2_f0.predict import _linux_memory_gb, host_memory_gb

    meminfo = tmp_path / "meminfo"
    meminfo.write_text(f"MemTotal:       {64 * 2**20} kB\nMemAvailable:   {48 * 2**20} kB\n")
    v2_max, v2_cur = tmp_path / "memory.max", tmp_path / "memory.current"
    v1_lim, v1_use = tmp_path / "limit_in_bytes", tmp_path / "usage_in_bytes"
    cgroups = ((v2_max, v2_cur), (v1_lim, v1_use))

    # Unlimited cgroup v2 ("max") and huge cgroup v1 sentinel (>= 1 << 50): host /proc/meminfo applies
    v2_max.write_text("max\n")
    v1_lim.write_text(f"{1 << 60}\n")
    assert _linux_memory_gb(meminfo, cgroups) == pytest.approx((64.0, 48.0))

    # 16 GiB cgroup v2 container with 4 GiB in use on a 64 GiB host -> (16.0, 12.0)
    v2_max.write_text(f"{16 * 2**30}\n")
    v2_cur.write_text(f"{4 * 2**30}\n")
    assert _linux_memory_gb(meminfo, cgroups) == pytest.approx((16.0, 12.0))

    # cgroup v1 16 GiB container with 5 GiB in use when cgroup v2 is absent -> (16.0, 11.0)
    v2_max.unlink()
    v1_lim.write_text(f"{16 * 2**30}\n")
    v1_use.write_text(f"{5 * 2**30}\n")
    assert _linux_memory_gb(meminfo, cgroups) == pytest.approx((16.0, 11.0))

    # Nested cgroup v2 hierarchy resolved via /proc/self/cgroup when root is unlimited ("max")
    v2_root = tmp_path / "cg2"
    nested = v2_root / "system.slice" / "container.scope"
    nested.mkdir(parents=True)
    (v2_root / "memory.max").write_text("max\n")
    (nested / "memory.max").write_text(f"{16 * 2**30}\n")
    (nested / "memory.current").write_text(f"{6 * 2**30}\n")
    proc_cg = tmp_path / "self_cgroup"
    proc_cg.write_text("0::/system.slice/container.scope\n")
    assert _linux_memory_gb(meminfo, None, proc_cg, v2_root, tmp_path / "no_v1") == pytest.approx((16.0, 10.0))

    # Cache-heavy cgroup v2: 15.5 GiB current usage, of which 12 GiB is inactive_file (1 GiB shmem)
    # and 0.5 GiB slab_reclaimable -> reclaimable = (12 - 1) + 0.5 = 11.5 GiB -> eff_used = 4.0 GiB -> avail = 12.0 GiB
    (nested / "memory.current").write_text(f"{int(15.5 * 2**30)}\n")
    (nested / "memory.stat").write_text(
        f"anon {3 * 2**30}\ninactive_file {12 * 2**30}\nshmem {1 * 2**30}\nslab_reclaimable {int(0.5 * 2**30)}\n"
    )
    assert _linux_memory_gb(meminfo, None, proc_cg, v2_root, tmp_path / "no_v1") == pytest.approx((16.0, 12.0))

    # Cache-heavy cgroup v1 with tighter ancestor cap (ancestor 16 GiB, child 32 GiB):
    # usage 15 GiB, total_inactive_file 11 GiB, total_shmem 1 GiB -> reclaim = 10 GiB -> eff_used = 5 GiB -> avail = 11 GiB
    v1_root = tmp_path / "cg1_mem"
    v1_parent = v1_root / "kubepods"
    v1_leaf = v1_parent / "pod1"
    v1_leaf.mkdir(parents=True)
    (v1_parent / "memory.limit_in_bytes").write_text(f"{16 * 2**30}\n")
    (v1_parent / "memory.usage_in_bytes").write_text(f"{15 * 2**30}\n")
    (v1_parent / "memory.stat").write_text(f"total_inactive_file {11 * 2**30}\ntotal_shmem {1 * 2**30}\n")
    (v1_leaf / "memory.limit_in_bytes").write_text(f"{32 * 2**30}\n")
    (v1_leaf / "memory.usage_in_bytes").write_text(f"{15 * 2**30}\n")
    (v1_leaf / "memory.stat").write_text(f"total_inactive_file {11 * 2**30}\ntotal_shmem {1 * 2**30}\n")
    proc_cg_v1 = tmp_path / "self_cgroup_v1"
    proc_cg_v1.write_text("5:memory:/kubepods/pod1\n")
    assert _linux_memory_gb(meminfo, None, proc_cg_v1, tmp_path / "no_v2", v1_root) == pytest.approx((16.0, 11.0))

    tot, avail = host_memory_gb()
    if tot is not None:
        assert tot > 0 and avail is not None and 0 <= avail <= tot


def test_store_pin_memory_and_host_ram_oom_shrink(tmp_path, monkeypatch):
    """StreamPredictor._store uses pin_memory=False on <= 24 GB RAM hosts,
    pin_memory=True only on > 24 GB CUDA hosts with ample available RAM, and
    triggers predict()'s OOM shrink retry cleanly when avail_gb is too small."""
    import slap2_f0.stream as sm

    model, wcfg = _model("box")
    pinned_calls = []
    orig_empty = torch.empty

    def fake_empty(shape, *args, **kwargs):
        if shape != ():
            pinned_calls.append(bool(kwargs.get("pin_memory", False)))
        kw = dict(kwargs)
        kw["pin_memory"] = False  # allow running on CPU-only torch builds
        return orig_empty(shape, *args, **kw)

    monkeypatch.setattr(torch, "empty", fake_empty)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a, **k: (64 * 1024, 15 * 2**30))  # force CPU spill
    sp_cuda = StreamPredictor(model, wcfg, torch.device("cuda"), torch.float16)

    # 16 GB host RAM: spilled CPU store must use pageable memory (pin_memory=False)
    monkeypatch.setattr(sm, "host_memory_gb", lambda: (16.0, 12.0))
    t16 = sp_cuda._store((128, 64), torch.float32, 0.25)
    assert t16.device.type == "cpu" and pinned_calls[-1] is False

    # 64 GB host RAM with ample free memory: pin_memory=True
    monkeypatch.setattr(sm, "host_memory_gb", lambda: (64.0, 48.0))
    sp_cuda._store((128, 64), torch.float32, 0.25)
    assert pinned_calls[-1] is True

    # Store > 65% of available host RAM raises _HostStoreBudgetExceeded, and cumulative stores count together
    monkeypatch.setattr(sm, "host_memory_gb", lambda: (16.0, 0.00001))
    with pytest.raises(sm._HostStoreBudgetExceeded, match="exceed safe available host RAM"):
        sp_cuda._store((128, 64), torch.float32, 0.25)

    # Three stores each at 40% of budget: first two succeed (80%), third exceeds 100% and raises!
    sp_cuda._rect_ram_tot = 16.0
    sp_cuda._rect_host_budget = 100_000
    sp_cuda._rect_host_used = 0
    sp_cuda._store((10_000,), torch.float32, 0.25)  # 40_000 B (40%)
    sp_cuda._store((10_000,), torch.float32, 0.25)  # 80_000 B (80%)
    with pytest.raises(sm._HostStoreBudgetExceeded):
        sp_cuda._store((10_000,), torch.float32, 0.25)  # 120_000 B (> 100%)
    sp_cuda._rect_ram_tot = sp_cuda._rect_host_budget = None
    sp_cuda._rect_host_used = 0

    # End-to-end: when a multi-tile rectangle's cumulative host stores exceed budget, predict() splits
    # rect.tiles into smaller rectangles (reducing N) and produces identical predictions!
    monkeypatch.setattr(torch, "empty", orig_empty)
    fn = tmp_path / "s" / "Path1" / "trial_000.h5"
    fn.parent.mkdir(parents=True)
    _trial(fn, 7, T=150, R=40, C=58)  # valid[2:20, 1:15] spans multiple 8x8 tiles in one connected Rect
    st = load_stats([fn])[str(fn)]
    cpu = torch.device("cpu")
    with TrialFile(fn) as tr:
        rows, cols = valid_index(tr)
        w_multi = WindowConfig(out_frames=wcfg.out_frames, out_px=8, t_reach=wcfg.t_reach, s_reach=wcfg.s_reach)
        monkeypatch.setattr(sm, "host_memory_gb", lambda: (16.0, 12.0))
        ref, _ = StreamPredictor(model, w_multi, cpu, None, chunk=64, layout="cl").predict(tr, st, rows, cols)

        # Compute exact single-store peak on the unsplit first rect (~240 px * 150 * 4 B * 3 wst + pf + hf)
        # so cumulative stores exceed budget on the multi-tile rect while fitting after splitting tiles!
        sp = StreamPredictor(model, w_multi, cpu, None, chunk=64, layout="cl")
        monkeypatch.setattr(sm, "host_memory_gb", lambda: (16.0, 0.0008))
        mu, _ = sp.predict(tr, st, rows, cols)
        assert sp.timings["host_splits"] >= 1
        np.testing.assert_allclose(mu, ref, rtol=2e-5, atol=2e-5)

        # Persistent exhaustion below even a single tile raises MemoryError cleanly
        monkeypatch.setattr(sm, "host_memory_gb", lambda: (16.0, 0.000001))
        with pytest.raises(MemoryError, match="exceed safe available host RAM"):
            StreamPredictor(model, w_multi, cpu, None, chunk=32, layout="cl").predict(tr, st, rows, cols)

        # Real planner output on a wide 96x512 grid (out_px=48, s_reach=27, max_px=24_576):
        # splits within row bands so every emitted Rect satisfies rect.area <= 24_576 and even parity!
        wide_want = np.ones((96, 512), dtype=bool)
        planned_15g = sm.plan_rects(wide_want, 48, 27, 24_576)
        assert planned_15g and all(r.area <= 24_576 for r in planned_15g)
        assert all((r.r1 - r.r0) % 2 == 0 and (r.c1 - r.c0) % 2 == 0 for r in planned_15g)
        all_tiles = [t for r in planned_15g for t in r.tiles]
        expected_tiles = [(r0, c0) for r0, cs in tile_origins(wide_want, 48) for c0 in cs]
        assert sorted(all_tiles) == sorted(expected_tiles) and len(all_tiles) == len(set(all_tiles))

        # Automatic max_px is capped to 24_576 on <= 17 GiB GPUs (e.g. T4), uncapped on larger GPUs,
        # tested through the real unmocked plan_rects!
        seen_rects = []
        monkeypatch.setattr(torch.Tensor, "to", lambda self, *a, **k: self)
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a, **k: (14 * 2**30, 15 * 2**30))

        class _Stop(Exception):
            pass

        orig_plan = sm.plan_rects

        def spy_plan(want, op, sR, max_px=0):
            rects_out = orig_plan(want, op, sR, max_px)
            seen_rects.append((max_px, rects_out))
            raise _Stop

        monkeypatch.setattr(sm, "plan_rects", spy_plan)
        for total_gib in (15, 24):
            monkeypatch.setattr(
                torch.cuda, "get_device_properties",
                lambda _d, g=total_gib: type("P", (), {"total_memory": g * 2**30})(),
            )
            with pytest.raises(_Stop):
                StreamPredictor(model, wcfg, torch.device("cuda"), torch.float16, chunk=256, layout="cl").predict(
                    tr, st, rows, cols
                )
        assert seen_rects[0][0] == 24_576 and all(r.area <= 24_576 for r in seen_rects[0][1])
        assert seen_rects[1][0] > 24_576


@pytest.mark.parametrize("kind", ["slab", "box", "shared", "edge_motion", "stats_all", "stats_session"])
def test_fused_ops_match_predict_trial(tmp_path, kind):
    """--fused_ops (GELU in place, one-pass residuals and modulation) gives the reference's baselines
    to rounding (float32, CPU, channels-last)."""
    from slap2_f0 import stream

    fn = tmp_path / "s" / "Path1" / "trial_000.h5"
    fn.parent.mkdir(parents=True)
    _trial(fn, 2)
    model, wcfg = _model(kind)
    st = load_stats([fn])[str(fn)]
    maps = _synth_maps(40, 58) if model.cfg.stats_width else None
    cpu = torch.device("cpu")
    with TrialFile(fn) as tr:
        rows, cols = valid_index(tr)
        mu_a, var_a = predict_trial(model, wcfg, tr, st, cpu, out_frames=40, rows=rows, cols=cols, maps=maps)
        stream.set_fused(True)
        try:
            sp = StreamPredictor(model, wcfg, cpu, None, chunk=5, max_px=600, pixel_block=50, layout="cl")
            with torch.no_grad():
                mu_b, var_b = sp.predict(tr, st, rows, cols, maps=maps)
        finally:
            stream.set_fused(False)
    np.testing.assert_allclose(mu_b, mu_a, rtol=2e-5, atol=2e-5)
    np.testing.assert_allclose(var_b, var_a, rtol=2e-5, atol=2e-5)


def test_fused_residual_keeps_the_reference_promotion():
    """With autocast-like dtypes (float32 alpha, half activations) the fused residual promotes as the
    reference does; with one dtype it is one in-place add (the same values to rounding)."""
    from slap2_f0 import stream
    from slap2_f0.model import _residual

    x = torch.randn(4, 3, 5, 8, dtype=torch.float16)
    h = torch.randn(4, 3, 5, 8, dtype=torch.float16)
    alpha = torch.tensor([0.37])
    stream.set_fused(True)
    try:
        with torch.no_grad():
            got = stream._residual_cl(x.clone(), alpha, h.clone())
            assert got.dtype == _residual(x.clone(), alpha, h.clone()).dtype == torch.float32
            same = stream._residual_cl(x.float(), alpha, h.float())
        torch.testing.assert_close(same, x.float() + alpha * h.float())
        gb = (torch.randn(1, 3, 5, 8), torch.randn(1, 3, 5, 8))
        with torch.no_grad():
            torch.testing.assert_close(stream._apply_mod_cl(h.float(), gb), h.float() * (1 + gb[0]) + gb[1])
    finally:
        stream.set_fused(False)


def test_compiled_steps_reuse_fall_back_and_pass_oom(monkeypatch):
    """_run_compiled: one compiled form per step, reused; a step that fails to compile (at creation or at
    its first call) runs eagerly from then on; a CUDA out-of-memory error (also a driver's) is passed on,
    keeping the compiled form (the engine's retry with smaller chunks uses it again)."""
    from slap2_f0 import stream

    made = []

    def fake_compile(fn, **kw):
        made.append(fn)

        def compiled(*a):
            compiled.calls += 1
            if compiled.oom is not None:
                raise compiled.oom
            return fn(*a) + 1  # marks the compiled path

        compiled.calls, compiled.oom = 0, None
        return compiled

    def eager(x):
        return x * 2

    monkeypatch.setattr(stream, "_COMPILED", {})
    monkeypatch.setattr(torch, "compile", fake_compile)
    x = torch.ones(3)
    assert torch.equal(stream._run_compiled("step", eager, x), x * 2 + 1)
    assert torch.equal(stream._run_compiled("step", eager, x), x * 2 + 1)
    assert len(made) == 1 and stream._COMPILED["step"].calls == 2  # compiled once, reused
    for oom in (
        torch.cuda.OutOfMemoryError("CUDA out of memory (test)"),
        RuntimeError("CUDA driver error: out of memory (test)"),  # a driver's, as the engine's _is_oom
    ):
        stream._COMPILED["step"].oom = oom
        with pytest.raises(type(oom)):
            stream._run_compiled("step", eager, x)
        assert stream._COMPILED["step"] is not eager  # kept for the retry
    stream._COMPILED["step"].oom = None
    assert torch.equal(stream._run_compiled("step", eager, x), x * 2 + 1)

    def failing_call(fn, **kw):
        def compiled(*a):
            raise RuntimeError("inductor failed (test)")
        return compiled

    monkeypatch.setattr(torch, "compile", failing_call)
    assert torch.equal(stream._run_compiled("call", eager, x), x * 2)  # eager result, once
    assert stream._COMPILED["call"] is eager
    assert torch.equal(stream._run_compiled("call", eager, x), x * 2)

    def failing_creation(fn, **kw):
        raise RuntimeError("no backend (test)")

    monkeypatch.setattr(torch, "compile", failing_creation)
    assert torch.equal(stream._run_compiled("create", eager, x), x * 2)
    assert stream._COMPILED["create"] is eager


@pytest.mark.parametrize("given,where_it_compiles,elsewhere", [
    ("", (False, False), (False, False)),
    ("--fast", (True, True), (True, False)),
    ("--fast --no-compile_ops", (True, False), (True, False)),
    ("--fast --no-fused_ops", (False, False), (False, False)),
    ("--engine stream --fused_ops", (True, False), (True, False)),
    ("--engine stream --compile_ops", (True, True), (True, True)),  # asked for: tried anywhere
    ("--fast --fused_ops --no-compile_ops", (True, False), (True, False)),
    ("--fast --stream_layout ncdhw", (False, False), (False, False)),  # its layers have no such steps
])
def test_fast_fuses_and_compiles_the_elementwise_steps(monkeypatch, given, where_it_compiles, elsewhere):
    """--fast fuses the elementwise steps and compiles them where torch.compile can; the options and
    their --no- forms decide where they are given."""
    import argparse

    from slap2_f0 import stream
    from slap2_f0.registered import add_arguments, elementwise_steps

    p = argparse.ArgumentParser()
    add_arguments(p)
    args = p.parse_args(["moco", "--ckpt", "c.pt", "--out", "o", *given.split()])
    for can, want in ((True, where_it_compiles), (False, elsewhere)):
        monkeypatch.setattr(stream, "can_compile", lambda device, can=can: can)
        assert elementwise_steps(args, torch.device("cpu")) == want
    for bad, why in (("--compile_ops --no-fused_ops", "no-fused_ops"),
                     ("--fast --fused_ops --stream_layout ncdhw", "stream_layout cl"),
                     ("--fast --compile_ops --stream_layout ncdhw", "stream_layout cl")):
        with pytest.raises(SystemExit, match=why):
            elementwise_steps(p.parse_args(["moco", "--ckpt", "c.pt", "--out", "o", *bad.split()]),
                              torch.device("cpu"))


def test_can_compile_needs_cuda_linux_and_triton(monkeypatch):
    """Without a CUDA device, Linux or Triton --fast leaves the compiled steps out."""
    from slap2_f0 import stream

    cuda, cpu = torch.device("cuda"), torch.device("cpu")
    monkeypatch.setattr(stream.sys, "platform", "linux")
    monkeypatch.setattr(stream.importlib.util, "find_spec", lambda name: object())
    assert stream.can_compile(cuda) and not stream.can_compile(cpu)
    monkeypatch.setattr(stream.importlib.util, "find_spec", lambda name: None)
    assert not stream.can_compile(cuda)
    monkeypatch.setattr(stream.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(stream.sys, "platform", "win32")
    assert not stream.can_compile(cuda)


def test_failed_compiled_step_runs_as_the_fused_one(monkeypatch):
    """A step whose compilation failed is not tried again: it takes the fused path."""
    from slap2_f0 import stream

    monkeypatch.setattr(stream, "COMPILE", True)
    monkeypatch.setattr(stream, "_COMPILED", {})
    with torch.no_grad():
        assert stream._compiles("gelu_cat", stream._gelu_cat_eager)
        stream._COMPILED["gelu_cat"] = stream._gelu_cat_eager  # what _run_compiled stores after a failure
        assert not stream._compiles("gelu_cat", stream._gelu_cat_eager)
        assert stream._compiles("gelu_residual", stream._gelu_residual_eager)
    assert not stream._compiles("gelu_residual", stream._gelu_residual_eager)  # with gradients
