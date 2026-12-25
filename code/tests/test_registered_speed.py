"""The speed options of predict-registered (slap2-F0-network#33) keep the
baselines: identical inputs (direct HDF5 reads, valid-pixel stats) and the
same files with prefetching, background writes and the streaming engine."""

import json
from dataclasses import asdict

import h5py
import numpy as np
import pytest
import torch

from slap2_f0 import stream
from slap2_f0.cli import main
from slap2_f0.registered import ArrayTrial, load_registered, movie_stats, read_pages_direct
from test_predict import _model
from test_registered import _write_registered


def _alignment(path, T, R, C, seed=0):
    """An alignment file with a motion event (discarded frames)."""
    rng = np.random.default_rng(seed)
    rne = -0.5 + 0.001 * rng.standard_normal(T)
    rne[200:202] += 0.05
    with h5py.File(path, "w") as f:
        f["numChannels"] = np.array([[2.0]])
        f["alignHz"] = np.array([[80.0]])
        f["recNegErr"] = rne[None]
        f["slap2/varFacDS"] = rng.uniform(1, 2, (T, C, R)).astype(np.float32)


@pytest.mark.parametrize("compression", ["gzip", None])
def test_read_pages_direct_matches_h5py(tmp_path, compression):
    """The same bytes as h5py's selection for page-chunked datasets; None for
    other layouts (the caller then reads through h5py)."""
    rng = np.random.default_rng(0)
    pages = rng.normal(size=(9, 5, 4)).astype(np.float32)
    pages[:, 0, 0] = np.nan
    fn = tmp_path / "m.h5"
    with h5py.File(fn, "w") as f:
        f.create_dataset("data", data=pages, chunks=(1, 5, 4), compression=compression)
        f.create_dataset("other", data=pages, chunks=(3, 5, 4), compression="gzip")
        f.create_dataset("shuffled", data=pages, chunks=(1, 5, 4), compression="gzip", shuffle=True)
    with h5py.File(fn, "r") as f:
        got = read_pages_direct(f["data"], range(1, 9, 2))
        assert got.tobytes() == f["data"][1:9:2].tobytes()
        assert read_pages_direct(f["other"], range(0, 9, 2)) is None
        assert read_pages_direct(f["shuffled"], range(0, 9, 2)) is None


def test_fast_read_and_valid_stats_are_identical(tmp_path):
    """load_registered with fast_read, and the mean image, variance and gain
    from the valid pixels only, equal the default path bit for bit."""
    rng = np.random.default_rng(3)
    T, R, C = 400, 9, 12
    act = rng.poisson(5.0 + 5 * rng.random((R, C)), (T, R, C)).astype(np.float32)
    act[:, :2, :3] = np.nan  # never imaged
    act[:150, 5, 5] = np.nan  # imaged in part of the trial
    path = _write_registered(tmp_path, "E1T1DMD1", act, np.full((T, R, C), 100, np.float32), "h5")
    adata = tmp_path / "E1T1DMD1_ALIGNMENTDATA.h5"
    _alignment(adata, T, R, C)
    a = load_registered(path, adata, rule="recnegerr")  # the alignment's motion event discards frames
    b = load_registered(path, adata, fast_read=True, rule="recnegerr")
    for x, y in zip(a, b):
        assert np.asarray(x).tobytes() == np.asarray(y).tobytes()
    movie, valid, discard, varfac, _ = a
    assert discard.any() and not valid.all()
    t0, t1 = ArrayTrial(movie, valid, discard, varfac), ArrayTrial(movie, valid, discard, varfac, valid_only=True)
    assert t0.mean_image.tobytes() == t1.mean_image.tobytes() and t0.scale == t1.scale
    s0, s1 = movie_stats(movie, valid, discard), movie_stats(movie, valid, discard, block=1, valid_only=True)
    assert s0["mean_movie"].tobytes() == s1["mean_movie"].tobytes()
    assert s0["var_movie"].tobytes() == s1["var_movie"].tobytes() and s0["gain"] == s1["gain"]


def test_speed_options_write_the_same_baselines(tmp_path):
    """--fast (streaming engine, prefetch in a worker process, background
    writes, valid-pixel stats, direct reads) writes the same files as the
    default path: same datasets and attributes (times aside), baselines
    within float32 rounding of each other before the float16 cast."""
    rng = np.random.default_rng(4)
    T, R, C = 300, 30, 34
    moco = tmp_path / "motion_correction"
    moco.mkdir()
    for k, stem in enumerate(("E1T1DMD1", "E1T2DMD1", "E1T1DMD2")):
        act = rng.poisson(5.0 + 5 * rng.random((R, C)), (T, R, C)).astype(np.float32)
        act[:, :4, :5] = np.nan
        _write_registered(moco, stem, act, np.full((T, R, C), 100, np.float32), "h5")
        _alignment(moco / f"{stem}_ALIGNMENTDATA.h5", T, R, C, seed=k)
    model, wcfg = _model(box=True)
    ck = tmp_path / "ck.pt"
    torch.save({"model": model.state_dict(), "config": asdict(model.cfg), "window": asdict(wcfg), "step": 7}, ck)
    common = ["predict-registered", str(moco), "--ckpt", str(ck), "--device", "cpu"]
    main(common + ["--out", str(tmp_path / "a"), "--out_frames", "64", "--sd"])
    report = tmp_path / "report.jsonl"
    main(common + ["--out", str(tmp_path / "b"), "--fast", "--prefetch", "2", "--stream_frames", "50", "--sd",
                   "--report", str(report)])
    steps = [(e["fused_ops"], e["compile_ops"]) for e in map(json.loads, report.read_text().splitlines())]
    assert steps == [(True, False)] * 3  # fused with --fast, not compiled on the CPU
    assert not stream.FUSED and not stream.COMPILE  # left off for the process's next prediction
    for stem in ("E1T1DMD1", "E1T2DMD1", "E1T1DMD2"):
        fa, fb = (tmp_path / d / f"{stem}_BASELINE-80Hz.h5" for d in ("a", "b"))
        with h5py.File(fa, "r") as a, h5py.File(fb, "r") as b:
            assert sorted(a) == sorted(b) == ["baseline", "sd"]
            for k in a:
                x, y = a[k][()].astype(np.float32), b[k][()].astype(np.float32)
                assert np.array_equal(np.isnan(x), np.isnan(y))
                ok = np.isfinite(x)
                # float16 storage: values within one float16 step (2^-10 relative)
                np.testing.assert_allclose(y[ok], x[ok], rtol=2 ** -10, atol=1e-6)
            keep = {k: v for k, v in a.attrs.items() if not k.startswith("seconds")}
            assert keep == {k: v for k, v in b.attrs.items() if not k.startswith("seconds")}


def test_checkpoint_with_the_encoder_reads_the_statistics_files(tmp_path):
    """predict-registered gives a checkpoint with a statistics encoder the maps of the statistics file beside
    each registered movie in both tile and stream (--fast) engines; a movie without the file stops the run
    before any work."""
    from slap2_f0.data import WindowConfig
    from slap2_f0.model import ModelConfig, SlabBlindSpotNet
    from slap2_f0.trialmaps import MAPS
    from test_model_stats import activate

    rng = np.random.default_rng(6)
    T, R, C = 120, 24, 26
    moco = tmp_path / "motion_correction"
    moco.mkdir()

    def write_maps(stem, seed):
        g = np.random.default_rng(seed)
        with h5py.File(moco / f"{stem}_REGSTATS-80Hz.h5", "w") as f:
            for k in MAPS:  # the file holds (channels, cols, rows)
                a = g.standard_normal((2, C, R)).astype(np.float32)
                f.create_dataset(f"maps/{k}", data=np.abs(a) + 1 if k == "var_ph" else a)

    for k, stem in enumerate(("E1T1DMD1", "E1T2DMD1")):
        act = rng.poisson(5.0 + 5 * rng.random((R, C)), (T, R, C)).astype(np.float32)
        act[:, :3, :4] = np.nan
        _write_registered(moco, stem, act, np.full((T, R, C), 100, np.float32), "h5")
        _alignment(moco / f"{stem}_ALIGNMENTDATA.h5", T, R, C, seed=k)
        write_maps(stem, k)
    torch.manual_seed(5)
    cfg = ModelConfig(gap=2, width=4, temporal_dilations=[1, 2], spatial_dilations=[1, 1], full_res_blocks=1,
                      window_reach=6, checkpoint=False, fuse_blocks=1, stats_width=6)
    model = SlabBlindSpotNet(cfg).eval()
    activate(model)
    wcfg = WindowConfig(out_frames=16, out_px=8, t_reach=cfg.gap + 1 + cfg.temporal_reach, s_reach=cfg.spatial_reach)
    ck = tmp_path / "ck.pt"
    torch.save({"model": model.state_dict(), "config": asdict(cfg), "window": asdict(wcfg), "step": 3}, ck)
    common = ["predict-registered", str(moco), "--ckpt", str(ck), "--device", "cpu", "--out_frames", "64"]
    main(common + ["--out", str(tmp_path / "a")])
    write_maps("E1T1DMD1", 99)  # other maps for the first trial only
    main(common + ["--out", str(tmp_path / "b")])
    got = {}
    for d in ("a", "b"):
        for stem in ("E1T1DMD1", "E1T2DMD1"):
            with h5py.File(tmp_path / d / f"{stem}_BASELINE-80Hz.h5", "r") as f:
                got[d, stem] = f["baseline"][()].astype(np.float32)
    ok = np.isfinite(got["a", "E1T1DMD1"])
    assert ok.mean() > 0.8
    assert np.abs(got["a", "E1T1DMD1"] - got["b", "E1T1DMD1"])[ok].max() > 1e-2  # the maps are read
    np.testing.assert_array_equal(got["a", "E1T2DMD1"], got["b", "E1T2DMD1"])
    main(common + ["--out", str(tmp_path / "c"), "--fast", "--stream_frames", "40", "--sd"])
    main(common + ["--out", str(tmp_path / "b_sd"), "--sd"])
    for stem in ("E1T1DMD1", "E1T2DMD1"):
        with h5py.File(tmp_path / "b_sd" / f"{stem}_BASELINE-80Hz.h5", "r") as a, \
                h5py.File(tmp_path / "c" / f"{stem}_BASELINE-80Hz.h5", "r") as b:
            for ds in ("baseline", "sd"):
                xa, xb = a[ds][()].astype(np.float32), b[ds][()].astype(np.float32)
                ok_ds = np.isfinite(xa)
                assert np.array_equal(np.isnan(xa), np.isnan(xb))
                np.testing.assert_allclose(xb[ok_ds], xa[ok_ds], rtol=2 ** -10, atol=1e-6)
    (moco / "E1T2DMD1_REGSTATS-80Hz.h5").unlink()
    with pytest.raises(SystemExit, match="1 of 2 registered movies have no <stem>_REGSTATS-80Hz.h5"):
        main(common + ["--out", str(tmp_path / "d"), "--fast"])
    assert not (tmp_path / "d").exists()


def test_slabbed_write_baseline_matches_full_array_bit_for_bit(tmp_path):
    """Slabbed write_baseline writes bit-for-bit identical /baseline, /sd,
    chunks, filters, NaNs, and attrs across multi-slab (T > 256) trials."""
    from slap2_f0.registered import write_baseline

    rng = np.random.default_rng(17)
    T, R, C = 600, 18, 22
    valid = rng.random((R, C)) > 0.25
    valid[0, :] = False
    rows, cols = (a.astype(np.int32) for a in np.nonzero(valid))
    mu = rng.uniform(0.5, 40.0, (T, len(rows))).astype(np.float16)
    sd = rng.uniform(0.1, 8.0, (T, len(rows))).astype(np.float16)
    attrs = {"checkpoint": "s8_ft", "step": 1700, "n_frames": T, "n_valid": int(valid.sum())}

    ref_path = tmp_path / "ref_BASELINE-80Hz.h5"
    full = np.full((T, R, C), np.nan, np.float16)
    full[:, rows, cols] = mu
    kw = dict(compression="gzip", compression_opts=1, shuffle=True, chunks=(min(256, T), min(64, C), min(64, R)))
    with h5py.File(ref_path, "w") as f:
        f.create_dataset("baseline", data=full.transpose(0, 2, 1), **kw)
        full[:, rows, cols] = sd
        f.create_dataset("sd", data=full.transpose(0, 2, 1), **kw)
        f.attrs.update(attrs)

    got_path = tmp_path / "got_BASELINE-80Hz.h5"
    elapsed = write_baseline(got_path, mu, sd, rows, cols, (T, R, C), attrs)
    assert elapsed >= 0 and not got_path.with_suffix(".h5.part").exists()
    with h5py.File(ref_path, "r") as ref, h5py.File(got_path, "r") as got:
        assert list(got.keys()) == ["baseline", "sd"]
        assert dict(got.attrs) == dict(ref.attrs)
        for name in ("baseline", "sd"):
            assert got[name].shape == ref[name].shape == (T, C, R)
            assert got[name].dtype == ref[name].dtype == np.float16
            assert got[name].chunks == ref[name].chunks == (256, 22, 18)
            assert got[name].compression == "gzip" and got[name].compression_opts == 1 and got[name].shuffle is True
            np.testing.assert_array_equal(got[name][()].view(np.uint16), ref[name][()].view(np.uint16))


def test_prepare_unit_float16_frame_varfac_single_copy_and_parity(tmp_path):
    """prepare_unit(..., frame_varfac=True) slab-loads one float16 normalized
    varfac with frame_varfac_ready=True, and StreamPredictor.predict and
    predict_trial match float32 predictions without copying the 3-D array."""
    from slap2_f0.data import WindowConfig
    from slap2_f0.model import ModelConfig, SlabBlindSpotNet
    from slap2_f0.predict import predict_trial, valid_index
    from slap2_f0.registered import prepare_unit
    from slap2_f0.stream import StreamPredictor
    from test_blindspot import _activate_box

    rng = np.random.default_rng(23)
    T, R, C = 300, 20, 24  # > 256 frames so multi-slab loading runs
    act = rng.poisson(6.0 + 4.0 * rng.random((R, C)), (T, R, C)).astype(np.float32)
    act[:, :3, :4] = np.nan
    movie_path = _write_registered(tmp_path, "E1T1DMD1", act, np.full((T, R, C), 50, np.float32), "h5")
    rne = -0.5 + 0.001 * rng.standard_normal(T)
    rne[140:143] += 0.05  # motion-discarded frames
    vf_ds = rng.uniform(0.8, 2.4, (T, C, R)).astype(np.float32)
    vf_ds[140:143] = 900.0
    vf_ds[10, 0, 0] = np.inf  # non-finite on unimaged pixel -> 0.0
    vf_ds[11, 0, 1] = np.nan
    adata = tmp_path / "E1T1DMD1_ALIGNMENTDATA.h5"
    with h5py.File(adata, "w") as f:
        f["numChannels"] = np.array([[2.0]])
        f["alignHz"] = np.array([[80.0]])
        f["recNegErr"] = rne[None]
        f["motionDSr"] = rng.uniform(-0.5, 0.5, T)[None]
        f["motionDSc"] = rng.uniform(-0.5, 0.5, T)[None]
        f["slap2/varFacDS"] = vf_ds

    prep = prepare_unit(movie_path, adata, valid_only=True, fast_read=True, frame_varfac=True, rule="recnegerr")
    tr, st = prep["tr"], prep["st"]
    fvf = tr._f["varfac"]
    assert tr.has_frame_varfac is True and tr.frame_varfac_ready is True
    assert fvf.dtype == np.float16 and fvf.shape == (T, R, C)
    assert np.isfinite(fvf).all() and (fvf >= 0).all()
    assert (fvf[:, ~tr.valid] == 0).all() and (fvf[tr.discard] == 0).all()

    # Reference ArrayTrial with full float32 unnormalized varFacDS (frame_varfac_ready=False)
    tr_ref = ArrayTrial(tr._f["movie"][0].copy(), tr.valid, tr.discard,
                        load_registered(movie_path, adata, fast_read=True, rule="recnegerr")[3],
                        valid_only=True, subpixel=tr.subpixel,
                        frame_varfac=vf_ds.transpose(0, 2, 1).copy())
    assert tr_ref.has_frame_varfac is True and tr_ref.frame_varfac_ready is False

    torch.manual_seed(9)
    cfg = ModelConfig(gap=2, width=6, temporal_dilations=[1, 2], spatial_dilations=[1, 1], full_res_blocks=1,
                      window_reach=6, box_radius=1, hp_width=4, hp_temporal_dilations=[1, 2],
                      hp_spatial_dilations=[1, 1], fuse_blocks=1, branch_mlp=1, frame_varfac=True,
                      subpixel_features=True, pointwise_init="zero_out")
    model = SlabBlindSpotNet(cfg).eval()
    _activate_box(model)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.05 * torch.randn_like(p))
    wcfg = WindowConfig(out_frames=24, out_px=8, t_reach=cfg.gap + 1 + cfg.temporal_reach, s_reach=cfg.spatial_reach,
                        frame_varfac=True, subpixel_features=True)
    cpu = torch.device("cpu")
    rows, cols = valid_index(tr)
    mu_ref, var_ref = predict_trial(model, wcfg, tr_ref, st, cpu, out_frames=64, rows=rows, cols=cols)
    mu_tile, var_tile = predict_trial(model, wcfg, tr, st, cpu, out_frames=64, rows=rows, cols=cols)

    seen_fvf = []
    sp = StreamPredictor(model, wcfg, cpu, None, chunk=64, max_px=256, layout="cl")
    orig_vf_rect = sp._vf_rect

    def spy_vf_rect(arr, *a):
        seen_fvf.append(arr)
        return orig_vf_rect(arr, *a)

    sp._vf_rect = spy_vf_rect
    mu_stream, var_stream = sp.predict(tr, st, rows, cols, movie=tr._f["movie"][0], masked=True)
    assert seen_fvf and all(a is fvf for a in seen_fvf)
    assert sp._fvf is None  # released after predict finishes
    np.testing.assert_allclose(mu_tile, mu_ref, rtol=2e-3, atol=1e-2)
    np.testing.assert_allclose(var_tile, var_ref, rtol=2e-3, atol=1e-2)
    np.testing.assert_allclose(mu_stream, mu_ref, rtol=2e-3, atol=1e-2)
    np.testing.assert_allclose(var_stream, var_ref, rtol=2e-3, atol=1e-2)
    np.testing.assert_allclose(mu_stream, mu_tile, rtol=2e-5, atol=2e-5)


def test_low_ram_throttles_prefetch_and_async_write(tmp_path, monkeypatch, capsys):
    """On <= 20 GB host/container RAM, --fast --prefetch 2 --async_write clamps
    prefetch=0 and async_write=False and prints a diagnostic note."""
    import json
    import slap2_f0.registered as reg

    monkeypatch.setattr(reg, "host_memory_gb", lambda: (16.0, 12.0))
    rng = np.random.default_rng(31)
    T, R, C = 80, 16, 18
    moco = tmp_path / "motion_correction"
    moco.mkdir()
    act = rng.poisson(6.0, (T, R, C)).astype(np.float32)
    _write_registered(moco, "E1T1DMD1", act, np.full((T, R, C), 50, np.float32), "h5")
    _alignment(moco / "E1T1DMD1_ALIGNMENTDATA.h5", T, R, C, seed=1)
    model, wcfg = _model(box=True)
    ck = tmp_path / "ck.pt"
    torch.save({"model": model.state_dict(), "config": asdict(model.cfg), "window": asdict(wcfg), "step": 5}, ck)
    report = tmp_path / "report.jsonl"
    main(["predict-registered", str(moco), "--ckpt", str(ck), "--out", str(tmp_path / "out"), "--device", "cpu",
          "--fast", "--prefetch", "2", "--async_write", "--report", str(report)])
    out_txt = capsys.readouterr().out
    assert "low host RAM (16.0 GB <= 20 GB): disabling prefetch and async_write" in out_txt
    entry = json.loads(report.read_text().strip())
    assert entry["engine"] == "stream"
    assert entry["prefetch"] == 0 and entry["async_write"] is False
    assert entry["valid_stats"] is True and entry["fast_read"] is True
