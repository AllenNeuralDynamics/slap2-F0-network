"""Tests for low-RAM chunked virtual SVD, discard-masked 3-D varfac,
frame_varfac, subpixel_features, warm-start, blind-spot causality, and
StreamPredictor parity."""

import h5py
import numpy as np
import pytest
import torch

from slap2_f0.data import WindowConfig
from slap2_f0.io import TrialFile, subpixel_blur
from slap2_f0.model import ModelConfig, SlabBlindSpotNet, make_inputs
from slap2_f0.predict import predict_trial, valid_index
from slap2_f0.rawsim import FrameEngine, PhotonModel, read_layout
from slap2_f0.registered import movie_stats
from slap2_f0.stream import StreamPredictor
from slap2_f0.train import load_compatible
from slap2_f0.trialmaps import SVD_MAPS, gains_at, shared_modes_from_bins, svd_geometry_from_engine, trial_maps
from slap2_f0.virtual import EventConfig, SceneConfig, draw_scene, render
from slap2_f0.virtualdata import VirtualTemplate, VirtualWindowDataset, virtual_trial
from test_virtualdata import events_record, write_files


@pytest.mark.filterwarnings("ignore:Mean of empty slice")
def test_register_8bins_matches_full_movie_svd(tmp_path):
    """FrameEngine.register_8bins + shared_modes_from_bins matches full-movie
    trial_maps(..., SVD_MAPS) to floating-point precision."""
    lay_path, st_path = write_files(tmp_path, seed=11, stem="E1T1DMD1")[:2]
    from slap2_f0.virtualdata import VirtualTemplate
    tp = VirtualTemplate.load(lay_path, st_path)
    layout = tp.layout
    model = tp.model
    box = (0, tp.mean.shape[0], 0, tp.mean.shape[1])
    eng = FrameEngine(layout, box, upstream=model.reach)
    area = eng.tissue_area()
    rng = np.random.default_rng(12)
    tissue = rng.uniform(0.5, 3.0, (area[1] - area[0], area[3] - area[2]))
    made = draw_scene(eng, tissue, SceneConfig(), 80.0, rng)
    got = render(eng, model, made["images"], (area[0], area[2]), made["courses"], [], made["residual"], rng,
                 keep_samples=True, return_movie_sums=True)
    full_movie = got["movie"]
    hidden = np.zeros(box[1::2], dtype=bool)
    hidden[0, :] = True
    full_movie[:, hidden] = np.nan
    svd_geo = svd_geometry_from_engine(eng, np.isfinite(full_movie))
    svd_geo_2d = svd_geometry_from_engine(eng, ~hidden)
    for k in ("v8_q", "v8_qa"):
        np.testing.assert_allclose(svd_geo_2d[k], svd_geo[k], rtol=1e-5, atol=1e-6)
    from slap2_f0.trialmaps import gain_curves
    curves = gain_curves(got["samples"], eng.photon_next)
    ref = trial_maps(full_movie, tp.geometry, curves, svd_geo, names=SVD_MAPS)
    mu_b, bins_b, cnt_b = eng.register_8bins(got["movie_sums"], hidden, chunk_bins=4)
    g_b = gains_at(curves, np.nan_to_num(mu_b))
    fast = shared_modes_from_bins(bins_b, cnt_b, mu_b, g_b, tp.geometry, svd_geo)
    np.testing.assert_allclose(mu_b, np.nanmean(full_movie.astype(np.float64), 0), rtol=1e-5, atol=1e-5)
    for k in SVD_MAPS:
        np.testing.assert_allclose(fast[k], ref[k], rtol=1e-4, atol=1e-4)
    # VirtualTemplate caches reciprocal-summed-weight frame_varfac_ref (median ~ 1.0 on valid pixels)
    ref_fvf = tp.ensure_frame_varfac_ref(row_strip=8)
    assert ref_fvf > 0 and ref_fvf != pytest.approx(tp.varfac_ref)
    v_norm = eng.register_varfac() / np.float32(ref_fvf)
    pos = v_norm > 0
    v_mean = np.where(pos.any(0), v_norm.sum(0) / np.maximum(pos.sum(0), 1), np.nan)
    assert float(np.nanmedian(v_mean[tp.valid])) == pytest.approx(1.0, rel=1e-3)


def test_subpixel_blur_and_discard_masked_trialfile_varfac(tmp_path):
    """subpixel_blur is 0 at integers, 1 at half-pixels, 0 on discarded/NaN
    frames, and TrialFile masks discarded frames in both 2-D and 3-D varfac."""
    mr = np.array([0.0, 0.5, -1.5, 0.25, np.nan], dtype=np.float64)
    mc = np.array([2.0, 3.5, 0.25, 0.75, 0.5], dtype=np.float64)
    disc = np.array([False, False, False, True, False])
    sb = subpixel_blur(mr, mc, disc)
    np.testing.assert_allclose(sb[0], [0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(sb[1], [1.0, 1.0], atol=1e-6)
    np.testing.assert_allclose(sb[2], [1.0, 0.75], atol=1e-6)
    np.testing.assert_allclose(sb[3], [0.0, 0.0], atol=1e-6)  # discarded
    np.testing.assert_allclose(sb[4], [0.0, 0.0], atol=1e-6)  # NaN

    T, R, C = 20, 6, 8
    fn = tmp_path / "trial_001.h5"
    movie = np.full((1, T, R, C), 10.0, dtype=np.float32)
    vf3 = np.full((T, R, C), 2.0, dtype=np.float32)
    vf3[:, :3, :] = 4.0  # median over valid pixels is 3.0 -> top half 4/3, bottom half 2/3
    vf3[5] = 500.0  # huge motion spike on discarded frame 5
    discard = np.zeros(T, dtype=np.uint8)
    discard[5] = 1
    with h5py.File(fn, "w") as f:
        f["movie"] = movie
        f["activity"] = np.zeros_like(movie)
        f["mean_image"] = np.full((1, R, C), 10.0, dtype=np.float32)
        f["varfac"] = vf3
        f["mask/valid"] = np.ones((R, C), dtype=np.uint8)
        f["mask/labeled"] = np.zeros((R, C), dtype=np.uint8)
        f["mask/footprint_support"] = np.zeros((R, C), dtype=np.uint8)
        f["frame/discard"] = discard
        f["frame/motion_row"] = np.full(T, 0.5, dtype=np.float32)
        f["frame/motion_col"] = np.full(T, 0.25, dtype=np.float32)
    with TrialFile(fn) as tr:
        assert tr.has_frame_varfac
        assert tr.varfac_ref == pytest.approx(3.0)
        np.testing.assert_allclose(tr.varfac[:3], 4.0 / 3.0, rtol=1e-6)
        np.testing.assert_allclose(tr.varfac[3:], 2.0 / 3.0, rtol=1e-6)
        p = tr.read(-2, 10, 0, R, 0, C, frame_varfac=True)
        assert p.varfac.shape == (10, R, C)
        assert (p.varfac[:2] == 0).all()  # outside trial
        assert (p.varfac[2 + 5] == 0).all()  # discarded frame 5 -> index 7
        np.testing.assert_allclose(p.varfac[2, :3], 4.0 / 3.0, rtol=1e-6)
        assert (p.subpixel[2 + 5] == 0).all()
        np.testing.assert_allclose(p.subpixel[2], [1.0, 0.75], rtol=1e-6)


def test_frame_varfac_and_subpixel_blindspot_warmstart_and_stream_parity(tmp_path):
    """frame_varfac and subpixel_features preserve the box blind spot,
    warm-start exactly via load_compatible, and match between predict_trial
    and StreamPredictor in both ncdhw and cl layouts."""
    base_cfg = ModelConfig(gap=4, width=8, temporal_dilations=[1, 2], spatial_dilations=[1, 1],
                           window_reach=6, box_radius=2, hp_width=8, hp_temporal_dilations=[1, 2],
                           hp_spatial_dilations=[1, 1], stats_width=8, fuse_blocks=1, branch_mlp=1,
                           pointwise_init="zero_out")
    grown_cfg = ModelConfig(**{**base_cfg.__dict__, "frame_varfac": True, "subpixel_features": True})
    torch.manual_seed(0)
    m_base = SlabBlindSpotNet(base_cfg).eval()
    # Give m_base non-trivial head weights so warm-start tests real predictions
    with torch.no_grad():
        for p in m_base.parameters():
            p.add_(0.02 * torch.randn_like(p))
    m_grown = SlabBlindSpotNet(grown_cfg).eval()
    summary = load_compatible(m_grown, m_base.state_dict(), base_cfg)
    assert "fuse.0.weight" in summary

    B, T, H, W = 1, 32, 20, 20
    movie = torch.rand(B, T, H, W) * 10.0 + 2.0
    mean_im = torch.full((B, H, W), 6.0)
    vf2 = torch.full((B, H, W), 1.2)
    vf3 = vf2[:, None].expand(-1, T, -1, -1).clone()
    scale = torch.tensor([6.0])
    gain = torch.tensor([2.0])
    stats = torch.randn(B, grown_cfg.stats_inputs, H, W) * 0.2
    sub = torch.rand(B, T, 2)
    reg = (slice(12, 20), slice(6, 14), slice(6, 14))

    # Exact warm-start parity before training updates fuse.0's new subpixel cols
    x2 = make_inputs(movie, mean_im, vf2, scale, gain=gain)
    x3 = make_inputs(movie, mean_im, vf3, scale, gain=gain)
    with torch.no_grad():
        mu0, var0 = m_base(x2, scale, gain, reg, stats=stats)
        mu1, var1 = m_grown(x3, scale, gain, reg, stats=stats, subpixel=sub)
    torch.testing.assert_close(mu1, mu0, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(var1, var0, rtol=1e-5, atol=1e-5)

    # Activate subpixel columns and vary vf3 in time, then verify blind-spot exactness
    with torch.no_grad():
        m_grown.fuse[0].weight[:, -2:].normal_(std=0.2)
    vf3_t = (0.7 + 0.8 * torch.rand(B, T, H, W))
    x_a = make_inputs(movie, mean_im, vf3_t, scale, gain=gain)
    movie_pert = movie.clone()
    # Perturb frame 15 inside box |dr|<=2, |dc|<=2 around pixel (10, 10) for frames 11..19 (|dt| <= gap=4)
    movie_pert[:, 11:20, 8:13, 8:13] += 500.0
    x_b = make_inputs(movie_pert, mean_im, vf3_t, scale, gain=gain)
    with torch.no_grad():
        mu_a, var_a = m_grown(x_a, scale, gain, (slice(15, 16), slice(10, 11), slice(10, 11)), stats=stats,
                              subpixel=sub)
        mu_b, var_b = m_grown(x_b, scale, gain, (slice(15, 16), slice(10, 11), slice(10, 11)), stats=stats,
                              subpixel=sub)
    torch.testing.assert_close(mu_a, mu_b, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(var_a, var_b, rtol=1e-5, atol=1e-5)

    # StreamPredictor parity (both ncdhw and cl) against predict_trial with 3D varfac + subpixel + stats
    rng = np.random.default_rng(5)
    n_f, n_r, n_c = 72, 22, 24
    mov_np = rng.poisson(8.0, (n_f, n_r, n_c)).astype(np.float32)
    valid = np.ones((n_r, n_c), dtype=bool)
    valid[:2, :3] = False
    discard = np.zeros(n_f, dtype=bool)
    discard[30:33] = True
    mov_np[:, ~valid] = np.nan
    mov_np[discard] = np.nan
    vf_h5 = rng.uniform(0.6, 1.8, (n_f, n_c, n_r)).astype(np.float32).transpose(0, 2, 1)
    fn = tmp_path / "trial_stream.h5"
    with h5py.File(fn, "w") as f:
        f["movie"] = mov_np[None]
        f["activity"] = np.zeros_like(mov_np)[None]
        f["mean_image"] = np.nanmean(mov_np[~discard], axis=0)[None].astype(np.float32)
        f["varfac"] = vf_h5
        f["mask/valid"] = valid.astype(np.uint8)
        f["mask/labeled"] = np.zeros((n_r, n_c), dtype=np.uint8)
        f["mask/footprint_support"] = np.zeros((n_r, n_c), dtype=np.uint8)
        f["frame/discard"] = discard.astype(np.uint8)
        f["frame/motion_row"] = rng.uniform(-1.0, 1.0, n_f).astype(np.float32)
        f["frame/motion_col"] = rng.uniform(-1.0, 1.0, n_f).astype(np.float32)
    wcfg = WindowConfig(out_frames=24, out_px=8, t_reach=grown_cfg.gap + 1 + grown_cfg.temporal_reach,
                        s_reach=grown_cfg.spatial_reach, frame_varfac=True, subpixel_features=True)
    reg_maps = {k: rng.uniform(-0.2, 0.5, (n_r, n_c)).astype(np.float32) for k in grown_cfg.needed_maps()}
    reg_maps["var_ph"] = np.abs(reg_maps["var_ph"]) + 1.0
    st = movie_stats(mov_np, valid, discard)
    cpu = torch.device("cpu")
    with TrialFile(fn) as tr:
        rows, cols = valid_index(tr)
        mu_ref, var_ref = predict_trial(m_grown, wcfg, tr, st, cpu, out_frames=24, out_px=8, rows=rows, cols=cols,
                                        maps=reg_maps)
        for layout in ("ncdhw", "cl"):
            sp = StreamPredictor(m_grown, wcfg, cpu, chunk=20, max_px=256, pixel_block=32, layout=layout)
            mu_s, var_s = sp.predict(tr, st, rows, cols, maps=reg_maps)
            np.testing.assert_allclose(mu_s, mu_ref, rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(var_s, var_ref, rtol=1e-5, atol=1e-5)

    # 2-D-only varfac export with frame_varfac=True must apply frame-wise masking identically across engines
    fn_2d = tmp_path / "trial_stream_2d.h5"
    with h5py.File(fn_2d, "w") as f:
        f["movie"] = mov_np[None]
        f["activity"] = np.zeros_like(mov_np)[None]
        f["mean_image"] = np.nanmean(mov_np[~discard], axis=0)[None].astype(np.float32)
        f["varfac"] = np.nanmean(vf_h5[~discard], axis=0).astype(np.float32)
        f["mask/valid"] = valid.astype(np.uint8)
        f["mask/labeled"] = np.zeros((n_r, n_c), dtype=np.uint8)
        f["mask/footprint_support"] = np.zeros((n_r, n_c), dtype=np.uint8)
        f["frame/discard"] = discard.astype(np.uint8)
    with TrialFile(fn_2d) as tr2:
        assert not tr2.has_frame_varfac
        rows, cols = valid_index(tr2)
        mu_ref2, var_ref2 = predict_trial(m_grown, wcfg, tr2, st, cpu, out_frames=24, out_px=8, rows=rows, cols=cols,
                                          maps=reg_maps)
        for layout in ("ncdhw", "cl"):
            sp = StreamPredictor(m_grown, wcfg, cpu, chunk=20, max_px=256, pixel_block=32, layout=layout)
            mu_s2, var_s2 = sp.predict(tr2, st, rows, cols, maps=reg_maps)
            np.testing.assert_allclose(mu_s2, mu_ref2, rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(var_s2, var_ref2, rtol=1e-5, atol=1e-5)
        # Also verify direct window parity against TrialFile.read(..., frame_varfac=True) across trial edge + discard
        tR, sR, op = wcfg.t_reach, wcfg.s_reach, wcfg.out_px
        ns = op + 2 * sR
        p_win = tr2.read(-tR, 24 + 2 * tR, -sR, ns, -sR, ns, frame_varfac=True)
        sc_t = torch.tensor([float(tr2.scale)])
        gn_t = torch.tensor([float(st["gain"])])
        from slap2_f0.data import _crop as _crop2d
        from slap2_f0.model import make_stats_from_maps
        vm_win = np.where(np.isfinite(p_win.mean_image), _crop2d(st["var_movie"], -sR, ns, -sR, ns), np.nan)
        x_win = make_inputs(torch.from_numpy(p_win.movie[None]), torch.from_numpy(p_win.mean_image[None]),
                            torch.from_numpy(p_win.varfac[None]), sc_t, torch.from_numpy(vm_win[None]), gn_t,
                            varfac_norm="trial", frame_varfac=True)
        mp_win = {k: torch.from_numpy(np.where(np.isfinite(p_win.mean_image),
                                               _crop2d(reg_maps[k], -sR, ns, -sR, ns), np.nan)[None])
                  for k in grown_cfg.needed_maps()}
        st_win = make_stats_from_maps(torch.from_numpy(p_win.mean_image[None]), sc_t, gn_t, mp_win, grown_cfg)
        with torch.no_grad():
            mu_w, var_w = m_grown(x_win, sc_t, gn_t, (slice(tR, tR + 24), slice(sR, sR + op), slice(sR, sR + op)),
                                  stats=st_win, subpixel=torch.from_numpy(p_win.subpixel[None]))
        mu_tile = mu_w[0].numpy() * float(tr2.scale)
        var_tile = var_w[0].numpy() * (float(tr2.scale) ** 2)
        in_tile = (rows < op) & (cols < op)
        np.testing.assert_allclose(mu_ref2[:24, in_tile], mu_tile[:, rows[in_tile], cols[in_tile]], rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(var_ref2[:24, in_tile], var_tile[:, rows[in_tile], cols[in_tile]],
                                   rtol=1e-5, atol=1e-5)


@pytest.mark.filterwarnings("ignore:Mean of empty slice")
def test_virtual_window_dataset_frame_varfac_and_subpixel_padded_flipped(tmp_path):
    """VirtualWindowDataset with frame_varfac=True and subpixel_features=True
    aligns 3-D varfac with movie finite mask across out-of-bounds spatial
    padding, trial-edge frame padding, and row/column flips, and preserves
    exact per-frame subpixel blur timing."""
    lay_path, st_path = write_files(tmp_path, seed=21, stem="E1T1DMD1")[:2]
    tp = VirtualTemplate.load(lay_path, st_path)
    # Direct out-of-bounds cropped/padded virtual_trial check
    vt = virtual_trial(tp, (-4, 12, -3, 14), SceneConfig(), EventConfig(), np.random.default_rng(7),
                       frame_varfac=True)
    assert vt["frame_varfac"].shape == vt["movie"].shape
    # Padded spatial margins (:4 rows, :3 cols) must be NaN in movie and 0 in frame_varfac
    assert np.isnan(vt["movie"][:, :4, :]).all() and (vt["frame_varfac"][:, :4, :] == 0).all()
    assert np.isnan(vt["movie"][:, :, :3]).all() and (vt["frame_varfac"][:, :, :3] == 0).all()
    np.testing.assert_array_equal(vt["frame_varfac"] > 0, np.isfinite(vt["movie"]))

    # Dataset-level test with edge_frac=1.0 (temporal padding) and flip="both" (row & col flips)
    wcfg = WindowConfig(out_frames=32, out_px=12, t_reach=10, s_reach=6, min_valid_fraction=0.05,
                        edge_frac=1.0, edge_frames=16, frame_varfac=True, subpixel_features=True)
    ds = VirtualWindowDataset([(lay_path, st_path, events_record())], wcfg, length=8, seed=9, per_trial=2,
                              flip="both")
    eng_full = FrameEngine(tp.layout, (0, tp.mean.shape[0], 0, tp.mean.shape[1]), upstream=tp.model.reach)
    ref_sub = subpixel_blur(eng_full.motion[:, 0], eng_full.motion[:, 1], ~eng_full.moved)
    saw_temporal_pad = False
    for idx in range(len(ds)):
        item = ds[idx]
        mov = item["movie"].numpy()
        vf = item["varfac"].numpy()
        sub = item["subpixel"].numpy()
        assert vf.shape == mov.shape and sub.shape == (mov.shape[0], 2)
        # After cropping, padding, and random row/col flips, varfac > 0 must match finite movie voxels everywhere
        np.testing.assert_array_equal(vf > 0, np.isfinite(mov))
        # Frames completely outside the trial have all-NaN movie and zero subpixel blur
        frame_has_data = np.isfinite(mov).any(axis=(1, 2))
        if not frame_has_data.all():
            saw_temporal_pad = True
            assert (sub[~frame_has_data] == 0.0).all()
        # Verify in-bounds subpixel slice matches a contiguous slice of ref_sub (invariant to spatial flips)
        valid_t = np.flatnonzero(frame_has_data)
        if valid_t.size >= 8:
            # Find matching start offset via exact t0 rng replay for VirtualWindowDataset
            rng_item = np.random.default_rng((ds.seed, idx, 1))
            _ = rng_item.random()  # c.edge_frac > 0 draw
            e = int(rng_item.integers(-wcfg.edge_frames, wcfg.edge_frames + 1))
            t0 = (e if rng_item.random() < 0.5 else tp.n_frames - wcfg.out_frames + e) - wcfg.t_reach
            ts, te = max(t0, 0), min(t0 + mov.shape[0], tp.n_frames)
            want_sub = np.zeros_like(sub)
            if ts < te:
                want_sub[ts - t0:te - t0] = ref_sub[ts:te]
            np.testing.assert_allclose(sub, want_sub, atol=1e-6)
    assert saw_temporal_pad
