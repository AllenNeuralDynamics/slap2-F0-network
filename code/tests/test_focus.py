"""Motion discards by the loss of in-focus structure (focus.py), as SILo's
default since GIAnT-Python#151: blurred frames are discarded and dimmed ones
kept, the trial's paths are pooled, saved statistics are read before the
movie, predict-registered records the rule, and the port gives GIAnT-Python's
values exactly (when GIAnT-Python is installed)."""

import json
from dataclasses import asdict

import h5py
import numpy as np
import pytest
import torch

from slap2_f0 import focus
from slap2_f0.cli import main
from slap2_f0.registered import load_registered, motion_discards
from test_predict import _model
from test_registered import _write_registered

T, R, C = 1200, 24, 28  # 15 s at 80 Hz: two template chunks
BLUR = slice(600, 603)  # a focal shift: the in-focus structure washes out
DIM = slice(300, 303)  # a frame-wide dimming, which is not a focal shift


def _blur(img, sigma=2.0):
    from scipy.ndimage import gaussian_filter

    return gaussian_filter(img, sigma)


def _session(moco, seed=0, paths=(1, 2), saved=False):
    """Registered trial-paths E1T1DMD<k> with structured images; on every path
    frames BLUR are defocused and frames DIM dimmed. ``saved``: the alignment
    files hold the statistics, as GIAnT-Python's registration saves them."""
    rng = np.random.default_rng(seed)
    moco.mkdir(parents=True, exist_ok=True)
    for d in paths:
        rate = 2.0 + 30.0 * (rng.random((R, C)) > 0.85)
        rates = np.repeat(rate[None], T, 0)
        rates[BLUR] = _blur(rate)
        rates[DIM] *= 0.7
        act = rng.poisson(rates).astype(np.float32)
        act[:, 0, 0] = np.nan
        other = rng.poisson(np.full((T, R, C), 50.0)).astype(np.float32)
        stem = f"E1T1DMD{d}"
        _write_registered(moco, stem, act, other, "h5")
        with h5py.File(moco / f"{stem}_ALIGNMENTDATA.h5", "w") as f:
            f["numChannels"] = np.array([[2.0]])
            f["alignHz"] = np.array([[80.0]])
            f["recNegErr"] = (-0.5 + 0.001 * rng.standard_normal(T))[None]
            f["DSframes"] = np.arange(1.0, T + 1)[None]
            f["motionDSr"] = np.zeros((1, T))
            f["motionDSc"] = np.zeros((1, T))
            f["slap2/varFacDS"] = np.ones((T, C, R), np.float32)
            if saved:
                stack = np.stack([act, other], 1)
                gain, loss = focus.focus_statistics(stack, 2, 80.0)
                f[focus.GAIN_FIELD] = gain.T.astype(np.float32)  # MATLAB frames x channels
                f[focus.LOSS_FIELD] = loss.T.astype(np.float32)
                f[focus.LOSS_FIELD].attrs["focus_version"] = focus.FOCUS_VERSION
    return moco


def test_blurred_frames_are_discarded_and_dimmed_ones_kept(tmp_path):
    moco = _session(tmp_path / "motion_correction")
    movie, valid, discard, _, _ = load_registered(moco / "E1T1DMD1_REGISTERED_DOWNSAMPLED-80Hz.h5",
                                                  moco / "E1T1DMD1_ALIGNMENTDATA.h5")
    assert discard[BLUR].all() and not discard[DIM].any() and discard.sum() < 12
    assert np.isnan(movie[BLUR]).all() and np.isfinite(movie[DIM][:, valid]).all()
    # recNegErr's rule (flat here) discards nothing; an unknown rule is refused
    _, _, d_rne, _, _ = load_registered(moco / "E1T1DMD1_REGISTERED_DOWNSAMPLED-80Hz.h5",
                                        moco / "E1T1DMD1_ALIGNMENTDATA.h5", rule="recnegerr")
    assert not d_rne.any()
    with pytest.raises(ValueError, match="motion_discards"):
        motion_discards(moco, "E1T1DMD1", T, 80.0, np.zeros(T), rule="median")
    # a higher size threshold than the loss keeps the frames
    d, src = motion_discards(moco, "E1T1DMD1", T, 80.0, np.zeros(T), focus_loss_thresh=1.5)
    assert not d.any() and src == {"E1T1DMD1": "movie", "E1T1DMD2": "movie"}


def test_paths_are_pooled(tmp_path):
    """The paths' evidence is pooled: both paths get the same discards on the
    frames they share."""
    moco = _session(tmp_path / "m")
    d1, _ = focus.trial_focus_discards(moco, "E1T1DMD1", T)
    d2, _ = focus.trial_focus_discards(moco, "E1T1DMD2", T)
    assert np.array_equal(d1, d2) and d1[BLUR].all()
    assert focus.trial_paths(moco, "E1T1DMD2") == (["E1T1DMD1", "E1T1DMD2"], 1)
    assert focus.trial_paths(moco, "single") == (["single"], 0)
    # discard_initial_s, and a longer request than the trial
    d, _ = focus.trial_focus_discards(moco, "E1T1DMD1", T + 5, discard_initial_s=1.0)
    assert d.size == T + 5 and d[:80].all() and not d[T:].any()


def test_saved_statistics_come_before_the_movie(tmp_path):
    """The alignment file's statistics, else an up-to-date sidecar's (GIAnT's
    giant focus-stats), else the movie's; a stale sidecar is not read."""
    moco = _session(tmp_path / "saved", saved=True)
    loss, hz, src = focus.trial_path_loss(moco, "E1T1DMD1")
    assert src == "alignment" and hz == 80.0 and loss.shape == (T, 2)

    moco = _session(tmp_path / "side")
    movie = moco / "E1T1DMD1_REGISTERED_DOWNSAMPLED-80Hz.h5"
    computed, _, src = focus.trial_path_loss(moco, "E1T1DMD1")
    assert src == "movie"
    side = focus.sidecar_path(movie)
    assert side.name == "E1T1DMD1_FOCUS-80Hz.h5"
    with h5py.File(moco / "E1T1DMD1_ALIGNMENTDATA.h5", "r") as a, h5py.File(side, "w") as f:
        f[focus.GAIN_FIELD] = np.zeros((2, T), np.float32)
        f[focus.LOSS_FIELD] = np.full((2, T), 0.5, np.float32)
        f[focus.LOSS_FIELD].attrs["focus_version"] = focus.FOCUS_VERSION
        f.attrs["alignment_digest"] = focus.alignment_digest(a)
        f.attrs["movie_identity"] = focus._movie_identity(movie)
        f.attrs["numChannels"] = 2
    loss, _, src = focus.trial_path_loss(moco, "E1T1DMD1")
    assert src == "sidecar" and np.all(loss == 0.5)
    with h5py.File(moco / "E1T1DMD1_ALIGNMENTDATA.h5", "a") as a:  # registered again: another motion
        a["motionDSr"][0, 5] = 0.25
    loss, _, src = focus.trial_path_loss(moco, "E1T1DMD1")
    assert src == "movie" and np.array_equal(loss, computed, equal_nan=True)
    assert focus.trial_path_loss(moco, "E1T9DMD1") is None
    with pytest.raises(FileNotFoundError, match="no registered movie"):
        movie.unlink()
        focus.trial_focus_discards(moco, "E1T1DMD1", T)


def test_predict_registered_records_the_rule(tmp_path):
    """The baseline files and the report say how frames were discarded."""
    moco = _session(tmp_path / "motion_correction")
    model, wcfg = _model(box=True)
    ck = tmp_path / "ck.pt"
    torch.save({"model": model.state_dict(), "config": asdict(model.cfg), "window": asdict(wcfg), "step": 7}, ck)
    common = ["predict-registered", str(moco), "--ckpt", str(ck), "--device", "cpu", "--out_frames", "128",
              "--files", "E1T1DMD1"]
    main(common + ["--out", str(tmp_path / "a"), "--report", str(tmp_path / "a.jsonl")])
    main(common + ["--out", str(tmp_path / "b"), "--motion_discards", "recnegerr"])
    with h5py.File(tmp_path / "a" / "E1T1DMD1_BASELINE-80Hz.h5", "r") as f:
        assert f.attrs["motion_discards"] == "focus" and f.attrs["focus_z_thresh"] == 4.0
        assert f.attrs["n_discarded"] == 3 and "motion_thresh" not in f.attrs
        assert json.loads(f.attrs["focus_paths"]) == {"E1T1DMD1": "movie", "E1T1DMD2": "movie"}
    with h5py.File(tmp_path / "b" / "E1T1DMD1_BASELINE-80Hz.h5", "r") as f:
        assert f.attrs["motion_discards"] == "recnegerr" and f.attrs["motion_thresh"] == 2.0
        assert f.attrs["n_discarded"] == 0 and "focus_paths" not in f.attrs

    entry = json.loads((tmp_path / "a.jsonl").read_text().splitlines()[0])
    assert entry["motion_discards"] == "focus" and entry["focus_computed"] == ["E1T1DMD1", "E1T1DMD2"]
    with pytest.raises(SystemExit, match="positive"):
        main(common + ["--out", str(tmp_path / "c"), "--focus_z_thresh", "0"])


def test_the_port_gives_giant_pythons_values(tmp_path):
    """The statistic and its saved copies equal GIAnT-Python's to rounding (the sums run in another order), the
    discards exactly."""
    pytest.importorskip("giant_python.extraction.raster.discards")
    from giant_python.extraction.raster import discards as g_discards
    from giant_python.registration import focus as g_focus

    moco = _session(tmp_path / "m", seed=3)
    movie = moco / "E1T1DMD2_REGISTERED_DOWNSAMPLED-80Hz.h5"
    ours = focus.focus_statistics(movie, 2, 80.0)
    theirs = g_focus.focus_statistics(movie, 2, 80.0)
    for a, b in zip(ours, theirs):
        np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-12)
    for stem in ("E1T1DMD1", "E1T1DMD2"):
        mine, _ = focus.trial_focus_discards(moco, stem, T, focus.FocusRule(0.05, 3.0), 0.5)
        rule = g_discards.FocusRule(0.05, 3.0)
        assert np.array_equal(mine, g_discards.trial_focus_discards(moco, stem, T, rule, 0.5))
    # GIAnT's sidecar is read as it writes it
    out = g_focus.write_sidecar(moco, "E1T1DMD1")
    assert out == focus.sidecar_path(moco / "E1T1DMD1_REGISTERED_DOWNSAMPLED-80Hz.h5")
    loss, _, src = focus.trial_path_loss(moco, "E1T1DMD1")
    assert src == "sidecar" and np.array_equal(loss, g_focus.trial_path_focus(moco, "E1T1DMD1")[0],
                                               equal_nan=True)
