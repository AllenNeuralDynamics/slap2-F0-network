"""Where real training windows put loss (data.WindowDataset): labeled pixels
outside every footprint have weight 1 by default (their target is the movie:
GIAnT fits no activity there) and 0 with w_unfitted=0, as in runs up to S4;
GIAnT fit artifacts, the trial-edge frames and discarded frames have none
either way."""
import h5py
import numpy as np

from slap2_f0.data import WindowConfig, WindowDataset
from slap2_f0.stats import load_stats

T, R, C, HZ = 200, 16, 16, 10.0  # 10 Hz: the 2 s edges are 20 frames
DISCARDED = 100


def _trial(fn):
    rng = np.random.default_rng(0)
    movie = rng.poisson(8.0, (1, T, R, C)).astype(np.float32)
    act = np.zeros_like(movie)
    act[0, 60:66, 3:8, 3:8] = 6.0  # an event in the footprint
    act[0, :, 13, 13] = 5000.0  # a GIAnT fit artifact: activity far above the movie at a dim pixel
    movie += np.where(act < 100, act, 0)
    sup = np.zeros((R, C), np.uint8)
    sup[3:8, 3:8] = 1
    lab = sup.copy()
    lab[10:13, 2:7] = 1  # labeled, outside every footprint
    disc = np.zeros(T, np.uint8)
    disc[DISCARDED] = 1
    with h5py.File(fn, "w") as f:
        f["movie"] = movie
        f["activity"] = act
        f["mean_image"] = movie[0].mean(0)[None]
        f["varfac"] = np.ones((R, C), np.float32)
        f["mask/valid"] = np.ones((R, C), np.uint8)
        f["mask/labeled"] = lab
        f["mask/footprint_support"] = sup
        f["frame/discard"] = disc
        f.attrs["nSources"] = np.array([1.0])
        f.attrs["alignHz"] = np.array([HZ])
    return fn


def _window(files, stats, **kw):
    # a loss region twice the trial's size in every axis holds the whole trial wherever it is placed
    cfg = WindowConfig(out_frames=2 * T, out_px=2 * R, t_reach=0, s_reach=0, **kw)
    return WindowDataset(files, cfg, stats, length=1, seed=0, flip="none")[0]


def test_labeled_pixels_outside_footprints_get_full_loss(tmp_path):
    fn = _trial(tmp_path / "trial_001.h5")
    stats = load_stats([fn])
    assert WindowConfig().w_unfitted == 1.0
    new = _window([fn], stats)  # the default
    old = _window([fn], stats, w_unfitted=0.0)  # runs up to S4
    assert np.array_equal(new["movie"].numpy(), old["movie"].numpy(), equal_nan=True)  # the same window
    w1, w0 = new["weight"].numpy(), old["weight"].numpy()
    lab, sup = new["labeled"].numpy().astype(bool), new["support"].numpy().astype(bool)
    outside = lab & ~sup
    assert outside.sum() == 15
    # frames with loss: the whole trial minus 2 s at each end and the discarded frame
    frames = w1.max((1, 2)) > 0
    assert frames.sum() == T - 2 * 20 - 1
    assert (w1[frames][:, outside] == 1).all()  # labeled outside every footprint: full loss by default
    assert (w0[:, outside] == 0).all()  # and none with w_unfitted 0
    others = ~outside
    assert np.array_equal(w1[:, others], w0[:, others])  # support and background pixels as before
    r0, c0 = np.argwhere(sup).min(0) - 3  # the trial's corner in the window (the footprint starts at 3, 3)
    assert (w1[:, r0 + 13, c0 + 13] == 0).all() and (w0[:, r0 + 13, c0 + 13] == 0).all()  # the fit artifact
    assert w1[frames][:, r0 + 14, c0 + 9].min() == 1  # background 4 px away has loss (the artifact mask is dilated)
    # trial edges, the discarded frame and frames outside the trial: no loss at any pixel
    movie = new["movie"].numpy()
    inside = np.isfinite(movie).any((1, 2))
    first = int(np.flatnonzero(inside)[0])
    for t in (first, first + 19, first + DISCARDED, first + T - 20, first + T - 1):
        assert w1[t].max() == 0, t
    assert w1[first + 20].max() > 0 and w1[first + T - 21].max() > 0
    assert (w1[~inside] == 0).all()


def test_trials_without_sources_weigh_every_valid_pixel(tmp_path):
    fn = _trial(tmp_path / "trial_001.h5")
    with h5py.File(fn, "a") as f:
        f["activity"][...] = 0
        f.attrs["nSources"] = np.array([0.0])
    stats = load_stats([fn])
    w0 = _window([fn], stats, w_unfitted=0.0)
    lab, sup = w0["labeled"].numpy().astype(bool), w0["support"].numpy().astype(bool)
    frames = w0["weight"].numpy().max((1, 2)) > 0
    assert (w0["weight"].numpy()[frames][:, lab & ~sup] == 1).all()  # a GFP control: no activity anywhere


def _with_activity_mask(fn, tau_s=None):
    """Add mask/activity: the event's frames (60-65) over the footprint plus 1 px, widened 4 frames forward."""
    am = np.zeros((T, R, C), np.uint8)
    am[60:70, 2:9, 2:9] = 1
    with h5py.File(fn, "a") as f:
        f["mask/activity"] = am
        if tau_s is not None:
            f.attrs["activityMaskTauSeconds"] = tau_s
    return am.astype(bool)


def test_activity_mask_trains_on_the_movie_outside_the_mask(tmp_path):
    """activity_mask: the target (and noisy) is the movie, not movie - activity, and the mask's samples weigh 0;
    every other weight is as without it."""
    fn = _trial(tmp_path / "trial_001.h5")
    am = _with_activity_mask(fn, 0.024)
    stats = load_stats([fn])
    plain = _window([fn], stats)
    masked = _window([fn], stats, activity_mask=True)
    movie = masked["movie"].numpy()
    assert np.array_equal(movie, plain["movie"].numpy(), equal_nan=True)  # the same window
    inside = np.isfinite(movie).any((1, 2))
    t0 = int(np.flatnonzero(inside)[0])
    r0, c0 = np.argwhere(masked["support"].numpy().astype(bool)).min(0) - 3
    s = float(masked["scale"])
    want = np.nan_to_num(movie / s)
    assert np.allclose(masked["target"].numpy(), want) and np.allclose(masked["noisy"].numpy(), want)
    # movie - activity without the mask: the event is subtracted there
    assert not np.allclose(plain["target"].numpy(), want)
    w, w0 = masked["weight"].numpy(), plain["weight"].numpy()
    m = np.zeros_like(w, bool)
    m[t0:t0 + T, r0:r0 + R, c0:c0 + C] = am
    assert m.sum() == am.sum() and (w[m] == 0).all() and (w0[m] > 0).any()
    assert np.array_equal(w[~m], w0[~m])


def test_activity_mask_needs_the_mask(tmp_path):
    """A trial without mask/activity is refused (not trained on movie targets without a mask), and residual
    inputs (subtract_frac) do not combine with movie targets."""
    import pytest

    fn = _trial(tmp_path / "trial_001.h5")
    stats = load_stats([fn])
    with pytest.raises(KeyError, match="mask/activity"):
        _window([fn], stats, activity_mask=True)
    cfg = WindowConfig(out_frames=2 * T, out_px=2 * R, activity_mask=True)
    with pytest.raises(ValueError, match="subtract_frac"):
        WindowDataset([fn], cfg, stats, length=1, subtract_frac=0.5)


def test_check_activity_masks(tmp_path):
    """train.check_activity_masks refuses files without a mask and counts masks written before GIAnT-Python#77
    (no activityMaskTauSeconds)."""
    import pytest

    from slap2_f0.train import check_activity_masks

    a, b, c = (_trial(tmp_path / f"trial_00{k}.h5") for k in (1, 2, 3))
    _with_activity_mask(a)  # old: no decay constant
    _with_activity_mask(b, 0.024)
    note = check_activity_masks([a, b])
    assert "1 written before GIAnT-Python#77" in note and "0.024 s" in note
    with pytest.raises(SystemExit, match="no mask/activity"):
        check_activity_masks([a, b, c])


def test_mask_widen_tau_is_the_wider_mask(tmp_path):
    """mask_widen_tau raises the mask's forward widening: the export's mask at 2 decay constants, widened to 3 when
    read, is the mask made at 3, in any window (events before it reach in) and in the loader's weights."""
    import pytest

    from slap2_f0.io import TrialFile
    from slap2_f0.train import check_activity_masks

    fn = _trial(tmp_path / "trial_001.h5")
    with h5py.File(fn) as f:
        hz = float(np.ravel(f.attrs["alignHz"])[0])
    tau = 4 / hz  # 4 frames
    on = np.zeros((T, R, C), bool)
    on[[10, 13, 40], 2:5, 2:5] = True
    on[60:66, 3:9, 3:9] = True

    def made(widen):  # the exporter's rule: from each event frame forward, plus 6 shared frames on both sides
        out = np.zeros_like(on)
        for t, r, c in np.argwhere(on):
            out[max(0, t - 6):t + round(widen * tau * hz) + 7, r, c] = True
        return out

    with h5py.File(fn, "a") as f:
        f["mask/activity"] = made(2).astype(np.uint8)
    with TrialFile(fn) as tr, pytest.raises(ValueError, match="how it was widened"):  # an older mask
        tr.read(0, T, 0, R, 0, C, activity_mask=True, mask_widen_tau=3)
    with pytest.raises(SystemExit, match="mask_widen_tau"):
        check_activity_masks([fn], 3)
    with h5py.File(fn, "a") as f:
        f.attrs["activityMaskTauSeconds"], f.attrs["activityMaskWidenTau"] = tau, 2.0
    assert "widened to 3" in check_activity_masks([fn], 3)
    with TrialFile(fn) as tr:
        assert np.array_equal(tr.read(0, T, 0, R, 0, C, activity_mask=True).activity_mask, made(2))
        for t0, nt in ((0, T), (19, 12), (31, 5), (56, 2), (-5, 40), (T - 10, 30)):
            got = tr.read(t0, nt, 0, R, 0, C, activity_mask=True, mask_widen_tau=3).activity_mask
            want = np.zeros((nt, R, C), bool)
            a, b = max(t0, 0), min(t0 + nt, T)
            want[a - t0:b - t0] = made(3)[a:b]
            assert np.array_equal(got, want), (t0, nt)
        with pytest.raises(ValueError, match="more than the 1"):
            tr.read(0, T, 0, R, 0, C, activity_mask=True, mask_widen_tau=1)
    stats = load_stats([fn])
    w2, w3 = (_window([fn], stats, activity_mask=True, mask_widen_tau=x)["weight"].numpy() for x in (0.0, 3.0))
    wp = _window([fn], stats)["weight"].numpy()
    assert (w3 <= w2).all() and ((w2 > 0) & (w3 == 0)).any()
    assert np.array_equal(w3[w3 > 0], wp[w3 > 0])  # the other weights stay
