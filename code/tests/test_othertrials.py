"""Maps of a recording's other trials (``othertrials``): the trial itself is left out, and the shared modes do not
depend on how each trial's modes are ordered, signed or rotated."""

import h5py
import numpy as np
import pytest
from scipy import ndimage

from slap2_f0 import othertrials as ot
from slap2_f0 import sessionmaps as sm
from slap2_f0.trialmaps import read_maps

R, C, BINS = 48, 60, 200
SIZES = (0.9, 0.6, 0.4)  # RMS of the planted modes, in units of the photon noise of 8 frames


@pytest.fixture(autouse=True)
def no_cache():
    for c in (ot._CACHE, ot._MAPS, sm._CACHE):
        c.clear()


def texture(seed, sigma=2.0):
    a = ndimage.gaussian_filter(np.random.default_rng(seed).standard_normal((R, C)), sigma)
    return a / a.std()


def planted():
    """Three images of unit RMS that are orthogonal to each other."""
    a = np.stack([texture(s).ravel() for s in (1, 2, 3)])
    q = np.linalg.qr(a.T)[0].T * np.sqrt(R * C)
    return q.reshape(3, R, C)


def write(fn, seed, sizes=SIZES, turn=None, noise=2.0, skew=None, slow=None):
    """A statistics file of a trial that changes along the planted modes: its own three modes, combined by ``turn``."""
    g = np.random.default_rng(seed)
    fn.parent.mkdir(parents=True, exist_ok=True)
    u = np.linalg.qr(g.standard_normal((BINS, 3)))[0]  # its time courses
    w = noise * np.sqrt(BINS) * np.asarray(sizes)[:, None, None] * planted() + noise * g.standard_normal((3, R, C))
    if turn is not None:
        u, w = u @ turn.T, np.einsum("ij,jrc->irc", turn, w)
    maps = {"mean": 50 + 3 * texture(7), "n_valid": np.full((R, C), 8.0 * BINS), "sigma8_ph": np.full((R, C), noise),
            "slow_rel": g.normal(0, 0.1, (R, C)) if slow is None else np.full((R, C), slow),
            "fast_skew_rel": g.normal(0, 0.05, (R, C)) if skew is None else skew}
    with h5py.File(fn, "w") as f:
        for k, v in maps.items():
            f.create_dataset(f"maps/{k}", data=np.swapaxes(np.asarray(v, np.float32)[None], 1, 2))
        f["svd/weight"] = np.swapaxes(w[None].astype(np.float32), -1, -2)
        f["svd/time_courses"] = u.T[None].astype(np.float32)
        f["svd/n_bins"] = np.int64(BINS)
    return fn


def trials(tmp_path, n=4, **kw):
    return [write(tmp_path / "s" / "motion_correction" / f"E1T{k}DMD1_REGSTATS-80Hz.h5", k, **kw) for k in range(1, n + 1)]


def corr(a, b):
    return np.corrcoef(np.ravel(a), np.ravel(b))[0, 1]


def test_the_trials_modes_are_found(tmp_path):
    """The planted modes, in order of size and in the movie's units; the count of trials; units of photon noise."""
    files = trials(tmp_path)
    m = ot.others_maps(files[0], ot.NAMES)
    for k, want in enumerate(planted()):
        got = m[f"others_mode{k + 1}"]
        assert abs(corr(got, want)) > 0.97
        assert np.sqrt((got ** 2).mean()) == pytest.approx(2.0 * SIZES[k], rel=0.1)
        np.testing.assert_allclose(m[f"others_svd_w{k + 1}"], got / 2.0, rtol=1e-5)
        assert got.sum() >= 0  # a mode's sign: it brightens the field
    np.testing.assert_allclose(m["others_svd_var_share"], sum(m[f"others_svd_w{k}"] ** 2 for k in (1, 2, 3)), rtol=1e-6)
    np.testing.assert_allclose(m["others_n"], 3)


def test_order_sign_and_rotation_do_not_matter(tmp_path):
    """Trials that store the same changes with their modes swapped, negated or rotated give the same maps."""
    g = np.random.default_rng(0)
    a = ot.others_maps(trials(tmp_path / "a")[0], ot.MODES)
    files = []
    for k in range(1, 5):
        turn = np.linalg.qr(g.standard_normal((3, 3)))[0] if k % 2 else np.eye(3)[[2, 0, 1]] * [[-1], [1], [-1]]
        files.append(write(tmp_path / "b" / "motion_correction" / f"E1T{k}DMD1_REGSTATS-80Hz.h5", k, turn=turn))
    b = ot.others_maps(files[0], ot.MODES)
    for k in ot.MODES:
        np.testing.assert_allclose(b[k], a[k], atol=2e-4 * np.abs(a[k]).max())


def test_the_trial_itself_is_left_out(tmp_path):
    """Another content of the trial's own file changes nothing in its maps (its skewness only says which pixels are
    quiet), and changes those of the others."""
    files = trials(tmp_path)
    own, other = ot.others_maps(files[0], ot.NAMES), ot.others_maps(files[1], ot.NAMES)
    ot._CACHE.clear(), ot._MAPS.clear(), sm._CACHE.clear()
    with h5py.File(files[0], "r+") as f:
        f["svd/weight"][...] = f["svd/weight"][()] + 40 * texture(11).T
        f["maps/slow_rel"][...] = 5.0
    a, b = ot.others_maps(files[0], ot.NAMES), ot.others_maps(files[1], ot.NAMES)
    for k in ot.NAMES:
        np.testing.assert_array_equal(a[k], own[k], err_msg=k)
    assert abs(corr(b["others_mode1"], other["others_mode1"])) < 0.9
    assert (b["others_slow_rel"] - other["others_slow_rel"]).min() > 1


def test_means_weigh_by_frames(tmp_path):
    files = [write(tmp_path / "s" / "motion_correction" / f"E1T{k}DMD1_REGSTATS-80Hz.h5", k, slow=v)
             for k, v in ((1, 0.0), (2, 1.0), (3, 2.0))]
    with h5py.File(files[2], "r+") as f:
        f["maps/n_valid"][..., 10:] = 3 * 8 * BINS  # rows from 10 on count three times
        f["maps/n_valid"][..., 30:] = 0  # and those from 30 on have no data there
    m = ot.others_maps(files[0], ("others_slow_rel", "others_n"))
    for rows, want, n in ((slice(2, 8), 1.5, 2), (slice(12, 28), 1.75, 2), (slice(32, 46), 1.0, 1)):
        np.testing.assert_allclose(m["others_slow_rel"][rows], want, atol=1e-4)
        np.testing.assert_allclose(m["others_n"][rows], n, atol=1e-6)


def test_one_trial_has_no_others(tmp_path):
    m = ot.others_maps(trials(tmp_path, n=1)[0], ot.NAMES)
    assert all(np.isnan(m[k]).all() for k in ot.NAMES if k != "others_n") and not m["others_n"].any()
    assert ot.recording_modes(tmp_path / "s" / "motion_correction" / "E1T1DMD1_REGSTATS-80Hz.h5") is None


def test_quiet_pixels(tmp_path):
    """Pixels with skewed fast changes are left out with their surround; synchronous activity there makes no mode."""
    g = np.random.default_rng(5)
    skew = g.normal(0, 0.05, (R, C))
    skew[20:24, 20:24] = 3.0
    ok = np.ones((R, C), bool)
    ok[:, :3] = False
    q = ot.quiet((skew, None, np.full((R, C), np.nan)), ok)
    assert not q[16:28, 16:28].any() and not q[:, :3].any() and q[30:, 5:].mean() > 0.6
    flat = np.zeros((R, C))  # a map without any noise still shows its active pixels
    assert ot.quiet((flat,), ok).sum() == ok.sum()
    flat[20:24, 20:24] = 3.0
    q = ot.quiet((flat + 0.1,), ok)
    assert not q[16:28, 16:28].any() and q[30:, 5:].all()
    files = trials(tmp_path, skew=skew)
    clean = ot.others_maps(files[0], ot.MODES)
    ot._CACHE.clear(), ot._MAPS.clear(), sm._CACHE.clear()
    for f in files:  # the first mode of every trial grows much at the active pixels
        with h5py.File(f, "r+") as h:
            h["svd/weight"][0, 0, 20:24, 20:24] += 200.0
    busy = ot.others_maps(files[0], ot.MODES)
    far = np.ones((R, C), bool)
    far[15:29, 15:29] = False
    for k in ot.MODES:
        assert abs(corr(busy[k][far], clean[k][far])) > 0.999


def test_top_modes_rank_and_mixing():
    g = np.random.default_rng(1)
    stack = np.outer([1.0, -2.0, 0.5, 0.0], g.standard_normal(500))
    out, mix = ot.top_modes(stack, np.ones(500), np.ones(500, bool), 3, how=True)
    np.testing.assert_allclose(mix.T @ stack, out, atol=1e-12)
    np.testing.assert_allclose((out[0] ** 2).sum(), (stack ** 2).sum())
    assert not out[1:].any()  # of rank one
    assert not ot.top_modes(np.zeros((3, 5)), np.ones(5), np.ones(5, bool)).any()


def test_recording_modes(tmp_path):
    """For simulations: the modes of all trials and their time courses, which together make each trial's changes."""
    files = trials(tmp_path)
    got = ot.recording_modes(files[2])
    assert got["modes"].shape == (3, R, C) and [c.shape for c in got["courses"]] == [(BINS, 3)] * 4
    np.testing.assert_allclose(np.sqrt(np.mean(np.concatenate(got["courses"]) ** 2, 0)), 1, rtol=0.05)
    with h5py.File(files[2], "r") as f:
        u, w = f["svd/time_courses"][0], np.swapaxes(f["svd/weight"][0], -1, -2)
    true, made = (u.T @ w.reshape(3, -1)), got["courses"][2] @ got["modes"].reshape(3, -1)
    assert corr(true, made) > 0.95 and np.std(made) == pytest.approx(np.std(true), rel=0.1)


def test_read_maps_and_the_disk_cache(tmp_path, monkeypatch):
    """``trialmaps.read_maps`` serves them beside a trial's own maps; unknown names raise."""
    files = trials(tmp_path)
    m = read_maps(files[1], ("slow_rel", "others_slow_rel", "others_mode2"), 0)
    assert set(m) == {"slow_rel", "others_slow_rel", "others_mode2"}
    np.testing.assert_allclose(m["others_mode2"], ot.others_maps(files[1], ("others_mode2",))["others_mode2"])
    with pytest.raises(KeyError):
        ot.others_maps(files[1], ("others_mean",))
