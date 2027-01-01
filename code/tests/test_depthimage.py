"""How each pixel changes with depth (``depthimage``): the stack's image, corrected by the recording's other trials."""

import os
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
from scipy import ndimage

from slap2_f0 import depthimage as di
from slap2_f0 import othertrials as ot
from slap2_f0 import sessionmaps as sm
from slap2_f0.trialmaps import read_maps

R, C, BINS, NOISE = 48, 60, 200, 1.0
SESSION = "123456_2025-01-02_03-04-05"


@pytest.fixture(autouse=True)
def no_cache(monkeypatch):
    for c in (di._CACHE, di._MAPS, ot._CACHE, ot._MAPS, sm._CACHE):
        c.clear()
    monkeypatch.delenv(di.ENV, raising=False)


def texture(seed, sigma=2.0):
    a = ndimage.gaussian_filter(np.random.default_rng(seed).standard_normal((R, C)), sigma)
    return a / a.std()


MEAN = 50 * np.exp(0.5 * texture(7))
REL = 0.2 * texture(1)  # each pixel's true change per um
STACK = REL + 0.1 * texture(2, 1.0)  # the stack's image of it, off


def write_trial(folder, k, noise=NOISE, image=True, spots=None):
    """A trial whose field changes with depth and brightness: its statistics file (three modes) and the stack's image.
    ``spots``: pixels that are active in the trial, synchronously, with some brightening of the whole field."""
    g = np.random.default_rng(k)
    folder.mkdir(parents=True, exist_ok=True)
    z, b = 0.3 * ndimage.gaussian_filter1d(g.standard_normal(BINS), 3) / 0.3, 0.02 * g.standard_normal(BINS)
    z, b = z - z.mean(), b - b.mean()
    movie = MEAN * (1 + z[:, None, None] * REL + b[:, None, None]) + noise * g.standard_normal((BINS, R, C))
    if spots is not None:
        a = (g.random(BINS) < 0.1) * 1.0
        movie = movie + (a - a.mean())[:, None, None] * MEAN * (0.05 + 1.0 * spots)
    d = (movie - movie.mean(0)).reshape(BINS, -1)
    u, s, vt = np.linalg.svd(d, full_matrices=False)
    fn = folder / f"E1T{k}DMD1_REGSTATS-80Hz.h5"
    maps = {"mean": MEAN, "n_valid": np.full((R, C), 8.0 * BINS), "sigma8_ph": np.full((R, C), noise),
            "slow_rel": np.full((R, C), 0.1), "fast_skew_rel": np.zeros((R, C)) if spots is None else 1.0 * spots}
    with h5py.File(fn, "w") as f:
        for name, v in maps.items():
            f.create_dataset(f"maps/{name}", data=np.swapaxes(np.asarray(v, np.float32)[None], 1, 2))
        f["svd/weight"] = np.swapaxes((s[:3, None] * vt[:3]).reshape(1, 3, R, C).astype(np.float32), -1, -2)
        f["svd/time_courses"] = u.T[None, :3].astype(np.float32)
        f["svd/n_bins"] = np.int64(BINS)
    if image:
        di.write_image(di.Path(str(fn).replace("_REGSTATS-80Hz.h5", di.SUFFIX)), STACK[None].astype(np.float32), z=1.0)
    return fn, z, b


def session(tmp_path, n=5, **kw):
    return [write_trial(tmp_path / SESSION / "motion_correction", k, **kw) for k in range(1, n + 1)]


def off(a):
    return float(np.sqrt(np.mean((a - REL)[MEAN > np.median(MEAN)] ** 2)))


def test_slope_of_planes():
    at = np.full((4, 5), 10.0)
    at[0, 0] = np.nan
    got = di.slope_of_planes(1.2 * at, at, 0.8 * at)
    assert np.isnan(got[0, 0]) and np.isfinite(got).sum() == 19
    np.testing.assert_allclose(got[1:], 0.2 * 10 / (10 + di.FLOOR * 10), rtol=1e-6)


def test_learned_from_the_other_trials(tmp_path):
    """The response is closer to the truth than the stack's image; the count of trials; the trial itself is left out;
    without an image there is none."""
    files = session(tmp_path)
    m = di.depth_maps(files[0][0])
    scale = np.vdot(m["depth_rel"], REL) / np.vdot(REL, REL)  # the unit of depth is free
    assert off(STACK) > 0.08 and off(m["depth_rel"] / scale) < 0.5 * off(STACK) and 0.8 < scale < 1.5
    np.testing.assert_allclose(m["depth_n"], 5)
    got = read_maps(files[0][0], ("depth_rel", "mean"), 0)
    np.testing.assert_array_equal(got["depth_rel"], m["depth_rel"])
    assert got["mean"].shape == (R, C)
    with pytest.raises(KeyError, match="depth_x"):
        di.depth_maps(files[0][0], ("depth_x",))

    with h5py.File(files[0][0], "r+") as f:  # the trial's own changes do not enter
        f["svd/weight"][...] = np.random.default_rng(0).standard_normal(f["svd/weight"].shape)
    di._CACHE.clear(), di._MAPS.clear(), sm._CACHE.clear()
    np.testing.assert_allclose(di.depth_maps(files[0][0])["depth_rel"], m["depth_rel"], rtol=1e-6)

    Path(str(files[0][0]).replace("_REGSTATS-80Hz.h5", di.SUFFIX)).unlink()
    none = di.depth_maps(files[0][0])
    assert np.isnan(none["depth_rel"]).all() and not none["depth_n"].any()


def test_one_trial_and_noisy_trials(tmp_path):
    """One trial has the stack's image alone; trials whose noise is 1.6 times the brightness do not spoil it."""
    one = session(tmp_path / "a", 1)[0][0]
    m = di.depth_maps(one)
    np.testing.assert_allclose(m["depth_rel"], STACK, atol=1e-5)
    np.testing.assert_allclose(m["depth_n"], 1)
    noisy = di.depth_maps(session(tmp_path / "b", 5, noise=80.0)[0][0])["depth_rel"]
    bright = MEAN > np.median(MEAN)
    like = lambda a: np.corrcoef(a[bright], REL[bright])[0, 1]  # noqa: E731
    assert like(noisy) > like(STACK) - 0.05


def test_synchronous_activity_hardly_enters(tmp_path):
    """Sources that are active together, and the field that brightens with them, are not taken for a response to depth."""
    spots = np.zeros((R, C))
    spots[10:13, 10:13] = spots[30:33, 40:43] = spots[20:23, 50:53] = 1
    files = session(tmp_path, spots=spots)
    m = di.depth_maps(files[0][0])["depth_rel"]
    scale = np.vdot(m[spots == 0], REL[spots == 0]) / np.vdot(REL[spots == 0], REL[spots == 0])
    assert abs((m / scale - REL)[spots > 0].mean()) < 0.1  # they add 100% when active


def test_a_recordings_courses(tmp_path):
    files = session(tmp_path)
    d = di.recording_depth(files[2][0])
    assert len(d["courses"]) == 5 and d["rel"].shape == d["stack"].shape == (R, C)
    for course, (_, z, _) in zip(d["courses"], files):
        assert abs(np.corrcoef(course, z)[0, 1]) > 0.95
    np.testing.assert_allclose(d["stack"], STACK, atol=1e-5)


def test_images_in_another_folder_and_the_disk_cache(tmp_path, monkeypatch):
    """The images may lie in a data asset of their own; what was learned is kept in the shared cache and made again when
    images appear."""
    files = session(tmp_path)
    want = di.depth_maps(files[0][0])["depth_rel"]
    store = tmp_path / "asset" / SESSION
    store.mkdir(parents=True)
    monkeypatch.setenv("SLAP2_F0_CACHE", str(tmp_path / "cache"))
    for f, _, _ in files:
        p = Path(str(f).replace("_REGSTATS-80Hz.h5", di.SUFFIX))
        p.rename(store / p.name)
    di._CACHE.clear(), di._MAPS.clear(), sm._CACHE.clear()
    assert di.image_file(files[0][0]) is None and np.isnan(di.depth_maps(files[0][0])["depth_rel"]).all()
    monkeypatch.setenv(di.ENV, str(tmp_path / "asset"))
    assert di.image_file(files[0][0]) == store / f"E1T1DMD1{di.SUFFIX}"
    np.testing.assert_allclose(di.depth_maps(files[0][0])["depth_rel"], want, rtol=1e-5)
    kept = sorted((tmp_path / "cache").rglob("depth_v*.npz"))
    assert kept
    di._CACHE.clear(), di._MAPS.clear(), sm._CACHE.clear()
    monkeypatch.setattr(di, "_learn", None)  # read, not made again
    np.testing.assert_allclose(di.depth_maps(files[0][0])["depth_rel"], want, rtol=1e-5)


def test_replaced_images_are_read_again(tmp_path, monkeypatch):
    """Another image of any of the recording's trials changes the response, in memory and in the shared cache."""
    monkeypatch.setenv("SLAP2_F0_CACHE", str(tmp_path / "cache"))
    files = [f for f, _, _ in session(tmp_path)]
    first = di.depth_maps(files[0])
    image = Path(str(files[1]).replace("_REGSTATS-80Hz.h5", di.SUFFIX))
    kept = image.read_bytes()
    image.unlink()
    fewer = di.depth_maps(files[0])
    assert np.nanmax(np.abs(fewer["depth_rel"] - first["depth_rel"])) > 1e-6
    image.write_bytes(kept)
    own = Path(str(files[0]).replace("_REGSTATS-80Hz.h5", di.SUFFIX))
    di.write_image(own, 3 * STACK[None].astype(np.float32), z=1.0)
    again = di.depth_maps(files[0])
    assert np.nanmax(np.abs(again["depth_rel"] - first["depth_rel"])) > 1e-5  # the other trials say the same as before
    di._CACHE.clear(), di._MAPS.clear(), sm._CACHE.clear()
    np.testing.assert_allclose(di.depth_maps(files[0])["depth_rel"], again["depth_rel"], rtol=1e-5)


def test_images_changed_in_place(tmp_path):
    """A file changed in place leaves its folder's time as it was: the keys in memory see it all the same, for images
    made beforehand and for those in registration's own files, also where such a file had none before (here within one
    tick of the clock: with the same time as before)."""
    files = [f for f, _, _ in session(tmp_path)]
    folder, states = files[1].parent, [di.images_state(files)]
    first, when = di.depth_maps(files[0])["depth_rel"], folder.stat().st_mtime_ns
    with h5py.File(str(files[1]).replace("_REGSTATS-80Hz.h5", di.SUFFIX), "r+") as f:
        f["slope"][...] = -2 * f["slope"][()]
    assert folder.stat().st_mtime_ns == when
    assert np.nanmax(np.abs(di.depth_maps(files[0])["depth_rel"] - first)) > 1e-6
    states.append(di.images_state(files))
    saved = Path(str(files[1]).replace("_REGSTATS-80Hz.h5", di.SAVED[0]))
    with h5py.File(saved, "w") as f:
        f["aData"] = 0
    states.append(di.images_state(files))
    when, same = folder.stat().st_mtime_ns, saved.stat().st_mtime_ns
    with h5py.File(saved, "r+") as f:
        f[di.PLANES] = np.zeros((4, 5, 1, 3))
    os.utime(saved, ns=(same, same))
    assert folder.stat().st_mtime_ns == when
    states.append(di.images_state(files))
    assert len(set(states)) == 4 and states[-1] == di.images_state(files)
    Path(str(files[1]).replace("_REGSTATS-80Hz.h5", di.SUFFIX)).unlink()
    assert di.image_file(files[1]) is None  # planes, but not where the trial lies
    with h5py.File(saved, "r+") as f:
        f["stackDepth/placementCorr"] = np.ones(512)
    os.utime(saved, ns=(same, same))
    assert di.image_file(files[1]) == saved


def test_pixels_without_weights_are_not_measured(tmp_path):
    """Where a trial's modes have no weights it does not count, neither as a response of zero nor in the fit of its
    modes: the others say the same as without it."""
    files = [f for f, _, _ in session(tmp_path)]
    gone = (slice(10, 20), slice(15, 30))
    first = di.depth_maps(files[0], names=("depth_rel", "depth_n"))
    for f in files[1:3]:
        with h5py.File(f, "r+") as h:
            w = np.swapaxes(h["svd/weight"][:], -1, -2)
            w[(slice(None), 1) + gone] = np.nan  # one of its modes
            h["svd/weight"][...] = np.swapaxes(w, -1, -2)
    di._CACHE.clear(), di._MAPS.clear(), sm._CACHE.clear()
    got = di.depth_maps(files[0], names=("depth_rel", "depth_n"))
    inner = np.zeros((R, C), bool)
    inner[12:18, 17:28] = True
    np.testing.assert_array_equal(got["depth_n"][inner], first["depth_n"][inner] - 2)
    np.testing.assert_array_equal(got["depth_n"][25:], first["depth_n"][25:])
    left = {k: np.sqrt(np.mean((v["depth_rel"] - REL)[inner] ** 2)) for k, v in (("first", first), ("got", got))}
    assert left["got"] < 1.6 * left["first"]


def test_a_flat_image_has_no_course(tmp_path):
    """A stack in which nothing changes with depth: no response and no course of depth, and no error."""
    fn = session(tmp_path, n=1)[0][0]
    di.write_image(Path(str(fn).replace("_REGSTATS-80Hz.h5", di.SUFFIX)), np.zeros((1, R, C), np.float32), z=1.0)
    assert not np.nan_to_num(di.depth_maps(fn)["depth_rel"]).any() and di.recording_depth(fn) is None


def test_the_learned_responses_variance():
    """Trials of unlike noise and unlike courses: the variance is that of the learned response over repeats."""
    from types import SimpleNamespace

    g = np.random.default_rng(0)
    noise, n, f = np.array([0.5, 1.0, 4.0]), 20_000, 60
    sums, gram = [], []
    for sd, size in zip(noise, ((1.0, 0.2), (0.5, 0.5), (2.0, 1.0))):
        z = g.standard_normal(f)
        q = np.stack([size[0] * z, size[1] * (0.6 * z + 0.8 * g.standard_normal(f))])  # depth and brightness go together
        y = 0.3 * q[0][:, None] + sd * g.standard_normal((f, n))
        sums.append(q @ y)
        gram.append(q @ q.T)
    c = SimpleNamespace(sums=np.array(sums), gram=np.array(gram), noise=noise[:, None].repeat(n, 1), mean=np.full(n, 2.0))
    learned, var, k = di._learned(c, np.ones(3, bool))
    assert (k == 3).all() and learned.mean() == pytest.approx(0.15, rel=0.02)
    np.testing.assert_allclose(var, learned.var(), rtol=0.05)


def test_courses_only_of_trials_with_an_image(tmp_path):
    files = [f for f, _, _ in session(tmp_path)]
    Path(str(files[3]).replace("_REGSTATS-80Hz.h5", di.SUFFIX)).unlink()
    d = di.recording_depth(files[0])
    assert len(d["courses"]) == 4 and all(z.any() for z in d["courses"])


def test_images_from_a_stack(tmp_path, monkeypatch):
    """``depth_images.depth_image`` finds a trial in the reference stack and takes the slope there."""
    depth = pytest.importorskip("giant_python.registration.depth")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from depth_images import depth_image

    z = np.arange(-6.0, 7.0)
    g = np.random.default_rng(0)
    big = ndimage.gaussian_filter(g.standard_normal((len(z), 160, 180)), (2.0, 1.5, 1.5))
    planes = 100 * np.exp(1.2 * big / big.std()).astype(np.float32)
    stack = depth.ReferenceStack(planes[None], z, (1,), "d")
    fn, al = tmp_path / "E1T1DMD1_REGSTATS-80Hz.h5", tmp_path / "E1T1DMD1_ALIGNMENTDATA.h5"
    mean = planes[7, 40:120, 50:140]  # at 1 um
    with h5py.File(fn, "w") as f:
        f["maps/mean"] = np.swapaxes(mean[None], 1, 2)
    with h5py.File(al, "w") as f:
        f["slap2/cropRow"], f["slap2/cropCol"] = np.array([[42.0]]), np.array([[50.0]])  # one-based and a little off
    slope, at = depth_image(fn, al, stack)
    assert at["row"] == pytest.approx(40, abs=0.3) and at["col"] == pytest.approx(50, abs=0.3)
    assert at["z"] == pytest.approx(1.0, abs=0.3)
    want = di.slope_of_planes(planes[8, 40:120, 50:140], mean, planes[6, 40:120, 50:140])
    assert np.corrcoef(np.nan_to_num(slope[0]).ravel(), want.ravel())[0, 1] > 0.8
    with pytest.raises(ValueError, match="correlates"):
        depth_image(fn, al, stack, min_corr=1.1)
    # its change with depth needs a plane on each side: none within 1 um of the stack's end
    cut = depth.ReferenceStack(planes[None, 7:], z[7:], (1,), "d")
    with pytest.raises(ValueError, match="end of the stack"):
        depth_image(fn, al, cut)
    # an image of an earlier run does not stay for a trial that gets none
    import depth_images

    out = tmp_path / "out"
    old = di.write_image(out / f"E1T1DMD1{di.SUFFIX}", slope)
    monkeypatch.setattr(depth, "load_table_stack", lambda table, path: None)
    assert depth_images.one_path(("t", [str(fn)], str(out), 1, 0.3))[0][1].startswith("no reference stack")
    assert not old.exists()


def test_images_that_registration_saved(tmp_path):
    """Without an image made beforehand, the stack's three images in the alignment file or the depth sidecar are read:
    the channel's own, the first one's where the stack lacks it; not of a trial that lies badly in the stack."""
    want = [di.read_image(di.image_file(write_trial(tmp_path / "a", k)[0])) for k in (1,)][0]
    fn = write_trial(tmp_path / "b", 1, image=False)[0]
    assert di.image_file(fn) is None
    at = np.full((R, C), 40.0)
    planes = np.stack([np.stack([at * (1 - s * STACK), at, at * (1 + s * STACK)]) for s in (1.0, 0.5)], 1)  # 3, channels
    for name, corr, found in ((di.SAVED[1], 0.9, True), (di.SAVED[0], 0.1, False), (di.SAVED[0], 0.9, True)):
        p = fn.with_name("E1T1DMD1" + name)
        p.unlink(missing_ok=True)
        with h5py.File(p, "w") as f:
            f[di.PLANES] = planes.astype(np.float32).T  # MATLAB's order
            f["stackDepth/channels"] = np.array([[1.0], [3.0]])
            f["stackDepth/placementCorr"] = np.array([[corr]])
        got = di.image_file(fn)
        assert got == (p if found else fn.with_name("E1T1DMD1" + di.SAVED[1]))
        for channel, size in ((0, 1.0), (1, 1.0), (2, 0.5)):
            np.testing.assert_allclose(di.read_image(got, channel), size * want / 1.05, atol=1e-5)  # FLOOR in the ratio
    assert np.isfinite(di.depth_maps(fn)["depth_rel"]).all()
    made = di.write_image(fn.with_name("E1T1DMD1" + di.SUFFIX), STACK[None].astype(np.float32))
    assert di.image_file(fn) == made


def test_coverage(tmp_path):
    """Trials with an image are counted, sessions without any are named, and a run without any is refused."""
    from slap2_f0.depthimage import coverage, write_image

    a, b = "123456_2026-01-02_03-04-05", "654321_2026-01-02_03-04-05"
    files = [tmp_path / s / f"E1T{t}DMD1_REGSTATS-80Hz.h5" for s in (a, b) for t in (1, 2)]
    with pytest.raises(SystemExit, match="none of the 4"):
        coverage(files)
    write_image(tmp_path / a / "E1T2DMD1_DEPTHIMAGE-80Hz.h5", np.zeros((1, 4, 5)))
    assert coverage(files + files[:1]) == f"depth images: 1 of 4 trials; none in {b}"


def test_image_of_a_folder_without_a_session(tmp_path, monkeypatch):
    """An injected set is found by its folder's name; a path that names a session never takes another folder's image."""
    from slap2_f0.depthimage import ENV, image_file, session_name, write_image

    stats = "E1T2DMD1_REGSTATS-80Hz.h5"
    want = write_image(tmp_path / "images" / "g890_orig" / "E1T2DMD1_DEPTHIMAGE-80Hz.h5", np.zeros((1, 4, 5)))
    monkeypatch.setenv(ENV, str(tmp_path / "images"))
    assert image_file(tmp_path / "asset" / "g890_orig" / "motion_correction" / stats) == want
    assert image_file(tmp_path / "asset" / "g890_base" / "motion_correction" / stats) is None
    assert image_file(tmp_path / "123456_2026-01-02_03-04-05" / "g890_orig" / "motion_correction" / stats) is None
    for rec in (tmp_path / "123456_2026-01-02_03-04-05" / "reg", tmp_path / "asset" / "g895_orig"):  # as they are written
        got = write_image(tmp_path / "images" / session_name(rec) / "E1T2DMD1_DEPTHIMAGE-80Hz.h5", np.zeros((1, 4, 5)))
        assert image_file(rec / "motion_correction" / stats) == got
