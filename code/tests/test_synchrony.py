"""How far each pixel follows synchronous activity, learned from the recording's other trials (``synchrony``)."""

import h5py
import numpy as np
import pytest
from scipy import ndimage

from slap2_f0 import sessionmaps as sm
from slap2_f0 import synchrony as sy
from slap2_f0.othertrials import quiet
from slap2_f0.trialmaps import read_maps
from test_sharedchange import with_images

R, C, BINS = 64, 72, 240
NOISE = 1.0  # photon noise of an average of 8 frames


@pytest.fixture(autouse=True)
def clear():
    """Nothing kept in memory from another test."""
    forget()


def forget():
    for c in (sy._CACHE, sy._MAPS, sm._CACHE):
        c.clear()


def texture(seed, sigma):
    a = ndimage.gaussian_filter(np.random.default_rng(seed).standard_normal((R, C)), sigma)
    return a / a.std()


def scene():
    """The mean image, the active spots, and how far each pixel follows them: the spots 1, the rest 0.1 to 0.7."""
    mean = 60 * np.exp(0.4 * texture(1, 2.0))
    spots = np.zeros((R, C), bool)
    g = np.random.default_rng(2)
    for r, c in zip(g.integers(6, R - 6, 14), g.integers(6, C - 6, 14)):
        spots[r - 2:r + 3, c - 2:c + 3] = True
        mean[r - 2:r + 3, c - 2:c + 3] = 120.0
    return mean, spots, np.where(spots, 1.0, np.clip(0.4 + 0.15 * texture(3, 1.5), 0.05, None))


def write(folder, k, size=0.06, light=0.1, shift=0.05):
    """A trial's statistics file with its three strongest shared courses: activity (bursts), slow light and motion."""
    mean, spots, follows = scene()
    g = np.random.default_rng(100 + k)
    t = np.arange(BINS)
    burst = ndimage.gaussian_filter1d((g.random(BINS) < 0.05).astype(float), 1.5)
    u = np.stack([size * burst / burst.std(), light * np.sin(2 * np.pi * (t / BINS + g.random())), shift * g.standard_normal(BINS)])
    u -= u.mean(1, keepdims=True)
    images = np.stack([mean * follows, mean, np.gradient(mean, axis=0)])
    x = np.einsum("kt,krc->trc", u, images) + NOISE * g.standard_normal((BINS, R, C))
    a, s, b = np.linalg.svd((x - x.mean(0)).reshape(BINS, -1), full_matrices=False)
    maps = {"mean": mean, "n_valid": np.full((R, C), 8.0 * BINS), "sigma8_ph": np.full((R, C), NOISE),
            "fast_skew_rel": np.where(spots, 2.0, 0.0) + g.normal(0, 0.05, (R, C))}
    fn = folder / f"E1T{k}DMD1_REGSTATS-80Hz.h5"
    folder.mkdir(parents=True, exist_ok=True)
    with h5py.File(fn, "w") as f:
        for n, v in maps.items():
            f.create_dataset(f"maps/{n}", data=np.swapaxes(np.asarray(v, np.float32)[None], 1, 2))
        f["svd/weight"] = np.swapaxes((s[:3, None] * b[:3]).reshape(1, 3, R, C).astype(np.float32), -1, -2)
        f["svd/time_courses"] = a[:, :3].T[None].astype(np.float32)
        f["svd/n_bins"] = np.int64(BINS)
    return fn


def compare(got, files):
    """Correlation with the truth at the quiet pixels, and the slope of the truth against it."""
    mean, spots, follows = scene()
    use = quiet((read_maps(files[0], ("fast_skew_rel",), 0)["fast_skew_rel"],), np.isfinite(got)) & ~spots
    x, y = got[use], ndimage.gaussian_filter(follows, 1)[use]
    return np.corrcoef(x, y)[0, 1], x.mean() / y.mean()


def test_the_other_trials_tell_what_follows_activity(tmp_path):
    """The map is found beside stronger slow light and motion, and the trial's own file does not enter it."""
    files = [write(tmp_path / "a", k) for k in range(1, 9)]
    got = read_maps(files[0], ("sync_rel", "mean"), 0)
    assert got["sync_rel"].shape == got["mean"].shape == (R, C)
    r, scale = compare(got["sync_rel"], files)
    assert r > 0.8 and scale == pytest.approx(1, abs=0.12), (r, scale)
    other = read_maps(files[1], ("sync_rel",), 0)["sync_rel"]
    with h5py.File(files[0], "r+") as f:
        w = f["svd/weight"][()]
        f["svd/weight"][...] = w * (1 + texture(9, 1.5).T)
    forget()
    np.testing.assert_allclose(read_maps(files[0], ("sync_rel",), 0)["sync_rel"], got["sync_rel"], atol=1e-6)
    assert np.nanmax(np.abs(read_maps(files[1], ("sync_rel",), 0)["sync_rel"] - other)) > 0.01


def test_there_is_no_map_where_nothing_tells_it(tmp_path):
    """Too few other trials, or none of the spots' activity: NaN, and the fit does without."""
    few = [write(tmp_path / "few", k) for k in range(1, sy.MIN_TRIALS + 1)]
    still = [write(tmp_path / "still", k, size=0.0005) for k in range(1, 9)]
    alone = write(tmp_path / "alone", 1)
    for f in (few[0], still[0], alone):
        assert np.isnan(read_maps(f, ("sync_rel",), 0)["sync_rel"]).all(), f
    with pytest.raises(KeyError):
        sy.sync_maps(alone, ("sync_what",))


def test_kept_on_disk(tmp_path, monkeypatch):
    """With a cache folder the sums are made once, and again when a file changes or gets its image of depth."""
    files = [write(tmp_path / "a", k) for k in range(1, 7)]
    monkeypatch.setenv("SLAP2_F0_CACHE", str(tmp_path / "cache"))
    made = []
    monkeypatch.setattr(sy, "_learn", lambda *a, of=sy._learn: made.append(1) or of(*a))

    def read():
        forget()
        return sy.sync_maps(files[2])["sync_rel"]
    a, b = read(), read()
    np.testing.assert_array_equal(a, b)
    assert len(made) == 1
    with_images(tmp_path / "a", [f.name[:-len("_REGSTATS-80Hz.h5")] for f in files])
    read()
    assert len(made) == 2
