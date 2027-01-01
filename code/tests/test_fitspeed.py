"""The field's fit made by several threads, from the valid pixels alone, where a trial is prepared, and applied on the GPU:
the same numbers as from the whole movie in one thread."""

import pickle

import h5py
import numpy as np
import pytest
import torch

from slap2_f0 import fieldfit as ff
from slap2_f0 import registered
from slap2_f0.stream import FitParts, StreamPredictor, fit_threads
from test_fieldfit import T, field

PARTS = ("course", "near", "fast", "gate")


@pytest.fixture(scope="module")
def made():
    movie, maps, mean = field()[:3]
    movie[100:104] = np.nan  # discarded frames
    movie[200:230, 30:40, 20:50] = np.nan  # a gap
    movie[:, ~np.isfinite(mean)] = np.nan
    fit = ff.FieldFit(maps, mean)
    return movie, maps, mean, fit, fit.solve(fit.sums(movie))


def test_the_valid_pixels_read_as_the_movie_does(made, tmp_path):
    movie, _, mean = made[:3]
    valid = np.isfinite(mean)
    rows, cols = np.nonzero(valid)
    part = np.r_[3:40, 90, 400:900]
    with h5py.File(tmp_path / "m.h5", "w") as f:
        f["m"] = movie.astype(np.float64)
        for v in (ff.ValidMovie(movie, valid, threads=3, block=50), ff.ValidMovie(f["m"], valid, threads=3)):
            assert v.shape == movie.shape and v.values.dtype == np.float32
            np.testing.assert_array_equal(v.values, movie[:, rows, cols])
            for k in (part, part[:37], part[::-1], part[:0]):
                np.testing.assert_array_equal(v[7:300, rows[k], cols[k]], movie[7:300, rows[k], cols[k]])
    gone = np.zeros(T, bool)
    gone[5:9] = True
    v = ff.ValidMovie(movie, valid, gone)
    assert np.isnan(v.values[5:9]).all() and np.isfinite(movie[5:9][:, valid]).all()


@pytest.mark.parametrize("given", ["movie", "valid pixels"])
def test_the_same_fit_from_several_threads(made, given):
    movie, _, mean, fit, want = made
    x = movie if given == "movie" else ff.ValidMovie(movie, np.isfinite(mean))
    got = fit.solve(fit.sums(x), threads=4)
    for k in PARTS:
        np.testing.assert_array_equal(getattr(got, k), getattr(want, k), err_msg=k)


def test_a_fit_sent_between_processes(made):
    fit, want = made[3:]
    data = pickle.dumps(want.light())
    got = pickle.loads(data)
    r, c = np.nonzero(fit.valid)
    for a, b in zip(got.pixels(r, c, 50, 90), want.pixels(r, c, 50, 90)):
        np.testing.assert_array_equal(a, b)
    assert got.courses().keys() == want.courses().keys() and got.arrays().keys() == want.arrays().keys()
    assert not isinstance(got.fit, ff.FieldFit)


@pytest.mark.parametrize("which", ["whole", "part", "nothing"])
def test_the_parts_on_the_device(made, which):
    """At the trial's ends, where the brightness around a pixel has no bin beyond, and with the frames cut out of a longer fit."""
    fit, change = made[3:]
    change = {"whole": change, "part": change.part(37, 300), "nothing": ff.Change.nothing(fit, T)}[which]
    r, c = np.nonzero(fit.valid)
    parts = FitParts(change, r, c, torch.device("cpu"))
    for a, b in ((0, 3), (0, change.n), (change.n - 5, change.n), (60, 61)):
        for k0, k1 in ((0, len(r)), (500, 777)):
            want = np.stack(change.pixels(r[k0:k1], c[k0:k1], a, b))
            np.testing.assert_allclose(parts(k0, k1, a, b).numpy(), want, atol=2e-6)


def test_the_callers_movie_stays(made):
    movie, _, mean, fit, change = made
    v = ff.ValidMovie(movie, np.isfinite(mean))
    was = v.values.copy()
    sp = StreamPredictor.__new__(StreamPredictor)
    sp.change, sp.device, sp.pixel_block = change, torch.device("cpu"), 1000
    got = sp._divided(v)
    np.testing.assert_array_equal(v.values, was)
    np.testing.assert_allclose(got.values, was / change.factor(v.rows, v.cols, 0, T), rtol=1e-5)
    np.testing.assert_array_equal(got[3:9, v.rows[:50], v.cols[:50]], got.values[3:9, :50])


@pytest.mark.parametrize("n, groups, want", [
    (2, "abab", [0, 1, 0, 1]), (1, "abab", [0, 0, 0, 0]), (3, "ababab", [0, 1, 2, 1, 0, 1]), (2, "aaaa", [0, 1, 0, 1]),
    (4, "abcabc", [0, 1, 2, 3, 1, 2])])
def test_a_process_keeps_to_an_imaging_path(monkeypatch, n, groups, want):
    class Pool:
        def __init__(self, k):
            self.k = k

        def submit(self, fn, *args):
            return fn(self.k, *args)

        def shutdown(self, **kw):
            closed.append(self.k)

    closed, ids = [], iter(range(n))
    monkeypatch.setattr(registered, "_pool", lambda m: Pool(next(ids)))
    loaders = registered._Loaders(n, list(groups))
    assert [loaders.submit(g, lambda k, v: k, 0) for g in groups] == want
    loaders.shutdown(cancel_futures=True)
    assert closed == list(range(n))


def test_threads_share_the_machine(monkeypatch):
    for cpus, share, want in ((16, 1, 8), (16, 4, 4), (2, 4, 1), (None, 1, 1)):
        monkeypatch.setattr("slap2_f0.stream.os.cpu_count", lambda: cpus)
        assert fit_threads(share) == want
