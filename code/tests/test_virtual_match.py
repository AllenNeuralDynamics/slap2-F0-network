"""The matching tool's own arithmetic: windows, areas under the ROC curve, the classifier."""

import importlib.util
import sys
from pathlib import Path

import h5py
import numpy as np


def load_tool():
    tools = Path(__file__).resolve().parents[2] / "tools"
    if str(tools) not in sys.path:
        sys.path.insert(0, str(tools))
    spec = importlib.util.spec_from_file_location("virtual_match", tools / "virtual_match.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    return tool


def test_windows_do_not_overlap_and_need_imaged_pixels(tmp_path):
    tool = load_tool()
    pages = np.full((48, 40, 30), np.nan, dtype=np.float32)  # (frames, cols, rows): 30 rows x 40 cols
    pages[:, 2:12, 3:13] = 1.0  # rows 3-12, cols 2-11: a full window
    pages[:, 25:35, 15:20] = 1.0  # half a window
    pages[:, 0, 29] = 1.0  # one pixel
    path = tmp_path / "movie.h5"
    with h5py.File(path, "w") as f:
        f["data"] = pages
    got = tool.windows(path, 1, 0, 10, 5)
    assert got[0] == (3, 13, 2, 12) and len(got) == 2  # the lone pixel's window has too few imaged pixels
    r0, r1, c0, c1 = got[1]
    assert r0 <= 15 and r1 >= 20 and c0 <= 25 and c1 >= 35
    assert tool.windows(path, 1, 0, 10, 1) == [got[0]]
    # windows share no pixel: a fully imaged 15 x 15 movie holds one window of 10, a 20 x 30 one holds six
    for shape, most in (((15, 15), 1), ((30, 20), 6)):  # (cols, rows) of the pages
        with h5py.File(path, "w") as f:
            f["data"] = np.ones((48,) + shape, dtype=np.float32)
        found = tool.windows(path, 1, 0, 10, 9)
        assert len(found) == most
        taken = np.zeros(shape[::-1], dtype=int)
        for r0, r1, c0, c1 in found:
            taken[r0:r1, c0:c1] += 1
        assert taken.max() == 1
    with h5py.File(path, "w") as f:
        f["data"] = np.full((48, 40, 30), np.nan, dtype=np.float32)
    assert tool.windows(path, 1, 0, 10, 3) == []


def test_auc_and_classifier():
    """The area is the chance that a labelled item scores higher (ties half); statistics that do not differ
    give 0.5 alone and together, one that differs is found, alone and by the classifier across trials."""
    tool = load_tool()
    assert tool.auc([1, 2, 3, 4], [False, False, True, True]) == 1.0
    assert tool.auc([4, 3, 2, 1], [False, False, True, True]) == 0.0
    assert tool.auc([1, 1, 1, 1], [False, True, False, True]) == 0.5
    assert tool.auc([1, 2, 2, 3], [False, False, True, True]) == 0.875  # one tie between the two kinds
    assert np.isnan(tool.auc([1, 2], [True, True]))
    rng = np.random.default_rng(0)
    n, k = 4000, len(tool.FEATURES)

    def trial(shift):
        """Pixels of one trial: recorded and simulated, the simulated ones' fourth statistic shifted."""
        mean = np.exp(rng.uniform(np.log(0.5), np.log(100), (2, n)))
        real = np.concatenate([mean[0][:, None], rng.normal(0, 1, (n, k))], 1)
        sim = np.concatenate([mean[1][:, None], rng.normal(0, 1, (n, k))], 1)
        sim[:, 4] += shift
        real[:5, 2] = np.nan  # pixels with a missing statistic are left out
        return {"real": real, "sim": sim}

    same = [trial(0.0) for _ in range(4)]
    rows = tool.summarise(same)
    assert [r["band"] for r in rows] == [list(b) for b in tool.BANDS]
    areas = np.array([[r["stats"][name]["auc"] for name in tool.FEATURES] for r in rows])
    assert np.abs(areas - 0.5).max() < 0.06 and abs(tool.classifier_auc(same) - 0.5) < 0.03
    # a pixel that lacks one statistic is left out of that statistic only
    lacking = tool.FEATURES[1]
    assert sum(r["stats"][lacking]["pixels"][0] for r in rows) == sum(r["pixels"][0] for r in rows) - 4 * 5
    assert all(r["stats"][tool.FEATURES[0]]["pixels"] == r["pixels"] for r in rows)
    # a statistic that the recording does not have at all (a short trial has no slow map): the others stand
    short = [dict(t) for t in same]
    for t in short:
        t["real"] = t["real"].copy()
        t["real"][:, 2] = np.nan
    rows_short = tool.summarise(short)
    assert len(rows_short) == len(rows)
    for r, full in zip(rows_short, rows):
        assert r["stats"][lacking]["auc"] is None and r["stats"][lacking]["pixels"][0] == 0
        assert r["stats"][lacking]["recorded"] is None and r["stats"][lacking]["pixels"][1] == r["pixels"][1]
        assert r["stats"][tool.FEATURES[0]] == full["stats"][tool.FEATURES[0]]
    assert np.isnan(tool.classifier_auc(short))  # the classifier needs every statistic
    off = [trial(1.0) for _ in range(4)]
    rows = tool.summarise(off)
    name = tool.FEATURES[3]
    for r in rows:
        assert r["stats"][name]["auc"] < 0.3  # recorded pixels score lower: the simulated ones were shifted up
        assert abs(r["stats"][name]["simulated"] - r["stats"][name]["recorded"] - 1.0) < 0.15
        others = [r["stats"][f]["auc"] for f in tool.FEATURES if f != name]
        assert np.abs(np.array(others) - 0.5).max() < 0.06
    assert tool.classifier_auc(off) > 0.72  # a shift of one SD in one statistic: 0.76 at best
    assert np.isnan(tool.classifier_auc(off[:1]))
    # a half without pixels that have every statistic: no area, and no error
    bare = [dict(t) for t in off]
    for i in (1, 3):
        bare[i] = {"real": np.full_like(off[i]["real"], np.nan), "sim": off[i]["sim"]}
    assert np.isnan(tool.classifier_auc(bare))
    gone = [{"real": np.full((10, k + 1), np.nan), "sim": np.full((10, k + 1), np.nan)} for _ in range(2)]
    assert np.isnan(tool.classifier_auc(gone))
    # held-out pixels are clipped at the training pixels' bounds
    feats, bounds = tool.design(off[0]["sim"])
    wide = off[0]["sim"].copy()
    wide[:, 1:] *= 100
    again, same_bounds = tool.design(wide, bounds)
    assert same_bounds is bounds and np.abs(again[:, :k]).max() <= np.abs(bounds).max() + 1e-12
    assert feats.shape == (n, 2 * k + 1)
    # the regression itself: a separable direction is found
    x = rng.normal(0, 1, (2000, 3))
    y = (x[:, 0] - 0.5 * x[:, 2] + rng.normal(0, 0.3, 2000) > 0).astype(float)
    w = tool.logistic(x, y)
    assert w[0] > 1 and w[2] < -0.5 and abs(w[1]) < 0.3 * w[0]
    assert tool.auc(x @ w[:3] + w[3], y > 0.5) > 0.95
