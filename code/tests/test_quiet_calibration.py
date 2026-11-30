"""The quiet-sample calibration tool on a synthetic trial: the bias and the noise ratio by class and
brightness, and the tails of events that reach beyond the mask by the time since the pixel was masked."""

import importlib.util
import sys
from pathlib import Path

import h5py
import numpy as np

T, R, C, HZ, GAIN = 2000, 20, 24, 80.0, 2.0
LOW = 0.03  # the model's baseline is 3% low


def load_tool():
    tools = Path(__file__).resolve().parents[2] / "tools"
    if str(tools) not in sys.path:
        sys.path.insert(0, str(tools))
    spec = importlib.util.spec_from_file_location("quiet_calibration", tools / "quiet_calibration.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    return tool


def make(tmp_path, kind=None):
    """An exported trial with one source and its activity mask, whose events decay beyond the mask, and the
    predictions of two models: a baseline 3% low with the right noise ("low"), and the right baseline with
    half the variance ("narrow")."""
    rng = np.random.default_rng(0)
    base = np.full((R, C), 0.6)  # photons x gain: dim background
    base[:, 12:] = 6.0  # a bright half
    base[4:9, 14:19] = 12.0
    sup = np.zeros((R, C), np.uint8)
    sup[4:9, 14:19] = 1
    lab = sup.copy()
    lab[12:16, 14:20] = 1
    valid = np.ones((R, C), np.uint8)
    valid[0] = 0
    act = np.zeros((T, R, C), np.float32)
    mask = np.zeros((T, R, C), np.uint8)
    t = np.arange(T)
    for onset in (400, 900, 1400):
        course = 8.0 * np.exp(-(t - onset) / 12.0) * (t >= onset)
        act[:, 4:9, 14:19] += course[:, None, None]
        mask[onset - 2:onset + 16, 4:9, 14:19] = 1  # 0.2 s: the tail goes on
    truth = np.broadcast_to(base, (T, R, C))
    movie = (truth + act + rng.standard_normal((T, R, C)) * np.sqrt(GAIN * truth)).astype(np.float32)
    root = tmp_path / "exports"
    fn = root / "sess" / "Path1" / "trial_001.h5"
    fn.parent.mkdir(parents=True)
    with h5py.File(fn, "w") as f:
        f["movie"] = movie[None]
        f["activity"] = act[None]
        if kind is None:
            f["mask/activity"] = mask
        else:
            f.attrs["kind"] = kind
    rows, cols = np.nonzero(valid)
    pred = tmp_path / "pred" / "sess" / "Path1" / "trial_001.h5"
    pred.parent.mkdir(parents=True)
    with h5py.File(pred, "w") as f:
        f.attrs.update({"slap2_f0_predictions": 1, "source": "sess/Path1/trial_001.h5", "frame_rate": HZ,
                        "gain": GAIN})
        f["rows"], f["cols"] = rows.astype(np.int32), cols.astype(np.int32)
        f["mask/valid"], f["mask/labeled"], f["mask/footprint_support"] = valid, lab, sup
        f["mean_image"] = base.astype(np.float32)
        disc = np.zeros(T, np.uint8)
        disc[700:705] = 1
        f["frame/discard"] = disc
        flat = np.broadcast_to(base[rows, cols], (T, len(rows)))
        f["baseline/low"] = ((1 - LOW) * flat).astype(np.float32)
        f["sd/low"] = np.sqrt(GAIN * flat).astype(np.float32)
        f["baseline/narrow"] = flat.astype(np.float32)
        f["sd/narrow"] = np.sqrt(0.5 * GAIN * flat).astype(np.float32)
        f["baseline/silo"] = flat.astype(np.float32)  # no sd: not scored
    return tmp_path / "pred", root


def test_calibration_by_class_brightness_and_time(tmp_path):
    tool = load_tool()
    pred, root = make(tmp_path)
    out = tool.run(pred, root, log=lambda *a: None)
    assert out["trials"] == 1 and set(out["models"]) == {"low", "narrow"}
    low, narrow = out["models"]["low"], out["models"]["narrow"]
    # the samples: valid pixels, kept frames, outside the mask
    n_frames = T - 2 * 160 - 5
    assert low["all"]["n"] == n_frames * (R - 1) * C - 3 * 18 * 25
    # background and labeled pixels outside footprints: the bias is the model's, the noise is right
    for name, tol in (("background", 0.3), ("labeled", 1.0)):  # 24 labeled pixels: a wider margin
        assert abs(low["class"][name]["bias %"] - 100 * LOW) < tol, name
        assert abs(low["class"][name]["var ratio"] - 1) < 0.03 and abs(narrow["class"][name]["var ratio"] - 2) < 0.06
        assert abs(narrow["class"][name]["bias %"]) < tol
    assert low["class"]["background"]["z mean"] > 0.01 and abs(low["class"]["background"]["z var"] - 1) < 0.03
    # brightness: the dim half at 0.3 photons per frame, the bright at 3 and 6
    assert low["brightness"]["0.25-0.5 ph"]["n"] > 0 and low["brightness"]["2-4 ph"]["n"] > 0
    assert low["brightness"]["4-6 ph" if "4-6 ph" in low["brightness"] else "> 4 ph"]["n"] > 0
    assert low["brightness"]["0-0.25 ph"]["n"] == 0
    # the tails of the events beyond the mask: a bias right after the mask ends that decays with time
    since = narrow["support since"]
    assert since["0-0.1 s"]["bias %"] > 5 and since["0-0.1 s"]["bias %"] > 1.5 * since["0.1-0.25 s"]["bias %"] > 0
    assert since["0.1-0.25 s"]["bias %"] > since["0.5-1 s"]["bias %"] + 3  # 25 pixels: about 1% of noise per bin
    assert abs(since["> 2 s"]["bias %"]) < 0.5 and abs(since["never"]["bias %"]) < 0.5
    assert narrow["since"]["never"]["n"] > narrow["support since"]["never"]["n"]  # pixels that are never masked
    tool.report(out, log=lambda *a: None)
    # one model only
    assert set(tool.run(pred, root, models=["narrow"], log=lambda *a: None)["models"]) == {"narrow"}
    # frames since the last masked frame
    m = np.zeros((6, 2), bool)
    m[1, 0] = m[3, 0] = True
    assert tool.since_masked(m).T.tolist() == [[-1, 0, 1, 0, 1, 2], [-1] * 6]


def test_trials_without_a_mask(tmp_path):
    """A trial without a mask is left out; a GFP recording with injected events is scored on movie - activity,
    every sample quiet."""
    tool = load_tool()
    pred, root = make(tmp_path / "gfp", kind="gfp_injected")
    out = tool.run(pred, root, log=lambda *a: None)
    low = out["models"]["low"]
    assert low["all"]["n"] == (T - 2 * 160 - 5) * (R - 1) * C
    assert abs(low["class"]["support"]["bias %"] - 100 * LOW) < 0.3  # the injected events are not in the truth
    assert list(k for k, v in low["since"].items() if v["n"]) == ["never"]
    said = []
    pred, root = make(tmp_path / "plain", kind="other")
    out = tool.run(pred, root, log=said.append)
    assert out["trials"] == 0 and not out["models"] and "no mask/activity" in said[0]
