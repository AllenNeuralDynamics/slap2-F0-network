"""code/injection_eval.py: checkpoints scored on injected sets (the pieces around the prediction and the scoring tool)."""

import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

CODE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE), str(CODE.parent / "tools")]

import injection_eval as ie  # noqa: E402


INJECTED_CHANNEL = ie.injected_channel


@pytest.fixture(autouse=True)
def _first_channel(monkeypatch):
    """The made-up sets of these tests have no truth file to read."""
    monkeypatch.setattr(ie, "injected_channel", lambda folder: 1)


def test_models_in_groups():
    assert ie.parse_models("a=/x/a.pt, c+cuts = /x/c.pt; b=/x/b.pt;") == [
        [("a", "/x/a.pt", False), ("c", "/x/c.pt", True)], [("b", "/x/b.pt", False)]]
    for bad in ("a", "a=", "=x.pt", "a=x.pt;a=y.pt", "a=x.pt,a+cuts=x.pt"):
        with pytest.raises(ValueError):
            ie.parse_models(bad)


def _session(folder):
    (folder / "motion_correction").mkdir(parents=True)
    (folder / "trial_table.h5").write_bytes(b"")
    (folder / "motion_correction" / "E1T1DMD1_ALIGNMENTDATA.h5").write_bytes(b"")


def test_sets_need_their_original_beside_them(tmp_path):
    pytest.importorskip("giant_python")
    for name in ("a_orig", "a_base", "a_lost", "a_untold"):
        _session(tmp_path / "asset" / name)
    for name, orig in (("a_base", "a_orig"), ("a_lost", "b_orig"), ("a_untold", "a_orig")):
        (tmp_path / "asset" / name / "recipe.json").write_text(json.dumps({"original": orig}))
        if name != "a_untold":
            (tmp_path / "asset" / name / "injection_truth.h5").write_bytes(b"")
    assert ie.find_sets(tmp_path) == {"a_base": (tmp_path / "asset", "a_orig")}


def _field(T=4000, P=200, low=0.02, seed=0):
    rng = np.random.default_rng(seed)
    image = np.linspace(1.0, 9.0, P)
    truth = np.broadcast_to(image * (1 + 0.1 * np.sin(np.arange(T) / 300))[:, None], (T, P))
    movie = rng.poisson(truth).astype(np.float32)
    return movie, (truth * (1 - low)).astype(np.float32), np.sqrt(truth).astype(np.float32)


def test_field_scores_find_a_low_baseline_and_a_right_noise():
    movie, base, sd = _field()
    s = ie.field_scores([ie.field_sums(movie, base, sd, np.ones(len(movie), bool))])
    assert s["all"]["bias %"] == pytest.approx(2.0, abs=0.2)
    assert s["all"]["z_var"] == pytest.approx(1.0, abs=0.02)
    assert s["bright tenth"]["8-frame error, % of the mean image's"] < 100  # it follows the drift
    # two trial-paths pool as their sums do
    m2, b2, s2 = _field(low=-0.02, seed=1)
    both = ie.field_scores([ie.field_sums(movie, base, sd, np.ones(len(movie), bool)),
                            ie.field_sums(m2, b2, s2, np.ones(len(m2), bool))])
    assert both["all"]["bias %"] == pytest.approx(0.0, abs=0.2)


def test_field_scores_leave_out_dropped_and_missing_frames():
    movie, base, sd = _field(T=800, P=40)
    keep = np.ones(800, bool)
    keep[100:140] = False
    want = ie.field_sums(movie, base, sd, keep)
    movie[100:140] = 1e6  # dropped frames do not count, whatever they hold
    assert ie.field_sums(movie, base, sd, keep) == want
    movie[300, 0] = np.nan  # one frame of one pixel: one frame and one 8-frame mean less
    got = ie.field_sums(movie, base, sd, keep)
    assert got["dim half"]["frames"] == want["dim half"]["frames"] - 1
    assert got["dim half"]["windows"] == want["dim half"]["windows"] - 1
    assert ie.field_scores([ie.field_sums(movie, base, None, keep)])["all"]["z_var"] != 0  # NaN without an SD


def test_field_reads_the_baselines_pixels_in_the_movies_order(tmp_path, monkeypatch):
    """Baseline files hold (MATLAB col, row) pages: a baseline equal to the movie has no error at any pixel."""
    rng = np.random.default_rng(0)
    T, R, C = 640, 7, 11
    movie = rng.uniform(1, 9, (T, R, C)).astype(np.float32)
    valid = rng.uniform(size=(R, C)) > 0.3
    movie[:, ~valid] = np.nan
    folder = tmp_path / "x_orig"
    out = tmp_path / "base" / "x_orig"
    out.mkdir(parents=True)
    with h5py.File(out / "E1T1DMD1_BASELINE-80Hz.h5", "w") as f:
        f["baseline"] = movie.transpose(0, 2, 1)
        f["sd"] = np.ones((T, C, R), np.float32)
        f.attrs.update(motion_discards="focus", focus_loss_thresh=0.1, focus_z_thresh=4.0)
    from slap2_f0 import registered

    monkeypatch.setattr(registered, "load_registered",
                        lambda *a, **k: (movie.copy(), valid, np.zeros(T, bool), None, 80.0))
    s = ie.score_field(folder, "E1T1DMD1", [("m", tmp_path / "base")])["m"]
    assert sum(c["se8_net"] for c in s.values()) == 0 and sum(c["pixels"] for c in s.values()) == valid.sum()
    assert sum(c["frames"] for c in s.values()) == valid.sum() * (T - 320)  # 2 s off each end
    with pytest.raises(FileNotFoundError):
        ie.score_field(folder, "E1T2DMD1", [("m", tmp_path / "base")])


def test_z_var_is_a_variance():
    """Residuals of 0 and 2 SD: a mean of 1 (a bias) and a variance of 1."""
    movie = np.tile(np.array([[5.0], [7.0]], np.float32), (400, 10))
    s = ie.field_scores([ie.field_sums(movie, np.full_like(movie, 5.0), np.ones_like(movie), np.ones(800, bool))])
    assert s["all"]["z_var"] == pytest.approx(1.0)


def test_the_field_is_scored_on_the_same_samples_for_all(tmp_path, monkeypatch):
    """A sample that one baseline lacks (or has no SD for) is left out for every baseline, and so are the frames past
    the shortest file."""
    from slap2_f0 import registered

    T, R, C = 640, 4, 5
    movie = np.random.default_rng(0).uniform(1, 9, (T, R, C)).astype(np.float32)
    valid = np.ones((R, C), bool)
    monkeypatch.setattr(registered, "load_registered",
                        lambda *a, **k: (movie.copy(), valid, np.zeros(T, bool), None, 80.0))
    models = []
    for name, n in (("whole", T), ("holes", T), ("short", T - 160)):
        base, sd = movie[:n].transpose(0, 2, 1).copy(), np.ones((n, C, R), np.float32)
        if name == "holes":
            base[200:210, 0, 0] = np.nan
            sd[300:304, 1, 1] = 0
        (tmp_path / name / "x_orig").mkdir(parents=True)
        with h5py.File(tmp_path / name / "x_orig" / "E1T1DMD1_BASELINE-80Hz.h5", "w") as f:
            f["baseline"], f["sd"] = base, sd
            f.attrs.update(motion_discards="focus", focus_loss_thresh=0.1, focus_z_thresh=4.0)
        models.append((name, tmp_path / name))
    s = ie.score_field(tmp_path / "x_orig", "E1T1DMD1", models)
    assert s["whole"] == s["holes"] == s["short"]
    assert sum(c["frames"] for c in s["whole"].values()) == (T - 320) * R * C - 14


def test_a_first_checkpoint_that_fails_does_not_stop_the_others(tmp_path, monkeypatch):
    """predict_registered.py makes no folder for a checkpoint it cannot find: the summary is written all the same."""
    asked = []
    monkeypatch.setattr(ie, "find_sets", lambda data: {"gfp_dim": (tmp_path, "a_orig")})
    monkeypatch.setattr(ie, "predict", lambda args, label, *a: asked.append(label) or int(label == "a"))
    monkeypatch.setattr(ie, "score", lambda sets, models, *a: [])
    monkeypatch.setattr(ie, "kept_stems", lambda folders, stems, scratch: stems)
    out = tmp_path / "out"
    assert ie.main([str(tmp_path), str(out), "--models", "a=a.pt,b=b.pt", "--trials", "1"]) == 1
    s = json.loads((out / "summary.json").read_text())
    assert asked == ["a", "b"] and s["models"]["a"]["exit_code"] == 1 and s["scored"][0]["models"] == ["b"]


def test_a_write_that_stops_leaves_the_file_before(tmp_path, monkeypatch):
    ie.write(tmp_path / "s.json", "first")
    monkeypatch.setattr(Path, "replace", lambda *a: (_ for _ in ()).throw(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        ie.write(tmp_path / "s.json", "second")
    assert (tmp_path / "s.json").read_text() == "first"


def test_sets_with_events_in_another_channel_are_refused(tmp_path, monkeypatch, capsys):
    """The baselines are predicted in channel 1: a set injected into channel 2 stops the run before any prediction."""
    asked = []
    for name, settings in (("one", None), ("first", {"channel": 0}), ("second", {"channel": 1})):
        (tmp_path / name).mkdir()
        with h5py.File(tmp_path / name / "injection_truth.h5", "w") as f:
            if settings is not None:
                f.attrs["settings"] = json.dumps(settings)
    monkeypatch.setattr(ie, "injected_channel", INJECTED_CHANNEL)
    assert [ie.injected_channel(tmp_path / n) for n in ("one", "first", "second")] == [1, 1, 2]
    monkeypatch.setattr(ie, "find_sets", lambda data: {n: (tmp_path, "orig") for n in ("first", "second")})
    monkeypatch.setattr(ie, "predict", lambda *a: asked.append(a) or 0)
    with pytest.raises(SystemExit):
        ie.main([str(tmp_path), str(tmp_path / "out"), "--models", "a=x.pt", "--trials", "1", "--sets", "first,second"])
    assert "second (channel 2)" in capsys.readouterr().err and not asked


class _Serial:
    """A process pool's map, in this process."""

    def __init__(self, *a):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def map(self, f, jobs):
        return map(f, jobs)


def test_scores_name_the_sums_they_were_made_from(tmp_path, monkeypatch):
    """Two groups of checkpoints, scored with the real tool: when the run stops while the second group is written, the
    scores and the sums of the first are both there; after a whole second group only its own are."""
    from test_injection_invariance import make

    inj_dir, root, _ = make(tmp_path / "data", (0.4, -0.7))
    movie, base, sd = _field(P=20)
    whole = ie.field_sums(movie, base, sd, np.ones(len(movie), bool))
    monkeypatch.setattr(ie, "ProcessPoolExecutor", _Serial)
    monkeypatch.setattr(ie, "score_field", lambda folder, stem, models: {m: whole for m, _ in models})
    out, sets = tmp_path / "out", {"copy": (inj_dir, "orig")}

    def scored(*labels):
        return ie.score(sets, [(m, root) for m in labels], [(1, 1)], out, tmp_path / "cache", 1)

    def files():
        rec = json.loads((out / "scores" / "copy.json").read_text())
        with np.load(out / "scores" / rec["sums"]) as z:
            return set(rec["models"]), {k.split("/")[0] for k in z.files}, z["a/src/inj"]

    assert scored("a") == []
    labels, in_sums, inj = files()
    assert labels == in_sums == {"a"} and inj.size
    write = ie.write
    monkeypatch.setattr(ie, "write", lambda path, text: (_ for _ in ()).throw(KeyboardInterrupt())
                        if path.name == "copy.json" else write(path, text))
    with pytest.raises(KeyboardInterrupt):
        scored("a", "b")
    assert files()[:2] == ({"a"}, {"a"})
    monkeypatch.setattr(ie, "write", write)
    assert scored("a", "b") == []
    assert files()[:2] == ({"a", "b"}, {"a", "b"})
    assert len(list((out / "scores").glob("*.npz"))) == 1


def test_a_trial_path_set_aside_in_one_set_is_left_out_of_all(tmp_path, monkeypatch):
    """890919_2026-12-16 registers without trials 1 and 2 of path 2: the other trial-paths are predicted and scored."""
    import predict_registered as pr

    lost = {"a_orig": {"E1T1DMD2"}, "gfp_dim": {"E1T3DMD1"}}
    monkeypatch.setattr(pr, "open_session", lambda folder, scratch: folder.name)
    monkeypatch.setattr(pr, "kept_units", lambda name: {f"E1T{t}DMD{d}": (d - 1, t - 1) for t in range(1, 5)
                                                        for d in (1, 2) if f"E1T{t}DMD{d}" not in lost[name]})
    monkeypatch.setattr(ie, "find_sets", lambda data: {"gfp_dim": (tmp_path, "a_orig")})
    got = {}
    monkeypatch.setattr(ie, "predict", lambda args, label, ckpt, cuts, stems: got.update(stems=stems) or 0)
    monkeypatch.setattr(ie, "score", lambda sets, models, units, *a: got.update(units=units) or [])
    assert ie.main([str(tmp_path), str(tmp_path / "out"), "--models", "a=a.pt", "--trials", "1,3"]) == 0
    assert got == {"stems": "E1T1DMD1,E1T3DMD2", "units": [(1, 1), (2, 3)]}
    assert ie.main([str(tmp_path), str(tmp_path / "out"), "--models", "a=a.pt", "--trials", "7"]) == 1


@pytest.mark.parametrize("args", [["--models", ""], ["--models", ";"],
                                  ["--models", "a=a.pt", "--reference", "r=/x,r=/y"],
                                  ["--models", "a=a.pt", "--reference", "a=/x"]])
def test_missing_models_and_repeated_labels_are_refused(tmp_path, args):
    with pytest.raises(SystemExit) as e:
        ie.main([str(tmp_path), str(tmp_path / "out"), "--trials", "1", *args])
    assert e.value.code == 2


def test_only_sets_of_recordings_without_activity_are_scored(tmp_path, monkeypatch):
    """The movie of a recording with activity is not its baseline's truth: its sets are left out of 'all' and refused
    by name. A set that is not qc_inject.py's is scored when named."""
    monkeypatch.setattr(ie, "find_sets", lambda data: {k: (tmp_path, f"{k}_orig") for k in ("gfp_dim", "inj5", "own")})
    monkeypatch.setattr(ie, "kept_stems", lambda folders, stems, scratch: stems)
    monkeypatch.setattr(ie, "predict", lambda *a: 0)
    got = []
    monkeypatch.setattr(ie, "score", lambda sets, *a: got.append(list(sets)) or [])
    args = [str(tmp_path), str(tmp_path / "out"), "--models", "a=a.pt", "--trials", "1"]
    assert ie.main(args) == 0 and ie.main([*args, "--sets", "own"]) == 0
    assert got == [["gfp_dim"], ["own"]]
    with pytest.raises(SystemExit):
        ie.main([*args, "--sets", "gfp_dim,inj5"])
