"""The injection-invariance tool on a synthetic recording and its copy with injected events, registered a
fraction of a pixel apart: the leak, the following, the noise ratios, the bias and the controls are recovered."""

import importlib.util
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

ROWS, COLS, T, HZ = 64, 80, 640, 80.0
SIGMA = 1.33
LEAK, FOLLOW, LOW = 0.2, 0.1, 0.03  # of the injected mean, of its time course; the baseline is 3% low


def load_tool():
    tools = Path(__file__).resolve().parents[2] / "tools"
    if str(tools) not in sys.path:
        sys.path.insert(0, str(tools))
    spec = importlib.util.spec_from_file_location("injection_invariance", tools / "injection_invariance.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    return tool


def tissue(rr, cc):
    """A smooth image (structures of 2-4 px), defined at any position."""
    rng = np.random.default_rng(1)
    out = np.full(np.broadcast(rr, cc).shape, 20.0)
    for _ in range(70):
        r0, c0, s, a = rng.uniform(0, ROWS), rng.uniform(0, COLS), rng.uniform(2.0, 4.0), rng.uniform(5, 25)
        out = out + a * np.exp(-((rr - r0) ** 2 + (cc - c0) ** 2) / (2 * s * s))
    return out


def make(tmp_path, shift, kappa=0.0, name="m", seed=0, said=None, motion=True, channels=1, channel=0,
         copy_stem="E1T1DMD1", recorded=False, orig="orig", rules=None):
    """The original and the copy (grid shifted by ``shift``), a model's baselines and noise SDs, the truth.
    ``said``: the copy's shift as the truth file has it, where its positions on the original's grid are those
    of another registration of the original (default: this one's). ``motion``: whether the alignment files
    hold the frames' shifts, which differ between the two registrations by the grids' shift. ``channels``: the
    movies' channels, the events injected into ``channel`` (zero-based; the others hold other tissue, without
    events). ``copy_stem``: the stem of the copy's files; ``recorded``: the truth file records the two
    registrations' alignment files (as the injection tool writes them). ``orig``: the original's folder; a name
    other than "orig" also gets a recipe.json in the copy that names it (a qc_inject set's). ``rules``: the
    discard rule each baseline file records, {"orig": attrs, "copy": attrs} (default: none recorded)."""
    rng = np.random.default_rng(seed)
    rr, cc = np.mgrid[0:ROWS, 0:COLS].astype(float)
    pos_o = np.array([[16.3, 18.6], [16.8, 58.2], [46.1, 20.4], [47.4, 60.9], [31.2, 39.5], [30.7, 8.1]])
    pos_c = pos_o + np.asarray(shift, float)
    said = np.asarray(shift if said is None else said, float)
    walk = np.cumsum(0.05 * rng.standard_normal((T, 2)), 0)
    walk[40:44] = np.nan  # frames without motion
    moved = {"orig": walk, "copy": walk - np.asarray(shift, float) + 0.02 * rng.standard_normal((T, 2))}
    t = np.arange(T)
    drift = 1 + 0.03 * np.sin(t / 90.0)
    courses = np.zeros((len(pos_o), T))
    for k in range(len(pos_o)):
        for onset in rng.integers(170, T - 180, 6):
            courses[k, onset:] += rng.uniform(4, 12) * np.exp(-(t[onset:] - onset) / 20.0)
    base_o = tissue(rr, cc)[None] * drift[:, None, None]
    base_c = tissue(rr - shift[0], cc - shift[1])[None] * drift[:, None, None]
    inj = np.zeros((T, ROWS, COLS))
    for k, p in enumerate(pos_c):
        inj += courses[k][:, None, None] * np.exp(-((rr - p[0]) ** 2 + (cc - p[1]) ** 2) / (2 * SIGMA ** 2))[None]
    movies = {"orig": base_o + 0.05 * rng.standard_normal(base_o.shape),
              "copy": base_c + inj + 0.05 * rng.standard_normal(base_c.shape)}
    mean_inj = inj[160:T - 160].mean(0)
    baselines = {"orig": (1 - LOW) * base_o, "copy": (1 - LOW) * base_c + LEAK * mean_inj + FOLLOW * (inj - mean_inj)}
    variances = {"orig": 0.5 * base_o, "copy": 0.5 * (base_c + kappa * inj)}
    inj_dir = tmp_path / "inj"
    folder = {"orig": orig, "copy": "copy"}
    stems = {"orig": "E1T1DMD1", "copy": copy_stem}
    # what the channels without events hold: other tissue, on each registration's own grid
    other = {"orig": 1.5 * tissue(rr, cc), "copy": 1.5 * tissue(rr - shift[0], cc - shift[1])}
    for ds in ("orig", "copy"):
        moco = inj_dir / folder[ds] / "motion_correction"
        moco.mkdir(parents=True, exist_ok=True)
        with h5py.File(moco / f"{stems[ds]}_ALIGNMENTDATA.h5", "w") as f:
            f["numChannels"] = np.array([[float(channels)]])
            f["alignHz"] = np.array([[HZ]])
            f["recNegErr"] = (-0.5 + 0.001 * rng.standard_normal(T))[None]
            if motion:
                f["motionDSr"], f["motionDSc"] = moved[ds][:, 0][None], moved[ds][:, 1][None]
        with h5py.File(moco / f"{stems[ds]}_REGISTERED_DOWNSAMPLED-80Hz.h5", "w") as f:
            pages = np.stack([movies[ds] if c == channel else other[ds][None] + 0 * movies[ds]
                              for c in range(channels)], 1).reshape(-1, ROWS, COLS)  # frames x channels
            f["data"] = pages.transpose(0, 2, 1).astype(np.float32)  # pages (cols, rows)
        root = tmp_path / name / folder[ds]
        root.mkdir(parents=True, exist_ok=True)
        with h5py.File(root / f"{stems[ds]}_BASELINE-80Hz.h5", "w") as f:
            f["baseline"] = baselines[ds].transpose(0, 2, 1).astype(np.float32)
            f["sd"] = np.sqrt(variances[ds]).transpose(0, 2, 1).astype(np.float32)
            for k, v in ((rules or {}).get(ds) or {}).items():
                f.attrs[k] = v
    with h5py.File(inj_dir / "copy" / "injection_truth.h5", "w") as f:
        f.attrs["settings"] = json.dumps({"sigma_px": SIGMA, "radius_sigmas": 4.0, "channel": channel})
        g = f.create_group("path1")
        g["trials"] = np.array([1])
        d = g.create_group("trials_detail/T1")
        d["positions_rc"] = pos_c - said
        d["positions_copy_rc"] = pos_c
        d["copy_shift_rc"] = said
        if recorded:  # paths of the machine that made it
            d.attrs["alignment"] = f"C:\\build\\{orig}\\motion_correction\\E1T1DMD1_ALIGNMENTDATA.h5"
            d.attrs["copy_alignment"] = f"/build/copy/motion_correction/{copy_stem}_ALIGNMENTDATA.h5"
    if orig != "orig":
        (inj_dir / "copy" / "recipe.json").write_text(json.dumps({"set": "copy", "original": orig}))
    return inj_dir, tmp_path / name, float((inj[160:T - 160]).mean() / base_o.mean())


@pytest.mark.parametrize("shift", [(0.0, 0.0), (0.4, -0.7), (-1.3, 1.0)])
def test_scores_are_recovered_on_shifted_grids(tmp_path, shift):
    tool = load_tool()
    inj_dir, root, _ = make(tmp_path, shift)
    out = tool.run([("m", root)], inj_dir, "copy", "orig", truth=True, dmds=(1,), log=lambda *a: None)
    got = out["models"]["m"]["pooled"]
    assert got["sources"] == 6 and got["controls"] >= 8
    lines = []
    assert tool.run([("m", root)], inj_dir, "copy", "orig", dmds=(1,), log=lines.append)["positions"] == {
        "E1T1DMD1": "motion"} and "another registration" not in lines[0]  # the file's own registration
    assert np.abs(np.array(out["copy_shift_rc"]["E1T1DMD1"]) - shift).max() < 0.005
    assert abs(got["leak"] - LEAK) < 0.03 and abs(got["following"] - FOLLOW) < 0.01
    lo, hi = out["models"]["m"]["interval"]["leak"]
    assert lo < got["leak"] < hi and hi - lo < 0.2
    # nothing is injected at the controls: what is left there is the difference of the two grids and the noise
    assert abs(got["control injected %"]) < 0.1 and abs(got["control baseline change %"]) < 0.1
    # the original's baseline is 3% low everywhere; the copy's is higher at the sources by the leak
    assert abs(got["bias at sources, original %"] - 100 * LOW) < 0.1
    assert abs(got["bias at controls, original %"] - 100 * LOW) < 0.1
    assert abs(got["bias at controls, copy %"] - 100 * LOW) < 0.15
    assert abs(got["bias at sources, copy %"] - (100 * LOW - LEAK * got["injected %"])) < 0.15
    assert 1 < got["injected %"] < 20
    # a noise estimate that does not see the events: the same in event frames and quiet frames
    assert abs(got["noise, event frames"] - 1) < 0.01 and abs(got["noise, quiet frames"] - 1) < 0.01
    assert got["noise, event frames, photons"] > 1.05
    assert set(out["models"]["m"]["trials"]) == {"E1T1DMD1"}
    # the leak by classes of the sources' injected activity: every source in at most one class
    sized = {k: v for k, v in got.items() if k.startswith("leak, injected")}
    counts = [v for k, v in got.items() if k.startswith("sources, injected")]
    assert sized and len(sized) == len(counts) and sum(counts) <= got["sources"] and min(counts) >= tool.MIN_BIN
    assert all(abs(v - LEAK) < 0.06 for v in sized.values())
    lines = []
    tool.report(out, log=lines.append)
    row = next(ln for ln in lines if ln.startswith("sources, injected"))
    assert row.split()[-1] == str(counts[0])  # a count, not a signed score


@pytest.mark.parametrize("shift", [(0.0, 0.0), (-0.6, 0.9)])
def test_positions_on_another_registration_of_the_original(tmp_path, shift):
    """The truth file's positions on the original's grid belong to the registration the injection was planned
    on. Given another registration of the original (here the file has the copy's grid as shifted by (0.57,
    -0.21) px, while the two lie as ``shift`` says), the windows are placed by the copy's positions and the
    shift that the registrations' motion shows, and the scores are those of the right positions. Without the
    motion in the files the file's positions are all there is, and the windows miss the sources."""
    tool = load_tool()
    said, lines = (0.57, -0.21), []
    inj_dir, root, _ = make(tmp_path / "a", shift, said=said)
    out = tool.run([("m", root)], inj_dir, "copy", "orig", truth=True, dmds=(1,), log=lines.append)
    got = out["models"]["m"]["pooled"]
    assert out["positions"]["E1T1DMD1"] == "motion" and "another registration" in lines[0]
    assert np.abs(np.array(out["copy_shift_rc"]["E1T1DMD1"]) - shift).max() < 0.01
    assert got["sources"] == 6 and abs(got["leak"] - LEAK) < 0.03 and abs(got["following"] - FOLLOW) < 0.01
    assert abs(got["control injected %"]) < 0.1 and abs(got["bias at sources, original %"] - 100 * LOW) < 0.1
    # the same file read against the registration it was planned on: nothing to say
    lines = []
    inj_dir, root, _ = make(tmp_path / "b", said, said=said)
    ours = tool.run([("m", root)], inj_dir, "copy", "orig", truth=True, dmds=(1,), log=lines.append)
    assert "another registration" not in lines[0] and abs(ours["models"]["m"]["pooled"]["leak"] - LEAK) < 0.03
    # alignment files without the motion: nothing to check the file against
    inj_dir, root, _ = make(tmp_path / "c", shift, said=said, motion=False)
    blind = tool.run([("m", root)], inj_dir, "copy", "orig", truth=True, dmds=(1,), log=lambda *a: None)
    assert blind["positions"]["E1T1DMD1"] == "file" and blind["copy_shift_rc"]["E1T1DMD1"] == list(said)
    off = blind["models"]["m"]["pooled"]
    assert abs(off["control injected %"]) > 5 * abs(got["control injected %"])


def test_leak_by_size_classes():
    """The leak in fixed classes of the injected activity (% of the original). A source is in the class whose
    lower edge it reaches (0.5% is in 0.5-1%), each class has its own leak and count, and a class with fewer
    than MIN_BIN sources and a source with negative injected activity are left out."""
    tool = load_tool()
    assert tool.SIZE_BINS == (0.0, 0.5, 1.0, 2.0, 4.0, 8.0, np.inf) and tool.MIN_BIN == 3
    classes = {  # injected % of the sources, and the leak of all of them
        "injected 0-0.5%": ([0.1, 0.2, 0.49], 1.0),
        "injected 0.5-1%": ([0.5, 0.7, 0.99], 0.8),
        "injected 1-2%": ([1.0, 1.5], 0.6),  # two sources: not reported
        "injected 2-4%": ([2.0, 3.0, 3.99], 0.5),
        "injected 4-8%": ([4.0, 7.99], 0.3),  # two sources: not reported
        "injected > 8%": ([8.0, 12.0, 20.0, 300.0], -0.2),
    }
    inj, leak = [-0.3], [0.9]  # a source with negative injected activity belongs to no class
    for values, k in classes.values():
        inj += values
        leak += [k] * len(values)
    order = np.random.default_rng(0).permutation(len(inj))
    inj, leak = np.array(inj)[order], np.array(leak)[order]
    mo = np.full(inj.size, 100.0)  # the original: injected activity in % of it is inj
    src = {"inj": inj, "mo": mo, "db": leak * inj, "sxy": np.zeros(inj.size), "sxx": np.ones(inj.size)}
    ctl = {"inj": np.zeros(4), "mo": np.full(4, 100.0), "db": np.zeros(4)}
    got = tool.scores(src, ctl, truth=False)
    want = {name: (len(values), k) for name, (values, k) in classes.items() if len(values) >= tool.MIN_BIN}
    assert {k[len("leak, "):] for k in got if k.startswith("leak, injected")} == set(want)
    assert {k[len("sources, "):] for k in got if k.startswith("sources, injected")} == set(want)
    for name, (count, k) in want.items():
        assert got[f"sources, {name}"] == count
        assert got[f"leak, {name}"] == pytest.approx(k, abs=1e-12)
    assert got["sources"] == inj.size  # the pooled scores count every source
    # all of them alike would give the same number in every class: here the classes differ
    assert len({round(got[f"leak, {name}"], 6) for name in want}) == len(want)


def test_noise_that_follows_the_events_and_refusals(tmp_path):
    """A variance that grows with the injected photons reads as the photons' ratio in the event frames; a
    trial without its baseline files is left out; sources whose window leaves the grid are dropped."""
    tool = load_tool()
    inj_dir, root, _ = make(tmp_path, (0.4, -0.7), kappa=1.0)
    out = tool.run([("m", root)], inj_dir, "copy", "orig", dmds=(1,), log=lambda *a: None)
    got = out["models"]["m"]["pooled"]
    assert abs(got["noise, event frames"] - got["noise, event frames, photons"]) < 0.01
    assert got["noise, event frames"] > 1.05 and abs(got["noise, quiet frames"] - 1) < 0.02
    assert "bias at sources, original %" not in got  # only with truth
    # the cache gives the same numbers
    again = tool.run([("m", root)], inj_dir, "copy", "orig", dmds=(1,), cache=tmp_path / "cache", log=lambda *a: None)
    third = tool.run([("m", root)], inj_dir, "copy", "orig", dmds=(1,), cache=tmp_path / "cache", log=lambda *a: None)
    assert len(list((tmp_path / "cache").glob("*.npy"))) == 2
    assert again["models"]["m"]["pooled"] == third["models"]["m"]["pooled"] == got
    # a model without baseline files for the trial: nothing scored, and said
    said = []
    none = tool.run([("x", tmp_path / "nowhere")], inj_dir, "copy", "orig", dmds=(1,), log=said.append)
    assert not none["models"] and "no baseline file" in said[0]
    # the noise SD in some files only: the trial-paths are pooled without the noise sums; a model with the SD
    # listed after one without still gets its noise rows in the report
    with h5py.File(inj_dir / "copy" / "injection_truth.h5", "r+") as f:
        f.copy("path1", "path2")
    for ds in ("orig", "copy"):
        moco = inj_dir / ds / "motion_correction"
        for kind in ("ALIGNMENTDATA", "REGISTERED_DOWNSAMPLED-80Hz"):
            (moco / f"E1T1DMD2_{kind}.h5").write_bytes((moco / f"E1T1DMD1_{kind}.h5").read_bytes())
        for name in ("m", "bare"):
            (tmp_path / name / ds).mkdir(parents=True, exist_ok=True)
            for dmd in (1, 2):
                src = root / ds / "E1T1DMD1_BASELINE-80Hz.h5"
                dst = tmp_path / name / ds / f"E1T1DMD{dmd}_BASELINE-80Hz.h5"
                if src != dst:
                    dst.write_bytes(src.read_bytes())
                if name == "bare" or dmd == 2:
                    with h5py.File(dst, "r+") as f:
                        del f["sd"]
    mixed = tool.run([("bare", tmp_path / "bare"), ("m", root)], inj_dir, "copy", "orig", log=lambda *a: None)
    assert "noise, event frames" in mixed["models"]["m"]["trials"]["E1T1DMD1"]
    assert "noise, event frames" not in mixed["models"]["m"]["trials"]["E1T1DMD2"]
    pooled = mixed["models"]["m"]["pooled"]
    assert "noise, event frames" not in pooled and pooled["sources"] == 12 and abs(pooled["leak"] - LEAK) < 0.03
    one = tool.run([("bare", tmp_path / "bare"), ("m", root)], inj_dir, "copy", "orig", dmds=(1,), log=lambda *a: None)
    lines = []
    tool.report(one, log=lines.append)
    row = next(ln for ln in lines if ln.startswith("noise, event frames "))
    assert row.split()[-2] == "-" and float(row.split()[-1]) > 1.05  # no value for the model without the SD
    # windows: off the grid, None; weights sum to 1 and centre on the position
    assert tool.window((2.0, 20.0), SIGMA, (COLS, ROWS)) is None
    idx, w = tool.window((20.3, 30.6), SIGMA, (COLS, ROWS))
    r, c = idx % ROWS, idx // ROWS
    assert abs(w.sum() - 1) < 1e-12 and abs((w * r).sum() - 20.3) < 0.01 and abs((w * c).sum() - 30.6) < 0.01
    # controls: beyond the footprint's radius plus the window's reach from every source
    clear = tool.clearance(4 * SIGMA, SIGMA)
    assert clear == 4 * SIGMA + 4 + 0.5
    ctl, of = tool.controls(np.array([[20.0, 20.0], [20.0, 32.0]]), clear)
    assert len(ctl) == 6 and sorted(of.tolist()) == [0, 0, 0, 1, 1, 1]  # the two between the sources are too near
    assert np.allclose(np.abs(ctl - np.array([[20.0, 20.0], [20.0, 32.0]])[of]).max(1), clear + tool.CONTROL_GAP)
    # a wider footprint and window move the controls out: none of them holds injected signal
    wide = tool.clearance(4 * 4.0, 4.0)
    far, _ = tool.controls(np.array([[40.0, 40.0]]), wide)
    assert wide == 16 + 12 + 0.5 and np.hypot(*(far - 40.0).T).min() >= wide


def test_qc_inject_sets(tmp_path):
    """A set of GIAnT source-extraction QC (code/run --mode qc_inject) as the asset holds it: the original
    named by the set's recipe.json, the events injected into channel 2 of a two-channel recording (WISC_TEST_REC's
    set), the two registrations' stems as the truth file records them (here the copy's trial is numbered 7), and
    baselines that record their discard rule. Read so, the scores are those of a one-channel recording; read in
    the other channel, the injected activity is gone."""
    tool = load_tool()
    rules = {"orig": {"motion_discards": "recnegerr", "motion_thresh": 2.0},
             "copy": {"motion_discards": "recnegerr", "motion_thresh": 2.0}}
    inj_dir, root, _ = make(tmp_path / "qc", (0.4, -0.7), channels=2, channel=1, copy_stem="E1T7DMD1",
                            recorded=True, orig="wisc_orig", rules=rules)
    assert tool.stem_of("C:\\a\\b\\E2T3DMD2_ALIGNMENTDATA.h5") == "E2T3DMD2" and tool.stem_of(None) is None
    assert tool.original_of(inj_dir / "copy") == "wisc_orig" and tool.original_of(tmp_path) is None
    lines = []
    out = tool.run([("m", root)], inj_dir, "copy", truth=True, dmds=(1,), log=lines.append)
    got = out["models"]["m"]["pooled"]
    assert out["orig"] == "wisc_orig" and out["channel"] == {"E1T1DMD1": 2}
    assert out["discards"]["E1T1DMD1"] == {"rule": "recnegerr", "motion_thresh": 2.0}
    assert "(copy E1T7DMD1)" in lines[0] and "channel 2" in lines[0]
    ref_dir, ref_root, _ = make(tmp_path / "one", (0.4, -0.7))  # the same recording with one channel
    ref = tool.run([("m", ref_root)], ref_dir, "copy", "orig", truth=True, dmds=(1,), rule="recnegerr",
                   log=lambda *a: None)["models"]["m"]["pooled"]
    for k in ("leak", "following", "injected %", "control injected %", "bias at sources, original %"):
        assert got[k] == pytest.approx(ref[k], abs=1e-9), k
    # the first channel holds no events: read there, nothing is injected
    wrong = tool.run([("m", root)], inj_dir, "copy", truth=True, dmds=(1,), channel=1, log=lambda *a: None)
    assert abs(wrong["models"]["m"]["pooled"]["injected %"]) < 0.05 * got["injected %"]
    # a channel the movie does not have is refused
    with pytest.raises(ValueError, match="channel 3"):
        tool.run([("m", root)], inj_dir, "copy", truth=True, dmds=(1,), channel=3, log=lambda *a: None)
    # no original named and no recipe.json: refused
    plain_dir, plain_root, _ = make(tmp_path / "plain", (0.0, 0.0))
    with pytest.raises(ValueError, match="recipe.json"):
        tool.run([("m", plain_root)], plain_dir, "copy", dmds=(1,), log=lambda *a: None)


def test_discard_rule_from_the_baseline_files(tmp_path):
    """--motion_discards auto: the rule (and thresholds) the baseline files record; recNegErr's for files
    without one (made before the focal-shift rule); files that disagree are refused (a rule must be given)."""
    tool = load_tool()
    focus = {"motion_discards": "focus", "focus_loss_thresh": 0.2, "focus_z_thresh": 5.0}
    inj_dir, root, _ = make(tmp_path / "f", (0.0, 0.0), rules={"orig": focus, "copy": focus})
    out = tool.run([("m", root)], inj_dir, "copy", "orig", dmds=(1,), log=lambda *a: None)
    assert out["discards"]["E1T1DMD1"] == {"rule": "focus", "focus_loss_thresh": 0.2, "focus_z_thresh": 5.0}
    inj_dir, root, _ = make(tmp_path / "n", (0.0, 0.0))
    out = tool.run([("m", root)], inj_dir, "copy", "orig", dmds=(1,), log=lambda *a: None)
    assert out["discards"]["E1T1DMD1"] == {"rule": "recnegerr", "motion_thresh": 2.0}
    inj_dir, root, _ = make(tmp_path / "d", (0.0, 0.0), rules={"orig": focus})
    with pytest.raises(ValueError, match="different discard rules or thresholds"):
        tool.run([("m", root)], inj_dir, "copy", "orig", dmds=(1,), log=lambda *a: None)
    other = dict(focus, focus_z_thresh=4.0)  # the same rule with other thresholds
    inj_dir, root, _ = make(tmp_path / "e", (0.0, 0.0), rules={"orig": focus, "copy": other})
    with pytest.raises(ValueError, match="different discard rules or thresholds"):
        tool.run([("m", root)], inj_dir, "copy", "orig", dmds=(1,), log=lambda *a: None)
    # a rule given is used as given
    out = tool.run([("m", root)], inj_dir, "copy", "orig", dmds=(1,), rule="recnegerr", log=lambda *a: None)
    assert out["discards"]["E1T1DMD1"] == {"rule": "recnegerr"}


def test_models_are_scored_on_the_same_frames(tmp_path):
    """Frames that one model's files lack are left out for every model: a copy of a model with holes, or cut short,
    has the scores of the model itself."""
    tool = load_tool()
    inj_dir, root, _ = make(tmp_path, (0.4, -0.7))
    quiet = dict(truth=True, dmds=(1,), log=lambda *a: None, keep_sums=True)
    alone = tool.run([("m", root)], inj_dir, "copy", "orig", **quiet)["models"]["m"]["sums"]["src"]["n"]
    models = [("m", root)]
    for name, cut in (("holes", None), ("short", T - 40)):
        for ds in ("orig", "copy"):
            (tmp_path / name / ds).mkdir(parents=True)
            fn = f"{ds}/E1T1DMD1_BASELINE-80Hz.h5"
            with h5py.File(root / fn, "r") as f, h5py.File(tmp_path / name / fn, "w") as g:
                base, sd = f["baseline"][:cut], f["sd"][:cut]
                if name == "holes" and ds == "copy":
                    base[200:210], sd[250:255] = np.nan, np.nan
                g["baseline"], g["sd"] = base, sd
        models.append((name, tmp_path / name))
    got = tool.run(models, inj_dir, "copy", "orig", **quiet)["models"]
    assert got["m"]["pooled"] == got["holes"]["pooled"] == got["short"]["pooled"]
    # 15 frames of the holes and 40 off the end (the 2 s left out there move with it)
    assert (alone - got["m"]["sums"]["src"]["n"] == 55).all()
