"""code/gfp_copies.py (code/run --mode gfp_copies) on a fake recording, with a stub in place of GIAnT-Python's
commands: the original is registered once with online compensation, every copy is injected, registered, compared
and exported with its own settings and seed, only the small files and the kept trials' movies reach the results,
and failures are reported per copy."""
import json
import sys
import textwrap
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/, for gfp_copies.py
import gfp_copies as gc  # noqa: E402

STUB = textwrap.dedent('''
    """Stands in for `python -m giant_python.cli ...` (first argument "giant") and for `python -m
    giant_python.simulation.injection ...` ("injection"): each command writes the files the real one would."""
    import json, os, sys
    from pathlib import Path
    tool, cmd, a = sys.argv[1], sys.argv[2], sys.argv[3:]
    TRIALS = (1, 2, 3, 4, 5)

    def moco_files(folder, trials, paths=(1, 2)):
        moco = Path(folder, "motion_correction")
        moco.mkdir(exist_ok=True)
        epoch = os.environ.get("STUB_EPOCH", "E1")  # the registration's epoch in its stems
        for t in trials:
            for k in paths:
                for tail in ("_ALIGNMENTDATA.h5", "_REGISTERED_DOWNSAMPLED-80Hz.h5", "_REGSTATS-80Hz.h5"):
                    (moco / f"{epoch}T{t}DMD{k}{tail}").write_bytes(b"x")
        (moco / "E1T1DMD1_REGISTERED_DOWNSAMPLED-80Hz.h5.partial").write_bytes(b"x")  # an interrupted write

    if tool == "giant" and cmd == "trial-table":
        assert Path(a[0], "rec.dat").is_file() and a[1] == "--save-dir"
        Path(a[2]).mkdir(parents=True, exist_ok=True)
        Path(a[2], "trial_table.h5").write_text(json.dumps({"datadr": a[0], "trim": a[3:],
                                                            "files": sorted(os.listdir(a[0]))}))
    elif tool == "giant" and cmd == "register":
        folder = Path(a[0]).parent
        assert a[1] == "--compensate-online" and a[2:] == ["--device", "cpu"]
        if os.environ.get("STUB_FAIL_REGISTER") == folder.name:
            sys.exit(4)
        paths = tuple(int(k) for k in os.environ.get("STUB_PATHS", "1,2").split(","))  # the paths registered
        moco_files(folder, TRIALS, paths)
    elif tool == "giant" and cmd == "export-f0-layout":
        assert a[1:] == ["--device", "cpu"]
        files = sorted(Path(a[0]).parent.glob("motion_correction/*_ALIGNMENTDATA.h5"))
        how = os.environ.get("STUB_LAYOUT", "")
        bad = [f for f in files if how == "partial" and "DMD2" in f.name]
        for f in files:
            if f not in bad:
                f.with_name(f.name.replace("_ALIGNMENTDATA.h5", "_F0LAYOUT.h5")).write_bytes(b"x")
                if how == "crash":  # killed after its first layout
                    sys.exit(137)
        if how == "silent":  # exit 1 without the command's summary
            sys.exit(1)
        print(f"giant export-f0-layout: {len(files) - len(bad)} of {len(files)} trials written or kept.")
        for f in bad:
            print(f"  failed: {f.with_name(f.name.replace('_ALIGNMENTDATA.h5', '_F0LAYOUT.h5'))}: ValueError('x')")
        sys.exit(1 if bad else 0)
    elif tool == "injection" and cmd == "inject":
        table, out = Path(a[0]), Path(a[1])
        assert table.is_file() and (table.parent / "motion_correction").is_dir()  # the original, registered
        if os.environ.get("STUB_FAIL_COPY") == out.name:
            print("placement failed")
            sys.exit(3)
        if a[a.index("--seed") + 1] in os.environ.get("STUB_UNCALIBRATED_SEEDS", "").split(","):
            (out / "raw").mkdir(parents=True)  # what a try leaves behind is cleared before the next
            print("ValueError: sources [43] have no data at their peak pixel, so their frame peaks cannot be "
                  "calibrated; move them or use size_reference='tissue'")
            sys.exit(1)
        (out / "raw").mkdir(parents=True)
        (out / "raw" / "rec.dat").write_bytes(b"x" * 1000)
        assert "--trials" not in a  # every trial: a selection would renumber the copy's trials
        (out / "trial_table.h5").write_text("copy")
        (out / "injection_truth.h5").write_text(json.dumps({"args": a[2:]}))
    elif tool == "injection" and cmd == "compare":
        truth = Path(a[0], "injection_truth.h5")
        truth.write_text(json.dumps(dict(json.loads(truth.read_text()), compared=True)))
    elif tool == "giant" and cmd == "export-f0-injected":
        copy, out = Path(a[0]), Path(a[1])
        assert "--expected" in a and json.loads((copy / "injection_truth.h5").read_text())["compared"]
        label, skip, crash = a[a.index("--label") + 1], os.environ.get("STUB_SKIP_TRIAL"), os.environ.get("STUB_CRASH")
        dies_at = os.environ.get("STUB_DIES_AT_TRIAL")  # an uncaught error on this trial, after the ones before
        for f in sorted((copy / "motion_correction").glob("*_ALIGNMENTDATA.h5")):
            t, k = f.name.split("T")[1].split("DMD")[0], f.name.split("DMD")[1][0]
            if t == dies_at:
                sys.exit(1)
            if t == skip:  # as the command reports a trial it cannot export, exiting 1 at the end
                print(f"[export-f0-injected] {label} path {k} trial {t} (original {t}): no valid pixels")
                continue
            (out / f"Path{k}").mkdir(parents=True, exist_ok=True)
            (out / f"Path{k}" / f"trial_{int(t):03d}.h5").write_text(json.dumps({"args": a[2:]}))
            print(f"[export-f0-injected] {label} path {k} trial {t} (original {t}): 2242 frames")
            if crash:  # killed after its first trial
                sys.exit(1 if crash == "quiet" else 137)
        if skip:
            sys.exit(1)
    else:
        sys.exit(f"unexpected command {tool} {cmd}")
''')


@pytest.fixture
def stubbed(tmp_path, monkeypatch):
    """A fake recording under data/, and the stub in place of both tools."""
    dyn = tmp_path / "data" / "gfp_2026-02-24" / "slap2" / "dynamic_data"
    dyn.mkdir(parents=True)
    (dyn / "rec.dat").write_bytes(b"")
    stub = tmp_path / "stub.py"
    stub.write_text(STUB)
    monkeypatch.setattr(gc, "GIANT", [sys.executable, str(stub), "giant"])
    monkeypatch.setattr(gc, "INJECTION", [sys.executable, str(stub), "injection"])
    monkeypatch.setenv("GIANT_PYTHON_REF", "a673714")
    monkeypatch.setenv("GIANT_PYTHON_COMMIT", "a673714" + "0" * 33)
    return tmp_path / "data", tmp_path / "results" / "gfp_copies", tmp_path / "scratch"


def _names(folder):
    return sorted(p.name for p in Path(folder).iterdir())


def run(data, out, *args):
    """The mode on the fake recording, named as it must be."""
    return gc.main([str(data), str(out), "--datasets", "gfp_2026-02-24", *args])


def test_copies_of_a_recording(stubbed):
    data, out, scratch = stubbed
    rc = run(data, out, "--copies", "base,dense", "--device", "cpu", "--scratch", str(scratch),
             "--seed", "100")
    assert rc == 0
    sess = out / "gfp_2026-02-24"
    assert _names(sess) == ["base", "dense", "orig", "stage_asset.json"]
    # the original: every small file, the movies of the held-out trials only, nothing half written
    moco = _names(sess / "orig" / "motion_correction")
    for tail, n in (("_REGSTATS-80Hz.h5", 10), ("_F0LAYOUT.h5", 10)):
        assert sum(f.endswith(tail) for f in moco) == n
    for tail in ("_REGISTERED_DOWNSAMPLED-80Hz.h5", "_ALIGNMENTDATA.h5"):  # the held-out trials' only
        assert [f for f in moco if f.endswith(tail)] == [f"E1T{t}DMD{k}{tail}" for t in (4, 5) for k in (1, 2)]
    assert (sess / "orig" / "trial_table.h5").is_file()
    assert "export-f0-layout" in (sess / "orig" / "orig.log").read_text()
    summary = json.loads((out / "summary.json").read_text())
    rep = summary["sessions"][0]
    assert [s["step"] for s in rep["orig"]["steps"]] == ["trial_table", "register", "layout"]
    assert rep["orig"]["layouts"] == 10 and rep["orig"]["layout_failed"] == []
    assert rep["orig"]["files"] == {"statistics": 10, "layouts": 10, "alignment_kept": 4, "movies_kept": 4}
    # each copy: its trial files, truth, trial table, small registration files and the kept trials' movies
    for label, place in (("base", 0), ("dense", 5)):
        copy = sess / label
        assert _names(copy) == ["copy.json", "copy.log", "f0_export", "injection_truth.h5", "motion_correction",
                                "trial_table.h5"]
        assert len(list((copy / "f0_export").glob("Path*/trial_*.h5"))) == 10
        info = json.loads((copy / "copy.json").read_text())
        assert [(s["step"], s["exit_code"]) for s in info["steps"]] == [
            ("inject", 0), ("register", 0), ("compare", 0), ("export", 0)]
        assert info["seed"] == 100 + place and info["trial_files"] == 10 and "error" not in info
        assert info["files"] == {"statistics": 10, "layouts": 0, "alignment_kept": 4, "movies_kept": 4}
        said = json.loads((copy / "injection_truth.h5").read_text())
        assert said["compared"] and said["args"][:2] == ["--device", "cpu"]
        given = " ".join(said["args"])
        assert f"--seed {100 + place}" in given and "--trials" not in given
        export = json.loads((copy / "f0_export" / "Path1" / "trial_001.h5").read_text())["args"]
        assert export[export.index("--label") + 1] == label and "a673714" in export[export.index("--giant-ref") + 1]
    base = " ".join(json.loads((sess / "base" / "injection_truth.h5").read_text())["args"])
    dense = " ".join(json.loads((sess / "dense" / "injection_truth.h5").read_text())["args"])
    assert "--rate-hz 1.0 --n-sources 60 --min-separation-px 6.0 --sizes 0.25 0.5 1.0 2.0 4.0 8.0" in base
    assert "--n-sources 150 --min-separation-px 3.0" in dense
    # nothing of the work is left: no raw copies in the results, the scratch folder empty
    assert not list(out.rglob("raw")) and not list(out.rglob("*.partial")) and not list(scratch.iterdir())
    record = json.loads((sess / "stage_asset.json").read_text())
    assert record["kind"] == "gfp_copies" and record["copies"] == ["base", "dense"]
    assert record["kept_movie_trials"] == [4, 5] and record["giant_python_ref"] == "a673714"


def _session_report(out):
    return json.loads((out / "summary.json").read_text())["sessions"][0]


def test_a_failed_copy(stubbed, monkeypatch, capsys):
    """All or nothing: a copy that fails leaves nothing of the run published (not the original, not the copies that
    were made); the attempt's reports and logs are kept apart. A copy made again replaces the earlier one."""
    data, out, scratch = stubbed
    monkeypatch.setenv("STUB_FAIL_COPY", "small")
    rc = run(data, out, "--copies", "small,busy", "--device", "cpu", "--scratch", str(scratch),
             "--keep_movie_trials", "2")
    assert rc == 1
    sess = out / "gfp_2026-02-24"
    rep = _session_report(out)
    by = {c["copy"]: c for c in rep["copies"]}
    small, busy = by["small"], by["busy"]
    assert small["error"].startswith("inject failed (exit 3)") and small["trial_files"] == 0
    assert "error" not in busy and busy["trial_files"] == 10 and busy["seed"] == 20261130 + 2
    assert "nothing published" in rep["error"] and "small" in rep["error"]
    failed = Path(rep["failed_dir"])
    assert failed.parent == sess and _names(sess) == [failed.name]  # nothing published, nothing staged left
    assert "placement failed" in (failed / "small" / "copy.log").read_text()
    assert json.loads((failed / "busy" / "copy.json").read_text())["trial_files"] == 10
    assert "small: 0 trial files" in capsys.readouterr().out and not list(scratch.iterdir())
    # without the failing copy: published
    monkeypatch.delenv("STUB_FAIL_COPY")
    assert run(data, out, "--copies", "busy", "--device", "cpu", "--scratch", str(scratch),
               "--keep_movie_trials", "2") == 0
    busy = json.loads((sess / "busy" / "copy.json").read_text())
    assert "error" not in busy and busy["trial_files"] == 10
    given = json.loads((sess / "busy" / "injection_truth.h5").read_text())["args"]
    assert "--trials" not in given and "--rate-hz 3.0" in " ".join(given)
    assert [f for f in _names(sess / "busy" / "motion_correction") if "_REGISTERED_" in f] == [
        "E1T2DMD1_REGISTERED_DOWNSAMPLED-80Hz.h5", "E1T2DMD2_REGISTERED_DOWNSAMPLED-80Hz.h5"]
    assert json.loads((sess / "stage_asset.json").read_text())["copies"] == ["busy"]
    # a copy whose registration fails: nothing published, the published files untouched
    before = _snapshot(sess)
    monkeypatch.setenv("STUB_FAIL_REGISTER", "large")
    assert run(data, out, "--copies", "large", "--device", "cpu", "--scratch", str(scratch),
               "--keep_movie_trials", "2") == 1
    large = _session_report(out)["copies"][0]
    assert large["error"].startswith("register failed (exit 4)") and not list(scratch.iterdir())
    assert not (sess / "large").exists() and _snapshot(sess) == before
    # a copy made again replaces the earlier one: nothing of it is left or counted
    (sess / "busy" / "f0_export" / "Path1" / "trial_099.h5").write_text("stale")
    monkeypatch.delenv("STUB_FAIL_REGISTER")
    assert run(data, out, "--copies", "busy", "--device", "cpu", "--scratch", str(scratch)) == 0
    again = json.loads((sess / "busy" / "copy.json").read_text())
    assert again["trial_files"] == 10 and not (sess / "busy" / "f0_export" / "Path1" / "trial_099.h5").exists()
    assert run(data, out, "--copies", "sparse", "--device", "cpu", "--scratch", str(scratch)) == 0
    assert json.loads((sess / "stage_asset.json").read_text())["copies"] == ["busy", "sparse"]  # the good ones


def test_a_copy_that_fails_again_keeps_the_published_one(stubbed, monkeypatch):
    """A copy made again that fails does not take the published copy, the original or the record with it."""
    data, out, scratch = stubbed
    assert run(data, out, "--copies", "base,busy", "--device", "cpu", "--scratch", str(scratch)) == 0
    sess = out / "gfp_2026-02-24"
    before = _snapshot(sess)
    monkeypatch.setenv("STUB_FAIL_COPY", "base")
    assert run(data, out, "--copies", "base", "--device", "cpu", "--scratch", str(scratch)) == 1
    rep = _session_report(out)
    assert rep["copies"][0]["error"].startswith("inject failed") and "nothing published" in rep["error"]
    assert _snapshot(sess) == before  # base, orig and stage_asset.json as they were
    assert "placement failed" in (Path(rep["failed_dir"]) / "base" / "copy.log").read_text()
    assert not list(sess.glob("*.staging")) and not list(sess.glob("*.replaced"))


def test_the_original_must_register_and_the_choices(stubbed, monkeypatch, capsys, tmp_path):
    data, out, scratch = stubbed
    monkeypatch.setenv("STUB_FAIL_REGISTER", "orig")
    assert run(data, out, "--copies", "base", "--device", "cpu", "--scratch", str(scratch)) == 1
    rep = json.loads((out / "summary.json").read_text())["sessions"][0]
    assert "not registered" in rep["orig"]["error"] and rep["copies"] == []
    # what the failed step printed stays in the results, apart (nothing published), though the work folder is gone
    assert not (out / "gfp_2026-02-24" / "orig").exists() and not list(scratch.iterdir())
    assert "register" in (Path(rep["failed_dir"]) / "orig.log").read_text()
    monkeypatch.delenv("STUB_FAIL_REGISTER")
    # layouts: a crash or an exit without the command's report fails the original; reported trial-paths do not
    for how in ("crash", "silent"):
        monkeypatch.setenv("STUB_LAYOUT", how)
        assert run(data, out, "--copies", "base", "--device", "cpu", "--scratch", str(scratch)) == 1
        rep = json.loads((out / "summary.json").read_text())["sessions"][0]
        assert "layouts were not written" in rep["orig"]["error"] and rep["copies"] == []
    monkeypatch.setenv("STUB_LAYOUT", "partial")
    assert run(data, out, "--copies", "base", "--device", "cpu", "--scratch", str(scratch)) == 0
    rep = json.loads((out / "summary.json").read_text())["sessions"][0]
    assert rep["orig"]["layouts"] == 5 and len(rep["orig"]["layout_failed"]) == 5 and "error" not in rep["orig"]
    assert rep["orig"]["layout_failed"][0] == {"file": "E1T1DMD2_F0LAYOUT.h5", "error": "ValueError('x')"}
    monkeypatch.delenv("STUB_LAYOUT")
    # a copy that is not in the list; a recording that is not attached
    assert run(data, out, "--copies", "base,nope", "--device", "cpu") == 1
    assert "no copy named nope" in capsys.readouterr().out
    assert gc.main([str(data), str(out), "--datasets", "other", "--device", "cpu"]) == 1
    assert "no SLAP2 recordings" in capsys.readouterr().out
    # the recordings must be named: events would otherwise go into every attached recording
    for given in ([], ["--datasets", "all"]):
        assert gc.main([str(data), str(out), "--device", "cpu"] + given) == 1
        assert "name the GFP recording" in capsys.readouterr().out
    # a list of one's own
    spec = tmp_path / "copies.json"
    spec.write_text(json.dumps({"slow": {"rate_hz": 0.5, "tau_s": 0.05, "class_weights": [3, 1], "sizes": [1, 2],
                                         "seed": 7},
                                "fast": {"rate_hz": 2.0}}))
    # beside the built-in list's copies: the whole recording again, so the copies left in place keep what they need
    assert run(data, out, "--spec", str(spec), "--copies", "slow", "--device", "cpu",
               "--scratch", str(scratch)) == 0
    sess = out / "gfp_2026-02-24"
    given = " ".join(json.loads((sess / "slow" / "injection_truth.h5").read_text())["args"])
    assert "--seed 7 --rate-hz 0.5 --tau-s 0.05 --sizes 1 2 --class-weights 3 1" in given
    assert not (sess / "fast").exists()
    for bad in ({"orig": {}}, {"a b": {}}, {"x": {"rate": 1.0}}, {}, []):
        spec.write_text(json.dumps(bad))
        assert run(data, out, "--spec", str(spec), "--device", "cpu") == 1
    # a recording outside DATA, by name and folder
    raw = data / "gfp_2026-02-24" / "slap2" / "dynamic_data"
    assert gc.main([str(tmp_path / "none"), str(tmp_path / "local"), "--raw", f"mine={raw}", "--copies", "base",
                    "--device", "cpu", "--max_duration_s", "60"]) == 0
    assert (tmp_path / "local" / "mine" / "base" / "copy.json").is_file()
    assert not (tmp_path / "local" / "_work").exists()
    assert json.loads((tmp_path / "local" / "mine" / "orig" / "trial_table.h5").read_text())["trim"] == [
        "--max-duration-s", "60.0"]


def test_a_skipped_trial_does_not_fail_the_copy(stubbed, monkeypatch, capsys):
    """``giant export-f0-injected`` exits 1 when it skips a trial (a trimmed trial without valid pixels) and
    writes the others: the copy stands, with the skipped trials in its report. An export that ends otherwise
    fails the copy, also with exit 1 if it named no skipped trial."""
    data, out, scratch = stubbed
    monkeypatch.setenv("STUB_SKIP_TRIAL", "2")
    assert run(data, out, "--copies", "base", "--device", "cpu", "--scratch", str(scratch)) == 0
    info = json.loads((out / "gfp_2026-02-24" / "base" / "copy.json").read_text())
    assert "error" not in info and info["trial_files"] == 8 and info["steps"][-1] == dict(
        info["steps"][-1], step="export", exit_code=1)
    assert info["skipped"] == [{"path": k, "trial": 2, "reason": "no valid pixels"} for k in (1, 2)]
    assert "base: 8 trial files, 2 trial(s) skipped" in capsys.readouterr().out
    monkeypatch.delenv("STUB_SKIP_TRIAL")
    for crash, code in (("killed", 137), ("quiet", 1)):
        monkeypatch.setenv("STUB_CRASH", crash)
        assert run(data, out, "--copies", "base", "--device", "cpu", "--scratch", str(scratch)) == 1
        info = _session_report(out)["copies"][0]
        assert info["error"].startswith(f"export failed (exit {code})") and info["trial_files"] == 1
    # a skipped trial and then an uncaught error on a later one: exit 1 as well, but not every trial-path is
    # accounted for
    monkeypatch.delenv("STUB_CRASH")
    monkeypatch.setenv("STUB_SKIP_TRIAL", "2")
    monkeypatch.setenv("STUB_DIES_AT_TRIAL", "4")
    assert run(data, out, "--copies", "base", "--device", "cpu", "--scratch", str(scratch)) == 1
    info = _session_report(out)["copies"][0]
    assert info["error"].startswith("export failed (exit 1)") and info["trial_files"] == 4 and len(info["skipped"]) == 2
    assert gc.export_trials("$ x export-f0-injected a b\n[export-f0-injected] c path 1 trial 3 (original 3): 10 "
                            "frames\n$ y export-f0-injected a b\n[export-f0-injected] c path 2 trial 1 (original "
                            "1): frames differ\n") == (0, [{"path": 2, "trial": 1, "reason": "frames differ"}])


def test_an_injection_that_cannot_calibrate_a_source_is_tried_with_other_sources(stubbed, monkeypatch):
    """The injection tool stops when a source it placed has no data at its peak pixel. The copy is then
    injected with another seed (the seed plus 1000), up to three seeds; other failures are not retried."""
    data, out, scratch = stubbed
    monkeypatch.setenv("STUB_UNCALIBRATED_SEEDS", "20261130,20262130")
    assert run(data, out, "--copies", "base,sparse", "--device", "cpu", "--scratch", str(scratch)) == 0
    sess = out / "gfp_2026-02-24"
    base = json.loads((sess / "base" / "copy.json").read_text())
    assert base["seed"] == 20263130 and base["seeds_tried"] == [20261130, 20262130, 20263130]
    assert [(s["step"], s["exit_code"]) for s in base["steps"]] == [
        ("inject", 1), ("inject", 1), ("inject", 0), ("register", 0), ("compare", 0), ("export", 0)]
    assert "--seed 20263130" in " ".join(json.loads((sess / "base" / "injection_truth.h5").read_text())["args"])
    assert "error" not in base and base["trial_files"] == 10
    sparse = json.loads((sess / "sparse" / "copy.json").read_text())  # the other copies keep their seeds
    assert sparse["seed"] == 20261131 and sparse["seeds_tried"] == [20261131]
    # three seeds without luck: the copy fails, with what the tool said in its log
    monkeypatch.setenv("STUB_UNCALIBRATED_SEEDS", "20261130,20262130,20263130")
    assert run(data, out, "--copies", "base", "--device", "cpu", "--scratch", str(scratch)) == 1
    rep = _session_report(out)
    base = rep["copies"][0]
    assert base["error"].startswith("inject failed (exit 1)") and len(base["seeds_tried"]) == 3
    assert "cannot be calibrated" in (Path(rep["failed_dir"]) / "base" / "copy.log").read_text()
    assert not list(scratch.iterdir())
    # another failure of the injection is not retried
    monkeypatch.delenv("STUB_UNCALIBRATED_SEEDS")
    monkeypatch.setenv("STUB_FAIL_COPY", "base")
    assert run(data, out, "--copies", "base", "--device", "cpu", "--scratch", str(scratch)) == 1
    base = _session_report(out)["copies"][0]
    assert base["seeds_tried"] == [20261130] and base["error"].startswith("inject failed (exit 3)")


def test_the_first_trials_only(stubbed):
    """--max_trials: the tools see a folder with the recording's other files and the raw files of its first
    trials only, under their own names; without it they see the recording's folder."""
    data, out, scratch = stubbed
    dyn = data / "gfp_2026-02-24" / "slap2" / "dynamic_data"
    for t in range(1, 8):
        for k in (1, 2):
            (dyn / f"activity_DMD{k}-TRIAL{t:06d}.dat").write_bytes(b"%d%d" % (k, t))
    (dyn / "activity_DMD1.meta").write_text("meta")
    (dyn / "reference_stack").mkdir()
    (dyn / "reference_stack" / "stack.tif").write_bytes(b"s")
    assert run(data, out, "--copies", "base", "--scratch", str(scratch), "--device", "cpu", "--max_trials", "5") == 0
    table = json.loads((out / "gfp_2026-02-24" / "orig" / "trial_table.h5").read_text())
    assert Path(table["datadr"]).name == "raw.first" and scratch in Path(table["datadr"]).parents
    assert table["files"] == sorted(["activity_DMD1.meta", "rec.dat", "reference_stack"]
                                    + [f"activity_DMD{k}-TRIAL{t:06d}.dat" for t in range(1, 6) for k in (1, 2)])
    assert not (scratch / "gfp_2026-02-24").exists()  # the links go with the work
    assert len(_names(dyn)) == 17 and (dyn / "activity_DMD2-TRIAL000007.dat").read_bytes() == b"27"  # untouched
    # the folder itself: the files are the recording's; a subfolder is a real folder with its files linked, so
    # that a search through the folders (rglob, which does not enter linked folders) finds the reference stack
    first = gc.first_trials(dyn, scratch / "two", 2)
    assert (first / "activity_DMD2-TRIAL000002.dat").read_bytes() == b"22"
    assert (first / "reference_stack").is_dir() and not (first / "reference_stack").is_symlink()
    assert [f.read_bytes() for f in first.rglob("stack.tif")] == [b"s"]
    assert not (first / "activity_DMD1-TRIAL000003.dat").exists()
    # the first trials that are there, whatever their numbers: of 1, 3 and 4 the first two are 1 and 3
    gaps = data / "gaps"
    gaps.mkdir()
    for t in (1, 3, 4):
        for k in (1, 2):
            (gaps / f"activity_DMD{k}-TRIAL{t:06d}.dat").write_bytes(b"x")
    assert _names(gc.first_trials(gaps, scratch / "gaps", 2)) == [
        f"activity_DMD{k}-TRIAL{t:06d}.dat" for k in (1, 2) for t in (1, 3)]
    assert len(_names(gc.first_trials(gaps, scratch / "gaps_all", 9))) == 6  # more than there are: all
    # all of it without the option
    assert run(data, out, "--copies", "base", "--scratch", str(scratch), "--device", "cpu") == 0
    table = json.loads((out / "gfp_2026-02-24" / "orig" / "trial_table.h5").read_text())
    assert Path(table["datadr"]) == dyn and len(table["files"]) == 17


def test_a_recording_without_room_is_stopped_before_its_registration(stubbed, monkeypatch, capsys, tmp_path):
    """The work needs WORK_FACTOR times the raw data used and every copy COPY_FACTOR more; a recording that does
    not fit is stopped after its trial table, with the numbers."""
    data, out, scratch = stubbed
    raw_bytes = gc.raw_bytes
    monkeypatch.setattr(gc, "raw_bytes", lambda table: int(10e9))
    monkeypatch.setattr(gc.shutil, "disk_usage", lambda folder: types.SimpleNamespace(free=int(48e9)))
    # two copies: 10 GB x (3.5 + 2 x 0.75) = 50 GB
    assert run(data, out, "--copies", "base,small", "--scratch", str(scratch), "--device", "cpu") == 1
    orig = json.loads((out / "summary.json").read_text())["sessions"][0]["orig"]
    assert "not enough room" in orig["error"] and "50.0 GB" in orig["error"] and "48.0 GB free" in orig["error"]
    assert [s["step"] for s in orig["steps"]] == ["trial_table"] and orig["registered"] == 0
    assert "not enough room" in capsys.readouterr().out
    names = _names(out / "gfp_2026-02-24")  # nothing published: the attempt's log apart
    assert len(names) == 1 and names[0].startswith("failed_")
    assert _names(out / "gfp_2026-02-24" / names[0]) == ["orig.log"]
    # one copy fits (42.5 GB)
    assert run(data, out, "--copies", "base", "--scratch", str(scratch), "--device", "cpu") == 0
    orig = json.loads((out / "summary.json").read_text())["sessions"][0]["orig"]
    assert (orig["raw_gb"], orig["work_gb"], orig["copies_gb"], orig["free_gb"]) == (10.0, 35.0, 7.5, 48.0)
    assert "out_free_gb" not in orig
    # the work and the results on two disks: each is checked against its own
    free = {"work": 100e9, "out": 5e9}
    monkeypatch.setattr(gc, "_same_disk", lambda a, b: False)
    monkeypatch.setattr(gc.shutil, "disk_usage", lambda folder: types.SimpleNamespace(
        free=int(free["out" if Path(folder) == out else "work"])))
    assert run(data, out, "--copies", "base", "--scratch", str(scratch), "--device", "cpu") == 1
    orig = json.loads((out / "summary.json").read_text())["sessions"][0]["orig"]
    assert "the copies need about 7.5 GB" in orig["error"] and "5.0 GB free" in orig["error"]
    assert str(out) in orig["error"] and orig["out_free_gb"] == 5.0
    free.update(work=30e9, out=100e9)
    assert run(data, out, "--copies", "base", "--scratch", str(scratch), "--device", "cpu") == 1
    orig = json.loads((out / "summary.json").read_text())["sessions"][0]["orig"]
    assert "the work needs about 35.0 GB" in orig["error"] and "30.0 GB free" in orig["error"]
    free.update(work=36e9, out=8e9)  # less than both together, enough for each
    assert run(data, out, "--copies", "base", "--scratch", str(scratch), "--device", "cpu") == 0

    # the raw data of a trial table: the files it lists; nothing for a table or a file that cannot be read
    h5py = pytest.importorskip("h5py")
    raw = tmp_path / "rawsize"
    raw.mkdir()
    names = [f"a_DMD{k}-TRIAL{t:06d}.dat" for t in (1, 2) for k in (1, 2)]
    for i, n in enumerate(names):
        (raw / n).write_bytes(b"x" * (100 + i))
    with h5py.File(tmp_path / "table.h5", "w") as h:
        h["datadr"] = [[str(raw).encode()]]
        h["filename"] = [[n.encode() for n in names[:2]], [n.encode() for n in names[2:]]]
    assert raw_bytes(tmp_path / "table.h5") == 100 + 101 + 102 + 103
    (raw / names[3]).unlink()
    assert raw_bytes(tmp_path / "table.h5") == 0
    (tmp_path / "text.h5").write_text("no table")
    assert raw_bytes(tmp_path / "text.h5") == 0 and raw_bytes(tmp_path / "none.h5") == 0


def test_seeds_do_not_depend_on_what_is_made():
    """A copy's seed is its place in the whole list, so making some copies again gives the same events."""
    assert gc.inject_args(gc.COPIES["busy"], 5)[:2] == ["--seed", "5"]
    assert gc.inject_args({"seed": 9, "rate_hz": 2.0}, 5) == ["--seed", "9", "--rate-hz", "2.0"]
    assert list(gc.COPIES) == ["base", "sparse", "busy", "small", "large", "dense", "dense_busy", "small_busy",
                               "sync"]
    assert "--sync-share 0.5" in " ".join(gc.inject_args(gc.COPIES["sync"], 1))
    assert "--sync-share" not in " ".join(gc.inject_args(gc.COPIES["base"], 1))


def _tree(folder):
    """The published tree (failed attempts' logs, kept apart, left out)."""
    return sorted(str(p.relative_to(folder)) for p in Path(folder).rglob("*")
                  if not p.relative_to(folder).parts[0].startswith("failed_"))


def _snapshot(folder):
    """Every published file's time and contents (failed attempts' logs left out)."""
    return {str(p.relative_to(folder)): (p.stat().st_mtime_ns, p.read_bytes()) for p in Path(folder).rglob("*")
            if p.is_file() and not p.relative_to(folder).parts[0].startswith("failed_")}


def test_copies_left_in_place_keep_what_they_need(stubbed, capsys):
    """A run makes the recording's original anew under the copies it does not rebuild: when its trials or kept
    movies would not hold what those copies need it is refused before anything is made or deleted (a partial
    rerun with fewer trials; a custom list reusing a label; a cut recording); a selection that covers them, or a
    rebuild of every copy there, is made."""
    data, out, scratch = stubbed
    dyn = data / "gfp_2026-02-24" / "slap2" / "dynamic_data"
    for t in range(1, 6):
        for k in (1, 2):
            (dyn / f"rec_DMD{k}-TRIAL{t:06d}.dat").write_bytes(b"")
    assert run(data, out, "--copies", "base,busy", "--device", "cpu", "--scratch", str(scratch)) == 0
    sess = out / "gfp_2026-02-24"
    need = gc.copy_needs(sess / "busy")
    assert need["trials"] == {1, 2, 3, 4, 5} and need["movies"] == {4, 5}
    assert need["paths"] == {(t, k) for t in range(1, 6) for k in (1, 2)} and (4, 2) in need["movie_paths"]
    before = _tree(sess)
    # base alone on the first three trials: busy would lose trials 4-5 and their movies
    assert run(data, out, "--copies", "base", "--max_trials", "3", "--keep_movie_trials", "1,2,3", "--device",
               "cpu", "--scratch", str(scratch)) == 1
    said = capsys.readouterr().out
    assert "give a separate OUT" in said and "busy: trials [4, 5] not in the new original" in said
    assert _tree(sess) == before
    # a custom list reusing the label base: rebuilt, but busy stays and is not supported
    spec = Path(str(scratch) + "_spec.json")
    spec.write_text(json.dumps({"base": {"rate_hz": 2.0}}))
    assert run(data, out, "--spec", str(spec), "--max_trials", "3", "--device", "cpu", "--scratch", str(scratch)) == 1
    assert "busy" in capsys.readouterr().out and _tree(sess) == before
    # the movies kept elsewhere, or a cut recording: refused as well
    assert run(data, out, "--copies", "base", "--keep_movie_trials", "1,2", "--device", "cpu") == 1
    assert "movies of trials [4, 5] not kept" in capsys.readouterr().out
    assert run(data, out, "--copies", "base", "--max_duration_s", "60", "--device", "cpu") == 1
    assert "--max_duration_s" in capsys.readouterr().out and _tree(sess) == before
    # allowed: base alone on the whole recording (busy keeps its trials and movies), and a rebuild of both on three
    assert run(data, out, "--copies", "base", "--device", "cpu", "--scratch", str(scratch)) == 0
    assert run(data, out, "--copies", "base,busy", "--max_trials", "3", "--keep_movie_trials", "1,2,3", "--device",
               "cpu", "--scratch", str(scratch)) == 0
    assert gc.unsupported_copies(sess, ["base", "busy"], dyn, 3, 0, {1}) == []
    assert gc.unsupported_copies(tmp := sess.parent / "none", [], dyn, 3, 0, {1}) == [] and not tmp.exists()


def test_a_path_the_copies_left_in_place_need(stubbed, monkeypatch, capsys):
    """Trial-paths, not only trials: a copy left in place that needs path 2 is not supported by an original with
    path 1 only. Found before anything is made where the raw file names tell the paths; else on the original
    staged in the work folder, before the old one is replaced: the folder is left as it was."""
    data, out, scratch = stubbed
    assert run(data, out, "--copies", "base,busy", "--device", "cpu", "--scratch", str(scratch)) == 0
    sess = out / "gfp_2026-02-24"
    before = _tree(sess)
    stamp = {p: p.stat().st_mtime_ns for p in sess.rglob("*") if p.is_file()}
    # the raw data in chunks (no file per trial): the trial-paths are known only after the registration
    monkeypatch.setenv("STUB_PATHS", "1")
    assert run(data, out, "--copies", "base", "--device", "cpu", "--scratch", str(scratch)) == 1
    said = capsys.readouterr().out
    assert "give a separate OUT" in said and "busy: E1T1DMD2_REGSTATS-80Hz.h5" in said
    assert _tree(sess) == before and all(p.stat().st_mtime_ns == t for p, t in stamp.items())
    assert not list(scratch.iterdir()) if scratch.exists() else True  # the staged original is gone
    rep = json.loads((out / "summary.json").read_text())["sessions"][0]
    assert rep["refused"] and "busy" in rep["orig"]["error"]
    # with files per trial-path whose names show path 1 only: refused before anything is made
    dyn = data / "gfp_2026-02-24" / "slap2" / "dynamic_data"
    for t in range(1, 6):
        (dyn / f"rec_DMD1-TRIAL{t:06d}.dat").write_bytes(b"")
    got = gc.unsupported_copies(sess, ["base"], dyn, 0, 0, {4, 5})
    assert [label for label, _ in got] == ["busy"] and "T1DMD2" in got[0][1]
    assert run(data, out, "--copies", "base", "--device", "cpu", "--scratch", str(scratch)) == 1
    assert "trial-paths" in capsys.readouterr().out and _tree(sess) == before
    # both paths registered again: allowed
    monkeypatch.setenv("STUB_PATHS", "1,2")
    for t in range(1, 6):
        (dyn / f"rec_DMD2-TRIAL{t:06d}.dat").write_bytes(b"")
    assert run(data, out, "--copies", "base", "--device", "cpu", "--scratch", str(scratch)) == 0
    need = gc.needed_stems(sess / "busy")
    assert need["movie_stems"] == {f"E1T{t}DMD{k}" for t in (4, 5) for k in (1, 2)}
    assert gc.staged_misses(sess / "orig" / "motion_correction", need) == []
    import shutil

    shutil.copytree(sess / "orig" / "motion_correction", scratch / "moco")
    (scratch / "moco" / "E1T5DMD1_REGISTERED_DOWNSAMPLED-80Hz.h5").unlink()
    (scratch / "moco" / "E1T3DMD2_REGSTATS-80Hz.h5").unlink()
    assert gc.staged_misses(scratch / "moco", need) == ["E1T3DMD2_REGSTATS-80Hz.h5",
                                                        "E1T5DMD1_REGISTERED_DOWNSAMPLED-80Hz.h5"]


def test_a_failed_original_leaves_the_published_one(stubbed, monkeypatch, capsys):
    """A failed registration, layout export or room check, or an exception, leaves every published file (the
    original, its log, the copies, stage_asset.json) as it was; the attempt's log is kept apart. A refused move
    while publishing puts everything back."""
    data, out, scratch = stubbed
    assert run(data, out, "--copies", "base,busy", "--device", "cpu", "--scratch", str(scratch)) == 0
    sess = out / "gfp_2026-02-24"
    before = _snapshot(sess)
    log = (sess / "orig" / "orig.log").read_text()
    failures = [("STUB_FAIL_REGISTER", "orig", "not registered"), ("STUB_LAYOUT", "crash", "layouts were not written")]
    for var, value, said in failures:
        monkeypatch.setenv(var, value)
        assert run(data, out, "--copies", "base", "--device", "cpu", "--scratch", str(scratch)) == 1
        monkeypatch.delenv(var)
        rep = _session_report(out)
        assert said in rep["orig"]["error"] and rep["copies"] == []
        assert _snapshot(sess) == before and (sess / "orig" / "orig.log").read_text() == log
        assert (Path(rep["failed_dir"]) / "orig.log").is_file()
        assert not list(sess.glob("*.staging")) and not list(sess.glob("*.replaced"))
        assert not scratch.exists() or not list(scratch.iterdir())
    with monkeypatch.context() as m:  # not enough room on the disks: stopped after the trial table
        m.setattr(gc, "room", lambda *a, **k: {"error": "not enough room: test"})
        assert run(data, out, "--copies", "base", "--device", "cpu", "--scratch", str(scratch)) == 1
    assert "not enough room: test" in capsys.readouterr().out and _snapshot(sess) == before

    def boom(*a, **k):
        raise RuntimeError("boom")

    with monkeypatch.context() as m:  # an exception while the copies are made
        m.setattr(gc, "run_copy", boom)
        with pytest.raises(RuntimeError, match="boom"):
            run(data, out, "--copies", "base", "--device", "cpu", "--scratch", str(scratch))
    assert _snapshot(sess) == before and not list(sess.glob("*.staging"))
    assert not scratch.exists() or not list(scratch.iterdir())
    real = gc._rename

    def refuse_late(src, dst, tries=50):  # the last target's move in refused: every target put back
        if Path(src).name == "base.staging":
            raise PermissionError("denied")
        real(src, dst, tries)

    with monkeypatch.context() as m:
        m.setattr(gc, "_rename", refuse_late)
        with pytest.raises(PermissionError):
            run(data, out, "--copies", "base", "--device", "cpu", "--scratch", str(scratch))
    assert _snapshot(sess) == before
    assert not list(sess.glob("*.staging")) and not list(sess.glob("*.replaced"))
    assert run(data, out, "--copies", "base", "--device", "cpu", "--scratch", str(scratch)) == 0
    assert not list(sess.glob("*.staging")) and not list(sess.glob("*.replaced"))


def test_an_interrupted_publication_stops_for_recovery(stubbed, capsys):
    """What a stopped publication left (a <name>.replaced, possibly the only complete version, or a .staging) is
    never removed: the run stops before anything is made and says how to recover."""
    data, out, scratch = stubbed
    assert run(data, out, "--copies", "base", "--device", "cpu", "--scratch", str(scratch)) == 0
    sess = out / "gfp_2026-02-24"
    (sess / "orig").rename(sess / "orig.replaced")  # stopped between the two moves: no published orig
    before = _snapshot(sess)
    assert run(data, out, "--copies", "base", "--device", "cpu", "--scratch", str(scratch)) == 1
    said = capsys.readouterr().out
    assert "interrupted publication" in said and "orig.replaced" in said and "Recover by hand" in said
    assert _snapshot(sess) == before and not list(sess.glob("failed_*"))
    (sess / "orig.replaced").rename(sess / "orig")  # recovered by hand
    (sess / "base.staging").mkdir()
    assert run(data, out, "--copies", "busy", "--device", "cpu", "--scratch", str(scratch)) == 1
    assert "base.staging" in capsys.readouterr().out and (sess / "base.staging").is_dir()
    (sess / "base.staging").rmdir()
    assert run(data, out, "--copies", "busy", "--device", "cpu", "--scratch", str(scratch)) == 0


def test_the_original_stems_the_copies_left_in_place_need(stubbed, monkeypatch, capsys, tmp_path):
    """The staged original must hold the full stems (epoch included) and 80 Hz files the copies left in place are
    compared with: an original registered as E2 does not replace the E1 one."""
    data, out, scratch = stubbed
    assert run(data, out, "--copies", "base,busy", "--device", "cpu", "--scratch", str(scratch)) == 0
    sess = out / "gfp_2026-02-24"
    before = _snapshot(sess)
    monkeypatch.setenv("STUB_EPOCH", "E2")
    assert run(data, out, "--copies", "base", "--device", "cpu", "--scratch", str(scratch)) == 1
    rep = _session_report(out)
    assert rep["refused"] and "busy: E1T1DMD1_REGSTATS-80Hz.h5" in rep["orig"]["error"]
    assert "give a separate OUT" in capsys.readouterr().out and _snapshot(sess) == before
    # the stems a truth file records for the original are used where it has them
    import h5py

    copy = tmp_path / "copy"
    (copy / "motion_correction").mkdir(parents=True)
    (copy / "motion_correction" / "E7T4DMD1_REGSTATS-80Hz.h5").write_bytes(b"x")
    (copy / "motion_correction" / "E7T4DMD1_REGISTERED_DOWNSAMPLED-80Hz.h5").write_bytes(b"x")
    with h5py.File(copy / "injection_truth.h5", "w") as f:
        d = f.create_group("path1/trials_detail/T4")
        d.attrs["alignment"] = "C:\\build\\orig\\motion_correction\\E1T4DMD1_ALIGNMENTDATA.h5"
        d.attrs["copy_alignment"] = "/build/copy/motion_correction/E7T4DMD1_ALIGNMENTDATA.h5"
    assert gc.needed_stems(copy) == {"stems": {"E1T4DMD1"}, "movie_stems": {"E1T4DMD1"}}
