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

    def moco_files(folder, trials):
        moco = Path(folder, "motion_correction")
        moco.mkdir(exist_ok=True)
        for t in trials:
            for k in (1, 2):
                for tail in ("_ALIGNMENTDATA.h5", "_REGISTERED_DOWNSAMPLED-80Hz.h5", "_REGSTATS-80Hz.h5"):
                    (moco / f"E1T{t}DMD{k}{tail}").write_bytes(b"x")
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
        moco_files(folder, TRIALS)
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
    """A recording is published whole or not at all: a copy that fails leaves nothing published (not the original,
    not the copies that were made); the attempt's reports and logs are kept apart, in OUT/_failed."""
    data, out, scratch = stubbed
    monkeypatch.setenv("STUB_FAIL_COPY", "small")
    rc = run(data, out, "--copies", "small,busy", "--device", "cpu", "--scratch", str(scratch),
             "--keep_movie_trials", "2")
    assert rc == 1
    sess = out / "gfp_2026-02-24"
    rep = _session_report(out)
    by = {c["copy"]: c for c in rep["copies"]}
    assert by["small"]["error"].startswith("inject failed (exit 3)") and by["small"]["trial_files"] == 0
    assert "error" not in by["busy"] and by["busy"]["trial_files"] == 10 and by["busy"]["seed"] == 20261130 + 2
    assert "nothing published" in rep["error"] and "small" in rep["error"]
    logs = Path(rep["failed_logs"])
    assert logs.parent == out / "_failed" and logs.name.startswith("gfp_2026-02-24_")
    assert "placement failed" in (logs / "small" / "copy.log").read_text()
    assert json.loads((logs / "busy" / "copy.json").read_text())["trial_files"] == 10
    assert (logs / "orig.log").is_file() and not sess.exists() and _names(out) == ["_failed", "summary.json"]
    assert "small: 0 trial files" in capsys.readouterr().out and not list(scratch.iterdir())
    # without the failing copy: published, with busy's kept movie trial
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
    assert _names(out) == ["_failed", "gfp_2026-02-24", "summary.json"]  # no build or backup folder left


def test_an_existing_folder_is_built_anew_whole(stubbed, capsys):
    """An existing recording folder is refused without --replace, and with it unless everything it holds is made
    again (none is lost); a replace builds the whole folder anew, nothing of the old one kept."""
    data, out, scratch = stubbed
    assert run(data, out, "--copies", "base,busy", "--device", "cpu", "--scratch", str(scratch)) == 0
    sess = out / "gfp_2026-02-24"
    before = _snapshot(sess)
    assert run(data, out, "--copies", "base,busy", "--device", "cpu", "--scratch", str(scratch)) == 1
    assert "exists: give --replace" in capsys.readouterr().out and _snapshot(sess) == before
    assert run(data, out, "--copies", "base", "--replace", "--device", "cpu", "--scratch", str(scratch)) == 1
    said = capsys.readouterr().out
    assert "would lack it" in said and "(busy)" in said and _snapshot(sess) == before
    assert gc.not_remade(sess, ["base"]) == ["busy"] and gc.not_remade(sess, ["base", "busy"]) == []
    # a loader copy of tools/inject_parity.py (no copy.json) or a file put there stops it too
    (sess / "base_loader").mkdir()
    (sess / "base_loader" / "loader.json").write_text("{}")
    (sess / "notes.txt").write_text("x")
    before = _snapshot(sess)
    assert run(data, out, "--copies", "base,busy", "--replace", "--device", "cpu", "--scratch", str(scratch)) == 1
    assert "(base_loader, notes.txt)" in capsys.readouterr().out and _snapshot(sess) == before
    (sess / "base_loader" / "loader.json").unlink()
    (sess / "base_loader").rmdir()
    (sess / "notes.txt").unlink()
    # the same under a label the run makes: a folder there without a stored copy's report is not one
    (sess / "sparse").mkdir()
    (sess / "sparse" / "loader.json").write_text("{}")
    before = _snapshot(sess)
    assert run(data, out, "--copies", "base,busy,sparse", "--replace", "--device", "cpu", "--scratch",
               str(scratch)) == 1
    assert "(sparse)" in capsys.readouterr().out and _snapshot(sess) == before
    (sess / "sparse" / "loader.json").unlink()
    (sess / "sparse").rmdir()
    (sess / "base" / "f0_export" / "Path1" / "trial_099.h5").write_text("stale")
    before = _snapshot(sess)
    assert run(data, out, "--copies", "base,busy,sparse", "--replace", "--device", "cpu", "--scratch",
               str(scratch)) == 0
    assert _names(sess) == ["base", "busy", "orig", "sparse", "stage_asset.json"]  # nothing of the old folder
    assert not (sess / "base" / "f0_export" / "Path1" / "trial_099.h5").exists()
    assert json.loads((sess / "stage_asset.json").read_text())["copies"] == ["base", "busy", "sparse"]
    assert _names(out) == ["_replaced", "gfp_2026-02-24", "summary.json"]
    kept, = (out / "_replaced").iterdir()  # the old version is kept whole, and training never reads it
    assert _snapshot(kept) == before and _session_report(out)["replaced"] == str(kept)
    assert "kept in" in capsys.readouterr().out
    # a further replace keeps both
    assert run(data, out, "--copies", "base,busy,sparse", "--replace", "--device", "cpu", "--scratch",
               str(scratch)) == 0
    assert len(list((out / "_replaced").iterdir())) == 2 and _snapshot(kept) == before


def test_a_failed_build_leaves_the_published_folder(stubbed, monkeypatch, capsys):
    """A failed original, copy, layout export or room check, an exception, or a refused move in: the published
    folder is untouched (contents and times), the attempt's logs kept in OUT/_failed, no build or backup left."""
    data, out, scratch = stubbed
    assert run(data, out, "--copies", "base,busy", "--device", "cpu", "--scratch", str(scratch)) == 0
    sess = out / "gfp_2026-02-24"
    before = _snapshot(sess)
    again = ["--copies", "base,busy", "--replace", "--device", "cpu", "--scratch", str(scratch)]

    def unchanged(logs=True):
        assert _snapshot(sess) == before
        assert not (out / "_staging").exists() and not (out / "_replaced").exists()
        assert not scratch.exists() or not list(scratch.iterdir())
        if logs:
            assert (Path(_session_report(out)["failed_logs"]) / "orig.log").is_file()

    for var, value, said in (("STUB_FAIL_REGISTER", "orig", "not registered"),
                             ("STUB_LAYOUT", "crash", "layouts were not written"),
                             ("STUB_FAIL_COPY", "busy", "copies failed: busy")):
        monkeypatch.setenv(var, value)
        assert run(data, out, *again) == 1
        monkeypatch.delenv(var)
        assert said in _session_report(out)["error"]
        unchanged()
    with monkeypatch.context() as m:  # not enough room on the disks: stopped after the trial table
        m.setattr(gc, "room", lambda *a, **k: {"error": "not enough room: test"})
        assert run(data, out, *again) == 1
    assert "not enough room: test" in capsys.readouterr().out
    unchanged()

    def boom(*a, **k):
        raise RuntimeError("boom")

    with monkeypatch.context() as m:  # an exception: raised again, logs kept all the same
        m.setattr(gc, "run_copy", boom)
        with pytest.raises(RuntimeError, match="boom"):
            run(data, out, *again)
    unchanged(logs=False)
    assert len(list((out / "_failed").iterdir())) == 5
    real = gc._rename

    def refuse_move_in(src, dst, tries=50):
        if Path(src).parent.name == "_staging":
            raise PermissionError("denied")
        real(src, dst, tries)

    with monkeypatch.context() as m:  # the new folder's move in refused: the old one put back
        m.setattr(gc, "_rename", refuse_move_in)
        with pytest.raises(PermissionError):
            run(data, out, *again)
    unchanged(logs=False)
    assert run(data, out, *again) == 0 and _snapshot(sess) != before


def test_an_interrupted_run_stops_for_recovery(stubbed, capsys):
    """A build an interrupted run left (OUT/_staging/<recording>) is never removed: the next run stops before
    anything is made and says how to recover. A version kept by --replace stops nothing."""
    data, out, scratch = stubbed
    kept = out / "_replaced" / "gfp_2026-02-24_20260101T000000"
    folder = out / "_staging" / "gfp_2026-02-24"
    for f in (kept, folder):
        f.mkdir(parents=True)
        (f / "keep.txt").write_text(f.name)
    assert run(data, out, "--copies", "base", "--device", "cpu", "--scratch", str(scratch)) == 1
    said = capsys.readouterr().out
    assert "interrupted run" in said and "recover by hand" in said and str(folder) in said
    assert str(out / "_replaced") in said
    assert (folder / "keep.txt").read_text() == folder.name and not (out / "gfp_2026-02-24").exists()
    assert not (out / "_failed").exists()
    (folder / "keep.txt").unlink()
    folder.rmdir()
    assert run(data, out, "--copies", "base", "--device", "cpu", "--scratch", str(scratch)) == 0
    assert (kept / "keep.txt").read_text() == kept.name


def test_the_original_must_register_and_the_choices(stubbed, monkeypatch, capsys, tmp_path):
    data, out, scratch = stubbed
    monkeypatch.setenv("STUB_FAIL_REGISTER", "orig")
    assert run(data, out, "--copies", "base", "--device", "cpu", "--scratch", str(scratch)) == 1
    rep = json.loads((out / "summary.json").read_text())["sessions"][0]
    assert "not registered" in rep["orig"]["error"] and rep["copies"] == []
    # what the failed step printed stays in the results, apart (nothing published), though the work folder is gone
    assert not (out / "gfp_2026-02-24" / "orig").exists() and not list(scratch.iterdir())
    assert "register" in (Path(rep["failed_logs"]) / "orig.log").read_text()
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
    # (into its own OUT: the built-in list's folder holds base, which this run does not make)
    assert run(data, out, "--spec", str(spec), "--copies", "slow", "--device", "cpu", "--replace") == 1
    assert "would lack it" in capsys.readouterr().out
    out = tmp_path / "own"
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
        assert run(data, out, "--copies", "base", "--replace", "--device", "cpu", "--scratch", str(scratch)) == 1
        info = _session_report(out)["copies"][0]
        assert info["error"].startswith(f"export failed (exit {code})") and info["trial_files"] == 1
    # a skipped trial and then an uncaught error on a later one: exit 1 as well, but not every trial-path is
    # accounted for
    monkeypatch.delenv("STUB_CRASH")
    monkeypatch.setenv("STUB_SKIP_TRIAL", "2")
    monkeypatch.setenv("STUB_DIES_AT_TRIAL", "4")
    assert run(data, out, "--copies", "base", "--replace", "--device", "cpu", "--scratch", str(scratch)) == 1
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
    assert run(data, out, "--copies", "base,sparse", "--replace", "--device", "cpu", "--scratch", str(scratch)) == 1
    rep = _session_report(out)
    base = rep["copies"][0]
    assert base["error"].startswith("inject failed (exit 1)") and len(base["seeds_tried"]) == 3
    assert "cannot be calibrated" in (Path(rep["failed_logs"]) / "base" / "copy.log").read_text()
    assert not list(scratch.iterdir())
    # another failure of the injection is not retried
    monkeypatch.delenv("STUB_UNCALIBRATED_SEEDS")
    monkeypatch.setenv("STUB_FAIL_COPY", "base")
    assert run(data, out, "--copies", "base,sparse", "--replace", "--device", "cpu", "--scratch", str(scratch)) == 1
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
    assert run(data, out, "--copies", "base", "--scratch", str(scratch), "--device", "cpu", "--replace") == 0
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
    assert not (out / "gfp_2026-02-24").exists()  # nothing published: the attempt's log apart
    logs = list((out / "_failed").iterdir())
    assert len(logs) == 1 and _names(logs[0]) == ["orig.log"]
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
    assert run(data, out, "--copies", "base", "--scratch", str(scratch), "--device", "cpu", "--replace") == 1
    orig = json.loads((out / "summary.json").read_text())["sessions"][0]["orig"]
    assert "the copies need about 7.5 GB" in orig["error"] and "5.0 GB free" in orig["error"]
    assert str(out) in orig["error"] and orig["out_free_gb"] == 5.0
    free.update(work=30e9, out=100e9)
    assert run(data, out, "--copies", "base", "--scratch", str(scratch), "--device", "cpu", "--replace") == 1
    orig = json.loads((out / "summary.json").read_text())["sessions"][0]["orig"]
    assert "the work needs about 35.0 GB" in orig["error"] and "30.0 GB free" in orig["error"]
    free.update(work=36e9, out=8e9)  # less than both together, enough for each
    assert run(data, out, "--copies", "base", "--scratch", str(scratch), "--device", "cpu", "--replace") == 0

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


def _snapshot(folder):
    """Every file's time and contents."""
    return {str(p.relative_to(folder)): (p.stat().st_mtime_ns, p.read_bytes()) for p in Path(folder).rglob("*")
            if p.is_file()}


def test_names_scratch_and_concurrent_builds(stubbed, monkeypatch, capsys, tmp_path):
    """Reserved names (a leading _) are refused for copies and recordings; a scratch that is OUT or lies in a
    recording's folder is refused (a replace would delete it with the folder); each run works in a folder of its
    own and removes only that; a build is claimed by making OUT/_staging/<recording>, and a recording published by
    another run during the build is not replaced without --replace."""
    data, out, scratch = stubbed
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"_hidden": {"rate_hz": 1.0}}))
    with pytest.raises(ValueError, match="cannot name a copy"):
        gc.read_spec(spec)
    raw = data / "gfp_2026-02-24" / "slap2" / "dynamic_data"
    assert gc.main([str(data), str(out), "--raw", f"_rec={raw}", "--copies", "base", "--device", "cpu"]) == 1
    assert "cannot start with _" in capsys.readouterr().out
    assert run(data, out, "--copies", "base", "--device", "cpu", "--scratch", str(scratch)) == 0
    sess = out / "gfp_2026-02-24"
    before = _snapshot(sess)
    for bad in (out, sess, sess / "work"):
        assert run(data, out, "--copies", "base", "--replace", "--device", "cpu", "--scratch", str(bad)) == 1
        assert "--scratch" in capsys.readouterr().out
    assert _snapshot(sess) == before
    import slap2_f0.io as sio

    assert {gc.STAGING, gc.BACKUP, gc.FAILED, gc.WORK} <= set(sio.UNPUBLISHED)  # the default scratch is skipped too
    # another run's work under the same scratch (its own folder) is left alone
    (scratch / "gfp_2026-02-24").mkdir(parents=True)
    (scratch / "gfp_2026-02-24" / "theirs.txt").write_text("another run")
    assert run(data, out, "--copies", "base", "--replace", "--device", "cpu", "--scratch", str(scratch)) == 0
    assert (scratch / "gfp_2026-02-24" / "theirs.txt").read_text() == "another run"
    assert sorted(p.name for p in scratch.iterdir()) == ["gfp_2026-02-24"]
    # the claim: another run holds OUT/_staging/<recording> (made after this run's first check)
    stg = out / "_staging" / "gfp_2026-02-24"
    stg.mkdir(parents=True)
    (stg / "theirs.txt").write_text("another build")
    real = gc.check_target
    def unclaimed_ok(out_, name, labels, replace, claimed=False):  # this run's first check passed before the claim
        return real(out_, name, labels, replace, claimed) if claimed else ""

    monkeypatch.setattr(gc, "check_target", unclaimed_ok)
    args = types.SimpleNamespace(keep_movie_trials="4,5", replace=True, max_trials=0, device="cpu", max_duration_s=0)
    rep = gc.run_session("gfp_2026-02-24", raw, out, scratch, {"base": gc.COPIES["base"]}, {"base": 1}, args, {})
    assert "another run is building" in rep["error"] and (stg / "theirs.txt").read_text() == "another build"
    monkeypatch.setattr(gc, "check_target", real)
    (stg / "theirs.txt").unlink()
    stg.rmdir()
    # published by another run while this one built (no --replace): not replaced
    shutil_rmtree = __import__("shutil").rmtree
    shutil_rmtree(sess)
    real_copy = gc.run_copy

    def copy_and_race(*a, **k):
        one = real_copy(*a, **k)
        sess.mkdir(exist_ok=True)
        (sess / "theirs.txt").write_text("published meanwhile")
        return one

    monkeypatch.setattr(gc, "run_copy", copy_and_race)
    assert run(data, out, "--copies", "base", "--device", "cpu", "--scratch", str(scratch)) == 1
    assert "nothing published" in _session_report(out)["error"] and "exists: give" in _session_report(out)["error"]
    assert sorted(p.name for p in sess.iterdir()) == ["theirs.txt"] and not stg.exists()
    monkeypatch.setattr(gc, "run_copy", real_copy)
    (sess / "theirs.txt").unlink()
    sess.rmdir()
    # a loader copy written into the published folder during a --replace: the replace stops, the folder stays
    assert run(data, out, "--copies", "base", "--device", "cpu", "--scratch", str(scratch)) == 0

    def copy_and_parity(*a, **k):
        one = real_copy(*a, **k)
        (sess / "base_loader").mkdir(exist_ok=True)
        (sess / "base_loader" / "loader.json").write_text("{}")
        return one

    monkeypatch.setattr(gc, "run_copy", copy_and_parity)
    assert run(data, out, "--copies", "base", "--replace", "--device", "cpu", "--scratch", str(scratch)) == 1
    assert "base_loader" in _session_report(out)["error"] and (sess / "base_loader" / "loader.json").is_file()
    assert (sess / "base" / "copy.json").is_file() and not stg.exists()
    monkeypatch.setattr(gc, "run_copy", real_copy)
    # a scratch that cannot be made: the claim is given back
    blocked = tmp_path / "blocked"
    blocked.write_text("a file")
    with pytest.raises(OSError):
        run(data, out / "other", "--copies", "base", "--device", "cpu", "--scratch", str(blocked))
    assert not (out / "other" / "_staging" / "gfp_2026-02-24").exists()
