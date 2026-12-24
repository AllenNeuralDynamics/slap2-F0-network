"""code/qc_inject.py (code/run --mode qc_inject) on fake recordings, with stubs in place of GIAnT-Python's commands
and of the vendored recipe scripts: each original is made once from its chosen trials and registered with online
compensation, a set a design needs is made first, the sets of recordings with activity get the original's SILo
plan, every copy is registered and compared, and failures are reported per set."""
import json
import shlex
import shutil
import sys
import textwrap
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/, for qc_inject.py
import qc_inject as qi  # noqa: E402

TOOLS = textwrap.dedent('''
    """Stands in for `python -m giant_python.cli ...` ("giant") and `python -m giant_python.simulation.injection
    ...` ("injection"): each command writes the files the real one would."""
    import json, os, re, sys
    from pathlib import Path
    tool, cmd, a = sys.argv[1], sys.argv[2], sys.argv[3:]

    if tool == "giant" and cmd == "trial-table":
        raw, out = Path(a[0]), Path(a[2])
        assert a[1] == "--save-dir"
        refs = [f for f in raw.rglob("*-REFERENCE.tif") if f.parent != raw]  # in a real folder below, searched
        assert refs and all(not f.parent.is_symlink() for f in refs), refs
        trials = sorted({int(m.group(1)) for f in raw.iterdir() for m in [re.search(r"TRIAL(\\d+)", f.name)] if m})
        out.mkdir(parents=True, exist_ok=True)
        (out / "trial_table.h5").write_text(json.dumps({"datadr": str(raw), "trials": trials}))
    elif tool == "giant" and cmd == "register":
        table = Path(a[0])
        assert a[1:] == ["--compensate-online", "--device", "cpu"]
        if os.environ.get("STUB_FAIL_REGISTER") == table.parent.name:
            sys.exit(4)
        moco = table.parent / "motion_correction"
        moco.mkdir(exist_ok=True)
        for t in range(1, 6):
            for k in (1, 2):
                for tail in ("_ALIGNMENTDATA.h5", "_REGISTERED_DOWNSAMPLED-80Hz.h5", "_REGSTATS-80Hz.h5"):
                    (moco / f"E1T{t}DMD{k}{tail}").write_bytes(b"x")
    elif tool == "giant" and cmd in ("silo-localize", "silo-plan"):
        assert os.environ["OMP_NUM_THREADS"] == "1"
        work = Path(a[a.index("--work-dir") + 1])
        assert a[a.index("--activity-channel") + 1] == ("2" if "wisc_orig" in work.parts else "1")
        if cmd == "silo-plan":
            assert (work / "localized").is_file()
            (work / "plan").mkdir(parents=True)
            for p in (1, 2):
                (work / "plan" / f"path{p}.h5").write_text("plan")
        else:
            work.mkdir(parents=True)
            (work / "localized").write_text("x")
    elif tool == "injection" and cmd == "inject":
        table, out = Path(a[0]), Path(a[1])
        assert (table.parent / "motion_correction").is_dir()  # the original, registered
        (out / "raw").mkdir(parents=True)
        (out / "raw" / "rec.dat").write_bytes(b"x")
        (out / "trial_table.h5").write_text("copy")
        (out / "injection_truth.h5").write_text(json.dumps({"args": a[2:]}))
    elif tool == "injection" and cmd == "compare":
        if os.environ.get("STUB_FAIL_COMPARE") == Path(a[0]).name:
            sys.exit(6)
        truth = Path(a[0], "injection_truth.h5")
        where = json.loads(truth.read_text()).get("alignment_dir")
        assert where is None or Path(where).is_dir(), where  # compare reopens the original's alignment files
        truth.write_text(json.dumps(dict(json.loads(truth.read_text()), compared=True)))
    else:
        sys.exit(f"unexpected command {tool} {cmd}")
''')

SCRIPT = textwrap.dedent('''
    """Stands in for a vendored recipe script (its own file name says which)."""
    import json, os, sys
    from pathlib import Path
    me = Path(__file__).stem
    if os.environ.get("STUB_FAIL_SCRIPT") == me:
        sys.exit(5)

    def copy(out, what):
        out = Path(out)
        assert Path(os.environ["QC_ORIG_TABLE"]).is_file()
        (out / "raw").mkdir(parents=True, exist_ok=True)
        (out / "raw" / "rec.dat").write_bytes(b"x")
        (out / "trial_table.h5").write_text("copy")
        (out / "injection_truth.h5").write_text(json.dumps({"by": me, **what}))

    if me.startswith("design_"):
        assert json.loads(Path(os.environ["QC_TRUTH0"]).read_text())["compared"]  # the gfp_inj60 copy, finished
        assert os.environ.get("N_RESTARTS") == ("10" if me == "design_pairs_847983" else None)  # the local setting
        args = sys.argv[1:]
        if me == "design_coact_847983":  # MODE OUT SEED ROT
            assert args[0] == "gfp" and len(args) == 4, args
            args = args[1:]
        out = Path(args[0])
        out.mkdir(parents=True)
        (out / "design.json").write_text("{}")
        (out / "sources.csv").write_text("path,source")
        (out / "design_args.json").write_text(json.dumps(args[1:]))
    elif me == "coact_truth":  # SET_DIR: the joint-event table of the injected copy
        out = Path(sys.argv[1])
        assert json.loads((out / "injection_truth.h5").read_text())["by"] == "inject_coact_847983"
        (out / "joint_events.csv").write_text("path,source,event")
    elif me == "xset_inject":
        name, sets = sys.argv[1], Path(os.environ["QC_SETS"])
        orig = (sets / f"{name}_orig").resolve()  # as the vendored script: the truth keeps this path
        assert (orig / "silo" / "work" / "plan" / "path1.h5").is_file()
        os.environ["QC_ORIG_TABLE"] = str(orig / "trial_table.h5")
        copy(sets / name, {"name": name, "alignment_dir": str(orig / "motion_correction")})
        (sets / name / "sources.csv").write_text("path,source")
    elif len(sys.argv) == 3:  # inject_<design>.py DESIGN OUT
        assert (Path(sys.argv[1]) / "design.json").is_file()
        copy(sys.argv[2], {"design": sys.argv[1]})
        (Path(sys.argv[2]) / "design.json").write_text("{\\"copied\\": 1}")  # the script's own copy
    else:  # inject_<name>.py OUT
        copy(sys.argv[1], {})
''')


def _session(data, name, trials):
    dyn = data / name / "slap2" / "dynamic_data"
    (dyn / "reference_stack").mkdir(parents=True)
    (dyn / "reference_stack" / "ref_DMD1-REFERENCE.tif").write_bytes(b"r")
    for t in trials:
        for k in (1, 2):
            (dyn / f"activity_DMD{k}-TRIAL{t:06d}.dat").write_bytes(b"d")
    for k in (1, 2):
        (dyn / f"activity_DMD{k}.meta").write_text("m")
    return dyn


@pytest.fixture
def stubbed(tmp_path, monkeypatch):
    """Fake 847983 and 780125 recordings under data/; stubs for the tools and the recipe scripts."""
    data = tmp_path / "data"
    _session(data, qi.GFP, range(1, 8))
    _session(data, qi.R780, list(range(2, 12)) + list(range(20, 25)))
    tools = tmp_path / "tools.py"
    tools.write_text(TOOLS)
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    names = {s[0] for r in qi.RECIPES.values() for s in r.get("steps", [])} | {"xset_inject.py"}
    for n in names:
        (scripts / n).write_text(SCRIPT)
    monkeypatch.setattr(qi, "GIANT", [sys.executable, str(tools), "giant"])
    monkeypatch.setattr(qi, "INJECTION", [sys.executable, str(tools), "injection"])
    monkeypatch.setattr(qi, "SCRIPTS", scripts)
    monkeypatch.setattr(qi, "SILO_MODULES", ())  # giant silo is stubbed: no need for its lazily imported modules
    monkeypatch.setenv("GIANT_PYTHON_REF", "fc1d72e")
    monkeypatch.setenv("GIANT_PYTHON_COMMIT", "fc1d72e" + "0" * 33)
    return data, tmp_path / "results" / "qc_inject"


def _names(folder):
    return sorted(p.name for p in Path(folder).iterdir())


def test_pick_trials(tmp_path):
    raw = _session(tmp_path / "data", "rec", list(range(2, 12)) + list(range(20, 25)))
    assert qi.pick_trials(raw, tmp_path / "first", first=5) == [2, 3, 4, 5, 6]
    files = _names(tmp_path / "first")
    assert [f for f in files if f.endswith(".dat")] == [f"activity_DMD{k}-TRIAL{t:06d}.dat"
                                                        for k in (1, 2) for t in (2, 3, 4, 5, 6)]
    assert "activity_DMD1.meta" in files and (tmp_path / "first" / "reference_stack").is_dir()
    assert not (tmp_path / "first" / "reference_stack").is_symlink()  # a real folder: the table's search enters it
    assert qi.pick_trials(raw, tmp_path / "named", numbers=[24, 20, 21]) == [20, 21, 24]
    with pytest.raises(ValueError, match=r"no trial\(s\) \[1\]"):
        qi.pick_trials(raw, tmp_path / "bad", numbers=[1, 2])


def test_order_puts_a_needed_set_first():
    assert qi.order_of(["gfp_dim", "gfp_sync"]) == ["gfp_inj60", "gfp_dim", "gfp_sync"]
    assert qi.order_of(["gfp_inj60", "gfp_pairs", "gfp_dim"]) == ["gfp_inj60", "gfp_pairs", "gfp_dim"]


def test_sets_and_originals(stubbed):
    data, out = stubbed
    # gfp_inj60 named last: made first all the same (gfp_pairs' design reads it), and kept (named)
    rc = qi.main([str(data), str(out), "--recipes", "gfp_pairs,gfp_sync,inj5,inj5b,gfp_inj60", "--device", "cpu"])
    assert rc == 0
    assert _names(out) == ["gfp_inj60", "gfp_orig", "gfp_pairs", "gfp_sync", "inj5", "inj5_orig", "inj5b",
                           "inj5b_orig", "stage_asset.json", "summary.json"]
    for s in ("gfp_inj60", "gfp_pairs", "gfp_sync", "inj5", "inj5b"):
        rep = json.loads((out / s / "recipe.json").read_text())
        assert "error" not in rep and rep["registered_trial_paths"] == 10 and rep["statistics_files"] == 10
        assert [x["step"] for x in rep["steps"]][-2:] == ["register", "compare"]
        assert json.loads((out / s / "injection_truth.h5").read_text())["compared"]
        assert (out / s / "raw" / "rec.dat").is_file()
    # the design's files beside the copy, the injection's own copy kept
    assert (out / "gfp_pairs" / "sources.csv").is_file()
    assert json.loads((out / "gfp_pairs" / "design.json").read_text()) == {"copied": 1}
    sync = json.loads((out / "gfp_sync" / "injection_truth.h5").read_text())["args"]
    assert sync[sync.index("--sync-share") + 1] == "0.5" and sync[sync.index("--seed") + 1] == "20261138"
    # originals: their chosen trials, a table and registration each (no SILo work, no raw links)
    origs = json.loads((out / "summary.json").read_text())["originals"]
    assert origs["gfp_orig"]["trial_numbers"] == [1, 2, 3, 4, 5]
    assert origs["inj5_orig"]["trial_numbers"] == [2, 3, 4, 5, 6]
    assert origs["inj5b_orig"]["trial_numbers"] == [20, 21, 22, 23, 24]
    assert [x["step"] for x in origs["inj5_orig"]["steps"]] == ["trial_table", "register", "silo_localize",
                                                                "silo_plan"]
    assert [x["step"] for x in origs["gfp_orig"]["steps"]] == ["trial_table", "register"]
    for o in ("gfp_orig", "inj5_orig", "inj5b_orig"):
        assert _names(out / o) == ["motion_correction", "original.json", "original.log", "trial_table.h5"]
        assert not (out / o).is_symlink()
    record = json.loads((out / "stage_asset.json").read_text())
    assert record["kind"] == "qc_inject" and record["sets"] == ["gfp_inj60", "gfp_pairs", "gfp_sync", "inj5",
                                                                "inj5b"]
    assert record["giant_python_commit"].startswith("fc1d72e") and record["online_compensation"]


def test_coact_sets_without_the_set_their_design_needs(stubbed):
    """The co-active sets: gfp_inj60 is made first for their design, then pruned (it is not named, so not part of
    the asset); each set gets its design's seed and rotation and its joint-event table."""
    data, out = stubbed
    rc = qi.main([str(data), str(out), "--recipes", "gfp_coact,gfp_coact2", "--device", "cpu"])
    assert rc == 0
    assert _names(out) == ["gfp_coact", "gfp_coact2", "gfp_inj60", "gfp_orig", "stage_asset.json", "summary.json"]
    assert _names(out / "gfp_inj60") == ["build.log", "recipe.json"]
    helper = json.loads((out / "gfp_inj60" / "recipe.json").read_text())
    assert "error" not in helper and "gfp_coact, gfp_coact2" in helper["pruned"]
    for s, args in (("gfp_coact", ["847991", "0"]), ("gfp_coact2", ["847992", "1"])):
        rep = json.loads((out / s / "recipe.json").read_text())
        assert "error" not in rep
        assert [x["step"] for x in rep["steps"]] == ["design_coact_847983", "inject_coact_847983", "coact_truth",
                                                    "register", "compare"]
        assert json.loads((out / s / "design_args.json").read_text()) == args
        assert (out / s / "joint_events.csv").is_file() and (out / s / "raw" / "rec.dat").is_file()
        assert (out / s / "sources.csv").is_file() and rep["registered_trial_paths"] == 10
    assert json.loads((out / "stage_asset.json").read_text())["sets"] == ["gfp_coact", "gfp_coact2"]
    assert json.loads((out / "summary.json").read_text())["sets"]["gfp_inj60"]["pruned"]


def test_failures_are_per_set(stubbed, monkeypatch):
    data, out = stubbed
    monkeypatch.setenv("STUB_FAIL_SCRIPT", "inject_gfp")  # gfp_inj60 fails: the designs that need it are not made
    rc = qi.main([str(data), str(out), "--recipes", "gfp_dim,gfp_sync", "--device", "cpu"])
    assert rc == 1
    sets = json.loads((out / "summary.json").read_text())["sets"]
    assert "inject_gfp failed (exit 5)" in sets["gfp_inj60"]["error"]
    assert sets["gfp_dim"]["error"] == "needs gfp_inj60, which was not made"
    assert "error" not in sets["gfp_sync"]
    # failed sets keep their report and log only: nothing there for predict_registered to find
    for s in ("gfp_inj60", "gfp_dim"):
        assert set(_names(out / s)) <= {"build.log", "recipe.json"} and "recipe.json" in _names(out / s)
    assert json.loads((out / "stage_asset.json").read_text())["sets"] == ["gfp_sync"]


def test_set_failing_after_its_registration_is_pruned(stubbed, monkeypatch):
    data, out = stubbed
    monkeypatch.setenv("STUB_FAIL_COMPARE", "gfp_sync")  # registered, then compare fails
    assert qi.main([str(data), str(out), "--recipes", "gfp_sync,gfp_footprints", "--device", "cpu"]) == 1
    rep = json.loads((out / "gfp_sync" / "recipe.json").read_text())
    assert rep["error"].startswith("injection compare failed") and [x["step"] for x in rep["steps"]][-1] == "compare"
    assert _names(out / "gfp_sync") == ["build.log", "recipe.json"]  # no table or alignment files left behind
    assert (out / "gfp_footprints" / "trial_table.h5").is_file()


def test_failed_original_skips_its_sets(stubbed, monkeypatch):
    data, out = stubbed
    monkeypatch.setenv("STUB_FAIL_REGISTER", "inj5_orig")
    rc = qi.main([str(data), str(out), "--recipes", "inj5,gfp_sync", "--device", "cpu"])
    assert rc == 1
    summary = json.loads((out / "summary.json").read_text())
    assert summary["sets"]["inj5"]["error"].startswith("original inj5_orig: register failed (exit 4)")
    assert "see inj5_orig/original.log" in summary["sets"]["inj5"]["error"]
    assert "error" not in summary["sets"]["gfp_sync"]
    # the failed original's log is where its error points; its table and registration are not published
    assert _names(out / "inj5_orig") == ["original.json", "original.log"]
    assert "register" in (out / "inj5_orig" / "original.log").read_text()
    assert (out / "gfp_orig" / "trial_table.h5").is_file()
    assert json.loads((out / "stage_asset.json").read_text())["originals"] == ["gfp_orig"]


def test_rerun_replaces_an_earlier_run(stubbed, monkeypatch):
    data, out = stubbed
    monkeypatch.setenv("STUB_FAIL_REGISTER", "inj5_orig")
    assert qi.main([str(data), str(out), "--recipes", "inj5", "--device", "cpu"]) == 1  # leaves inj5_orig's log
    monkeypatch.delenv("STUB_FAIL_REGISTER")
    for _ in range(2):  # then a whole run, made again into the same folder
        assert qi.main([str(data), str(out), "--recipes", "inj5", "--device", "cpu"]) == 0
        assert _names(out / "inj5_orig") == ["motion_correction", "original.json", "original.log", "trial_table.h5"]
        assert "error" not in json.loads((out / "inj5" / "recipe.json").read_text())
    # a failed rerun leaves nothing of the earlier complete set to be taken for this run's
    monkeypatch.setenv("STUB_FAIL_REGISTER", "inj5_orig")
    assert qi.main([str(data), str(out), "--recipes", "inj5", "--device", "cpu"]) == 1
    assert _names(out / "inj5") == ["recipe.json"]
    assert json.loads((out / "inj5" / "recipe.json").read_text())["error"].startswith("original inj5_orig")
    assert _names(out / "inj5_orig") == ["original.json", "original.log"]


def test_something_else_in_an_originals_place(stubbed):
    data, out = stubbed
    assert qi.main([str(data), str(out), "--recipes", "inj5,gfp_sync", "--device", "cpu"]) == 0
    shutil.rmtree(out / "inj5_orig")
    (out / "inj5_orig").mkdir()
    (out / "inj5_orig" / "notes.txt").write_text("not an original")
    # refused before anything is made or deleted: the earlier sets, the earlier gfp_orig (replaceable, but checked
    # together with inj5_orig's place) and the folder are kept
    assert qi.main([str(data), str(out), "--recipes", "gfp_sync,inj5", "--device", "cpu"]) == 2
    assert (out / "inj5_orig" / "notes.txt").is_file() and (out / "inj5" / "recipe.json").is_file()
    assert (out / "gfp_orig" / "trial_table.h5").is_file() and (out / "gfp_sync" / "recipe.json").is_file()


def test_session_not_attached_and_unknown_set(stubbed):
    data, out = stubbed
    assert qi.main([str(data), str(out), "--recipes", "gfp_sync,nope"]) == 2
    rc = qi.main([str(data), str(out), "--recipes", "i885", "--device", "cpu"])
    assert rc == 1
    err = json.loads((out / "summary.json").read_text())["sets"]["i885"]["error"]
    assert err == f"original i885_orig: session {qi.R885} is not attached under {data}"
    (data / qi.WISC / "ref_stacks").mkdir(parents=True)  # a session without its raw folder is not attached
    assert qi.main([str(data), str(out), "--recipes", "wisc", "--device", "cpu"]) == 1
    err = json.loads((out / "summary.json").read_text())["sets"]["wisc"]["error"]
    assert err == f"original wisc_orig: session {qi.WISC}/raw_dat is not attached under {data}"


def _wisc(data):
    """Another lab's layout (WISC_TEST_REC): raw_dat/ with one -CYCLE- acquisition per path, ref_stacks/ beside it."""
    rec = data / qi.WISC
    (rec / "raw_dat").mkdir(parents=True)
    (rec / "ref_stacks").mkdir()
    for k in (1, 2):
        for c in ("000000", "001740"):
            (rec / "raw_dat" / f"acq_DMD{k}-CYCLE-{c}.dat").write_bytes(b"d")
        (rec / "raw_dat" / f"acq_DMD{k}.meta").write_text("m")
        (rec / "ref_stacks" / f"refstack_DMD{k}-REFERENCE.tif").write_bytes(b"r")
        (rec / "ref_stacks" / f"refstack_DMD{k}.meta").write_text("m")
    return rec


def test_with_references_links_the_reference_stacks_below_the_raw_files(tmp_path):
    rec = _wisc(tmp_path)
    dest = tmp_path / "linked"
    assert qi.with_references(rec / "raw_dat", rec / "ref_stacks", dest) == 4
    assert _names(dest) == ["acq_DMD1-CYCLE-000000.dat", "acq_DMD1-CYCLE-001740.dat", "acq_DMD1.meta",
                            "acq_DMD2-CYCLE-000000.dat", "acq_DMD2-CYCLE-001740.dat", "acq_DMD2.meta", "ref_stacks"]
    refs = dest / "ref_stacks"
    assert refs.is_dir() and not refs.is_symlink()  # a real folder: the builder's search does not enter links
    assert _names(refs) == ["refstack_DMD1-REFERENCE.tif", "refstack_DMD1.meta", "refstack_DMD2-REFERENCE.tif",
                            "refstack_DMD2.meta"]
    assert (refs / "refstack_DMD2-REFERENCE.tif").read_bytes() == b"r"
    with pytest.raises(FileNotFoundError):
        qi.with_references(rec / "raw_dat", rec / "nope", tmp_path / "other")


def test_data_without_the_aind_layout(stubbed, monkeypatch):
    """wisc: the trial table of WISC_TEST_REC built from a folder holding raw_dat's files and its reference stacks,
    its first five trials kept from a slimmed link folder; the plan in channel 2 (the stub checks it)."""
    data, out = stubbed
    rec = _wisc(data)
    before = sorted(str(f.relative_to(rec)) for f in rec.rglob("*"))
    picked = []

    def fake_slim(full, n, raw, dest):  # the real one reads the table and the chunks' headers
        assert Path(raw).name == "wisc_orig_all" and n == 5
        assert json.loads(Path(full).read_text())["datadr"] == str(raw)  # built from the linked folder
        for f in Path(raw).rglob("*"):
            to = Path(dest) / f.relative_to(raw)
            if f.is_dir():
                to.mkdir(parents=True, exist_ok=True)
            elif not (f.suffix == ".dat" and "CYCLE-000000" not in f.name):
                to.parent.mkdir(parents=True, exist_ok=True)
                to.write_bytes(f.read_bytes())
        return 2, 4

    def fake_select(full, n, dest, data_dir=None):
        picked.append((Path(full).parent.name, n))
        assert Path(data_dir).name == "wisc_orig_raw"
        assert sorted(f.name for f in Path(data_dir).glob("*.dat")) == [f"acq_DMD{k}-CYCLE-000000.dat" for k in (1, 2)]
        assert (Path(data_dir) / "ref_stacks" / "refstack_DMD1-REFERENCE.tif").is_file()
        Path(dest).mkdir(parents=True, exist_ok=True)
        (Path(dest) / "trial_table.h5").write_text(json.dumps({"datadr": str(data_dir), "trials": list(range(1, n + 1))}))
        return n

    monkeypatch.setattr(qi, "select_columns", fake_select)
    monkeypatch.setattr(qi, "slim_chunks", fake_slim)
    assert qi.main([str(data), str(out), "--recipes", "wisc", "--device", "cpu"]) == 0
    assert picked == [("wisc_orig_full", 5)]
    orig = json.loads((out / "summary.json").read_text())["originals"]["wisc_orig"]
    assert orig["reference_files"] == 4 and orig["channel"] == 2
    assert orig["trial_numbers"] == [1, 2, 3, 4, 5] and orig["chunks"] == {"kept": 2, "of": 4}
    assert [x["step"] for x in orig["steps"]] == ["trial_table", "register", "silo_localize", "silo_plan"]
    assert "error" not in json.loads((out / "wisc" / "recipe.json").read_text())
    assert json.loads((out / "stage_asset.json").read_text())["sets"] == ["wisc"]
    assert (out / "wisc_orig" / "original.json").is_file() and not (out / "_work").exists()
    assert sorted(str(f.relative_to(rec)) for f in rec.rglob("*")) == before  # the session only read


def test_run_script_passes_the_mode_its_arguments():
    """code/run's qc_inject command, continuation lines joined as bash joins them: DATA, OUT and --recipes only."""
    text = (Path(__file__).resolve().parents[1] / "run").read_text()
    assert "|qc_recipes|" in text  # a parameter code/run takes
    # the last branch of that name is the command's (the first sets giant_python_ref's default)
    block = text.rsplit('elif [[ "$mode" == "qc_inject" ]]; then', 1)[1].split('status="${PIPESTATUS[0]}"', 1)[0]
    command = block.replace("\\\n", " ").split("2>&1", 1)[0]
    words = shlex.split(" ".join(line for line in command.splitlines() if not line.strip().startswith("#")))
    assert words == ["PYTHONPATH=$pypath", "python3", "-u", "$CODE/qc_inject.py", "$DATA", "$RESULTS/qc_inject",
                     "--recipes", "$qc_recipes"]


@pytest.mark.parametrize("script", ["design_dim_847983", "design_pairs_847983", "design_coact_847983",
                                    "xset_inject"])
def test_brightness_near_the_edge(script, monkeypatch, tmp_path):
    """The recipes' brightness under a footprint: patches running over any edge of the image are clipped (they
    failed or wrapped), and inside the image the value is the footprint-weighted mean as before."""
    pytest.importorskip("giant_python")
    import importlib
    import numpy as np

    monkeypatch.setenv("QC_TRUTH0", str(tmp_path / "truth.h5"))  # read at import, not used here
    monkeypatch.setenv("QC_SETS", str(tmp_path))
    monkeypatch.syspath_prepend(str(qi.SCRIPTS))
    mod = importlib.import_module(script)
    img = np.arange(40 * 50, dtype=float).reshape(40, 50)
    inside = mod.brightness(img, np.array([20.3, 25.6]))
    fp = mod.inj.GaussianFootprint(1.33, 4.0)
    patch, (r0, c0) = mod.inj.footprint_patch(fp, np.array([20.3, 25.6]), 6)
    assert inside == pytest.approx(float(np.sum(patch * img[r0:r0 + 13, c0:c0 + 13]) / patch.sum()))
    for pos in ([2.2, 3.4], [37.6, 47.9], [1.0, 48.5], [38.7, 0.4]):  # within 6 px of the corners
        b = mod.brightness(img, np.array(pos))
        assert np.isfinite(b) and img.min() <= b <= img.max()


def test_recording_without_trial_files(stubbed, monkeypatch):
    """885233 is one long trial in -CYCLE- chunks: the session's own trial table, its first five trials kept."""
    data, out = stubbed
    dyn = data / qi.R885 / "slap2" / "dynamic_data"
    dyn.mkdir(parents=True)
    for k in (1, 2):
        for c in ("000000", "318000"):
            (dyn / f"acquisition_DMD{k}-TRIAL000001-CYCLE-{c}.dat").write_bytes(b"d")
        (dyn / f"acquisition_DMD{k}.meta").write_text("m")
    (dyn / "reference_stack").mkdir()
    (dyn / "reference_stack" / "ref_DMD1-REFERENCE.tif").write_bytes(b"r")
    assert not qi.has_trial_files(dyn) and qi.has_trial_files(data / qi.R780 / "slap2" / "dynamic_data")
    picked = []

    def fake_select(full, n, dest, data_dir=None):
        picked.append((Path(full).parent.name, n))
        assert Path(full).is_file()  # the whole session's table, built from the session folder itself
        assert json.loads(Path(full).read_text())["datadr"] == str(dyn)
        # the original reads the link folder that holds only the chunks its trials need
        assert Path(data_dir).name == "i885_orig_raw"
        assert sorted(f.name for f in Path(data_dir).glob("*.dat")) == [
            f"acquisition_DMD{k}-TRIAL000001-CYCLE-000000.dat" for k in (1, 2)]
        assert (Path(data_dir) / "acquisition_DMD1.meta").is_file()
        assert (Path(data_dir) / "reference_stack" / "ref_DMD1-REFERENCE.tif").is_file()
        Path(dest).mkdir(parents=True, exist_ok=True)
        (Path(dest) / "trial_table.h5").write_text(json.dumps({"datadr": str(data_dir), "trials": list(range(1, n + 1))}))
        return n

    def fake_slim(full, n, raw, dest):  # the real one reads the table and the chunks' headers
        assert Path(raw) == dyn and n == 5
        for f in Path(raw).rglob("*"):
            to = Path(dest) / f.relative_to(raw)
            if f.is_dir():
                to.mkdir(parents=True, exist_ok=True)
            elif not (f.suffix == ".dat" and "CYCLE-000000" not in f.name):
                to.parent.mkdir(parents=True, exist_ok=True)
                to.write_bytes(f.read_bytes())
        return 2, 4

    monkeypatch.setattr(qi, "select_columns", fake_select)
    monkeypatch.setattr(qi, "slim_chunks", fake_slim)
    assert qi.main([str(data), str(out), "--recipes", "i885", "--device", "cpu"]) == 0
    assert picked == [("i885_orig_full", 5)]
    orig = json.loads((out / "summary.json").read_text())["originals"]["i885_orig"]
    assert orig["trial_numbers"] == [1, 2, 3, 4, 5] and "trials_from" in orig
    assert orig["chunks"] == {"kept": 2, "of": 4}
    assert [x["step"] for x in orig["steps"]] == ["trial_table", "register", "silo_localize", "silo_plan"]
    assert "error" not in json.loads((out / "i885" / "recipe.json").read_text())
    assert json.loads((out / "stage_asset.json").read_text())["sets"] == ["i885"]


def test_no_asset_marker_when_nothing_was_made(stubbed):
    data, out = stubbed
    out.mkdir(parents=True)
    (out / "stage_asset.json").write_text("{}")  # an earlier run's
    assert qi.main([str(data), str(out), "--recipes", "i885", "--device", "cpu"]) == 1  # 885233 not attached
    assert not (out / "stage_asset.json").exists() and (out / "summary.json").is_file()


def _small_table(path, n, datadr):
    """A trial table of n trials on two paths (GIAnT-Python's own writer)."""
    import numpy as np
    from giant_python.io.hdf5 import save_struct_h5

    names = np.array([[f"acq_DMD{d}-TRIAL000001-CYCLE-{t:06d}.dat" for t in range(n)] for d in (1, 2)], dtype=object)
    save_struct_h5(path, {
        "datadr": str(datadr), "savedr": str(Path(path).parent), "filename": names,
        "true_trial_ix": np.arange(1, n + 1, dtype=float), "epoch": np.ones(n),
        "slap2_info": {"first_line": np.array([[1.0 + 1000 * t for t in range(n)]] * 2),
                       "last_line": np.array([[1000.0 * (t + 1) for t in range(n)]] * 2)}})


def test_select_columns_keeps_the_first_trials(tmp_path):
    """select_columns on a real (small) trial table: the first trials' files and lines, datadr unchanged, the
    destination made; a request beyond the table keeps every trial; a table without trials is an error."""
    pytest.importorskip("giant_python")
    import numpy as np
    from giant_python.io.hdf5 import load_struct_h5

    raw = tmp_path / "dynamic_data"
    full = tmp_path / "full" / "trial_table.h5"
    full.parent.mkdir()
    _small_table(full, 7, raw)
    dest = tmp_path / "new" / "orig"  # does not exist yet
    assert qi.select_columns(full, 5, dest) == 5
    t = load_struct_h5(dest / "trial_table.h5")
    names = np.atleast_2d(np.asarray(t["filename"], dtype=object))
    assert names.shape == (2, 5) and str(names[0, 4]) == "acq_DMD1-TRIAL000001-CYCLE-000004.dat"
    first = np.asarray(t["slap2_info"]["first_line"]).reshape(2, 5)
    last = np.asarray(t["slap2_info"]["last_line"]).reshape(2, 5)
    assert first[0].tolist() == [1.0, 1001.0, 2001.0, 3001.0, 4001.0] and last[1, -1] == 5000.0
    assert Path(str(t["datadr"])) == raw.absolute() and Path(str(t["savedr"])) == dest.absolute()
    assert qi.select_columns(full, 20, tmp_path / "all") == 7  # more than there are: every trial
    with pytest.raises(ValueError, match="no trials"):
        qi.select_columns(full, 0, tmp_path / "none")


def test_silo_modules_checked_before_any_registration(stubbed, monkeypatch):
    """Sets that need the original's SILo plan stop at once when giant silo's lazily imported modules are missing."""
    data, out = stubbed
    monkeypatch.setattr(qi, "SILO_MODULES", ("json", "no_such_module_for_qc_inject"))
    assert qi.missing_modules(qi.SILO_MODULES) == ["no_such_module_for_qc_inject"]
    out.mkdir(parents=True)
    (out / "stage_asset.json").write_text("{}")  # an earlier run's marker
    assert qi.main([str(data), str(out), "--recipes", "inj5", "--device", "cpu"]) == 2
    assert not (out / "_work").exists() and not (out / "inj5").exists()  # nothing registered or made
    assert not (out / "stage_asset.json").exists()  # and the earlier marker does not stand for this run
    # sets without a plan (the GFP family) do not need them
    assert qi.main([str(data), str(out), "--recipes", "gfp_sync", "--device", "cpu"]) == 0


def test_a_module_found_but_failing_to_load_counts_as_missing(tmp_path, monkeypatch):
    """find_spec would find it; importing it fails (as a native extension that does not load)."""
    pkg = tmp_path / "qc_inject_broken_module"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("raise ImportError('libsomething.so: cannot open shared object file')")
    monkeypatch.syspath_prepend(str(tmp_path))
    assert qi.missing_modules(["json", "qc_inject_broken_module"]) == ["qc_inject_broken_module"]


class _Chunk:
    def __init__(self, name, cycles, lines_per_cycle=5):
        self.datFileName, self.numCycles, self.header = f"/raw/{name}", cycles, {"linesPerCycle": lines_per_cycle}


def test_chunks_needed_covers_the_lines_and_one_more():
    """Chunks of 10 cycles x 5 lines: lines 1-60 need chunks 0 and 1 (lines 1-100), and chunk 2 as margin; a
    path whose lines run past the last chunk keeps every chunk."""
    rec = {"p1": [_Chunk(f"a_DMD1-TRIAL000001-CYCLE-{c:06d}.dat", 10) for c in (0, 10, 20, 30)],
           "p2": [_Chunk(f"a_DMD2-TRIAL000001-CYCLE-{c:06d}.dat", 10) for c in (0, 10)]}
    opener = lambda path: type("R", (), {"hDataFiles": rec["p1" if "DMD1" in str(path) else "p2"]})()
    keep = qi.chunks_needed(Path("/raw"), {0: "a_DMD1-TRIAL000001-CYCLE-000000.dat",
                                           1: "a_DMD2-TRIAL000001-CYCLE-000000.dat"}, {0: 60, 1: 500}, opener)
    assert sorted(keep) == ["a_DMD1-TRIAL000001-CYCLE-000000.dat", "a_DMD1-TRIAL000001-CYCLE-000010.dat",
                            "a_DMD1-TRIAL000001-CYCLE-000020.dat",
                            "a_DMD2-TRIAL000001-CYCLE-000000.dat", "a_DMD2-TRIAL000001-CYCLE-000010.dat"]
    # exactly at a chunk's end: that chunk and one more
    keep = qi.chunks_needed(Path("/raw"), {0: "a_DMD1-TRIAL000001-CYCLE-000000.dat"}, {0: 50}, opener)
    assert sorted(keep) == ["a_DMD1-TRIAL000001-CYCLE-000000.dat", "a_DMD1-TRIAL000001-CYCLE-000010.dat"]


def test_slim_chunks_groups_every_recording_the_trials_read(tmp_path, monkeypatch):
    """Trials 1-3 from one acquisition and 4-5 from another on path 1: both get their chunks, each up to its own
    trials' last line; the link folder holds the kept chunks and the non-chunk files only."""
    pytest.importorskip("giant_python")
    import numpy as np
    from giant_python.io.hdf5 import save_struct_h5

    raw = tmp_path / "dynamic_data"
    (raw / "reference_stack").mkdir(parents=True)
    (raw / "reference_stack" / "ref_DMD1-REFERENCE.tif").write_bytes(b"r")
    for acq in ("a", "b"):
        for c in ("000000", "003000", "006000"):
            for d in (1, 2):
                (raw / f"{acq}_DMD{d}-TRIAL000001-CYCLE-{c}.dat").write_bytes(b"d")
    for d in (1, 2):
        (raw / f"a_DMD{d}.meta").write_text("m")
    names = np.array([[f"{acq}_DMD{d}-TRIAL000001-CYCLE-000000.dat" for acq in "aaabb"] for d in (1, 2)], dtype=object)
    last = np.array([[100.0, 200.0, 300.0, 150.0, 250.0]] * 2)
    full = tmp_path / "full" / "trial_table.h5"
    full.parent.mkdir()
    save_struct_h5(full, {"datadr": str(raw), "savedr": str(full.parent), "filename": names,
                          "slap2_info": {"first_line": last - 99, "last_line": last}})
    seen = {}

    def fake_needed(r, first_files, need, opener=None):
        seen.update(need)
        return {"a_DMD1-TRIAL000001-CYCLE-000000.dat", "b_DMD1-TRIAL000001-CYCLE-000000.dat",
                "b_DMD1-TRIAL000001-CYCLE-003000.dat", "a_DMD2-TRIAL000001-CYCLE-000000.dat",
                "b_DMD2-TRIAL000001-CYCLE-000000.dat"}

    monkeypatch.setattr(qi, "chunks_needed", fake_needed)
    kept, total = qi.slim_chunks(full, 5, raw, tmp_path / "link")
    assert seen == {(0, "a_DMD1-TRIAL000001-CYCLE-000000.dat"): 300, (0, "b_DMD1-TRIAL000001-CYCLE-000000.dat"): 250,
                    (1, "a_DMD2-TRIAL000001-CYCLE-000000.dat"): 300, (1, "b_DMD2-TRIAL000001-CYCLE-000000.dat"): 250}
    assert (kept, total) == (5, 12)
    assert sorted(f.name for f in (tmp_path / "link").glob("*.dat")) == sorted(fake_needed(None, {}, {}))
    assert (tmp_path / "link" / "a_DMD1.meta").is_file()
    assert (tmp_path / "link" / "reference_stack" / "ref_DMD1-REFERENCE.tif").is_file()


def test_xset_rate_shares_thin_each_source_to_its_share(monkeypatch, tmp_path):
    """i885_40: every share for 8 of a path's 40 sources (in a seeded order of each path's own), and the thinned
    draw keeps a subset of the module's events, about each source's share of them, the same on every call."""
    pytest.importorskip("giant_python")
    import importlib
    import numpy as np

    monkeypatch.setenv("QC_SETS", str(tmp_path))
    monkeypatch.syspath_prepend(str(qi.SCRIPTS))
    mod = importlib.import_module("xset_inject")
    cfg = mod.CFG["i885_40"]
    scales = mod.rate_scales(cfg)
    for p in (1, 2):
        shares, counts = np.unique(scales[p], return_counts=True)
        assert sorted(shares) == sorted(cfg["rate_scales"]) and set(counts) == {mod.N_SRC // 5}
    assert not np.array_equal(scales[1], scales[2])
    assert mod.rate_scales(mod.CFG["i885"]) is None
    settings = mod.inj.InjectionSettings(rate_hz=1.0, seed=1)
    full_draw = mod.inj.draw_events

    def fake_path(ctx, cells, options):
        """A path's two 100 s trials, drawn through the (thinned) module function."""
        return [mod.inj.draw_events(40, 1.0, 1e7, 1e-5, settings, np.random.default_rng(t), trial=t)
                for t in (1, 2)]

    monkeypatch.setattr(mod.inj, "_inject_path", fake_path)
    monkeypatch.setattr(mod.inj, "draw_events", full_draw)
    mod.thin_events(scales, 7)
    for p in (1, 2):
        kept = mod.inj._inject_path({"dmd": p}, [], {})
        again = mod.inj._inject_path({"dmd": p}, [], {})
        for t, ev in zip((1, 2), kept):
            full = full_draw(40, 1.0, 1e7, 1e-5, settings, np.random.default_rng(t), trial=t)
            pairs = set(zip(full.source.tolist(), full.onset_line.tolist()))
            assert set(zip(ev.source.tolist(), ev.onset_line.tolist())) <= pairs
            np.testing.assert_array_equal(ev.onset_line, again[t - 1].onset_line)
        n_full = np.bincount(full.source, minlength=40) * 2  # about the same in both trials
        n_kept = sum(np.bincount(ev.source, minlength=40) for ev in kept)
        for s in cfg["rate_scales"]:
            m = scales[p] == s
            expect = s * n_full[m].sum()
            assert abs(n_kept[m].sum() - expect) < 4 * np.sqrt(expect) + 3, (p, s)


def test_xset_near_design_places_beside_own_sources(monkeypatch, tmp_path):
    """i885_40n: every source's nearest own source 3-6 px away, two sources per (rate share, distance band), 8 px
    apart, one per own source; the same on every call, different between paths; too few own sources is an error."""
    pytest.importorskip("giant_python")
    import importlib
    import numpy as np
    from scipy.spatial import cKDTree

    monkeypatch.setenv("QC_SETS", str(tmp_path))
    monkeypatch.syspath_prepend(str(qi.SCRIPTS))
    mod = importlib.import_module("xset_inject")
    cfg = mod.CFG["i885_40n"]
    image = np.ones((200, 300))
    own = []
    for r in range(10, 190, 12):  # bright dendrite-like lines with own sources every 15 px along them
        image[r - 2: r + 3] = 10.0
        own += [(r, c) for c in range(12, 290, 15)]
    own = np.array(own, float)
    valid = np.ones(image.shape, bool)
    placement = mod.inj.PlacementSettings(exclude_px=8.0)
    out = {p: mod.near_design(cfg, p, image, valid, own, placement) for p in (1, 2)}
    for p, (pos, shares, bands, n_cand) in out.items():
        assert pos.shape == (mod.N_SRC, 2) and n_cand > mod.N_SRC
        d, nearest = cKDTree(own).query(pos)
        assert d.min() >= 3.0 and d.max() <= 6.0
        lo, hi = cfg["near_own_px"]
        np.testing.assert_array_equal(bands, np.minimum(((d - lo) / (hi - lo) * 4).astype(int), 3))
        assert len(set(nearest.tolist())) == mod.N_SRC
        sep = np.hypot(*(pos[:, None] - pos[None]).transpose(2, 0, 1)) + np.eye(len(pos)) * 1e3
        assert sep.min() >= 8.0
        for s in cfg["rate_scales"]:
            assert np.bincount(bands[shares == s], minlength=4).tolist() == [2, 2, 2, 2]
        again = mod.near_design(cfg, p, image, valid, own, placement)
        np.testing.assert_array_equal(again[0], pos)
        np.testing.assert_array_equal(again[1], shares)
    assert not np.array_equal(out[1][0], out[2][0])
    with pytest.raises(ValueError, match="no free candidate"):
        mod.near_design(cfg, 1, image, valid, own[:20], placement)


def test_xset_near_design_places_shoulders_beside_active_own_sources(monkeypatch, tmp_path):
    """i885_40s: 20 sources per path, each 2-3 px from its nearest own source, which is in the more active half of
    the own sources; two per (rate share, distance band), one per own source, 8 px apart."""
    pytest.importorskip("giant_python")
    import importlib
    import numpy as np
    from scipy.spatial import cKDTree

    monkeypatch.setenv("QC_SETS", str(tmp_path))
    monkeypatch.syspath_prepend(str(qi.SCRIPTS))
    mod = importlib.import_module("xset_inject")
    cfg = mod.CFG["i885_40s"]
    assert mod.n_sources(cfg) == 20 and mod.n_sources(mod.CFG["i885_40n"]) == mod.N_SRC
    image = np.ones((200, 300))
    own = []
    for r in range(10, 190, 12):
        image[r - 2: r + 3] = 10.0
        own += [(r, c) for c in range(12, 290, 15)]
    own = np.array(own, float)
    activity = np.random.default_rng(0).random(len(own))
    valid = np.ones(image.shape, bool)
    placement = mod.inj.PlacementSettings(exclude_px=8.0)
    for p in (1, 2):
        pos, shares, bands, n_cand = mod.near_design(cfg, p, image, valid, own, placement, activity)
        assert pos.shape == (20, 2)
        d, nearest = cKDTree(own).query(pos)
        assert d.min() >= 2.0 and d.max() <= 3.0
        assert np.all(activity[nearest] >= np.quantile(activity, 0.5))
        assert len(set(nearest.tolist())) == 20
        sep = np.hypot(*(pos[:, None] - pos[None]).transpose(2, 0, 1)) + np.eye(len(pos)) * 1e3
        assert sep.min() >= 8.0
        for s in cfg["rate_scales"]:
            assert np.bincount(bands[shares == s], minlength=2).tolist() == [2, 2]
    # without the activity filter more own sources are eligible
    loose = dict(cfg, near_active_share=None)
    assert mod.near_design(loose, 1, image, valid, own, placement, activity)[3] > n_cand


def test_xset_own_sources_keep_full_precision_activities(monkeypatch, tmp_path):
    """The recorded activities feed near_design's more-active-half filter, so they are not rounded: two own
    sources 3e-5 apart straddle the median and only the upper one qualifies."""
    pytest.importorskip("giant_python")
    import importlib
    from types import SimpleNamespace

    import numpy as np

    monkeypatch.setenv("QC_SETS", str(tmp_path))
    monkeypatch.syspath_prepend(str(qi.SCRIPTS))
    mod = importlib.import_module("xset_inject")
    act_im = np.zeros((10, 10))
    rows, cols = np.array([2, 4, 6, 8]), np.array([2, 4, 6, 8])
    act_im[rows, cols] = [10.0, 40.00001, 40.00004, 70.0]
    plan = SimpleNamespace(source_rows=rows, source_cols=cols, act_im=act_im, n_sources=4, shifts=np.zeros((1, 2)),
                           warp=SimpleNamespace(aligned=[True], coords=lambda k, r, c: (r, c)))
    monkeypatch.setattr(mod, "read_plan", lambda path: plan)
    monkeypatch.setattr(mod.inj, "plan_path", lambda *a, **k: SimpleNamespace(trial_shift=np.zeros((1, 2))))
    _, _, info = mod.own_sources(tmp_path, 1, [1], [None], None, None)
    act = np.array(info["activity"], float)
    assert act[1] < np.quantile(act, 0.5) < act[2]


def test_held_out_sets_use_the_847983_copies_settings():
    """The S9 plan's held-out GFP sets: gfp_copies' base and small_busy settings (so held-out scores compare with the
    847983 copies), each set its own seed, on the two held-out sessions only, without a SILo plan; the short sets
    take the first 20 trials, the full ones every trial (890919: its first 54, which fit the results disk)."""
    import gfp_copies

    sets = {k: v for k, v in qi.RECIPES.items()  # the 4f sets (their 4s versions: test_indicator_kinetics.py)
            if k.startswith(("g890_", "g895_")) and "_4s_" not in k}
    assert sorted(sets) == ["g890_base", "g890_full", "g890_small_busy", "g895_base", "g895_full", "g895_small_busy"]
    seeds = []
    for name, recipe in sets.items():
        kind = "small_busy" if name.endswith("small_busy") else "base"
        cli = recipe["cli"]
        seed = int(cli[cli.index("--seed") + 1])
        seeds.append(seed)
        assert cli == gfp_copies.inject_args(gfp_copies.COPIES[kind], seed)
        orig = qi.ORIGINALS[recipe["original"]]
        assert orig["session"] == (qi.G890 if name.startswith("g890") else qi.G895)
        assert orig["plan"] is False and orig["channel"] == 1
        full = qi.G890_LONG_TRIALS if name.startswith("g890") else qi.ALL_TRIALS
        assert orig["first"] == (full if name.endswith("_full") else qi.HELD_OUT_TRIALS)
    assert qi.HELD_OUT_TRIALS < qi.G890_LONG_TRIALS < 66  # 890919_2026-12-16 holds 66 trials
    assert len(set(seeds)) == len(seeds)
    small = qi.RECIPES["g890_small_busy"]["cli"]
    assert small[small.index("--rate-hz") + 1] == "3.0" and small[small.index("--sizes") + 1:][:3] == ["0.25", "0.5", "1.0"]
