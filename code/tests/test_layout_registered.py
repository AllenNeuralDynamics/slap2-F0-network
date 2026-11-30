"""code/layout_registered.py (code/run --mode layout) on fake registration and raw assets, with a stub in place of
``giant export-f0-layout``: layouts land where the registration asset has its movies, failures and missing raw
recordings are reported per session, and every session folder says what it is as an asset."""
import json
import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/, for layout_registered.py
import layout_registered as lr  # noqa: E402

STUB = textwrap.dedent('''
    """Stands in for `python -m giant_python.cli export-f0-layout`: writes a layout for every alignment file but the
    DMD2 ones, which it reports as failed (as the command does), and exits 1 when one failed."""
    import argparse, sys
    from pathlib import Path
    a = sys.argv[1:]
    assert a[0] == "export-f0-layout"
    p = argparse.ArgumentParser()
    p.add_argument("table"); p.add_argument("--datadr"); p.add_argument("--moco"); p.add_argument("--out")
    p.add_argument("--device"); p.add_argument("--overwrite", action="store_true")
    args = p.parse_args(a[1:])
    assert args.device == "cpu" and args.overwrite and Path(args.datadr, "rec.dat").is_file()
    stems = sorted(f.name[:-len("_ALIGNMENTDATA.h5")] for f in Path(args.moco).glob("*_ALIGNMENTDATA.h5"))
    import os
    if os.environ.get("STUB_MODE") == "crash":  # one layout written, then killed
        Path(args.out, stems[0] + "_F0LAYOUT.h5").write_bytes(b"layout")
        sys.exit(137)
    bad = [s for s in stems if s.endswith("DMD2")]
    for s in stems:
        if s not in bad:
            Path(args.out, s + "_F0LAYOUT.h5").write_bytes(b"layout")
    print(f"giant export-f0-layout: {len(stems) - len(bad)} of {len(stems)} trials written or kept.")
    for s in bad:
        print(f"  failed: {Path(args.out, s + '_F0LAYOUT.h5')}: ValueError('raster cycle too long')")
    sys.exit(1 if bad else 0)
''')


def _registered(data, asset, name, stems, raw=True):
    moco = data / asset / name / "motion_correction"
    moco.mkdir(parents=True)
    (data / asset / name / "trial_table.h5").write_bytes(b"")
    for s in stems:
        (moco / f"{s}_ALIGNMENTDATA.h5").write_bytes(b"")
    (data / asset / "stage_asset.json").write_text(json.dumps({"kind": "registration"}))
    if raw:
        dyn = data / name / "slap2" / "dynamic_data"
        dyn.mkdir(parents=True)
        (dyn / "rec.dat").write_bytes(b"")


def test_layout_sessions(tmp_path, monkeypatch, capsys):
    data, out = tmp_path / "data", tmp_path / "results" / "layout"
    _registered(data, "giantreg_a_300s", "sessA", ["E1T1DMD1", "E1T2DMD1"])
    _registered(data, "giantreg_b_300s", "sessB", ["E1T1DMD1", "E1T1DMD2"])
    _registered(data, "giantreg_c_300s", "sessC", ["E1T1DMD1"], raw=False)
    stub = tmp_path / "stub.py"
    stub.write_text(STUB)
    monkeypatch.setattr(lr, "GIANT", [sys.executable, str(stub)])
    monkeypatch.setenv("GIANT_PYTHON_REF", "996cd2a")
    monkeypatch.setenv("GIANT_PYTHON_COMMIT", "996cd2a" + "0" * 33)
    rc = lr.main([str(data), str(out), "--jobs", "2", "--threads", "2"])
    assert rc == 1  # sessC has no raw recording attached
    rep = {r["session"]: r for r in json.loads((out / "summary.json").read_text())["sessions"]}
    a, b, c = rep["sessA"], rep["sessB"], rep["sessC"]
    # layouts next to where the registration asset keeps its movies: <session>/<session>/motion_correction
    assert sorted(p.name for p in (out / "sessA" / "sessA" / "motion_correction").iterdir()) == [
        "E1T1DMD1_F0LAYOUT.h5", "E1T2DMD1_F0LAYOUT.h5"]
    assert (a["registered"], a["written"], a["exit_code"], a["failed"]) == (2, 2, 0, [])
    assert a["registration_asset"] == "giantreg_a_300s" and a["raw_asset"] == "sessA"
    assert (b["registered"], b["written"], b["exit_code"]) == (2, 1, 1)
    assert b["failed"] == [{"file": "E1T1DMD2_F0LAYOUT.h5", "error": "ValueError('raster cycle too long')"}]
    assert b["missing"] == ["E1T1DMD2"] and (b["giant_written"], b["giant_requested"]) == (1, 2)
    assert c["written"] == 0 and "no raw recording" in c["error"]
    st = json.loads((out / "sessB" / "stage_asset.json").read_text())
    assert st["kind"] == "f0_layout" and st["registered"] == 2 and st["written"] == 1
    assert st["giant_python_ref"] == "996cd2a" and st["registration_asset"] == "giantreg_b_300s"
    assert json.loads((out / "sessB" / "sessB" / "layout_report.json").read_text())["written"] == 1
    assert "export-f0-layout" in (out / "sessA" / "sessA" / "layout.log").read_text()
    log = capsys.readouterr().out
    assert "sessB: 1 of 2 registered trial-paths, 1 failed, exit 1" in log


def test_named_sessions(tmp_path, monkeypatch):
    data, out = tmp_path / "data", tmp_path / "out"
    _registered(data, "giantreg_a_300s", "sessA", ["E1T1DMD1"])
    _registered(data, "giantreg_b_300s", "sessB", ["E1T1DMD1"])
    stub = tmp_path / "stub.py"
    stub.write_text(STUB)
    monkeypatch.setattr(lr, "GIANT", [sys.executable, str(stub)])
    assert lr.main([str(data), str(out), "--sessions", "sessB"]) == 0
    assert (out / "sessB").is_dir() and not (out / "sessA").exists()
    assert lr.main([str(data), str(out), "--sessions", "sessX"]) == 1  # not registered here


def test_stale_layouts_and_abnormal_exits(tmp_path, monkeypatch):
    """Layouts left from an earlier run do not count as written, and a crash after one layout fails the session
    (exit 1 is accepted only with GIAnT's summary and failed trials)."""
    data, out = tmp_path / "data", tmp_path / "out"
    _registered(data, "giantreg_b_300s", "sessB", ["E1T1DMD2"])  # its only trial-path fails in the stub
    stale = out / "sessB" / "sessB" / "motion_correction"
    stale.mkdir(parents=True)
    (stale / "E1T9DMD1_F0LAYOUT.h5").write_bytes(b"old")  # not registered now
    (stale / "E1T1DMD2_F0LAYOUT.h5").write_bytes(b"old")  # registered, and fails again in this run
    stub = tmp_path / "stub.py"
    stub.write_text(STUB)
    monkeypatch.setattr(lr, "GIANT", [sys.executable, str(stub)])
    assert lr.main([str(data), str(out)]) == 1
    rep = json.loads((out / "sessB" / "sessB" / "layout_report.json").read_text())
    assert rep["written"] == 0 and rep["missing"] == ["E1T1DMD2"] and "error" not in rep  # per-trial failure
    assert not list(stale.glob("*_F0LAYOUT.h5"))  # the earlier run's layouts are gone, not published
    _registered(data, "giantreg_c_300s", "sessC", ["E1T1DMD1", "E1T2DMD1"])
    monkeypatch.setenv("STUB_MODE", "crash")
    assert lr.main([str(data), str(out), "--sessions", "sessC"]) == 1
    rep = json.loads((out / "sessC" / "sessC" / "layout_report.json").read_text())
    assert rep["written"] == 1 and rep["exit_code"] == 137 and "abnormally" in rep["error"]


def test_concurrency_options_checked(tmp_path):
    """--threads 0 or --jobs < 0 are refused before anything runs (argparse exit 2)."""
    import pytest

    data = tmp_path / "data"
    _registered(data, "giantreg_a_300s", "sessA", ["E1T1DMD1"])
    for bad in (["--threads", "0"], ["--jobs", "-1"]):
        with pytest.raises(SystemExit) as e:
            lr.main([str(data), str(tmp_path / "out")] + bad)
        assert e.value.code == 2
    assert not (tmp_path / "out").exists()
