"""The register mode's records for the registration asset: the statistics
sidecars of the registered trial-paths and stage_asset.json."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/, for register_gpu.py
import register_gpu as rg  # noqa: E402


def test_sidecars_lists_trial_paths_without_one(tmp_path):
    moco = tmp_path / "motion_correction"
    moco.mkdir()
    (moco / "E1T1DMD1_REGSTATS-80Hz.h5").write_bytes(b"x" * 10)
    (moco / "E1T2DMD1_REGSTATS-80Hz.h5").write_bytes(b"x" * 10)
    fields = {
        "registration_failed": np.array([[0, 0, 0], [0, 1, 0]], bool),
        "fn_adata": np.array([["E1T1DMD1_ALIGNMENTDATA.h5", "E1T2DMD1_ALIGNMENTDATA.h5", ""],
                              ["E1T1DMD2_ALIGNMENTDATA.h5", "E1T2DMD2_ALIGNMENTDATA.h5", ""]], object),
    }
    rec = rg.sidecars(moco, fields)
    assert rec["n"] == 2 and rec["gb"] > 0
    # path 2 trial 2 failed registration and empty cells have no recording
    assert rec["missing"] == ["E1T1DMD2"]


def test_n_trials_reads_the_trial_axis(tmp_path):
    """MATLAB's filename is paths x trials; a column-major file holds it as
    (trials, paths), a row-major one as (paths, trials). One trial of two
    paths is one trial either way."""
    import h5py

    for row_major, data, n in ((0, [["a", "b"]], 1), (0, [["a", "b"]] * 3, 3), (1, [["a"], ["b"]], 1),
                               (1, [["a", "c", "e"], ["b", "d", "f"]], 3), (None, [["a", "b"]], 1)):
        p = tmp_path / f"t{row_major}_{n}.h5"
        with h5py.File(p, "w") as f:
            f["filename"] = np.array(data, dtype=object).astype("S")
            if row_major is not None:
                f["row_major"] = np.array([[row_major]], np.uint8)
        assert rg._n_trials(p) == n, (row_major, data)
    assert rg._n_trials(tmp_path / "missing.h5") is None


def test_stage_record():
    env = {"giant_python_commit": "abc", "giant_python_ref": "dev", "gpu": {"name": "L40S"}}
    args = SimpleNamespace(max_duration_s=180.0, compensate_online=0, schedule="sequential", keep_registered=1)
    rec = rg.stage_record(env, args, [{"session": "s1", "status": "ok"}, {"session": "s2", "status": "failed"}])
    assert rec["kind"] == "registration" and rec["format"] == rg.STAGE_FORMAT
    assert rec["max_duration_s"] == 180.0 and rec["compensate_online"] is False and rec["keep_registered"] is True
    assert rec["sessions"] == {"s1": "ok", "s2": "failed"} and rec["giant_python_commit"] == "abc"


def test_max_workers_caps_by_host_ram_and_alloc_conf_is_set(monkeypatch, tmp_path):
    monkeypatch.setattr(rg.os, "cpu_count", lambda: 16)
    monkeypatch.setattr(rg, "host_memory_gb", lambda: (16.0, 12.0))
    assert rg._max_workers() == 3
    monkeypatch.setattr(rg, "host_memory_gb", lambda: (5.0, 3.0))
    assert rg._max_workers() == 1
    monkeypatch.setattr(rg, "host_memory_gb", lambda: (64.0, 48.0))
    assert rg._max_workers() == 15
    monkeypatch.setattr(rg, "host_memory_gb", lambda: (None, None))
    assert rg._max_workers() == 16

    monkeypatch.setitem(sys.modules, "giant_python", SimpleNamespace(__version__="0.0.0"))
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    empty = tmp_path / "empty"
    empty.mkdir()
    assert rg.main([str(empty), str(tmp_path / "out")]) == 1
    assert rg.os.environ.get("PYTORCH_CUDA_ALLOC_CONF") == "expandable_segments:True"
