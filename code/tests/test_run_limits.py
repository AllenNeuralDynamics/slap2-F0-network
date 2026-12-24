"""The train mode's limits in code/run (--stop_after_min, --min_cpus, --min_memory_gb), with a stand-in for python3."""

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

RUN = Path(__file__).resolve().parents[1] / "run"

STUB = """#!/usr/bin/env bash
# stands in for python3: notes its arguments, then sleeps STUB_SLEEP seconds
echo "stub $*"
echo "$*" >> "$CAPSULE_ROOT/calls.txt"
exec sleep "${STUB_SLEEP:-0}"
"""


def _bash():
    if sys.platform != "win32":
        return shutil.which("bash")
    git = shutil.which("git")  # not the bash of Windows' Linux subsystem, which sees other paths
    for up in Path(git).resolve().parents if git else ():
        if (up / "bin" / "bash.exe").is_file():
            return str(up / "bin" / "bash.exe")
    return None


BASH = _bash()
pytestmark = pytest.mark.skipif(BASH is None, reason="needs bash")


def _train(tmp_path, *args, sleep=0):
    """Run code/run in train mode with two stages in a folder of its own: (result, seconds, the stub's calls)."""
    root = tmp_path / "capsule"
    (root / "data").mkdir(parents=True)
    stub = tmp_path / "bin"
    stub.mkdir()
    for name in ("python3", "nvidia-smi"):
        (stub / name).write_bytes((STUB if name == "python3" else "#!/usr/bin/env bash\n").encode())
        (stub / name).chmod(0o755)
    env = dict(os.environ, CAPSULE_ROOT=root.as_posix(), STUB_SLEEP=str(sleep),
               PATH=f"{stub}{os.pathsep}{os.environ['PATH']}")
    env.pop("F0_BOOTSTRAPPED", None)
    t0 = time.monotonic()
    res = subprocess.run([BASH, RUN.as_posix(), "--mode", "train", "--train_args", "--steps 1", "--finetune_args",
                          "--steps 2", *args], env=env, capture_output=True, text=True, timeout=120)
    calls = root / "calls.txt"
    return res, time.monotonic() - t0, calls.read_text().splitlines() if calls.exists() else [], root


def test_no_limits_runs_both_stages(tmp_path):
    res, _, calls, _ = _train(tmp_path)
    assert res.returncode == 0, res.stdout + res.stderr
    assert len(calls) == 2 and "results/train" in calls[0] and "results/finetune" in calls[1]


@pytest.mark.parametrize("flag", ["--min_cpus", "--min_memory_gb"])
def test_small_machine_stops_before_training(tmp_path, flag):
    res, _, calls, root = _train(tmp_path, flag, "100000")
    assert res.returncode == 3 and not calls
    assert "Machine too small" in (root / "results/logs/too_small.txt").read_text()


def test_machine_large_enough_trains(tmp_path):
    res, _, calls, _ = _train(tmp_path, "--min_cpus", "1", "--min_memory_gb", "1", "--stop_after_min", "5")
    assert res.returncode == 0 and len(calls) == 2, res.stdout + res.stderr


def test_time_limit_keeps_the_log_and_skips_the_second_stage(tmp_path):
    res, secs, calls, root = _train(tmp_path, "--stop_after_min", "1", sleep=100)
    assert res.returncode == 124 and len(calls) == 1, res.stdout + res.stderr
    assert 50 < secs < 95
    log = (root / "results/logs/train.log").read_text()
    assert "stub" in log and "Time limit" in log


@pytest.mark.parametrize("value", ["1.5", "-1", "soon", ""])
def test_a_limit_that_is_no_whole_number_is_refused(tmp_path, value):
    res, _, calls, _ = _train(tmp_path, "--stop_after_min", value)
    assert res.returncode == 2 and not calls
