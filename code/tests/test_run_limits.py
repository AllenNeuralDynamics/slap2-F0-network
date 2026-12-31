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
# stands in for python3: answers the question for the memory (-c), else notes its arguments and sleeps
if [[ "$1" == "-c" ]]; then sleep "${STUB_PROBE_SLEEP:-0}"; echo "${STUB_MEMORY-64}"; exit; fi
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


def _train(tmp_path, *args, sleep=0, **more):
    """Run code/run in train mode with two stages in a folder of its own: (result, seconds, the stub's calls)."""
    root = tmp_path / "capsule"
    (root / "data").mkdir(parents=True, exist_ok=True)
    stub = tmp_path / "bin"
    stub.mkdir(parents=True, exist_ok=True)
    for name in ("python3", "nvidia-smi"):
        (stub / name).write_bytes((STUB if name == "python3" else "#!/usr/bin/env bash\nexec sleep ${STUB_SMI_SLEEP:-0}\n").encode())
        (stub / name).chmod(0o755)
    env = dict(os.environ, CAPSULE_ROOT=root.as_posix(), STUB_SLEEP=str(sleep),
               PATH=f"{stub}{os.pathsep}{os.environ['PATH']}")
    env.pop("F0_BOOTSTRAPPED", None)
    env.pop("F0_RUN_START", None)
    env.update(more)
    t0 = time.monotonic()
    res = subprocess.run([BASH, RUN.as_posix(), "--mode", "train", "--train_args", "--steps 1", "--finetune_args",
                          "--steps 2", *args], env=env, capture_output=True, text=True, timeout=120)
    calls = root / "calls.txt"
    return res, time.monotonic() - t0, calls.read_text().splitlines() if calls.exists() else [], root


def test_no_limits_runs_both_stages(tmp_path):
    res, _, calls, _ = _train(tmp_path)
    assert res.returncode == 0, res.stdout + res.stderr
    assert len(calls) == 2 and "results/train" in calls[0] and "results/finetune" in calls[1]


def test_attached_depth_images_are_found(tmp_path):
    """Data assets with depth images are given to every command; folders that are named already stay."""
    data = tmp_path / "capsule" / "data"
    for name in ("s9_depth_images_v1", "s9_depth_images_eval_v1", "other"):
        (data / name).mkdir(parents=True)
    res, _, calls, _ = _train(tmp_path)
    assert res.returncode == 0 and len(calls) == 2
    line = next(x for x in res.stdout.splitlines() if x.startswith("depth images: "))
    assert line.count("/s9_depth_images_") == 2 and "other" not in line
    res = _train(tmp_path / "more", SLAP2_F0_DEPTH="/somewhere")[0]
    assert "depth images: /somewhere" in res.stdout
    assert "depth images: none attached" in _train(tmp_path / "none")[0].stdout


@pytest.mark.parametrize("flag", ["--min_cpus", "--min_memory_gb"])
def test_small_machine_stops_before_training(tmp_path, flag):
    res, _, calls, root = _train(tmp_path, flag, "100000")
    assert res.returncode == 3 and not calls
    assert "Machine too small" in (root / "results/logs/too_small.txt").read_text()


@pytest.mark.parametrize("memory, code", [("99", 3), ("100", 0), ("", 3)])
def test_memory_is_the_packages_figure(tmp_path, memory, code):
    """slap2_f0.predict.host_memory_gb: with the container's limits (cgroup v2 and v1, nested); unknown: no start."""
    res, _, calls, _ = _train(tmp_path, "--min_memory_gb", "100", STUB_MEMORY=memory)
    assert res.returncode == code and len(calls) == (2 if code == 0 else 0), res.stdout + res.stderr


def test_a_stuck_memory_check_ends_at_the_limit(tmp_path):
    res, secs, calls, root = _train(tmp_path, "--min_memory_gb", "1", "--stop_after_min", "1", STUB_PROBE_SLEEP="60",
                                    F0_RUN_START=str(int(time.time()) - 50))
    assert res.returncode == 124 and not calls and secs < 45, res.stdout + res.stderr
    assert "Time limit" in (root / "results/logs/train.log").read_text()
    assert not (root / "results/logs/too_small.txt").exists()


def test_a_stuck_package_check_ends_at_the_limit(tmp_path):
    """After a handover (F0_BOOTSTRAPPED) the run checks which slap2_f0 python3 imports, before it trains."""
    res, secs, calls, _ = _train(tmp_path, "--stop_after_min", "1", STUB_PROBE_SLEEP="60", F0_BOOTSTRAPPED="1",
                                 F0_RUN_START=str(int(time.time()) - 50))
    assert res.returncode == 124 and not calls and secs < 45, res.stdout + res.stderr
    res, _, calls, _ = _train(tmp_path / "ok", F0_BOOTSTRAPPED="1")
    assert res.returncode == 0 and len(calls) == 2, res.stdout + res.stderr


def test_a_stuck_nvidia_smi_ends_at_the_limit(tmp_path):
    res, secs, calls, _ = _train(tmp_path, "--stop_after_min", "1", STUB_SMI_SLEEP="60",
                                 F0_RUN_START=str(int(time.time()) - 50))
    assert res.returncode == 124 and not calls and secs < 45, res.stdout + res.stderr


@pytest.mark.parametrize("name", ["OMP_NUM_THREADS", "OMP_THREAD_LIMIT"])
def test_cpus_are_counted_without_the_thread_settings(tmp_path, name):
    count = subprocess.run([BASH, "-c", "env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc"], capture_output=True, text=True)
    if int(count.stdout or 0) < 2:  # the CPUs this process may use, as code/run counts them
        pytest.skip("one CPU")
    res, _, calls, _ = _train(tmp_path, "--min_cpus", "2", **{name: "1"})
    assert res.returncode == 0 and len(calls) == 2, res.stdout + res.stderr


def test_time_before_a_handover_counts(tmp_path):
    """--f0_ref goes on in another checkout's code/run: the limit is from the first start (F0_RUN_START)."""
    res, secs, calls, _ = _train(tmp_path, "--stop_after_min", "2", sleep=100, F0_RUN_START=str(int(time.time()) - 105))
    assert res.returncode == 124 and len(calls) == 1 and secs < 60, res.stdout + res.stderr
    res, _, calls, _ = _train(tmp_path / "late", "--stop_after_min", "2", F0_RUN_START=str(int(time.time()) - 130))
    assert res.returncode == 124 and not calls


def test_handover_passes_the_start_and_the_limit_bounds_the_clone(tmp_path):
    repo = tmp_path / "repo"
    (repo / "code").mkdir(parents=True)
    (repo / "code/run").write_bytes(b'echo "handed over: $F0_RUN_START"\n')
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.com"]
    for cmd in (["init", "-q"], ["add", "."], ["commit", "-q", "-m", "x"]):
        subprocess.run([*git, *cmd], check=True, capture_output=True)
    start = str(int(time.time()) - 30)
    res, _, _, _ = _train(tmp_path, "--f0_ref", "HEAD", "--stop_after_min", "5", F0_REPO=repo.as_posix(), F0_RUN_START=start)
    assert res.returncode == 0 and f"handed over: {start}" in res.stdout, res.stdout + res.stderr
    res, _, _, _ = _train(tmp_path / "late", "--f0_ref", "HEAD", "--stop_after_min", "5", F0_REPO=repo.as_posix(),
                          F0_RUN_START=str(int(time.time()) - 400))
    assert res.returncode == 124 and "handed over" not in res.stdout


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


def test_the_sensor_evaluation_ends_at_the_limit(tmp_path):
    """--mode eval keeps what was scored by then (eval.csv is written as the scores come)."""
    res, secs, calls, root = _train(tmp_path, "--mode", "eval", "--eval_args", "--windows 8", "--stop_after_min", "2",
                                    sleep=100, F0_RUN_START=str(int(time.time()) - 105))
    assert res.returncode == 124 and len(calls) == 1 and "evaluate" in calls[0] and secs < 60, res.stdout + res.stderr
    assert "Time limit" in (root / "results/logs/eval.log").read_text()


@pytest.mark.parametrize("mode", ["eval", "injection_eval"])
def test_a_stuck_setup_of_the_evaluations_ends_at_the_limit(tmp_path, mode):
    res, secs, calls, _ = _train(tmp_path, "--mode", mode, "--stop_after_min", "1", STUB_SMI_SLEEP="60",
                                 F0_RUN_START=str(int(time.time()) - 50))
    assert res.returncode == 124 and not calls and secs < 45, res.stdout + res.stderr
