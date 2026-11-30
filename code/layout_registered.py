"""Raster layouts of registered sessions attached as data assets, for the raw-sample simulator.

Run by ``code/run --mode layout`` (GIAnT-Python on PYTHONPATH, default commit 996cd2a: layout version 3). For every
registered session found under DATA (a folder with ``trial_table.h5`` and ``motion_correction/*_ALIGNMENTDATA.h5``,
the results of ``code/run --mode register --keep_registered 1`` attached as a data asset), GIAnT-Python's
``giant export-f0-layout`` writes one ``<stem>_F0LAYOUT.h5`` per trial and imaging path from the session's raw
``.dat`` files (the raw recording attached under DATA, ``<session>/slap2/dynamic_data``), its alignment files and
its trial table, on the CPU. Sessions run side by side (``--jobs``), each with ``--threads`` threads. Outputs::

    OUT/<session>/<session>/motion_correction/<stem>_F0LAYOUT.h5   the layout files
    OUT/<session>/<session>/layout.log                              giant export-f0-layout's output
    OUT/<session>/<session>/layout_report.json                      counts, failed trial-paths and why, times
    OUT/<session>/stage_asset.json                                  what OUT/<session> is as an asset (kind "f0_layout")
    OUT/summary.json                                                every session

Make one data asset per session from the computation's ``layout/<session>`` folder: it mirrors the registration
asset (``<session>/motion_correction/``), so both can be mounted side by side.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from predict_registered import _git_commit, find_sessions, mount_of, stage_records

STAGE_FORMAT = 1
"""Version of the layout asset's layout (stage_asset.json)."""

GIANT = [sys.executable, "-m", "giant_python.cli"]
"""How ``giant`` is run (GIAnT-Python on PYTHONPATH, no console script)."""


def raw_folder(data: Path, name: str) -> Path | None:
    """The session's raw ``.dat`` folder: the raw recording attached as ``DATA/<session>`` (as the register mode
    found it), or None."""
    dyn = Path(data) / name / "slap2" / "dynamic_data"
    return dyn if dyn.is_dir() and any(dyn.glob("*.dat")) else None


def failures(log_text: str) -> list:
    """The trial-paths ``giant export-f0-layout`` reports as failed: [{"file", "error"}]."""
    out = []
    for m in re.finditer(r"^\s*failed: (.+?): (.*)$", log_text, re.M):
        out.append({"file": Path(m.group(1)).name, "error": m.group(2).strip()})
    return out


def run_session(name: str, folder: Path, data: Path, out: Path, threads: int, giant=None) -> dict:
    """``giant export-f0-layout`` of one session (``giant``: the command, default GIANT); its report."""
    giant = GIANT if giant is None else giant
    t0 = time.time()
    dest = out / name / name
    moco_out = dest / "motion_correction"
    moco_out.mkdir(parents=True, exist_ok=True)
    # this run writes every layout anew: earlier files go first, so a trial-path that fails now cannot be counted
    # (or published) through a layout of an earlier run (GIAnT keeps an existing file when regenerating it fails)
    for old in moco_out.glob("*_F0LAYOUT.h5"):
        old.unlink()
    moco = folder / "motion_correction"
    registered = sorted(p.name[: -len("_ALIGNMENTDATA.h5")] for p in moco.glob("*_ALIGNMENTDATA.h5"))
    rep = {"session": name, "registration_asset": mount_of(folder, data), "registered": len(registered)}
    raw = raw_folder(data, name)
    if raw is None:
        rep.update(written=0, exit_code=None, failed=[], error=f"no raw recording attached as {data / name}")
    else:
        rep["raw_asset"] = mount_of(raw, data)
        env = dict(os.environ)
        for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            env[var] = str(threads)
        # --overwrite: GIAnT keeps existing layout files otherwise, whatever their version or registration
        cmd = giant + ["export-f0-layout", str(folder / "trial_table.h5"), "--datadr", str(raw), "--moco", str(moco),
                       "--out", str(moco_out), "--device", "cpu", "--overwrite"]
        with open(dest / "layout.log", "w") as log:
            log.write(" ".join(cmd) + "\n")
            log.flush()
            proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
        text = (dest / "layout.log").read_text(errors="replace")
        # only the layouts of the trial-paths registered now (files left from an earlier run do not count)
        on_disk = {p.name[: -len("_F0LAYOUT.h5")] for p in moco_out.glob("*_F0LAYOUT.h5")}
        written = sorted(on_disk & set(registered))
        rep.update(written=len(written), exit_code=proc.returncode, failed=failures(text),
                   missing=sorted(set(registered) - on_disk))
        summary = re.findall(r"giant export-f0-layout: (\d+) of (\d+) trials written or kept", text)
        if summary:
            rep["giant_written"], rep["giant_requested"] = (int(x) for x in summary[-1])
        # exit 1 with GIAnT's summary and its list of failed trials is per-trial failure; anything else (a crash,
        # an out-of-memory kill, exit 1 without them) fails the session whatever it wrote before
        per_trial = proc.returncode == 1 and bool(summary) and bool(rep["failed"])
        if proc.returncode != 0 and not per_trial:
            rep["error"] = f"giant export-f0-layout ended abnormally (exit {proc.returncode}); see layout.log"
    rep["seconds"] = round(time.time() - t0, 1)
    rep["records"] = stage_records(folder, data)
    (dest / "layout_report.json").write_text(json.dumps(rep, indent=1))
    return rep


def stage_record(name: str, rep: dict, env_info: dict) -> dict:
    """OUT/<session>/stage_asset.json: what the folder holds as a data asset."""
    return {"kind": "f0_layout", "format": STAGE_FORMAT, "session": name,
            "layout": f"{name}/motion_correction/<stem>_F0LAYOUT.h5 (giant export-f0-layout), "
                      f"{name}/layout_report.json, {name}/layout.log",
            "registration_asset": rep.get("registration_asset"), "raw_asset": rep.get("raw_asset"),
            "registered": rep.get("registered"), "written": rep.get("written"), **env_info}


def main(argv=None) -> int:
    """Layouts of every (or the named) registered session under DATA."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("data", type=Path, help="the attached data assets (/root/capsule/data)")
    p.add_argument("out", type=Path, help="results folder (OUT)")
    p.add_argument("--sessions", default="all", help="session names, comma-separated (default: all registered)")
    p.add_argument("--jobs", type=int, default=0, help="sessions side by side (0: CPUs // threads)")
    p.add_argument("--threads", type=int, default=8, help="threads per session")
    args = p.parse_args(argv)
    if args.threads < 1 or args.jobs < 0:
        p.error(f"--threads must be at least 1 and --jobs at least 0 (got {args.threads}, {args.jobs})")
    sessions = find_sessions(args.data)
    if args.sessions not in ("", "all"):
        wanted = set(args.sessions.split(","))
        unknown = wanted - {n for n, _ in sessions}
        if unknown:
            print(f"no registered session named {', '.join(sorted(unknown))} under {args.data}", flush=True)
            return 1
        sessions = [(n, f) for n, f in sessions if n in wanted]
    if not sessions:
        print(f"no registered sessions under {args.data}", flush=True)
        return 1
    jobs = args.jobs or max(1, (os.cpu_count() or args.threads) // args.threads)
    env_info = {"giant_python_ref": os.environ.get("GIANT_PYTHON_REF", ""),  # exported by code/run
                "giant_python_commit": os.environ.get("GIANT_PYTHON_COMMIT", ""),
                "slap2_f0_network_commit": _git_commit(Path(__file__).resolve().parent)}
    print(f"{len(sessions)} session(s), {jobs} at a time, {args.threads} threads each; GIAnT-Python "
          f"{env_info['giant_python_ref']} -> {env_info['giant_python_commit']}", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)

    def one(item):
        name, folder = item
        rep = run_session(name, folder, args.data, args.out, args.threads)
        (args.out / name / "stage_asset.json").write_text(json.dumps(stage_record(name, rep, env_info), indent=1))
        why = f" ({rep['error']})" if rep.get("error") else ""
        print(f"{name}: {rep['written']} of {rep['registered']} registered trial-paths, {len(rep.get('failed', []))} "
              f"failed, exit {rep['exit_code']}, {rep['seconds']:.0f} s{why}", flush=True)
        return rep

    with ThreadPoolExecutor(jobs) as ex:
        reports = list(ex.map(one, sessions))
    summary = {"sessions": reports, **env_info}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    # per-trial failures are reported, not fatal; a session without a raw recording or without any layout fails
    return 1 if any(r.get("error") or r["written"] == 0 for r in reports) else 0


if __name__ == "__main__":
    sys.exit(main())
