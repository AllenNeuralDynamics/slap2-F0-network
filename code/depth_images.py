"""The images of how each pixel of a registered trial changes with depth, from the sessions' reference stacks.

Run by ``code/run --mode depth_images`` (GIAnT-Python on PYTHONPATH: its ``registration.depth``, dev since #181). For
every registered session found under DATA (a folder with ``trial_table.h5`` and ``motion_correction/``), each trial and
path with a statistics file is found in the session's reference stack, which the trial table holds, and the relative
change of the stack's brightness per micrometre at the trial's pixels is written (``slap2_f0.depthimage.write_image``)::

    OUT/<session>/<stem>_DEPTHIMAGE-80Hz.h5   slope (channels, cols, rows); where the trial lies in the stack
    OUT/summary.json                          every session: trial-paths written, and why others are not

On the CPU, some seconds per trial-path. Attach the folder as a data asset and name it to training (``--depth_images``),
or put the files beside the statistics files. A trial that correlates less than ``--min_corr`` with its stack, and a
session without a stack, get no image: the network then has none, as in recordings without a stack.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):  # one process per path does the work
    os.environ.setdefault(_k, "1")

import h5py  # noqa: E402
import numpy as np  # noqa: E402

STATS = "_REGSTATS-80Hz.h5"
MIN_CORR = 0.3
"""Least correlation of a trial's mean image with the stack (the recordings of the f0v4 exports have 0.6 to 0.97)."""


def depth_image(stats_file: Path, alignment_file: Path, stack, min_corr: float = MIN_CORR) -> tuple:
    """The trial's ``slope`` ``(channels of its movie, rows, cols)`` and where it lies in ``stack`` (a dict)."""
    from giant_python.registration import depth as D

    from slap2_f0.depthimage import slope_of_planes

    with h5py.File(stats_file, "r") as f:
        mean = np.swapaxes(np.asarray(f["maps/mean"][()], np.float64), 1, 2)  # (channels, rows, cols)
    with h5py.File(alignment_file, "r") as f:
        origin = tuple(float(np.ravel(f[f"slap2/{k}"][()])[0]) - 1 for k in ("cropRow", "cropCol"))
    both = [c for c in range(len(mean)) if c + 1 in stack.channels]
    if not both:
        raise ValueError(f"the stack has channels {stack.channels}, the movie {len(mean)}")
    of = [stack.channels.index(c + 1) for c in both]
    part = D.ReferenceStack(stack.images[of], stack.z, tuple(c + 1 for c in both), stack.digest)
    mean[np.broadcast_to(~(mean > 0), mean.shape)] = np.nan
    at, planes = D.place(part, mean[both], origin)
    if not at.corr >= min_corr:
        raise ValueError(f"correlates {at.corr:.2f} with the stack")
    if not stack.z[0] + 1.0 <= at.z <= stack.z[-1] - 1.0:  # its change needs the planes 1 um above and below
        raise ValueError(f"lies at {at.z:.1f} um, at the end of the stack ({stack.z[0]:.1f} to {stack.z[-1]:.1f} um)")
    out = np.full(mean.shape, np.nan, np.float32)
    here, up, down = (D._at(planes, stack.z, at.z + d) for d in (0.0, 1.0, -1.0))
    for c, k in zip(both, range(len(both))):
        out[c] = slope_of_planes(up[k], here[k], down[k])
    for c in range(len(mean)):
        if c not in both:
            out[c] = out[both[0]]
    return out, {"row": at.row, "col": at.col, "z": at.z, "corr": at.corr, "stack": stack.digest,
                 "step": float(np.median(np.diff(stack.z)))}


def one_path(job: tuple) -> list:
    """The images of some trials of one session and path: ``(stem, None or why not, correlation)`` each."""
    table, stats_files, out, path, min_corr = job
    from giant_python.registration.depth import load_table_stack

    from slap2_f0.depthimage import SUFFIX, write_image

    stems = [Path(f).name[: -len(STATS)] for f in stats_files]
    for s in stems:  # none stays from an earlier run for a trial that gets none now
        (Path(out) / f"{s}{SUFFIX}").unlink(missing_ok=True)
    try:
        stack = load_table_stack(table, path)
    except (ValueError, KeyError, OSError) as e:
        return [(s, f"stack: {e}", None) for s in stems]
    if stack is None:
        return [(s, "no reference stack in the trial table", None) for s in stems]
    found = []
    for f, stem in zip(stats_files, stems):
        try:
            slope, at = depth_image(Path(f), Path(f).with_name(f"{stem}_ALIGNMENTDATA.h5"), stack, min_corr)
            write_image(Path(out) / f"{stem}{SUFFIX}", slope, **at)
            found.append((stem, None, at["corr"]))
        except (ValueError, KeyError, OSError) as e:
            found.append((stem, str(e).splitlines()[0][:200], None))
    return found


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("data", type=Path, help="the attached data assets (/root/capsule/data)")
    p.add_argument("out", type=Path, help="results folder (OUT)")
    p.add_argument("--sessions", default="all", help="session names, comma-separated (default: all registered)")
    p.add_argument("--jobs", type=int, default=0, help="paths side by side (0: one per CPU, at most one per 6 GB)")
    p.add_argument("--chunk", type=int, default=8, help="trials a job takes before it loads its stack anew")
    p.add_argument("--min_corr", type=float, default=MIN_CORR)
    args = p.parse_args(argv)
    from predict_registered import find_sessions
    from slap2_f0.regmaps import SESSION

    named = {}
    for folder_name, folder in find_sessions(args.data):
        m = SESSION.search(folder_name)
        name = m.group(0) if m else folder_name
        if name in named:
            print(f"two registrations of {name}: {named[name]} and {folder}", flush=True)
            return 1
        named[name] = folder
    if args.sessions not in ("", "all"):
        named = {k: v for k, v in named.items() if k in args.sessions.split(",")}
    if not named:
        print(f"no registered sessions under {args.data}", flush=True)
        return 1
    jobs = []
    for name, folder in named.items():
        by_path = {}
        for f in sorted((folder / "motion_correction").glob("*" + STATS)):
            by_path.setdefault(int(f.name.split("DMD")[1].split("_")[0]), []).append(str(f))
        for path, files in by_path.items():
            jobs += [(name, (str(folder / "trial_table.h5"), files[i:i + args.chunk], str(args.out / name), path,
                             args.min_corr)) for i in range(0, len(files), args.chunk)]
    try:
        room = int(os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 6e9)
    except (AttributeError, ValueError, OSError):
        room = 8
    n = args.jobs or max(1, min(os.cpu_count() or 1, room))
    t0, report = time.time(), {name: {"written": 0, "corr": [], "not": {}} for name in named}
    print(f"{len(named)} sessions, {sum(len(j[1][1]) for j in jobs)} trial-paths, {n} at a time", flush=True)
    with ProcessPoolExecutor(n) as ex:
        for (name, _), got in zip(jobs, ex.map(one_path, [j for _, j in jobs])):
            r = report[name]
            for stem, why, corr in got:
                if why is None:
                    r["written"] += 1
                    r["corr"].append(round(corr, 3))
                else:
                    r["not"][stem] = why
            print(f"{time.time() - t0:.0f} s {name}: {r['written']} written, {len(r['not'])} not", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(
        {"sessions": report, "giant_python_commit": os.environ.get("GIANT_PYTHON_COMMIT", "")}, indent=1))
    for name, r in report.items():
        why = Counter(r["not"].values()).most_common(2)
        low = f", correlation {min(r['corr']):.2f} to {max(r['corr']):.2f}" if r["corr"] else ""
        print(f"{name}: {r['written']} trial-paths{low}" + (f"; not: {why}" if why else ""), flush=True)
    return 0 if any(r["written"] for r in report.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
