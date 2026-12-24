"""Injected copies of a GFP control recording: training data of the kind ``gfp``.

Run by ``code/run --mode gfp_copies`` (GIAnT-Python on PYTHONPATH). A GFP recording has no activity, so events
injected into a copy of its raw samples are known exactly: the copy's movie less the injected activity is the true
event-free movie, under the recording's own noise, motion and sampling. The injected events can be redrawn without
limit; the recording under them stays the same. For every GFP recording named with ``--datasets`` and attached
under DATA (``<session>/slap2/dynamic_data/*.dat``):

1. the original: trial table and registration with online compensation, registration's statistics files, and the
   raster layouts (``giant trial-table``, ``giant register --compensate-online``, ``giant export-f0-layout``);
2. each copy (``COPIES``, or ``--spec``; ``--copies`` selects): events injected into a copy of the raw data
   (``python -m giant_python.simulation.injection inject``), the copy registered the same way, its registration
   recorded in the truth file (``injection compare``), and the trial files written (``giant export-f0-injected
   --expected``). An injection that stops because a source it placed cannot be calibrated is tried again with
   other sources (the seed plus 1000, up to three seeds; ``copy.json`` has the seed used).

Outputs::

    OUT/<session>/orig/trial_table.h5, motion_correction/     statistics and layout files of the original
    OUT/<session>/<copy>/f0_export/Path<k>/trial_<NNN>.h5     trial files of kind gfp_injected
    OUT/<session>/<copy>/injection_truth.h5, trial_table.h5   the injected events; the copy's trial table
    OUT/<session>/<copy>/motion_correction/                   the copy's statistics files
    OUT/<session>/<copy>/copy.json                            settings, commands, exit codes, times
    OUT/<session>/stage_asset.json                            what the folder is as a data asset (kind "gfp_copies")
    OUT/summary.json                                          every session and copy

The registered movies and alignment files of ``--keep_movie_trials`` (default 4,5: the trials held out of
training) are kept for the original and every copy, so that ``tools/injection_invariance.py --inj OUT/<session>
--copy <copy> --orig orig`` runs on them; the other movies and alignment files (0.1-0.2 GB each) and the copies'
raw data are deleted as each copy is finished. Every trial is injected in every copy (the loader holds trials out),
so a copy's trials are the original's. ``--max_trials`` uses only the recording's first trials (the lowest trial
numbers it has, whole and under their own numbers: the work folder gets links to their raw files). The work is
done in a folder of the run's own under ``--scratch`` (default ``OUT/_work``; not OUT itself or a recording's
folder) and only these files are moved to OUT, so the trial tables' own
folders (``datadr``, ``savedr``) are those of the run, not of the asset. It needs room: the original's
registration, one copy's raw data and its registration at a time in the work folder, and every copy's trial files
in OUT (``WORK_FACTOR``, ``COPY_FACTOR`` times the raw data used); a recording that would not fit on their disks
is stopped after its trial table, before any registration.

Each recording's folder is built whole, never in part: the original and every copy of the run in
``OUT/_staging/<session>`` (on OUT's disk, outside the recording's folder, which training and the data asset read),
moved into place in one step only if all of them were made. An existing ``OUT/<session>`` is refused unless
``--replace`` is given, and then only if the run makes everything it holds again (another copy, or a loader copy of
``tools/inject_parity.py``, stops it); the old folder is moved to
``OUT/_replaced/<session>_<time>``, put back if the new one's move in fails, and otherwise kept there: no run ever
deletes a published folder, delete it by hand when it is not needed. On any failure the published folder is not
touched and the attempt's logs are kept in ``OUT/_failed/<session>_<time>``. A build an interrupted run left
(``_staging/<session>``) stops the next run for recovery by hand; a run claims a recording by making that
folder, so two runs never build it at once. Names starting with ``_`` are OUT's own and cannot name a recording or
a copy.

For training: ``slap2-f0 train ... --shares gfp=<share>,... --gfp_root OUT/<session> --gfp_holdout 4,5 --regstats
OUT/<session>`` (the copies' statistics files are paired with their trial files by name and mean image).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from predict_registered import _git_commit
from register_gpu import _sessions

STAGE_FORMAT = 1
"""Version of the asset's layout (stage_asset.json)."""

GIANT = [sys.executable, "-m", "giant_python.cli"]
"""How ``giant`` is run (GIAnT-Python on PYTHONPATH, no console script)."""
INJECTION = [sys.executable, "-m", "giant_python.simulation.injection"]
"""GIAnT-Python's injection tool."""

SIZES = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
"""The injection tool's size classes (peaks in 200 Hz frames, in units of ``photon_scale`` raw counts)."""

COPIES = {
    "base": {"rate_hz": 1.0, "sizes": SIZES, "n_sources": 60, "min_separation_px": 6.0},
    "sparse": {"rate_hz": 0.3, "sizes": SIZES, "n_sources": 60, "min_separation_px": 6.0},
    "busy": {"rate_hz": 3.0, "sizes": SIZES, "n_sources": 60, "min_separation_px": 6.0},
    "small": {"rate_hz": 1.0, "sizes": (0.25, 0.5, 1.0), "n_sources": 60, "min_separation_px": 6.0},
    "large": {"rate_hz": 1.0, "sizes": (2.0, 4.0, 8.0, 16.0), "n_sources": 60, "min_separation_px": 6.0},
    "dense": {"rate_hz": 1.0, "sizes": SIZES, "n_sources": 150, "min_separation_px": 3.0},
    "dense_busy": {"rate_hz": 3.0, "sizes": SIZES, "n_sources": 150, "min_separation_px": 3.0},
    "small_busy": {"rate_hz": 3.0, "sizes": (0.25, 0.5, 1.0), "n_sources": 60, "min_separation_px": 6.0},
    "sync": {"rate_hz": 1.0, "sizes": SIZES, "n_sources": 60, "min_separation_px": 6.0, "sync_share": 0.5},
}
"""The copies made by default: event rate per source, size classes (drawn with equal weights), sources per path
and their smallest distance. ``base`` is the setting of the ground-truth set 847983_inj with other sources and
events. ``small`` and ``small_busy`` hold only events that add little to a bright source's mean, which the present
networks take into the baseline (docs/plan.md, the leak by size). Every copy has its own seed (``--seed`` plus
its place in this list, or its ``seed``). Events of different sources are independent, except in ``sync``, where
about half of every source's events come at onsets common to all sources of the path (``sync_share``, GIAnT-Python
from #83): activity in many sources at once, which pooling over the pixels of a frame could take for a change of
the baseline."""

KEYS = {"rate_hz", "sizes", "class_weights", "n_sources", "min_separation_px", "tau_s", "sigma_px", "seed",
        "sync_share", "rise_s", "min_interval_s", "edge_s", "calibration_s"}

KINETICS_4S = {"tau_s": 0.153, "rise_s": 0.0, "min_interval_s": 0.6, "edge_s": 0.6}
"""iGluSnFR4s events (the user, 2026-12-23): decay 153 ms, an instant rise, a source's onsets at least 0.6 s apart
(about 4 tau) and none within 0.6 s of a trial's ends (at least the 4s blind window, +-46 frames = 0.575 s). The
injection tool's defaults are iGluSnFR4f's (24 ms, 0, 0.1 s, 0.25 s)."""

CALIBRATION_4S = {"calibration_s": 16.0}
"""The injection tool's calibration window for 4s events (its default, 4 s, is iGluSnFR4f's). It calibrates
each source's frame peak from isolated events, one source class (sources whose footprints overlap take turns,
a greedy colouring of the sources less than 2 footprint radii = 10.6 px apart) per slot of 6 tau + 2 frame
reaches: 0.92 + 0.03 = 0.95 s at 153 ms (0.17 s at 24 ms), so 4 s holds 4 slots (23 at 24 ms) and the draw stops
when there are more classes. Base placements (60 sources, 6 px apart) on 847983's fields need 2-4 classes (300
draws per path, gfpinject.place on the stored copy's labeled pixels), but denser fields can need more: a source
has at most 12 neighbours within 10.6 px at 6 px spacing in a hexagonal packing, so 16 s (16 slots) holds any
realistic placement. The tool caps the window at the trial's length (trials shorter than about 17 s hold fewer
slots)."""

COPIES_4S = {
    "inj847983_4s": {**COPIES["base"], **KINETICS_4S, **CALIBRATION_4S, "seed": 20261223},
}
"""The iGluSnFR4s copies (``--spec 4s``): ``inj847983_4s``, the parity copy of the loader's 4s injection
(``tools/inject_parity.py --copies inj847983_4s --trials 1,2,3``), ``base``'s design with 4s kinetics on the
training field 847983's trials 1-3 (its trials 4-5 stay held out). Run it with the first three trials and their
movies kept: ``--datasets 847983_2026-02-24_08-47-45 --spec 4s --max_trials 3 --keep_movie_trials 1,2,3``
(code/run: ``--gfp_spec 4s --gfp_max_trials 3 --keep_movie_trials 1,2,3``)."""

SPECS = {"4s": (COPIES_4S, {"max_trials": 3, "keep_movie_trials": "1,2,3"})}
"""Built-in copy lists ``--spec`` takes by name, with the run settings they are meant for (a run with others is
made, with a note)."""

WORK_FACTOR = 3.5
"""Room the work needs at a time, in units of the raw data used: the original's registration (registered movies
and alignment files, about 1.25), one copy's raw data (1) and its registration (1.25). A copy's work is deleted
when the copy is finished."""
COPY_FACTOR = 0.75
"""Room each finished copy takes in OUT, in the same units: its trial files (about 0.6) and the kept trials'
movies and alignment files."""
TRIAL_FILE = re.compile(r"-TRIAL(\d+)\.dat$")
"""A trial's raw file (``<name>_DMD<path>-TRIAL<number>.dat``)."""

SEED_TRIES = 3
"""Seeds a copy's injection is tried with when a source cannot be calibrated."""
SEED_STEP = 1000
"""What each further try adds to the seed (far from the other copies' seeds, which differ by 1)."""
UNCALIBRATED = "cannot be calibrated"
"""In the injection tool's message when a source it placed has no data at its peak pixel in the stretch it
calibrates sizes on (seen on registrations with online compensation, 1 or 2 of 60 sources): other sources, drawn
with another seed, are then tried. From GIAnT-Python#84 (dev 72664df, the mode's default) the tool moves such a
source itself and stops only after five moves, so this is a second guard."""
"""What a copy's settings may hold (the injection tool's options of the same names)."""


def read_spec(path) -> dict:
    """The copies of a JSON file ``{label: settings}``, checked against ``KEYS``."""
    spec = json.loads(Path(path).read_text())
    if not isinstance(spec, dict) or not spec:
        raise ValueError(f"{path}: expected a non-empty object of copies")
    for label, s in spec.items():
        if not isinstance(s, dict) or set(s) - KEYS:
            raise ValueError(f"{path}: copy {label!r} has settings other than {sorted(KEYS)}")
        if label == "orig" or label.startswith("_") or not label.replace("_", "").isalnum():
            raise ValueError(f"{path}: {label!r} cannot name a copy (letters, digits and _, not first; not 'orig')")
    return spec


def inject_args(settings: dict, seed: int) -> list:
    """The injection tool's options for a copy's settings."""
    out = ["--seed", str(int(settings.get("seed", seed)))]
    for key in ("rate_hz", "n_sources", "min_separation_px", "tau_s", "sigma_px", "sync_share", "rise_s",
                "min_interval_s", "edge_s", "calibration_s"):
        if key in settings:
            out += ["--" + key.replace("_", "-"), str(settings[key])]
    for key in ("sizes", "class_weights"):
        if settings.get(key):
            out += ["--" + key.replace("_", "-")] + [str(v) for v in settings[key]]
    return out


def _run(cmd: list, log: Path, steps: list, name: str, env=None) -> bool:
    """Run one step with its output appended to ``log``; record it in ``steps``. True if it exited 0."""
    t0 = time.time()
    with open(log, "a") as f:
        f.write("\n$ " + " ".join(str(c) for c in cmd) + "\n")
        f.flush()
        code = subprocess.run([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT, env=env).returncode
    steps.append({"step": name, "exit_code": code, "seconds": round(time.time() - t0, 1)})
    return code == 0


def export_trials(log_text: str) -> tuple:
    """What ``giant export-f0-injected`` said of each trial in the last export of a copy's log: the number it
    wrote and those it skipped, ``[{"path", "trial", "reason"}]``."""
    last = log_text.rsplit("export-f0-injected ", 1)[-1]  # after the command line of the last export
    written, skipped = 0, []
    for m in re.finditer(r"^\[export-f0-injected\] \S+ path (\d+) trial (\d+) \(original \d+\): (.*)$", last, re.M):
        if re.fullmatch(r"\d+ frames", m.group(3).strip()):
            written += 1
        else:
            skipped.append({"path": int(m.group(1)), "trial": int(m.group(2)), "reason": m.group(3).strip()})
    return written, skipped


def _stems(moco: Path) -> list:
    return sorted(p.name[: -len("_ALIGNMENTDATA.h5")] for p in Path(moco).glob("*_ALIGNMENTDATA.h5"))


def _trial_of(stem: str) -> int:
    """The one-based trial of a stem ``E<e>T<trial>DMD<path>``."""
    return int(stem.split("T", 1)[1].split("DMD")[0])


def publish_moco(moco: Path, dest: Path, keep_trials: set) -> dict:
    """Move a registration's statistics and layout files, and the registered movies and alignment files of the
    kept trials, to ``dest``; the rest is left to be deleted with the work folder. Returns the counts."""
    dest.mkdir(parents=True, exist_ok=True)
    counts = {"statistics": 0, "layouts": 0, "alignment_kept": 0, "movies_kept": 0}
    for f in sorted(Path(moco).iterdir()):
        if not f.is_file() or f.name.endswith(".partial"):
            continue
        kind = ("movies_kept" if "_REGISTERED_DOWNSAMPLED-" in f.name
                else "alignment_kept" if f.name.endswith("_ALIGNMENTDATA.h5")
                else "statistics" if "_REGSTATS-" in f.name else "layouts" if f.name.endswith("_F0LAYOUT.h5") else None)
        if kind is None or (kind.endswith("_kept") and _trial_of(f.name.split("_", 1)[0]) not in keep_trials):
            continue
        shutil.move(str(f), str(dest / f.name))
        counts[kind] += 1
    return counts


def good_copies(folder: Path) -> list:
    """The copies in a recording's results folder that were made without an error, of this run or earlier ones."""
    out = []
    for info in sorted(Path(folder).glob("*/copy.json")):
        if not json.loads(info.read_text()).get("error"):
            out.append(info.parent.name)
    return out


def _link(src: Path, to: Path) -> None:
    """``to`` as a link to the file ``src``: symbolic, else hard (no right to make symbolic links, as on
    Windows), else a copy."""
    try:
        os.symlink(src.resolve(), to)
    except OSError:
        try:
            os.link(src, to)
        except OSError:
            shutil.copy2(src, to)


def first_trials(raw: Path, dest: Path, max_trials: int) -> Path:
    """A folder ``dest`` that holds the recording's first ``max_trials`` trials: the ``max_trials`` lowest trial
    numbers that ``raw`` has, on every path, under their own numbers. The folders of ``raw`` are made anew and
    its files linked, without the raw files of the other trials. The folders are real ones, not links: the trial
    table looks for the reference stacks with a search that does not enter linked folders."""
    raw = Path(raw)
    numbers = sorted({int(m.group(1)) for f in raw.rglob("*") for m in [TRIAL_FILE.search(f.name)] if m})
    keep = set(numbers[:max_trials])
    dest.mkdir(parents=True, exist_ok=True)
    for f in sorted(raw.rglob("*")):
        to = dest / f.relative_to(raw)
        if f.is_dir():
            to.mkdir(parents=True, exist_ok=True)
            continue
        m = TRIAL_FILE.search(f.name)
        if m and int(m.group(1)) not in keep:
            continue
        to.parent.mkdir(parents=True, exist_ok=True)
        _link(f, to)
    return dest


def raw_bytes(table: Path) -> int:
    """The size of the raw files a trial table lists; 0 if the table or a file cannot be read."""
    try:
        import h5py

        with h5py.File(table, "r") as h:
            def text(v):
                return v.decode() if isinstance(v, bytes) else str(v)

            folder = Path(text(h["datadr"][()].ravel()[0]))
            return sum((folder / text(v)).stat().st_size for v in h["filename"][()].ravel())
    except (ImportError, OSError, KeyError, IndexError, ValueError):
        return 0


def _same_disk(a: Path, b: Path) -> bool:
    """Whether two existing folders are on one file system."""
    return os.stat(a).st_dev == os.stat(b).st_dev


def room(used: int, n_copies: int, work: Path, out: Path) -> dict:
    """What a recording needs against what is free: ``raw_gb`` (the raw data used), ``work_gb`` (the work at a
    time, ``WORK_FACTOR``), ``copies_gb`` (``n_copies`` finished copies in ``out``, ``COPY_FACTOR`` each),
    ``free_gb`` (the work's disk) and, where ``out`` is on another disk, ``out_free_gb``. ``error`` if the work
    or the copies do not fit on their disk, or both together on the one they share."""
    need_work, need_out = used * WORK_FACTOR, used * COPY_FACTOR * n_copies
    free_work, free_out = shutil.disk_usage(work).free, shutil.disk_usage(out).free
    rep = {"raw_gb": round(used / 1e9, 2), "work_gb": round(need_work / 1e9, 1),
           "copies_gb": round(need_out / 1e9, 1), "free_gb": round(free_work / 1e9, 1)}
    what = f"not enough room: {rep['raw_gb']} GB of raw data and {n_copies} copies"
    if _same_disk(work, out):
        if need_work + need_out > free_work:
            rep["error"] = (f"{what} need about {(need_work + need_out) / 1e9:.1f} GB (the work {rep['work_gb']}, "
                            f"the copies {rep['copies_gb']}), and {work} has {rep['free_gb']} GB free")
        return rep
    rep["out_free_gb"] = round(free_out / 1e9, 1)
    if need_work > free_work:
        rep["error"] = f"{what}: the work needs about {rep['work_gb']} GB, and {work} has {rep['free_gb']} GB free"
    elif need_out > free_out:
        rep["error"] = (f"{what}: the copies need about {rep['copies_gb']} GB, and {out} has "
                        f"{rep['out_free_gb']} GB free")
    return rep


def run_original(name: str, raw: Path, work: Path, device: str, max_duration_s: float, n_copies: int = 1,
                 out: Path = None) -> dict:
    """Trial table, registration with online compensation and layouts of the original, in ``work``. The
    registration is not started if the work and ``n_copies`` copies in ``out`` (default: beside the work) would
    not fit on their disks (``room``)."""
    work.mkdir(parents=True, exist_ok=True)
    rep, steps, log = {"raw": str(raw)}, [], work / "orig.log"
    table = work / "trial_table.h5"
    trim = ["--max-duration-s", str(max_duration_s)] if max_duration_s else []
    ok = _run(GIANT + ["trial-table", raw, "--save-dir", work] + trim, log, steps, "trial_table")
    if ok:
        rep.update(room(raw_bytes(table), n_copies, work, out or work))
        if "error" in rep:
            rep.update(steps=steps, registered=0)
            return rep
    ok = ok and _run(GIANT + ["register", table, "--compensate-online", "--device", device], log, steps, "register")
    rep.update(steps=steps, registered=len(_stems(work / "motion_correction")))
    if not ok or not rep["registered"]:
        rep["error"] = f"the original was not registered (step {steps[-1]['step']}, exit {steps[-1]['exit_code']})"
        return rep
    done = _run(GIANT + ["export-f0-layout", table, "--device", "cpu"], log, steps, "layout")
    text = log.read_text(errors="replace").rsplit("export-f0-layout ", 1)[-1]  # after the command's own line
    summary = re.findall(r"giant export-f0-layout: (\d+) of (\d+) trials written or kept", text)
    rep["layout_failed"] = [{"file": Path(f).name, "error": e.strip()}
                            for f, e in re.findall(r"^\s*failed: (.+?): (.*)$", text, re.M)]
    rep["layouts"] = len(list((work / "motion_correction").glob("*_F0LAYOUT.h5")))
    # exit 1 with the command's summary and its list of failed trials is a per-trial report; anything else (a
    # crash, a kill, exit 1 without them) is not, whatever was written before
    per_trial = steps[-1]["exit_code"] == 1 and bool(summary) and bool(rep["layout_failed"])
    if (not done and not per_trial) or rep["layouts"] == 0:
        rep["error"] = f"the original's layouts were not written (exit {steps[-1]['exit_code']}); see orig.log"
    return rep


def run_copy(label: str, settings: dict, seed: int, orig: Path, work: Path, dest: Path, device: str,
             keep_trials: set, giant_ref: str) -> dict:
    """One copy: inject, register, compare, export; its files moved to ``dest`` and the rest deleted. Every
    trial of the original is injected, so the copy's trials are the original's (a selection would renumber
    them, and the kept trials and the invariance tool go by the trial number)."""
    t0 = time.time()
    for old in (work, dest):  # this run makes the copy anew: nothing of an earlier one is counted or kept
        if old.exists():
            shutil.rmtree(old)
    work.parent.mkdir(parents=True, exist_ok=True)
    dest.mkdir(parents=True, exist_ok=True)
    log, steps = dest / "copy.log", []
    rep = {"copy": label, "settings": {k: (list(v) if isinstance(v, tuple) else v) for k, v in settings.items()},
           "seed": int(settings.get("seed", seed)), "seeds_tried": []}
    for k in range(SEED_TRIES):  # the injection, again with other sources if one cannot be calibrated
        rep["seed"] = int(settings.get("seed", seed)) + k * SEED_STEP
        rep["seeds_tried"].append(rep["seed"])
        if work.exists():
            shutil.rmtree(work)
        done = _run(INJECTION + ["inject", orig / "trial_table.h5", work, "--device", device]
                    + inject_args(dict(settings, seed=rep["seed"]), seed), log, steps, "inject")
        said = log.read_text(errors="replace").rsplit("\n$ ", 1)[-1]  # this try's output
        if done or UNCALIBRATED not in said:
            break
    stages = (
        ("register", GIANT + ["register", work / "trial_table.h5", "--compensate-online", "--device", device]),
        ("compare", INJECTION + ["compare", work]),
        ("export", GIANT + ["export-f0-injected", work, dest / "f0_export", "--expected", "--label", label,
                            "--device", device] + (["--giant-ref", giant_ref] if giant_ref else [])),
    )
    if not done:
        rep["error"] = f"inject failed (exit {steps[-1]['exit_code']}); see copy.log"
    for step, cmd in stages if done else ():
        if _run(cmd, log, steps, step):
            continue
        if step == "export" and steps[-1]["exit_code"] == 1:
            # the command exits 1 when it skipped a trial (one without valid pixels, say) and wrote the others:
            # a per-trial report only if it accounted for every registered trial-path (one that died on a later
            # trial did not)
            written, rep["skipped"] = export_trials(log.read_text(errors="replace"))
            if written and rep["skipped"] and written + len(rep["skipped"]) == len(_stems(work / "motion_correction")):
                continue
        rep["error"] = f"{step} failed (exit {steps[-1]['exit_code']}); see copy.log"
        break
    rep["steps"] = steps
    rep["trial_files"] = len(list((dest / "f0_export").glob("Path*/trial_*.h5")))
    if "error" not in rep and rep["trial_files"] == 0:
        rep["error"] = "no trial files written"
    for small in ("injection_truth.h5", "trial_table.h5"):
        if (work / small).is_file():
            shutil.copy2(work / small, dest / small)
    if (work / "motion_correction").is_dir():
        rep["files"] = publish_moco(work / "motion_correction", dest / "motion_correction", keep_trials)
    shutil.rmtree(work, ignore_errors=True)  # the copy's raw data and whatever is left
    rep["seconds"] = round(time.time() - t0, 1)
    (dest / "copy.json").write_text(json.dumps(rep, indent=1))
    return rep


STAGING, BACKUP, FAILED, WORK = "_staging", "_replaced", "_failed", "_work"
"""Folders of OUT beside the recordings' (on the same disk, outside every recording's folder, which is what training
and the data assets read): ``_staging/<recording>`` a recording being built (made by the run that builds it: its
claim), ``_replaced/<recording>_<time>`` a version ``--replace`` moved aside (kept), ``_failed/<recording>_<time>`` a
failed attempt's logs, ``_work`` the default scratch (each run works in a folder of its own there). Recordings and
copies cannot be named with a leading ``_``; ``slap2_f0.io.UNPUBLISHED`` lists these names, so that discovery never
reads them."""


def not_remade(folder: Path, labels) -> list:
    """What a recording's results folder holds that a run making the copies ``labels`` would not make again: other
    copies, and anything put there by hand or by another tool (``tools/inject_parity.py`` writes its loader copies
    beside the stored ones), also under one of the labels (a stored copy has its report, ``copy.json``)."""
    made = {"orig", "stage_asset.json", *labels}
    return sorted(p.name for p in Path(folder).iterdir()
                  if p.name not in made or (p.name in labels and not (p / "copy.json").is_file()))


def check_target(out: Path, name: str, labels, replace: bool, claimed: bool = False) -> str:
    """Why a run cannot build recording ``name`` into ``out`` (empty if it can): a build in progress or left by an
    interrupted run (``_staging``: recovered by hand, never removed by another run), a published folder without
    ``replace``, or one holding anything this run does not make again (``not_remade``).
    ``claimed``: the run holds ``_staging/<name>`` itself (checked again after its claim)."""
    dest, stg = out / name, out / STAGING / name
    if stg.exists() and not claimed:
        return (f"{stg} exists: another run is building {name}, or an interrupted run left it; nothing was changed. "
                f"If no run is, recover by hand: delete {stg}, and if {dest} is missing move its last version back "
                f"from {out / BACKUP} (if there is one); then run again")
    if dest.exists() and not replace:
        return (f"{dest} exists: give --replace to build it anew (the run must make everything it holds again), "
                "or another OUT")
    lost = not_remade(dest, labels) if dest.exists() else []
    if lost:
        return (f"{dest} holds what this run does not make ({', '.join(lost)}): the new folder would lack it; make "
                "the copies too (--copies), move the rest away, or give a separate OUT")
    return ""


def _rename(src: Path, dst: Path, tries: int = 50) -> None:
    """Rename a folder, retrying for up to 5 s while Windows refuses it (a scanner holding a file just written)."""
    for k in range(tries):
        try:
            Path(src).rename(dst)
            return
        except PermissionError:
            if k == tries - 1:
                raise
            time.sleep(0.1)


def publish(stg: Path, dest: Path, bak: Path) -> None:
    """Move the built recording ``stg`` into place: the published one, if any, moved aside to ``bak`` first, where
    it stays, or put back if the move in fails. Nothing published is ever deleted."""
    if dest.exists():
        bak.parent.mkdir(parents=True, exist_ok=True)
        _rename(dest, bak)
    try:
        _rename(stg, dest)
    except BaseException:
        if bak.exists() and not dest.exists():
            _rename(bak, dest)
        raise


def _dated(folder: Path, name: str) -> Path:
    """A path in ``folder`` for what is set aside of recording ``name`` now (``<name>_<time>``), not taken yet."""
    stamp = f"{name}_{time.strftime('%Y%m%dT%H%M%S')}"
    dest, k = folder / stamp, 1
    while dest.exists():
        k += 1
        dest = folder / f"{stamp}_{k}"
    return dest


def keep_logs(out: Path, name: str, work_orig: Path, stg: Path) -> Path:
    """A failed attempt's logs, apart from the published folder: ``_failed/<recording>_<time>/`` with the
    original's log (``orig.log``) and each copy's report and log (``<copy>/copy.json``, ``copy.log``)."""
    dest = _dated(out / FAILED, name)
    dest.mkdir(parents=True)
    if (work_orig / "orig.log").is_file():
        shutil.copy2(work_orig / "orig.log", dest / "orig.log")
    for info in sorted(Path(stg).glob("*/copy.*")):
        if info.name in ("copy.json", "copy.log"):
            (dest / info.parent.name).mkdir(exist_ok=True)
            shutil.copy2(info, dest / info.parent.name / info.name)
    return dest


def run_session(name: str, raw: Path, out: Path, scratch: Path, copies: dict, seeds: dict, args,
                env_info: dict) -> dict:
    """One recording's complete folder, built anew: the original and every copy (``seeds``: each copy's seed), in
    ``out/_staging/<name>`` (nothing of a published folder is kept or reused), published by one folder swap
    (``publish``) only if the original and every copy were made. On any failure, an exception included, the
    published folder is not touched, the build is removed and its logs kept in ``out/_failed`` (``keep_logs``);
    an exception is raised again. Returns the recording's report."""
    t0 = time.time()
    keep = {int(t) for t in args.keep_movie_trials.split(",") if t}
    replace = getattr(args, "replace", False)
    dest, stg = out / name, out / STAGING / name
    rep = {"session": name, "copies": [], "orig": {}}
    why = check_target(out, name, copies, replace)
    if not why:
        try:  # the claim: one run builds a recording at a time (made atomically, never by two runs)
            stg.parent.mkdir(parents=True, exist_ok=True)
            stg.mkdir()
        except FileExistsError:
            why = f"{stg} exists: another run is building {name}"
        else:
            why = check_target(out, name, copies, replace, claimed=True)  # again, now that the build is ours
            if why:
                stg.rmdir()
    if why:
        rep["orig"]["error"] = rep["error"] = why
        print(f"{name}: {why}", flush=True)
        return rep
    try:
        scratch.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix=f"{name}_", dir=scratch))  # this run's own: never another's or a recording
    except BaseException:
        stg.rmdir()  # nothing was built: the claim goes with the run
        raise
    ok = False
    try:
        if args.max_trials:
            raw = first_trials(raw, work / "raw.first", args.max_trials)  # no copy can have this name
        rep["orig"] = run_original(name, raw, work / "orig", args.device, args.max_duration_s, len(copies), out)
        if "error" not in rep["orig"]:
            for label, settings in copies.items():
                one = run_copy(label, settings, seeds[label], work / "orig", work / label, stg / label, args.device,
                               keep, env_info.get("giant_python_commit", ""))
                rep["copies"].append(one)
                said = f" ({one['error']})" if one.get("error") else ""
                left = f", {len(one['skipped'])} trial(s) skipped" if one.get("skipped") else ""
                print(f"{name} {label}: {one['trial_files']} trial files{left}, {one['seconds']:.0f} s{said}",
                      flush=True)
        failed = [c["copy"] for c in rep["copies"] if c.get("error")]
        if "error" not in rep["orig"] and not failed:
            # the original last (the copies read its registration where it was made), then the folder's record
            orig = stg / "orig"
            orig.mkdir()
            shutil.copy2(work / "orig" / "trial_table.h5", orig / "trial_table.h5")
            rep["orig"]["files"] = publish_moco(work / "orig" / "motion_correction", orig / "motion_correction", keep)
            if (work / "orig" / "orig.log").is_file():
                shutil.copy2(work / "orig" / "orig.log", orig / "orig.log")
            record = {"kind": "gfp_copies", "format": STAGE_FORMAT, "session": name,
                      "layout": "orig/motion_correction (statistics, layouts; movies and alignment files of the kept "
                                "trials); <copy>/f0_export/Path<k>/trial_<NNN>.h5 (kind gfp_injected), <copy>/"
                                "injection_truth.h5, <copy>/motion_correction (statistics; kept trials), "
                                "<copy>/copy.json",
                      "copies": good_copies(stg), "kept_movie_trials": sorted(keep), "online_compensation": True,
                      **env_info}
            (stg / "stage_asset.json").write_text(json.dumps(record, indent=1))
            why = check_target(out, name, copies, replace, claimed=True)  # what came there during the build
            if why:
                rep["error"] = f"nothing published: {why}"
            else:
                bak = _dated(out / BACKUP, name)
                publish(stg, dest, bak)
                ok = True
                if bak.exists():
                    rep["replaced"] = str(bak)
                    print(f"{name}: the previous version is kept in {bak}; delete it when it is not needed", flush=True)
        else:
            rep["error"] = "nothing published: " + (rep["orig"].get("error") or f"copies failed: {', '.join(failed)}")
    finally:
        if not ok:  # the published folder is untouched; the attempt's logs are kept, the build removed
            try:
                rep["failed_logs"] = str(keep_logs(out, name, work / "orig", stg))
            except OSError as e:
                rep["failed_logs"] = f"not kept: {e}"
            shutil.rmtree(stg, ignore_errors=True)
            print(f"{name}: {rep.get('error', 'stopped by an exception')}; logs in {rep['failed_logs']}", flush=True)
        shutil.rmtree(work, ignore_errors=True)
        for d in (out / STAGING, out / BACKUP):  # helper folders go when empty
            try:
                d.rmdir()
            except OSError:
                pass
    rep["seconds"] = round(time.time() - t0, 1)
    return rep


def main(argv=None) -> int:
    """Copies of every (or the named) GFP recording under DATA."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("data", type=Path, help="the attached data assets (/root/capsule/data)")
    p.add_argument("out", type=Path, help="results folder (OUT)")
    p.add_argument("--datasets", default="", help="the GFP recordings (folder names under DATA), comma-separated; "
                                                  "they must be named: events are injected into each")
    p.add_argument("--copies", default="all", help="copies to make, comma-separated (default: all of the list)")
    p.add_argument("--spec", default="", help="JSON file {label: settings} in place of the built-in list, or the "
                                              f"name of a built-in list ({', '.join(SPECS)})")
    p.add_argument("--keep_movie_trials", default="4,5", help="trials whose registered movies are kept")
    p.add_argument("--replace", action="store_true",
                   help="build a recording's existing folder anew (refused if it holds anything else than this "
                        "run makes); the old one is kept in OUT/_replaced")
    p.add_argument("--max_duration_s", type=float, default=0, help="use only the recording's first seconds (the "
                                                                   "last trial is cut short)")
    p.add_argument("--max_trials", type=int, default=0,
                   help="use only the recording's first trials: this many of its lowest trial numbers, whole (0: all)")
    p.add_argument("--seed", type=int, default=20261130, help="the first copy's seed; each copy has its own")
    p.add_argument("--device", default="auto", help="auto (cuda if there is one), cpu or cuda")
    p.add_argument("--scratch", type=Path, default=None,
                   help="work folder (default: OUT/_work); it needs about 3.5 times the raw data used")
    p.add_argument("--raw", default="", help="NAME=FOLDER: one recording's raw .dat folder, in place of those "
                                             "under DATA (local runs)")
    args = p.parse_args(argv)
    try:
        if args.spec in SPECS:
            spec = {k: dict(v) for k, v in SPECS[args.spec][0].items()}
            meant = SPECS[args.spec][1]
            if int(args.max_trials) != meant["max_trials"] or args.keep_movie_trials != meant["keep_movie_trials"]:
                print(f"note: the copies of --spec {args.spec} are meant for --max_trials {meant['max_trials']} "
                      f"--keep_movie_trials {meant['keep_movie_trials']} (given {args.max_trials}, "
                      f"{args.keep_movie_trials})", flush=True)
        else:
            spec = read_spec(args.spec) if args.spec else {k: dict(v) for k, v in COPIES.items()}
    except (OSError, ValueError) as err:
        print(err, flush=True)
        return 1
    seeds = {label: args.seed + i for i, label in enumerate(spec)}  # by place in the whole list, whatever is made
    if args.copies not in ("", "all"):
        unknown = [c for c in args.copies.split(",") if c not in spec]
        if unknown:
            print(f"no copy named {', '.join(unknown)} (there are {', '.join(spec)})", flush=True)
            return 1
        spec = {c: spec[c] for c in spec if c in args.copies.split(",")}
    if args.device == "auto":
        try:
            import torch

            args.device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            args.device = "cpu"
    if args.raw:  # a recording outside DATA (local runs)
        name, _, folder = args.raw.partition("=")
        sessions = [(name, Path(folder))] if name and Path(folder).is_dir() else []
    elif args.datasets in ("", "all"):
        # every attached recording would get events: a capsule holds sensor recordings too
        print("name the GFP recording(s) with --datasets: a recording with activity is no control", flush=True)
        return 1
    else:
        sessions = list(_sessions(args.data, args.datasets))
    if not sessions:
        print(f"no SLAP2 recordings ({args.raw or args.datasets}) under {args.data}", flush=True)
        return 1
    reserved = [name for name, _ in sessions if name.startswith("_")]
    if reserved:  # OUT's own folders (STAGING, ...) start with _
        print(f"recording names cannot start with _ ({', '.join(reserved)})", flush=True)
        return 1
    scratch = (args.scratch or args.out / WORK).resolve()
    out_r = args.out.resolve()
    if scratch == out_r or (out_r in scratch.parents and not scratch.relative_to(out_r).parts[0].startswith("_")):
        # a work folder in OUT itself or in a recording's folder would be read, published or deleted with it
        print(f"--scratch {scratch} is OUT or lies in a recording's folder of OUT: give another", flush=True)
        return 1
    # each recording's folder is built whole: refused before anything is made where it exists (without --replace,
    # or holding anything this run would not make again) or an interrupted run left its build or backup
    why = [w for w in (check_target(args.out, name, spec, args.replace) for name, _ in sessions) if w]
    if why:
        print("; ".join(why), flush=True)
        return 1
    env_info = {"giant_python_ref": os.environ.get("GIANT_PYTHON_REF", ""),  # exported by code/run
                "giant_python_commit": os.environ.get("GIANT_PYTHON_COMMIT", ""),
                "slap2_f0_network_commit": _git_commit(Path(__file__).resolve().parent)}
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"{len(sessions)} recording(s), copies {', '.join(spec)}, device {args.device}; GIAnT-Python "
          f"{env_info['giant_python_ref']} -> {env_info['giant_python_commit']}", flush=True)
    reports = [run_session(name, raw, args.out, scratch, spec, seeds, args, env_info) for name, raw in sessions]
    try:  # the default scratch goes when no run works there any more (each removed its own folder)
        (args.out / WORK).rmdir()
    except OSError:
        pass
    (args.out / "summary.json").write_text(json.dumps({"sessions": reports, **env_info}, indent=1))
    bad = [r["session"] for r in reports if r.get("error") or r["orig"].get("error") or not r["copies"]
           or any(c.get("error") for c in r["copies"])]
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
