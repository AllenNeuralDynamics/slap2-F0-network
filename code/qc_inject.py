"""Injected ground-truth sets for GIAnT source-extraction QC, built on the stage capsule (``code/run --mode qc_inject``).

The QC sets of giant-integration-tests-prototype (code/qc_datasets.csv) were first made on one workstation from
local registrations. This mode makes them again on Code Ocean from the raw recordings, with the scripts that made
them (``code/qc_inject/``, vendored with their local paths turned into environment variables) and current
GIAnT-Python, whose registration compensates the online correction and writes statistics files by default
(GIAnT-Python#113).

For every set named with ``--recipes``:

1. its original (``ORIGINALS``): the session's raw files of the chosen trials linked into a folder of their own
   (whole trials under their own numbers: the lowest trial numbers, or the numbers named) and its trial table
   (``giant trial-table``); for a recording without a file per trial (one long trial in ``-CYCLE-`` chunks, as
   885233) the session's own trial table, cut into trials by the builder, and its first trials
   (``injection.write_copy_table``, as the injection makes a copy's table), read from a folder that links only
   the chunks those trials need (and one more): the SLAP2 reader opens every chunk beside the first, so the
   injection would copy the whole recording (885233: 267 chunks, 95 GB, for 5 trials); data shared by another
   lab, without the AIND layout (WISC_TEST_REC: raw_dat/ and ref_stacks/ side by side), is first linked into a
   folder that holds its reference stacks below the .dat files, where the trial-table builder looks for them;
   then the registration (``giant register --compensate-online``); for the sets injected into
   recordings with activity also a SILo plan (``giant silo-localize`` + ``silo-plan``, median baseline, in the
   recording's activity channel), whose sources the injected ones keep 8 px away from;
2. the design, for the sets that have one (pairs, dim, ext and the co-active pairs coact and coact2: positions
   chosen in the path frame of the ``gfp_inj60`` copy, which is made first), and the injection;
3. the copy registered the same way and its registration recorded in the truth file (``injection compare``).

Outputs (one data asset per run: the folder OUT)::

    OUT/<set>/trial_table.h5, motion_correction/   the copy's trial table and registration (movies, alignment
                                                   and statistics files)
    OUT/<set>/raw/                                 the copy's raw files (the injected samples)
    OUT/<set>/injection_truth.h5                   the injected sources and events
    OUT/<set>/sources.csv, design.json, ...        the recipe's design files, where it has them
    OUT/<set>/recipe.json, build.log               steps, exit codes, times, versions; the steps' output
    OUT/<original>/trial_table.h5, motion_correction/, original.json
                                                   each original used, registered (its raw files are the
                                                   session's own: the table's datadr is the run's link folder)
    OUT/summary.json, OUT/stage_asset.json         every set; what the folder is as an asset (kind "qc_inject")

A failed set's folder keeps only recipe.json and build.log, and so does a set made only because a named set's
design needs it (``gfp_inj60`` for ``--recipes gfp_coact``): it is not listed as made. OUT is meant to be a fresh results folder (a Code
Ocean run's is): sets of an earlier run that this one does not make again are left as they were.

The trial tables' folders (``datadr``, ``savedr``) are those of the run: a reader of the asset takes ``raw/`` and
``motion_correction/`` beside the table (and the session's own ``slap2/dynamic_data`` for an original).
``predict_registered`` finds every set and original in the asset (folders with a trial table and alignment files).
The work (the originals and their link folders) is done in OUT/_work, on the results disk, and removed at the end.

usage: qc_inject.py DATA OUT --recipes gfp_inj60,gfp_pairs,... [--device auto] [--keep_work 0]
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from gfp_copies import CALIBRATION_4S, COPIES, KINETICS_4S, TRIAL_FILE, _link, inject_args, raw_bytes
from predict_registered import _git_commit
from register_gpu import _sessions

STAGE_FORMAT = 1
"""Version of the asset's layout (stage_asset.json)."""
GIANT = [sys.executable, "-m", "giant_python.cli"]
INJECTION = [sys.executable, "-m", "giant_python.simulation.injection"]
SCRIPTS = Path(__file__).resolve().parent / "qc_inject"

GFP = "847983_2026-02-24_08-47-45"
R780 = "780125_2025-03-14_09-30-06"
R885 = "885233_2026-10-02_14-34-25"
WISC = "WISC_TEST_REC"
# the S9 plan's held-out GFP sessions (decision 1, 2026-12-19: one session per mouse, never used for training)
G890 = "890919_2026-12-16_15-27-11"
G895 = "895958_2026-12-15_16-27-45"
HELD_OUT_TRIALS = 20
"""Trials of the short held-out sets (about 3 min of each 20-min recording, both paths)."""
ALL_TRIALS = 1_000_000
"""``first`` for a whole recording (pick_trials, select_columns and slim_chunks keep what there is)."""
G890_LONG_TRIALS = 54
"""Trials of g890_full: 890919's whole recording (66 trials, 102.3 GB raw) does not fit the stage capsule's results
disk (the set needs ``ROOM_FACTOR`` x 102.3 = 307 GB beside the original's registration, 272 GB were free; run of
2026-12-20). Its first 54 trials (about 84 GB raw) need about 251 GB, with room to spare for chunks that hold
more than the trials kept."""

ORIGINALS = {
    # session (folder under DATA), trials (the lowest `first` trial numbers, or the trial `numbers`), the SILo
    # activity channel (one-based) and whether the recipe needs the original's own sources (a SILo plan); for a
    # session without the AIND layout (slap2/dynamic_data) its `raw` folder and the `refs` folder of its
    # reference stacks, both in the session's folder
    "gfp_orig": dict(session=GFP, first=5, channel=1, plan=False),
    "inj5_orig": dict(session=R780, numbers=[2, 3, 4, 5, 6], channel=1, plan=True),
    "inj5b_orig": dict(session=R780, numbers=[20, 21, 22, 23, 24], channel=1, plan=True),
    "i885_orig": dict(session=R885, first=5, channel=1, plan=True),
    # 40 trials (the seeding's session-length checks): the SILo plan with 8 localization workers, not 4
    "i885_40_orig": dict(session=R885, first=40, channel=1, plan=True, workers=8),
    "i885_40n_orig": dict(session=R885, first=40, channel=1, plan=True, workers=8),  # the same trials, for i885_40n
    "i885_40s_orig": dict(session=R885, first=40, channel=1, plan=True, workers=8),  # the same trials, for i885_40s
    "wisc_orig": dict(session=WISC, first=5, channel=2, plan=True, raw="raw_dat", refs="ref_stacks"),
    # the held-out GFP sessions (continuous recordings in -CYCLE- chunks, cut into trials by the builder): their
    # first 20 trials, and the whole recording (890919: its first 54 trials, G890_LONG_TRIALS)
    "g890_orig": dict(session=G890, first=HELD_OUT_TRIALS, channel=1, plan=False),
    "g895_orig": dict(session=G895, first=HELD_OUT_TRIALS, channel=1, plan=False),
    "g890_full_orig": dict(session=G890, first=G890_LONG_TRIALS, channel=1, plan=False),
    "g895_full_orig": dict(session=G895, first=ALL_TRIALS, channel=1, plan=False),
}
"""The originals the sets are injected into. The local sets used: 847983's five trials (all it holds locally);
780125's trials 2-6 (inj5: the first five of its MATLAB-built table) and 20-24 (inj5b); 885233's one local
file per path, cut by hand (i885, 20.5 s and 83.4 s), where this mode takes its first five trials; and the 40 s of
Kort's WISC2 recording held locally (wisc, 3 trials of 13.3 s), where this mode takes the first five trials the
builder cuts the attached 600 s into (about 19.5 s each). WISC_TEST_REC (asset ef6cde4a) has its activity in
channel 2: its plan and its injection use channel 2."""

RECIPES = {
    # the 847983 GFP family: the local recipes (D:/GIAnT_testdata/siloref/{injection,detect,wp6}/scripts)
    "gfp_inj60": dict(original="gfp_orig", steps=[["inject_gfp.py", "{out}"]]),
    "gfp_pairs": dict(original="gfp_orig", needs="gfp_inj60", env={"N_RESTARTS": "10"},  # as the local design
                      steps=[["design_pairs_847983.py", "{design}"], ["inject_pairs_847983.py", "{design}", "{out}"]]),
    "gfp_dim": dict(original="gfp_orig", needs="gfp_inj60",
                    steps=[["design_dim_847983.py", "{design}"], ["inject_dim_847983.py", "{design}", "{out}"]]),
    "gfp_ext": dict(original="gfp_orig", needs="gfp_inj60",
                    steps=[["design_ext_847983.py", "{design}"], ["inject_ext_847983.py", "{design}", "{out}"]]),
    "gfp_footprints": dict(original="gfp_orig", steps=[["inject_fp_847983.py", "{out}"]]),
    # gfp_copies' copy 'sync': 60 sources, about half of each source's events at onsets common to the path
    "gfp_sync": dict(original="gfp_orig", cli=["--n-sources", "60", "--sync-share", "0.5", "--seed", "20261138"]),
    # co-active pairs (loceval, D:/GIAnT_testdata/siloref/loceval/scripts; GIAnT-Python#117's localization censor):
    # 48 pairs per path, separations 2-5 px x shared event fraction 0.25 / 0.5 / 1 x brightness 1:1 / 1:3, plus 18
    # isolated controls; joint events have identical onsets (joint_events.csv, coact_gate.md); coact2 is a second
    # placement (seed, orientation classes rotated)
    "gfp_coact": dict(original="gfp_orig", needs="gfp_inj60",
                      steps=[["design_coact_847983.py", "gfp", "{design}", "847991", "0"],
                             ["inject_coact_847983.py", "{design}", "{out}"], ["coact_truth.py", "{out}"]]),
    "gfp_coact2": dict(original="gfp_orig", needs="gfp_inj60",
                       steps=[["design_coact_847983.py", "gfp", "{design}", "847992", "1"],
                              ["inject_coact_847983.py", "{design}", "{out}"], ["coact_truth.py", "{out}"]]),
    # recordings with activity: the event settings of injection/780125_5tr_inj (sdeval's xset_inject.py)
    "inj5": dict(original="inj5_orig", xset=True),
    "inj5b": dict(original="inj5b_orig", xset=True),
    "i885": dict(original="i885_orig", xset=True),
    # 885233's first 40 trials, the sources' events thinned to five rates (xset_inject.py's CFG)
    "i885_40": dict(original="i885_40_orig", xset=True),
    # the same, each source 3-6 px from its nearest own source (the seeding's false seeds and recall in dense regions)
    "i885_40n": dict(original="i885_40n_orig", xset=True),
    # the same, each source 2-3 px from a more active own source (shoulders beside brighter sources)
    "i885_40s": dict(original="i885_40s_orig", xset=True),
    "wisc": dict(original="wisc_orig", xset=True),  # injected into channel 2 (xset_inject.py's CFG)
    # the S9 plan's held-out GFP fields (step 1b): the settings of gfp_copies' copies of 847983, so the network's
    # held-out scores (tools/injection_invariance.py) compare with its 847983 copies: base (isolated sources) and
    # small_busy (the leak class: small events at 3 Hz) on the first 20 trials, and base on the whole recording
    # (seed counts against session length); each set its own seed
    "g890_base": dict(original="g890_orig", cli=inject_args(COPIES["base"], 20261216)),
    "g890_small_busy": dict(original="g890_orig", cli=inject_args(COPIES["small_busy"], 20261217)),
    "g890_full": dict(original="g890_full_orig", cli=inject_args(COPIES["base"], 20261218)),
    "g895_base": dict(original="g895_orig", cli=inject_args(COPIES["base"], 20261215)),
    "g895_small_busy": dict(original="g895_orig", cli=inject_args(COPIES["small_busy"], 20261219)),
    "g895_full": dict(original="g895_full_orig", cli=inject_args(COPIES["base"], 20261220)),
    # their iGluSnFR4s versions (the 4s plan, step 2): the same designs and originals with 4s kinetics (gfp_copies'
    # KINETICS_4S: decay 153 ms, instant rise, onsets 0.6 s apart and 0.6 s from a trial's ends), each its own seed
    # (and the calibration window 4s events need: CALIBRATION_4S)
    "g890_4s_base": dict(original="g890_orig", cli=inject_args(COPIES["base"], 20261224), **KINETICS_4S,
                         **CALIBRATION_4S),
    "g890_4s_small_busy": dict(original="g890_orig", cli=inject_args(COPIES["small_busy"], 20261225), **KINETICS_4S,
                               **CALIBRATION_4S),
    "g895_4s_base": dict(original="g895_orig", cli=inject_args(COPIES["base"], 20261226), **KINETICS_4S,
                         **CALIBRATION_4S),
    "g895_4s_small_busy": dict(original="g895_orig", cli=inject_args(COPIES["small_busy"], 20261227), **KINETICS_4S,
                               **CALIBRATION_4S),
}
"""The sets. ``steps``: vendored scripts and their arguments ({out}: the set's folder, {design}: its design folder);
``cli``: options of the injection tool's ``inject``; ``xset``: ``qc_inject/xset_inject.py <set>``. ``tau_s``,
``rise_s``, ``min_interval_s``, ``edge_s``, ``calibration_s`` (optional, ``KINETICS``): the events' kinetics and
calibration window where they are not the injection tool's defaults (iGluSnFR4f's: 0.024, 0, 0.1, 0.25, 4 s),
given to ``inject`` as its options (after ``cli``)
and to the vendored scripts as ``QC_INJ_KINETICS`` (JSON), which their ``InjectionSettings`` take. ``needs``: a set
whose truth the design reads (QC_TRUTH0), made first (and pruned after the run unless named too). ``env``: settings the scripts read from the environment (the
pairs design ran locally with 10 restarts, not its default 20: with them and the local truth the vendored scripts
write the local designs byte for byte)."""

KINETICS = ("tau_s", "rise_s", "min_interval_s", "edge_s", "calibration_s")
"""The kinetics a recipe may set, and the calibration window they need (the injection tool's settings and options
of these names)."""


def kinetics_of(recipe: dict) -> dict:
    """The kinetics a recipe sets (``KINETICS``), as floats; empty for the injection tool's defaults."""
    return {k: float(recipe[k]) for k in KINETICS if k in recipe}


def kinetics_args(recipe: dict) -> list:
    """The injection tool's options for a recipe's kinetics (``--tau-s 0.153 ...``)."""
    return [a for k, v in kinetics_of(recipe).items() for a in ("--" + k.replace("_", "-"), str(v))]


SILO_MODULES = ("bottleneck", "cv2")
"""Modules giant silo imports only when it needs them (localization's moving median, morphology): an
environment without them fails silo-localize after the originals' registrations, so they are checked first.
code/run installs them when the capsule's environment lacks them."""

ROOM_FACTOR = 3.0
"""Room a set needs on the results disk, in units of its original's raw data: the copy's raw files (1) and its
registration (about 1.25), with a margin."""


def run(cmd: list, log: Path, steps: list, name: str, env: dict | None = None) -> bool:
    """One step with its output appended to ``log``, recorded in ``steps``; True if it exited 0."""
    t0 = time.time()
    with open(log, "a") as f:
        f.write("\n$ " + " ".join(str(c) for c in cmd) + "\n")
        f.flush()
        code = subprocess.run([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT, env=env).returncode
    steps.append({"step": name, "exit_code": code, "seconds": round(time.time() - t0, 1)})
    print(f"  {name}: exit {code} ({time.time() - t0:.0f} s)", flush=True)
    return code == 0


def missing_modules(names) -> list:
    """The modules of ``names`` this Python cannot import (as giant's subprocesses, which inherit PYTHONPATH):
    each is imported, so one that is found but fails to load (a native extension, say) counts as missing."""
    out = []
    for m in names:
        try:
            importlib.import_module(m)
        except Exception:  # noqa: BLE001 - any failure to import is a missing module here
            out.append(m)
    return out


def pick_trials(raw: Path, dest: Path, first: int | None = None, numbers: list | None = None) -> list:
    """A folder ``dest`` with the raw files of the chosen trials of ``raw`` (every path, under their own trial
    numbers) and every file that is not a trial's: the lowest ``first`` trial numbers, or ``numbers``. Folders are
    made anew (the trial table's reference-stack search does not enter linked folders) and files linked. Returns
    the trial numbers kept."""
    raw = Path(raw)
    have = sorted({int(m.group(1)) for f in raw.rglob("*") for m in [TRIAL_FILE.search(f.name)] if m})
    if numbers:
        missing = sorted(set(int(n) for n in numbers) - set(have))
        if missing:
            raise ValueError(f"{raw} has no trial(s) {missing}")
        keep = sorted(int(n) for n in numbers)
    else:
        keep = have[: int(first)]
    if not keep:
        raise ValueError(f"no trial files in {raw}")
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
    return keep


def dir_link(target: Path, link: Path) -> None:
    """``link`` as a link to the folder ``target``: symbolic, or a junction where symbolic links need a right
    the user lacks (Windows)."""
    try:
        link.symlink_to(Path(target).resolve(), target_is_directory=True)
    except OSError:
        if os.name != "nt":
            raise
        import _winapi

        _winapi.CreateJunction(str(Path(target).resolve()), str(link))


def remove_link(link: Path) -> None:
    """Remove the link (symbolic or junction) ``link`` if there is one, never what it points to."""
    if link.is_symlink():
        link.unlink()
    elif getattr(os.path, "isjunction", lambda _: False)(link):
        os.rmdir(link)


def _is_link(path: Path) -> bool:
    return path.is_symlink() or getattr(os.path, "isjunction", lambda _: False)(path)


def blocked_original(out: Path, name: str) -> str:
    """What stands in the place of the original ``name`` in ``out`` and is neither a link nor an original an earlier
    run published (a folder with ``original.json``): an error message, else "". Changes nothing."""
    slot = out / name
    if not os.path.lexists(slot) or _is_link(slot) or (slot.is_dir() and (slot / "original.json").is_file()):
        return ""
    return f"{slot} is in the way of the original {name}"


def clear_original(out: Path, name: str) -> None:
    """Remove a link in the place of the original ``name``, or its folder from an earlier run (check with
    ``blocked_original`` first)."""
    slot = out / name
    remove_link(slot)
    if slot.is_dir() and (slot / "original.json").is_file():
        shutil.rmtree(slot)


def session_raw(data: Path, spec: dict) -> Path | None:
    """The raw folder of an original's session under ``data``: ``slap2/dynamic_data`` (the AIND layout), or the
    spec's own ``raw`` folder for data without it; None if it is not attached (or holds no .dat file)."""
    if spec.get("raw"):
        raw = Path(data) / spec["session"] / spec["raw"]
        return raw if raw.is_dir() and any(raw.glob("*.dat")) else None
    return dict(_sessions(data, spec["session"])).get(spec["session"])


def with_references(raw: Path, refs: Path, dest: Path) -> int:
    """A folder ``dest`` with every file of ``raw`` linked and the files of ``refs`` linked in ``dest/<refs'
    name>``: the trial-table builder searches for the reference stacks only below the .dat folder, and data from
    another lab may keep them beside it. The folders are made anew (the search does not enter linked folders).
    Returns the number of reference files linked."""
    refs = Path(refs)
    if not refs.is_dir():
        raise FileNotFoundError(f"no reference-stack folder {refs}")
    n = 0
    for src, to in ((Path(raw), Path(dest)), (refs, Path(dest) / refs.name)):
        for f in sorted(src.rglob("*")):
            target = to / f.relative_to(src)
            if f.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            _link(f, target)
            if src == refs:
                n += 1
    return n


def has_trial_files(raw: Path) -> bool:
    """Whether ``raw`` holds a file per trial (``-TRIALnnnnnn.dat``), not one long trial in chunks."""
    return any(TRIAL_FILE.search(f.name) for f in Path(raw).rglob("*.dat"))


def select_columns(full: Path, n: int, dest: Path, data_dir: Path | None = None) -> int:
    """``dest/trial_table.h5``: the first ``n`` trials (columns) of the trial table ``full``, with ``data_dir``
    as its raw folder (default: the table's own); returns the number kept."""
    import numpy as np
    from giant_python.io.hdf5 import load_struct_h5
    from giant_python.simulation.injection import write_copy_table

    table = load_struct_h5(full)
    k = min(int(n), np.atleast_2d(np.asarray(table["filename"], dtype=object)).shape[1])
    if k < 1:
        raise ValueError(f"{full} has no trials")
    Path(dest).mkdir(parents=True, exist_ok=True)  # write_copy_table does not make it
    write_copy_table(table, np.arange(k), Path(data_dir) if data_dir else Path(str(table["datadr"])), dest)
    return k


def chunks_needed(raw: Path, first_files: dict, need_lines: dict, opener=None) -> set:
    """Names of the chunk files of CYCLE-split recordings that hold lines 1..``need_lines[key]`` of each recording
    ``key`` (whose first chunk is ``first_files[key]``; slim_chunks uses one key per path and acquisition), and
    one chunk more (frames near the last trial's end read the lines after it). ``opener`` stands in for
    ``giant_python.io.slap2.open_slap2_file`` (tests)."""
    if opener is None:
        from giant_python.io.slap2 import open_slap2_file as opener
    keep = set()
    for d, name in first_files.items():
        reader = opener(Path(raw) / name)
        files = list(getattr(reader, "hDataFiles", None) or [reader])
        lines_per_cycle = int(files[0].header["linesPerCycle"])
        end = 0
        for i, df in enumerate(files):
            keep.add(Path(str(df.datFileName)).name)
            end += int(df.numCycles) * lines_per_cycle
            if end >= need_lines[d]:
                if i + 1 < len(files):
                    keep.add(Path(str(files[i + 1].datFileName)).name)
                break
    return keep


def slim_chunks(full: Path, n: int, raw: Path, dest: Path) -> tuple:
    """A folder ``dest`` with the chunks the first ``n`` trials of the trial table ``full`` need (chunks_needed)
    and every file of ``raw`` that is not a chunk (.meta, reference stacks); returns (kept, chunks in raw)."""
    import numpy as np
    from giant_python.io.hdf5 import load_struct_h5

    table = load_struct_h5(full)
    names = np.atleast_2d(np.asarray(table["filename"], dtype=object))
    k = min(int(n), names.shape[1])
    last = np.asarray(table["slap2_info"]["last_line"], dtype=float).reshape(names.shape)
    # every recording the chosen trials read (a path may have several, each with its own chunks and lines)
    first_files, need = {}, {}
    for d in range(names.shape[0]):
        for t in range(k):
            name = str(names[d, t]).strip()
            if name:
                first_files[(d, name)] = name
                need[(d, name)] = max(need.get((d, name), 0), int(last[d, t]))
    keep = chunks_needed(raw, first_files, need)
    raw = Path(raw)
    total = 0
    for f in sorted(raw.rglob("*")):
        to = dest / f.relative_to(raw)
        if f.is_dir():
            to.mkdir(parents=True, exist_ok=True)
            continue
        if f.suffix == ".dat":
            total += 1
            if f.name not in keep:
                continue
        to.parent.mkdir(parents=True, exist_ok=True)
        _link(f, to)
    return len(keep), total


def prepare_original(name: str, data: Path, work: Path, device: str) -> dict:
    """Trial table, registration (and SILo plan) of one original, in ``work/<name>``."""
    spec = ORIGINALS[name]
    dest = work / name
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    log, steps = dest / "original.log", []
    rep = {"original": name, **spec, "steps": steps}
    t0 = time.time()
    raw = session_raw(data, spec)
    if raw is None:
        where = f"{spec['session']}/{spec['raw']}" if spec.get("raw") else spec["session"]
        rep["error"] = f"session {where} is not attached under {data}"
        return rep
    if spec.get("refs"):  # data without the AIND layout: its reference stacks linked below its .dat files
        try:
            rep["reference_files"] = with_references(raw, Path(data) / spec["session"] / spec["refs"],
                                                     work / f"{name}_all")
        except OSError as e:
            rep["error"] = f"linking the session's files failed: {e}"
            return rep
        raw = work / f"{name}_all"
    if has_trial_files(raw) or spec.get("numbers"):
        try:
            rep["trial_numbers"] = pick_trials(raw, work / f"{name}_raw", spec.get("first"), spec.get("numbers"))
        except (ValueError, OSError) as e:
            rep["error"] = f"trial selection failed: {e}"
            return rep
        ok = run(GIANT + ["trial-table", work / f"{name}_raw", "--save-dir", dest], log, steps, "trial_table")
    else:  # one long trial in chunks: the builder's trials of the whole session, the first ones kept
        full = work / f"{name}_full"
        ok = run(GIANT + ["trial-table", raw, "--save-dir", full], log, steps, "trial_table")
        if ok:
            try:
                kept, total = slim_chunks(full / "trial_table.h5", spec["first"], raw, work / f"{name}_raw")
                k = select_columns(full / "trial_table.h5", spec["first"], dest, data_dir=work / f"{name}_raw")
            except (ValueError, OSError, KeyError) as e:
                rep["error"] = f"trial selection failed: {e}"
                return rep
            rep["trial_numbers"] = list(range(1, k + 1))
            rep["trials_from"] = "the session's trial table (no file per trial): its first trials"
            rep["chunks"] = {"kept": kept, "of": total}
    ok = ok and run(GIANT + ["register", dest / "trial_table.h5", "--compensate-online", "--device", device],
                    log, steps, "register")
    if ok and spec.get("plan"):
        env = dict(os.environ, OMP_NUM_THREADS="1")
        common = ["--moco-dir", dest / "motion_correction", "--work-dir", dest / "silo" / "work",
                  "--out-dir", dest / "silo" / "source_extraction", "--activity-channel", str(spec["channel"]),
                  "--verbose"]
        ok = run(GIANT + ["silo-localize", dest / "trial_table.h5", "--workers", str(spec.get("workers", 4))]
                 + common, log, steps,
                 "silo_localize", env)
        ok = ok and run(GIANT + ["silo-plan", dest / "trial_table.h5", "--workers", "2"] + common, log, steps,
                        "silo_plan", env)
    rep["registered_trial_paths"] = len(list((dest / "motion_correction").glob("*_ALIGNMENTDATA.h5")))
    rep["raw_gb"] = round(raw_bytes(dest / "trial_table.h5") / 1e9, 2)
    rep["seconds"] = round(time.time() - t0, 1)
    if not ok:
        rep["error"] = f"{steps[-1]['step']} failed (exit {steps[-1]['exit_code']}); see {name}/original.log"
    print(f"original {name}: {rep.get('error', 'done')} (trials {rep.get('trial_numbers')}, {rep['raw_gb']} GB raw, "
          f"{rep['seconds'] / 60:.1f} min)", flush=True)
    return rep


def make_set(name: str, out: Path, work: Path, device: str, done: dict) -> dict:
    """One injected set in ``out/<name>``: design, injection, registration, compare."""
    recipe = RECIPES[name]
    orig = work / recipe["original"]
    dest = out / name
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    log, steps = dest / "build.log", []
    rep = {"set": name, "original": recipe["original"], "recipe": recipe, "steps": steps}
    t0 = time.time()
    need = ROOM_FACTOR * raw_bytes(orig / "trial_table.h5")
    free = shutil.disk_usage(out).free
    if need > free:
        rep["error"] = f"not enough room: about {need / 1e9:.1f} GB needed, {free / 1e9:.1f} GB free"
        return finish(rep, dest, t0)
    env = dict(os.environ, QC_ORIG_TABLE=str(orig / "trial_table.h5"), INJ_DEVICE=device, **recipe.get("env", {}))
    env.pop("QC_INJ_KINETICS", None)  # only the recipe's own
    if kinetics_of(recipe):
        env["QC_INJ_KINETICS"] = json.dumps(kinetics_of(recipe))
    if recipe.get("needs"):
        if done.get(recipe["needs"], {"error": "not made"}).get("error"):
            rep["error"] = f"needs {recipe['needs']}, which was not made"
            return finish(rep, dest, t0)
        env["QC_TRUTH0"] = str(out / recipe["needs"] / "injection_truth.h5")
    design = work / f"{name}_design"
    if design.exists():
        shutil.rmtree(design)
    if recipe.get("xset"):
        # xset_inject.py reads QC_SETS/<set>_orig (registration and SILo plan) and writes QC_SETS/<set>: here
        # QC_SETS is OUT, with <set>_orig a link to the original's work folder for the step
        link = out / recipe["original"]
        why = blocked_original(out, recipe["original"])  # checked and cleared before the run; this is a guard
        if why:
            rep["error"] = why
            return finish(rep, dest, t0)
        clear_original(out, recipe["original"])
        dir_link(orig, link)
        try:
            ok = run([sys.executable, SCRIPTS / "xset_inject.py", name], log, steps, "inject",
                     dict(env, QC_SETS=str(out)))
        finally:
            remove_link(link)
    elif recipe.get("cli"):
        ok = run(INJECTION + ["inject", orig / "trial_table.h5", dest, "--device", device] + recipe["cli"]
                 + kinetics_args(recipe), log, steps, "inject", env)
    else:
        for step in recipe["steps"]:
            args = [a.format(out=dest, design=design) for a in step[1:]]
            ok = run([sys.executable, SCRIPTS / step[0]] + args, log, steps, step[0].removesuffix(".py"), env)
            if not ok:
                break
    if not ok:
        rep["error"] = f"{steps[-1]['step']} failed (exit {steps[-1]['exit_code']}); see {name}/build.log"
        return finish(rep, dest, t0)
    if design.is_dir():  # the design's files beside the copy, where the injection did not copy them itself
        for f in design.iterdir():
            if f.is_file() and not (dest / f.name).exists():
                shutil.copy2(f, dest / f.name)
    if not run(GIANT + ["register", dest / "trial_table.h5", "--compensate-online", "--device", device],
               log, steps, "register"):
        rep["error"] = f"registration of the copy failed; see {name}/build.log"
        return finish(rep, dest, t0)
    if not run(INJECTION + ["compare", dest], log, steps, "compare"):
        rep["error"] = f"injection compare failed; see {name}/build.log"
        return finish(rep, dest, t0)
    moco = dest / "motion_correction"
    rep["registered_trial_paths"] = len(list(moco.glob("*_ALIGNMENTDATA.h5")))
    rep["statistics_files"] = len(list(moco.glob("*_REGSTATS-*.h5")))
    if not rep["registered_trial_paths"]:
        rep["error"] = "no alignment files written"
    return finish(rep, dest, t0)


def finish(rep: dict, dest: Path, t0: float) -> dict:
    """Record a set's report in its folder. A failed set keeps only its report and log: none of its files (a trial
    table and alignment files, say) is left for predict_registered or the QC to take for a set."""
    rep["seconds"] = round(time.time() - t0, 1)
    if rep.get("error"):
        for item in dest.iterdir():
            if item.name not in ("recipe.json", "build.log"):
                shutil.rmtree(item) if item.is_dir() and not item.is_symlink() else item.unlink()
    (dest / "recipe.json").write_text(json.dumps(rep, indent=1, default=str))
    print(f"set {rep['set']}: {rep.get('error', 'done')} ({rep['seconds'] / 60:.1f} min)", flush=True)
    return rep


def prune_needed(rep: dict, dest: Path, for_sets: list) -> None:
    """A set made only for other sets' designs (not named): its folder keeps only its report and log, as a failed
    set's does, so that predict_registered and the QC take nothing of it for a set."""
    for item in dest.iterdir():
        if item.name not in ("recipe.json", "build.log"):
            shutil.rmtree(item) if item.is_dir() and not item.is_symlink() else item.unlink()
    rep["pruned"] = f"made only for the design of {', '.join(for_sets)}; its files were removed after the run"
    (dest / "recipe.json").write_text(json.dumps(rep, indent=1, default=str))
    print(f"set {rep['set']}: pruned (made only for {', '.join(for_sets)})", flush=True)


def publish_original(rep: dict, work: Path, out: Path) -> None:
    """An original's trial table and registration (not its SILo work or linked raw files) to ``out/<name>``; of a
    failed original only its log, which its error points to."""
    src, dest = work / rep["original"], out / rep["original"]
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    items = ("original.log",) if rep.get("error") else ("trial_table.h5", "motion_correction", "original.log")
    for item in items:
        if (src / item).exists():
            shutil.move(str(src / item), str(dest / item))
    (dest / "original.json").write_text(json.dumps(rep, indent=1, default=str))


def order_of(names: list) -> list:
    """The sets in the order they are made: one a design needs comes before it (and is made too)."""
    order = []
    for r in names:
        need = RECIPES[r].get("needs")
        if need and need not in order:
            order.append(need)
        if r not in order:
            order.append(r)
    return order


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("data", type=Path, help="the attached data assets (/root/capsule/data)")
    p.add_argument("out", type=Path, help="results folder (OUT): one folder per set and original")
    p.add_argument("--recipes", required=True, help=f"comma-separated sets: {', '.join(RECIPES)}")
    p.add_argument("--device", default="auto", help="registration and injection device (auto: cuda if present)")
    p.add_argument("--keep_work", type=int, default=0, help="1: keep OUT/_work (the originals' work folders)")
    args = p.parse_args(argv)
    names = [r.strip() for r in args.recipes.split(",") if r.strip()]
    unknown = [r for r in names if r not in RECIPES]
    if unknown or not names:
        print(f"unknown or no sets {unknown} (there are {', '.join(RECIPES)})", flush=True)
        return 2
    order = order_of(names)
    if any(ORIGINALS[RECIPES[n]["original"]].get("plan") for n in order):
        gone = missing_modules(SILO_MODULES)
        if gone:  # before any registration: giant silo-localize would fail on them after it
            stale = args.out / "stage_asset.json"
            if stale.exists():  # this run makes nothing: an earlier run's marker must not stand for it
                stale.unlink()
            print(f"the sets {', '.join(n for n in order if ORIGINALS[RECIPES[n]['original']].get('plan'))} need "
                  f"giant silo, which needs {', '.join(gone)}: not importable here (code/run installs them)",
                  flush=True)
            return 2
    if args.device == "auto":
        try:
            import torch

            args.device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            args.device = "cpu"
    info = {"giant_python_ref": os.environ.get("GIANT_PYTHON_REF", ""),
            "giant_python_commit": os.environ.get("GIANT_PYTHON_COMMIT", ""),
            "slap2_f0_network_commit": _git_commit(Path(__file__).resolve().parent),
            "online_compensation": True}
    args.out.mkdir(parents=True, exist_ok=True)
    # room for each original: every place checked before any is cleared (an earlier run's originals are
    # replaced; anything else stops the run before anything is made or deleted)
    used = list(dict.fromkeys(RECIPES[n]["original"] for n in order))
    blocked = [w for w in (blocked_original(args.out, o) for o in used) if w]
    if blocked:
        print("; ".join(blocked), flush=True)
        return 2
    for o in used:
        clear_original(args.out, o)
    work = args.out / "_work"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir()
    print(f"sets {', '.join(order)}; device {args.device}; GIAnT-Python {info['giant_python_ref']} -> "
          f"{info['giant_python_commit']}", flush=True)
    t0 = time.time()
    originals, done = {}, {}
    for name in order:
        oname = RECIPES[name]["original"]
        if oname not in originals:
            originals[oname] = prepare_original(oname, args.data, work, args.device)
        if originals[oname].get("error"):
            # the set's folder is made anew with only its report, as for any failed set: a complete set of an
            # earlier run in its place would be taken for this run's
            dest = args.out / name
            if dest.exists():
                shutil.rmtree(dest)
            dest.mkdir(parents=True)
            done[name] = finish({"set": name, "original": oname, "recipe": RECIPES[name], "steps": [],
                                 "error": f"original {oname}: {originals[oname]['error']}"}, dest, time.time())
            continue
        done[name] = make_set(name, args.out, work, args.device, done)
    for rep in originals.values():  # after every set: the copies read the originals where they were made
        publish_original(rep, work, args.out)
    for name in order:  # made only for a named set's design: not part of the asset
        if name not in names and not done[name].get("error"):
            prune_needed(done[name], args.out / name, [n for n in names if RECIPES[n].get("needs") == name])
    good = [n for n, r in done.items() if not r.get("error") and not r.get("pruned")]
    summary = {"sets": done, "originals": originals, "seconds": round(time.time() - t0, 1), **info}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    marker = args.out / "stage_asset.json"
    if good:  # what the folder is as an asset; with no set made it is none (the launcher makes no asset of it)
        marker.write_text(json.dumps(
            {"kind": "qc_inject", "format": STAGE_FORMAT, "made": time.strftime("%Y-%m-%dT%H:%M:%S"),
             "sets": good, "originals": [o for o, r in originals.items() if not r.get("error")],
             "layout": "<set>/{trial_table.h5, motion_correction/, raw/, injection_truth.h5, recipe.json}; "
                       "<original>/{trial_table.h5, motion_correction/, original.json} (raw: the session's own)",
             **info}, indent=1))
    elif marker.exists():
        marker.unlink()
    if not args.keep_work:
        shutil.rmtree(work, ignore_errors=True)
    bad = [n for n, r in done.items() if r.get("error")]
    print(f"made {len(good)} of {len(done)} sets in {(time.time() - t0) / 60:.1f} min"
          + (f"; failed: {', '.join(bad)}" if bad else ""), flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
