"""The released checkpoints of the F0 network, by name.

The weights are assets of this repository's GitHub releases. A network's name
says what it was trained for: indicator, frame rate, version
(``iGluSnFR4f_80Hz_v3``, ``iGluSnFR4s_80Hz_v2``); the earlier ``s8_ft``,
``s7_ft`` and ``s6_ft`` are for iGluSnFR4f at 80 Hz too. A ``--ckpt`` value that is not an existing file
but a released name is downloaded once into the cache folder
(``$SLAP2_F0_CKPT_CACHE``, default ``~/.cache/slap2_f0/checkpoints``), its
sha256 is checked, and the cached file is used from then on.
``slap2-f0 checkpoint NAME`` does the same and prints the file's path, for
programs that need a path (``giant silo --f0-ckpt``).

A checkpoint records the indicator it was trained for (``indicator``:
name, decay time constant ``tau_s``, ``frame_hz`` and the blind window's
``gap``; ``indicator_of``). Checkpoints from before the key are iGluSnFR4f
(tau 24 ms) at 80 Hz. The baseline files written from a checkpoint carry the
same as attributes (``baseline_attrs``: ``f0_indicator``, ``f0_tau_s``,
``f0_gap``, ``f0_frame_hz``), so that GIAnT-Python can warn when they do not
match the recording.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import re
import shutil
import tempfile
import time
import urllib.request
from pathlib import Path

RELEASE_URL = "https://github.com/AllenNeuralDynamics/slap2-F0-network/releases/download"
# torch.load(weights_only=True) keeps crafted files from running code only from torch 2.6 on
# (CVE-2025-32434); the Code Ocean images still have 2.4, so older versions are allowed, with a warning
SAFE_LOAD_TORCH = (2, 6)
CURRENT = "iGluSnFR4f_80Hz_v3"
"""The network for iGluSnFR4f recordings, and ``slap2-f0 checkpoint``'s default. iGluSnFR4s has its own
(``iGluSnFR4s_80Hz_v2``)."""
# name -> (release tag, file name, sha256)
RELEASED = {
    "iGluSnFR4f_80Hz_v3": ("iGluSnFR4f_80Hz_v3", "slap2_f0_iGluSnFR4f_80Hz_v3.pt",
                           "c4ce6623d0cc4bb79a7d5cf141c8050afe3ccbe3b79e9b67d22cead4b0df7ff9"),
    "iGluSnFR4f_80Hz_v2": ("iGluSnFR4f_80Hz_v2", "slap2_f0_iGluSnFR4f_80Hz_v2.pt",
                           "c299cd7241bdcdcf81fc02dbea7b949c1a86981ab32ab2ffcc790497d96c4e39"),
    "iGluSnFR4s_80Hz_v2": ("iGluSnFR4s_80Hz_v2", "slap2_f0_iGluSnFR4s_80Hz_v2.pt",
                           "6da175583bb0eddcd5a75a305deb5bf917a56fc2f65370fe1324ebf6fb159796"),
    "iGluSnFR4s_80Hz_v1": ("iGluSnFR4s_80Hz_v1", "slap2_f0_iGluSnFR4s_80Hz_v1.pt",
                           "4da8408570a4d95013913498e872a359ff91f10c2d3d416a160695c0cad4baa6"),
    "iGluSnFR4f_80Hz_v1": ("iGluSnFR4f_80Hz_v1", "slap2_f0_iGluSnFR4f_80Hz_v1.pt",
                           "aced7de06985bcb6483b25b66604541cc77d49e2b3a46b195dfa62c839ab82ca"),
    "s8_ft": ("s8_ft", "slap2_f0_s8_ft.pt", "c7b17ed845d92c5aa5ffe79db7b815c80d65c6e210c35793a31dba1e9b48df22"),
    "s7_ft": ("s7_ft", "slap2_f0_s7_ft.pt", "196353df71c591e811eb1b69b76dee7398d0e0e71e28eb9ef98c08e9667b8e51"),
    "s6_ft": ("s7_ft", "slap2_f0_s6_ft.pt", "7f0658ef51e4c32a0332586bfa495a97bd13c44f3a62fbc9ef35fab731fb543d"),
}


INDICATOR = "iGluSnFR4f"
"""The indicator of a checkpoint without an ``indicator`` record (every checkpoint before iGluSnFR4s)."""
INDICATOR_TAU_S = 0.024
"""Its decay time constant, s (SILo's tau_s)."""
FRAME_HZ = 80.0
"""The frame rate of every checkpoint: the 80 Hz registered movies."""
DEFAULT_GAP = 8
"""``ModelConfig.gap`` where a checkpoint's config does not give it."""


def indicator_record(name: str = INDICATOR, tau_s: float = INDICATOR_TAU_S, gap: int = DEFAULT_GAP,
                     frame_hz: float = FRAME_HZ) -> dict:
    """The ``indicator`` entry a checkpoint is saved with: the indicator it was trained for, its decay time
    constant (s), the frame rate and the blind window's gap (frames on each side). A decay or frame rate that is
    not finite and positive, a negative gap or an empty name is refused (ValueError)."""
    tau_s, frame_hz, gap = float(tau_s), float(frame_hz), int(gap)
    if not (math.isfinite(tau_s) and tau_s > 0 and math.isfinite(frame_hz) and frame_hz > 0 and gap >= 0
            and str(name).strip()):
        raise ValueError(f"indicator {name!r}: tau_s and frame_hz must be finite and positive and the gap >= 0, not "
                         f"{tau_s}, {frame_hz}, {gap}")
    return {"name": str(name), "tau_s": tau_s, "frame_hz": frame_hz, "gap": gap}


def indicator_of(ck: dict) -> dict:
    """A loaded checkpoint's indicator record (``indicator_record``): its own, else iGluSnFR4f, 24 ms, 80 Hz.
    The gap is always the model's (``config["gap"]``), which is what the network hides."""
    rec = ck.get("indicator") or {}
    cfg = ck.get("config") or {}
    gap = cfg.get("gap", rec.get("gap", DEFAULT_GAP))
    return indicator_record(rec.get("name", INDICATOR), rec.get("tau_s", INDICATOR_TAU_S), int(gap),
                            rec.get("frame_hz", FRAME_HZ))


def baseline_attrs(ck: dict) -> dict:
    """The attributes a baseline file written from the checkpoint ``ck`` carries (``f0_indicator``,
    ``f0_tau_s``, ``f0_gap``, ``f0_frame_hz``), read by GIAnT-Python to warn on a mismatch with the recording."""
    rec = indicator_of(ck)
    return {"f0_indicator": rec["name"], "f0_tau_s": rec["tau_s"], "f0_gap": rec["gap"],
            "f0_frame_hz": rec["frame_hz"]}


def agreed_indicator(cks: list, weights: list, names: list | None = None) -> dict:
    """The indicator record (``indicator_of``) that the checkpoints with a nonzero weight share, for a weighted
    average of them (``average``, ``avg:``); a checkpoint without a record counts as iGluSnFR4f. Stops when they
    differ. With every weight zero, the first checkpoint's (the average itself refuses such weights)."""
    names = names or [f"checkpoint {i + 1}" for i in range(len(cks))]
    used = [(n, indicator_of(ck)) for n, ck, w in zip(names, cks, weights) if float(w) != 0]
    if not used:
        return indicator_of(cks[0]) if cks else indicator_record()
    for n, rec in used[1:]:
        if rec != used[0][1]:
            raise SystemExit(f"{n} was trained for {rec}, {used[0][0]} for {used[0][1]}: checkpoints of different "
                             "indicators (or blind windows) cannot be averaged")
    return used[0][1]


def describe_indicator(ck: dict) -> str:
    """One line naming the checkpoint's indicator, tau and blind window, for logs."""
    rec = indicator_of(ck)
    note = "" if ck.get("indicator") else " (no indicator record: read as iGluSnFR4f)"
    return (f"indicator {rec['name']}, tau {1000 * rec['tau_s']:g} ms, blind window +-{rec['gap']} frames at "
            f"{rec['frame_hz']:g} Hz{note}")


def cache_dir() -> Path:
    """Where released checkpoints are kept after their download."""
    env = os.environ.get("SLAP2_F0_CKPT_CACHE")
    return Path(env) if env else Path.home() / ".cache" / "slap2_f0" / "checkpoints"


def sha256(path: str | Path) -> str:
    """The file's sha256, hex."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def url(name: str) -> str:
    """The download address of a released checkpoint."""
    tag, fname, _ = RELEASED[name]
    return f"{RELEASE_URL}/{tag}/{fname}"


def fetch(name: str, dest: str | Path | None = None) -> Path:
    """The local file of a released checkpoint: the cached one if its sha256
    is right, else downloaded (to a temporary file of this call's own, checked,
    then renamed over the cached name in one step, so a failed, corrupted or
    concurrent download never leaves a partial or unchecked file there)."""
    if name not in RELEASED:
        raise KeyError(f"{name} is not a released checkpoint ({', '.join(RELEASED)})")
    _, fname, digest = RELEASED[name]
    folder = Path(dest) if dest else cache_dir()
    out = folder / fname
    if _checked(out, digest):
        return out
    folder.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f"{fname}.", suffix=".part", dir=folder)
    tmp = Path(tmp)
    try:
        with os.fdopen(fd, "wb") as f, urllib.request.urlopen(url(name), timeout=60) as r:  # the file is closed if the request fails
            shutil.copyfileobj(r, f)
        got = sha256(tmp)
        if got != digest:
            raise RuntimeError(f"{url(name)}: sha256 {got}, expected {digest}; the file was not kept")
        _put_in_place(tmp, out, digest)
    finally:
        tmp.unlink(missing_ok=True)
    return out


def _checked(path: Path, digest: str) -> bool:
    """Whether the file is there with this sha256 (False while another call is
    replacing it, on Windows)."""
    try:
        return path.is_file() and sha256(path) == digest
    except PermissionError:
        return False


def _put_in_place(tmp: Path, out: Path, digest: str, tries: int = 100) -> None:
    """Rename the checked download over the cached name. On Windows the rename
    is refused while another call has that file open or is renaming its own
    copy there; then the call retries for up to 10 s, and stops as soon as the
    cached file is a checked one (only complete, checked files are ever put
    there)."""
    for _ in range(tries):
        try:
            os.replace(tmp, out)
            return
        except PermissionError:
            if _checked(out, digest):
                return
            time.sleep(0.1)
    raise PermissionError(f"could not put the downloaded {out.name} in place in {out.parent}")


def torch_loads_safely(version: str | None = None) -> bool:
    """Whether this torch's ``weights_only=True`` load is safe for untrusted
    files (2.6 or later)."""
    if version is None:
        import torch

        version = torch.__version__
    parts = re.findall(r"\d+", version)[:2]
    return tuple(int(x) for x in parts) >= SAFE_LOAD_TORCH


def resolve(ckpt: str | Path) -> Path:
    """A checkpoint argument as a file: an existing path as it is, a released
    name through ``fetch``."""
    p = Path(ckpt)
    if p.is_file():
        return p
    if str(ckpt) in RELEASED:
        return fetch(str(ckpt))
    raise FileNotFoundError(f"no checkpoint file {ckpt} (released checkpoints by name: {', '.join(RELEASED)})")


def add_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("names", nargs="*", default=[CURRENT],
                   help=f"released checkpoints ({', '.join(RELEASED)}; default {CURRENT})")
    p.add_argument("--dest", default="", help="download into this folder instead of the cache folder")


def run(args: argparse.Namespace) -> None:
    """Print the local path of each named checkpoint, downloading it first if needed."""
    for name in args.names:
        print(fetch(name, args.dest or None))
