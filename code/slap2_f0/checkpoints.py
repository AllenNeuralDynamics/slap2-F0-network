"""The released checkpoints of the F0 network, by name.

The weights are assets of this repository's GitHub release ``s7_ft``. A
``--ckpt`` value that is not an existing file but a released name (``s7_ft``,
``s6_ft``) is downloaded once into the cache folder
(``$SLAP2_F0_CKPT_CACHE``, default ``~/.cache/slap2_f0/checkpoints``), its
sha256 is checked, and the cached file is used from then on.
``slap2-f0 checkpoint NAME`` does the same and prints the file's path, for
programs that need a path (``giant silo --f0-ckpt``).
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import urllib.request
from pathlib import Path

RELEASE_URL = "https://github.com/AllenNeuralDynamics/slap2-F0-network/releases/download"
CURRENT = "s7_ft"
# name -> (release tag, file name, sha256)
RELEASED = {
    "s7_ft": ("s7_ft", "slap2_f0_s7_ft.pt", "196353df71c591e811eb1b69b76dee7398d0e0e71e28eb9ef98c08e9667b8e51"),
    "s6_ft": ("s7_ft", "slap2_f0_s6_ft.pt", "7f0658ef51e4c32a0332586bfa495a97bd13c44f3a62fbc9ef35fab731fb543d"),
}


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
    is right, else downloaded (to a temporary name, checked, then renamed, so
    a failed or corrupted download never takes the file's place)."""
    if name not in RELEASED:
        raise KeyError(f"{name} is not a released checkpoint ({', '.join(RELEASED)})")
    _, fname, digest = RELEASED[name]
    folder = Path(dest) if dest else cache_dir()
    out = folder / fname
    if out.is_file() and sha256(out) == digest:
        return out
    folder.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f"{fname}.part{os.getpid()}")
    try:
        with urllib.request.urlopen(url(name), timeout=60) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f)
        got = sha256(tmp)
        if got != digest:
            raise RuntimeError(f"{url(name)}: sha256 {got}, expected {digest}; the file was not kept")
        os.replace(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)
    return out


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
