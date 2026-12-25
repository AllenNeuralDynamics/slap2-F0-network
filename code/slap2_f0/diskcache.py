"""What the loader's workers compute once and share: a folder for results that depend only on the input files.

Loader workers are separate processes, and the validation loaders start new ones at every validation, so what a
worker keeps in memory is computed again by each of them. With ``$SLAP2_F0_CACHE`` set (``train`` sets it to
``--gfpinj_cache``), the sessions' aligned and pooled maps (``sessionmaps``) and the focal-shift statistics
(``focus``) are kept there as files, named by their inputs' paths, sizes and times. Two workers may make the same
file at once: each writes its own, then publishes it.

``KeptItems`` keeps a validation set's windows, which are the same at every validation."""

from __future__ import annotations

import os
import pickle
import shutil
import uuid
from pathlib import Path
from typing import Callable, Optional

import torch
from torch.utils.data import Dataset

ENV = "SLAP2_F0_CACHE"


def cache_dir() -> Optional[Path]:
    """The shared cache folder, None without one."""
    d = os.environ.get(ENV, "")
    return Path(d) if d else None


def publish(path: Path, write: Callable) -> None:
    """``write(file)`` to a file of this process's own, then moved to ``path``. A cache that cannot be written (a
    full disk) or a file another process holds open costs only the time saved: no error."""
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(tmp, "wb") as f:
            write(f)
        os.replace(tmp, path)
    except (OSError, RuntimeError):  # torch.save raises a RuntimeError when its file cannot be written
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


MIN_FREE_GB = 20.0
"""``KeptItems`` keeps nothing more once the disk has less than this free: checkpoints and logs come first."""


class KeptItems(Dataset):
    """``dataset`` with its items kept in ``folder`` after their first use. Only for a dataset that gives the same
    item for the same index every time, and for a folder of its own: nothing here tells one dataset's items from
    another's."""

    def __init__(self, dataset, folder, min_free_gb: float = MIN_FREE_GB):
        self.dataset, self.folder, self.min_free_gb = dataset, Path(folder), float(min_free_gb)

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, i: int) -> dict:
        path = self.folder / f"{int(i)}.pt"
        if path.exists():
            try:
                return torch.load(path, weights_only=True)
            except (OSError, RuntimeError, EOFError, pickle.UnpicklingError):  # unreadable: made again
                pass
        item = self.dataset[i]
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            room = shutil.disk_usage(self.folder).free > self.min_free_gb * 2**30
        except OSError:  # a disk that cannot be written: the item is only not kept
            room = False
        if room:
            publish(path, lambda f: torch.save(item, f))
        return item
