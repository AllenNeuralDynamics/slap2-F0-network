"""Training windows of several kinds in fixed shares.

The next network is trained on three kinds of windows: sensor recordings
with the loss masked during activity, GFP recordings with injected events
and virtual trials (``data.WindowDataset``, ``virtualdata.
VirtualWindowDataset``). ``MixedWindows`` gives every kind a fixed share of
the windows, whatever amount of data stands behind it, instead of one
probability per window and draws by the minutes available. The shares hold
over any stretch of batches: the kinds of a batch's items are laid out by
their accumulated claims (the kind that is owed most gets the next item),
so a kind's count in the first ``n`` batches is within one item of its
share, and no batch depends on chance for its composition.

Each kind's items are numbered on their own: the kind's dataset sees the
indices 0, 1, 2, ... in order. A kind whose consecutive items share a costly
state, as ``per_trial`` items of ``VirtualWindowDataset`` share one rendered
trial, is numbered so that the items of one group reach one loader worker:
a ``DataLoader`` hands batch ``j`` to worker ``j mod workers``, so the
batches are split into as many lanes as there are workers, and a group's
items are consecutive within a lane. If a loader hands the batches out
otherwise the items are the same; only renders are repeated.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset


def parse_shares(spec: str) -> dict:
    """``"real=0.4,virtual=0.5,gfp=0.1"`` -> the kinds and their shares, in
    the order given (any positive scale; kinds with share 0 are left out)."""
    out = {}
    for part in spec.split(","):
        name, _, value = part.strip().partition("=")
        if not name:
            continue
        share = float(value) if value else 1.0
        if not np.isfinite(share) or share < 0:
            raise ValueError(f"the share of {name} must be a number >= 0, not {value!r}")
        if name in out:
            raise ValueError(f"{name} is listed twice")
        if share > 0:
            out[name] = share
    if not out:
        raise ValueError(f"no kind with a positive share in {spec!r}")
    return out


def layout(shares: Sequence[float], n_batches: int, batch: int) -> np.ndarray:
    """How many items of each kind every batch holds: ``(n_batches, kinds)``
    int, each row summing to ``batch``. Every item goes to the kind that is
    owed most (its share of the items so far, less what it got), the first
    of equals."""
    f = np.asarray(shares, np.float64)
    f = f / f.sum()
    owed = np.zeros(f.size)
    out = np.zeros((n_batches, f.size), np.int64)
    for b in range(n_batches):
        owed += batch * f
        for _ in range(batch):
            k = int(np.argmax(owed))
            owed[k] -= 1
            out[b, k] += 1
    return out


class MixedWindows(Dataset):
    """Items of several window datasets in fixed shares (module docstring).

    Parameters
    ----------
    parts : dict
        Kind -> its dataset. The datasets' own lengths do not matter: a
        kind's items are its dataset's items 0, 1, 2, ...
    shares : dict
        Kind -> its share of the items (any positive scale); the kinds are
        taken in this order. Every kind needs its dataset.
    length : int
        Items.
    batch : int
        The loader's batch size: the shares are laid out per batch.
    lanes : int
        The loader's workers (at least 1), for the grouped kinds.
    grouped : dict, optional
        Kind -> how many consecutive items share a state (default: the
        dataset's ``per_trial``, 1 without it).
    keys : sequence of str, optional
        The fields of an item (default: whatever each dataset gives; the
        kinds must then agree, or the batches cannot be formed). An item
        without the paired fields of ``gfpinject`` items (``pair``,
        ``pair_<field>``) gets ``pair`` 0 and zeros shaped as its own
        ``<field>`` (``fill_pairs``), so that kinds with and without an
        original window share a batch.

    An item also carries ``kind``: the index of its kind in ``names``.
    """

    def __init__(self, parts: dict, shares: dict, length: int, batch: int = 1, lanes: int = 1,
                 grouped: Optional[dict] = None, keys: Optional[Sequence[str]] = None):
        missing = [k for k in shares if k not in parts]
        if missing:
            raise ValueError(f"no dataset for {', '.join(missing)}")
        self.names = [k for k, v in shares.items() if v > 0]
        if not self.names:
            raise ValueError("no kind with a positive share")
        self.parts = {k: parts[k] for k in self.names}
        self.shares = np.array([float(shares[k]) for k in self.names])
        self.shares = self.shares / self.shares.sum()
        self.length, self.batch, self.lanes = int(length), max(int(batch), 1), max(int(lanes), 1)
        self.keys = None if keys is None else tuple(keys)
        per = [max(int((grouped or {}).get(k, getattr(parts[k], "per_trial", 1))), 1) for k in self.names]
        n_batches = -(-self.length // self.batch)
        counts = layout(self.shares, n_batches, self.batch)
        self.kind = np.repeat(np.tile(np.arange(len(self.names)), n_batches), counts.ravel()).astype(np.int16)
        self.index = np.zeros(self.kind.size, np.int64)
        lane = np.repeat(np.arange(n_batches) % self.lanes, self.batch)
        for k, group in enumerate(per):
            mine = self.kind == k
            if group == 1:
                self.index[mine] = np.arange(int(mine.sum()))
                continue
            for ln in range(self.lanes):  # a group's items are consecutive within a lane
                sel = mine & (lane == ln)
                c = np.arange(int(sel.sum()))
                self.index[sel] = ((c // group) * self.lanes + ln) * group + c % group

    def __len__(self) -> int:
        return self.length

    def counts(self) -> dict:
        """Items per kind."""
        return {k: int((self.kind[:self.length] == i).sum()) for i, k in enumerate(self.names)}

    def __getitem__(self, i: int) -> dict:
        k = int(self.kind[i])
        name = self.names[k]
        item = self.parts[name][int(self.index[i])]
        if self.keys is not None:
            missing = [key for key in self.keys if key not in item]
            if missing:
                item = {**item, **fill_pairs(item, missing)}
                missing = [key for key in self.keys if key not in item]
            if missing:
                raise KeyError(f"items of kind {name} lack {', '.join(missing)}")
            item = {key: item[key] for key in self.keys}
        item["kind"] = torch.tensor(k, dtype=torch.uint8)
        return item


def fill_pairs(item: dict, missing: Sequence[str]) -> dict:
    """The paired fields (``gfpinject.pair_keys``) an item lacks: ``pair`` 0 (no original window) and
    ``pair_<field>`` zeros shaped as the item's ``<field>``. Other missing fields are not filled."""
    out = {}
    for key in missing:
        if key == "pair":
            out[key] = torch.tensor(0.0)
        elif key.startswith("pair_") and key[len("pair_"):] in item:
            out[key] = torch.zeros_like(item[key[len("pair_"):]])
    return out
