"""Motion discards from the loss of in-focus structure (focal shifts), as in GIAnT.

A port of GIAnT-Python's ``registration.focus`` (the statistic) and
``extraction.raster.discards`` (the rule), SILo's default since
GIAnT-Python#151 (December 2026), so that the network's inputs are masked as
SILo masks them (``registered.load_registered``). The two are kept equal:
GIAnT-Python does not import slap2-f0, and slap2-f0 does not import GIAnT.

The statistic. Each frame of each channel is fitted, by weighted least
squares, as ``g * T + a * H``. T is the mean image of the frame's chunk (at
most 10 s, recNegErr's chunks), H = T - blur(T) its structure finer than
:data:`SCALE_PX` (8 pixels), and the weights 1 / (T + 0.5) those of photon
counts. loss = -a / g is the share of the chunk's fine structure that the
frame has lost relative to its gain: about 0 for a frame like the others,
0.1 for one whose in-focus structure is 10% dimmer. Registration (GIAnT-Python
since December 2026) saves it in the alignment file (``focusLoss``, frames x
channels); ``giant focus-stats`` saves it for older registrations in a
sidecar, ``<stem>_FOCUS-<rate>.h5``; without either it is computed here from
the registered movie.

The rule. Each channel's loss has its 4 s running median (truncated at the
trial's ends) subtracted; the channels of a path, then the trial's paths
(DMDs, which image at the same times and share the brain's motion), are
averaged with inverse-variance weights. A frame is discarded when the pooled
loss exceeds :attr:`FocusRule.loss_thresh` (10%) and :attr:`FocusRule.z_thresh`
(4) robust SDs of the frame-to-frame noise; neighbours within about 25 ms whose
loss exceeds half the threshold join it, and gaps of up to about 50 ms are
closed, as in recNegErr's rule (``registered.discard_frames``).
"""

from __future__ import annotations

import hashlib
import math
import re
import warnings
from collections import OrderedDict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

from .diskcache import cache_dir, publish
from .io import read_pages_direct

SCALE_PX = 8.0
"""Gaussian SD (pixels) below which image structure counts as fine."""

CHUNK_S = 10.0
"""Longest template chunk (seconds), as recNegErr's."""

TEMPLATE_NAN_FRACTION = 0.2
"""A template pixel is missing where more of the chunk's frames are NaN."""

MIN_PIXELS = 64
"""Fewest template pixels a fit uses; fewer give NaN."""

FOCUS_VERSION = 1
"""Version of the statistic's definition (GIAnT-Python's); saved ones of another are computed again."""

LOSS_FIELD = "focusLoss"
GAIN_FIELD = "focusGain"

SD_FLOOR = 1e-6
"""Least noise SD of a loss series: a series without noise is judged against this."""

RULES = ("focus", "recnegerr")
"""The motion-discard rules: SILo's default (focus) and MATLAB's (recNegErr)."""

_BLOCK_FRAMES = 64
_KEEP_BYTES = 2**30  # a chunk whose pixels with data fit in this is read once, not twice


@dataclass(frozen=True)
class FocusRule:
    """Thresholds of the focal-shift discards (GIAnT-Python's
    ``focus_loss_thresh`` and ``focus_z_thresh``)."""

    loss_thresh: float = 0.1
    z_thresh: float = 4.0


# ---------------------------------------------------------------- statistic

def chunk_bounds(n_frames: int, align_hz: float) -> list[tuple[int, int]]:
    """recNegErr's template chunks: at most 10 s, of nearly equal length,
    as zero-based [start, stop) frame ranges."""
    if n_frames <= 0:
        return []
    n_chunks = math.ceil(n_frames / (align_hz * CHUNK_S))
    e = np.linspace(1, n_frames + 1, n_chunks + 1)
    edges = (np.sign(e) * np.floor(np.abs(e) + 0.5)).astype(int) - 1  # MATLAB round
    return [(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:]) if b > a]


def nan_blur(image: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur that ignores NaN pixels (and keeps them NaN), float64."""
    from scipy.ndimage import gaussian_filter

    ok = np.isfinite(image)
    num = gaussian_filter(np.where(ok, image, 0.0).astype(np.float64), sigma)
    den = gaussian_filter(ok.astype(np.float64), sigma)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = num / den
    out[~ok] = np.nan
    return out


class _ChunkFit:
    """The template of one channel in one chunk and the fit of frames to it."""

    def __init__(self, total: np.ndarray, count: np.ndarray, n_frames: int) -> None:
        with np.errstate(divide="ignore", invalid="ignore"):
            t = total / count
        t[(n_frames - count) > TEMPLATE_NAN_FRACTION * n_frames] = np.nan
        valid = np.isfinite(t) & (t > 0)
        self.idx = np.flatnonzero(valid.ravel())
        if self.idx.size < MIN_PIXELS:
            self.idx = np.zeros(0, int)
            return
        fine = (t - nan_blur(t, SCALE_PX)).ravel()[self.idx]
        tv = t.ravel()[self.idx]
        w = 1.0 / (tv + 0.5)
        self.wt, self.wh = w * tv, w * fine
        self.c_tt, self.c_th, self.c_hh = self.wt * tv, self.wt * fine, self.wh * fine

    def fit(self, frames: np.ndarray, at: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Fit (frames, pixels) to g T + a H: g and -a / g per frame (NaN
        where the fit is undetermined). ``at``: where the template's pixels
        are in ``frames``, if it does not hold every pixel."""
        at = self.idx if at is None else at
        k = frames.shape[0]
        if self.idx.size == 0:
            return np.full(k, np.nan), np.full(k, np.nan)
        a11, a12, a22, b1, b2 = np.zeros((5, k))
        s_tt, s_th, s_hh = self.c_tt.sum(), self.c_th.sum(), self.c_hh.sum()
        for i, frame in enumerate(frames):  # frame by frame, and the sums less the missing pixels': a tenth of the time
            f = frame[at].astype(np.float64)
            miss = np.flatnonzero(~np.isfinite(f))
            f[miss] = 0.0
            if 2 * miss.size > f.size:  # few pixels left: summed themselves, exact where none is left
                ok = np.ones(f.size, bool)
                ok[miss] = False
                a11[i], a12[i], a22[i] = self.c_tt[ok].sum(), self.c_th[ok].sum(), self.c_hh[ok].sum()
            else:
                a11[i] = s_tt - self.c_tt[miss].sum()
                a12[i] = s_th - self.c_th[miss].sum()
                a22[i] = s_hh - self.c_hh[miss].sum()
            b1[i], b2[i] = f @ self.wt, f @ self.wh
        with np.errstate(divide="ignore", invalid="ignore"):
            det = a11 * a22 - a12**2
            g = (a22 * b1 - a12 * b2) / det
            a = (a11 * b2 - a12 * b1) / det
            loss = -a / g
        bad = ~(det > 0) | ~np.isfinite(loss)
        g[bad] = np.nan
        loss[bad] = np.nan
        return g, loss


class _Movie:
    """Frames of a registered movie (HDF5 /data or TIFF pages, channels
    interleaved), or of an array (frames, channels, rows, cols)."""

    def __init__(self, source, num_channels: int) -> None:
        self.nc = int(num_channels)
        self._h5 = self._tif = self._arr = None
        if isinstance(source, np.ndarray):
            self._arr = source
            self.n_frames = source.shape[0]
            self.shape = source.shape[2:]
            return
        path = Path(source)
        if path.suffix == ".h5":
            self._h5 = h5py.File(path, "r")
            self._ds = self._h5[next(iter(self._h5.keys()))]
            n_pages = self._ds.shape[0]
            self.shape = self._ds.shape[1:]
        else:
            import tifffile

            self._tif = tifffile.TiffFile(path)
            n_pages = len(self._tif.pages)
            self.shape = self._tif.pages[0].shape
        self.n_frames = n_pages // self.nc

    def read(self, a: int, b: int) -> np.ndarray:
        """Frames a to b - 1 as (frames, channels, pixels) float32."""
        if self._arr is not None:
            x = self._arr[a:b]
        elif self._h5 is not None:
            x = read_pages_direct(self._ds, range(a * self.nc, b * self.nc))
            if x is None:
                x = self._ds[a * self.nc: b * self.nc]
        else:
            x = self._tif.asarray(key=range(a * self.nc, b * self.nc))
        return np.asarray(x, np.float32).reshape(b - a, self.nc, -1)

    def close(self) -> None:
        if self._h5 is not None:
            self._h5.close()
        if self._tif is not None:
            self._tif.close()


def _blocks(a: int, b: int) -> Iterator[tuple[int, int]]:
    for s in range(a, b, _BLOCK_FRAMES):
        yield s, min(s + _BLOCK_FRAMES, b)


def focus_statistics(movie, num_channels: int, align_hz: float) -> tuple[np.ndarray, np.ndarray]:
    """Each frame's gain and loss of fine structure per channel, (frames,
    channels) float64 each, of a registered movie (path) or of its frames
    (frames, channels, rows, cols). NaN where a frame or template has too few
    pixels. GIAnT-Python's ``focus_statistics``."""
    mv = _Movie(movie, num_channels)
    try:
        n, nc = mv.n_frames, mv.nc
        n_pix = int(np.prod(mv.shape))
        gain = np.full((n, nc), np.nan)
        loss = np.full((n, nc), np.nan)
        for a, b in chunk_bounds(n, align_hz):
            held, seen = [], None
            total = np.zeros((nc, n_pix))
            count = np.zeros((nc, n_pix))
            for s, e in _blocks(a, b):
                x = mv.read(s, e)
                block = np.zeros((nc, n_pix), np.float32)  # the block's float32 sums, frame by frame
                for frame in x:
                    ok = np.isfinite(frame)
                    block += np.where(ok, frame, np.float32(0))
                    count += ok
                total += block
                if seen is None:  # the pixels with data in the first block: nearly always the template's
                    seen = [np.flatnonzero(np.isfinite(x[:, c]).any(0)) for c in range(nc)]
                    keep = sum(p.size for p in seen) * 4 * (b - a) <= _KEEP_BYTES
                if keep:
                    held.append([x[:, c][:, seen[c]] for c in range(nc)])
            fits = [_ChunkFit(total[c].reshape(mv.shape), count[c].reshape(mv.shape), b - a) for c in range(nc)]
            if seen is None or not all(np.isin(f.idx, p, assume_unique=True).all() for f, p in zip(fits, seen)):
                keep = False  # a template pixel without data in the whole first block: read again
            for i, (s, e) in enumerate(_blocks(a, b)):
                x = None if keep else mv.read(s, e)
                for c in range(nc):
                    gain[s:e, c], loss[s:e, c] = (fits[c].fit(held[i][c], np.searchsorted(seen[c], fits[c].idx))
                                                  if keep else fits[c].fit(x[:, c]))
        return gain, loss
    finally:
        mv.close()


# ------------------------------------------------------- saved statistics

def _oriented(x: np.ndarray, num_channels: int | None) -> np.ndarray:
    """MATLAB frames x channels as stored (channels, frames), back to (frames, channels)."""
    x = np.asarray(x, np.float64)
    if x.ndim == 1:
        return x[:, None]
    if num_channels is not None and x.shape[0] == num_channels and x.shape[1] != num_channels:
        return x.T
    return x


def _read_loss(grp, num_channels: int | None) -> np.ndarray | None:
    """The (frames, channels) loss of the current version saved in a group, or None."""
    if LOSS_FIELD not in grp or GAIN_FIELD not in grp:
        return None
    if int(grp[LOSS_FIELD].attrs.get("focus_version", 0)) != FOCUS_VERSION:
        return None
    return _oriented(grp[LOSS_FIELD][()], num_channels)


def registered_movie(moco_dir: str | Path, stem: str, align_hz: float | None = None) -> Path | None:
    """The registered movie GIAnT computes a trial-path's statistic from: the
    one at the alignment's rate before one at another, a TIFF before an HDF5
    file (GIAnT-Python's ``registered_movie``; ``registered_movies``, which
    picks the movie the network reads, prefers the newer file instead)."""
    found = [p for p in sorted(Path(moco_dir).glob(f"{stem}_REGISTERED_DOWNSAMPLED-*"))
             if p.suffix in (".tif", ".h5")]
    rate = None if align_hz is None else f"-{align_hz:g}Hz"
    found.sort(key=lambda p: (rate is not None and not p.stem.endswith(rate), p.suffix != ".tif"))
    return found[0] if found else None


def sidecar_path(movie_path: str | Path) -> Path:
    """GIAnT's sidecar of a registered movie: <stem>_FOCUS-<rate>.h5 beside it."""
    p = Path(movie_path)
    stem, rest = p.name.split("_REGISTERED_DOWNSAMPLED-", 1)
    return p.with_name(f"{stem}_FOCUS-{rest.rsplit('.', 1)[0]}.h5")


def alignment_digest(alignment: h5py.File) -> str:
    """SHA-256 of the alignment's frame times and motion (float64), which
    identify the registration a sidecar was made from (GIAnT-Python's
    ``alignment_digest``)."""
    h = hashlib.sha256()
    for key in ("DSframes", "motionDSr", "motionDSc"):
        h.update(np.ascontiguousarray(alignment[key][()], dtype=np.float64).ravel().tobytes())
    return h.hexdigest()


def _movie_identity(movie: Path) -> str:
    st = movie.stat()
    return f"{movie.name}:{st.st_size}:{st.st_mtime_ns}"


def read_sidecar(path: Path, adata: Path, movie: Path) -> np.ndarray | None:
    """The loss in a sidecar made from this registration and this movie
    file, or None (none there, or stale)."""
    if not Path(path).exists():
        return None
    with h5py.File(adata, "r") as a, h5py.File(path, "r") as f:
        if f.attrs.get("alignment_digest") != alignment_digest(a):
            return None
        if f.attrs.get("movie_identity") != _movie_identity(movie):
            return None
        return _read_loss(f, int(f.attrs.get("numChannels", 0)) or None)


_CACHE: OrderedDict = OrderedDict()
_CACHE_SIZE = 16


def _kept_file(movie: Path, key: tuple) -> Path | None:
    """Where the loss computed from ``movie`` is kept for other processes (``diskcache``); None without a cache."""
    d = cache_dir()
    if d is None:
        return None
    name = hashlib.sha1(f"focus{FOCUS_VERSION}|{key}".encode()).hexdigest()[:20]
    return d / f"{Path(movie).name.split('_REGISTERED')[0]}_focus_{name}.npy"


def _read_kept(path: Path | None) -> np.ndarray | None:
    if path is None or not path.exists():
        return None
    try:
        return np.load(path)
    except (OSError, ValueError, EOFError):  # unreadable: computed again
        return None


def trial_path_loss(moco_dir: str | Path, stem: str) -> tuple[np.ndarray, float, str] | None:
    """A trial-path's (frames, channels) loss of fine structure, its frame
    rate and where the loss came from ('alignment', 'sidecar' or 'movie'):
    the alignment file's, else an up-to-date sidecar's, else computed from the
    registered movie (kept for the next call while neither file changes).
    None without an alignment file or (with nothing saved) a movie."""
    adata = Path(moco_dir) / f"{stem}_ALIGNMENTDATA.h5"
    if not adata.exists():
        return None
    with h5py.File(adata, "r") as f:
        hz = float(np.asarray(f["alignHz"]).ravel()[0])
        nc = int(np.asarray(f["numChannels"]).ravel()[0]) if "numChannels" in f else 1
        saved = _read_loss(f, nc)
    if saved is not None:
        return saved, hz, "alignment"
    movie = registered_movie(moco_dir, stem, hz)
    if movie is None:
        return None
    side = read_sidecar(sidecar_path(movie), adata, movie)
    if side is not None:
        return side, hz, "sidecar"
    key = tuple((str(p.resolve()), p.stat().st_mtime_ns, p.stat().st_size) for p in (adata, movie))
    if key in _CACHE:
        _CACHE.move_to_end(key)
        return _CACHE[key], hz, "movie"
    kept = _kept_file(movie, key)
    loss = _read_kept(kept)
    if loss is None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            loss = focus_statistics(movie, nc, hz)[1]
        if kept is not None:
            publish(kept, lambda f: np.save(f, loss))
    _CACHE[key] = loss
    while len(_CACHE) > _CACHE_SIZE:
        _CACHE.popitem(last=False)
    return loss, hz, "movie"


# --------------------------------------------------------------------- rule

def _dilate(b: np.ndarray, w: int) -> np.ndarray:
    h = w // 2
    p = np.concatenate([np.zeros(h, bool), b, np.zeros(h, bool)])
    return np.lib.stride_tricks.sliding_window_view(p, w).any(1)


def _erode(b: np.ndarray, w: int) -> np.ndarray:
    h = w // 2
    p = np.concatenate([np.ones(h, bool), b, np.ones(h, bool)])
    return np.lib.stride_tricks.sliding_window_view(p, w).all(1)


def robust_diff_sd(x: np.ndarray) -> float:
    """Noise SD of a series from its successive differences: 1.4826
    MAD(diff(x)) / sqrt(2) over the finite samples; NaN with fewer than three."""
    x = np.asarray(x, np.float64)
    d = np.diff(x[np.isfinite(x)])
    if d.size < 2:
        return math.nan
    return float(1.4826 * np.median(np.abs(d - np.median(d))) / math.sqrt(2))


def nan_medfilt_truncate(x: np.ndarray, n: int) -> np.ndarray:
    """Running median over n samples, NaN left out, truncated at the ends
    (the window of MATLAB's medfilt1(x, n, 'truncate')); a window without
    finite samples gives NaN."""
    x = np.asarray(x, np.float64)
    size = x.size
    lo = n // 2 if n % 2 == 0 else (n - 1) // 2
    hi = n - 1 - lo
    padded = np.concatenate([np.full(lo, np.nan), x, np.full(hi, np.nan)])
    if size == 0:
        return x.copy()
    windows = np.lib.stride_tricks.sliding_window_view(padded, n)
    out = np.full(size, np.nan)
    any_ok = np.isfinite(windows).any(axis=1)
    if any_ok.any():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            out[any_ok] = np.nanmedian(windows[any_ok], axis=1)
    return out


def _pool(series: Sequence[np.ndarray]) -> tuple[np.ndarray, float]:
    """Inverse-variance average of series of equal length (NaN left out) and
    its noise SD. A series without a noise estimate is left out; one whose
    estimate is 0 counts with :data:`SD_FLOOR`."""
    num = np.zeros(series[0].size)
    den = np.zeros(series[0].size)
    for s in series:
        sd = robust_diff_sd(s)
        if not np.isfinite(sd):
            continue
        sd = max(sd, SD_FLOOR)
        ok = np.isfinite(s)
        num[ok] += s[ok] / sd**2
        den[ok] += 1.0 / sd**2
    with np.errstate(invalid="ignore", divide="ignore"):
        pooled = np.where(den > 0, num / den, np.nan)
    return pooled, robust_diff_sd(pooled)


def path_series(loss: np.ndarray, align_hz: float) -> np.ndarray:
    """A path's loss per frame: each channel's detrended by its 4 s running
    median, the channels pooled."""
    loss = np.asarray(loss, np.float64)
    if loss.ndim == 1:
        loss = loss[:, None]
    n = math.floor(4 * align_hz + 0.5)
    det = [loss[:, c] - nan_medfilt_truncate(loss[:, c], n) for c in range(loss.shape[1])]
    return _pool(det)[0]


def focus_discards(losses: Sequence[np.ndarray | None], align_hz: float, rule: FocusRule | None = None,
                   discard_initial_s: float = 0.0) -> list[np.ndarray | None]:
    """The discards of each path of a trial from their (frames, channels)
    losses (None for a path without one, which gets None). The paths' series
    are pooled over the frames they share and judged against the pooled
    series' noise; a longer path's own frames are judged on its own series."""
    rule = rule or FocusRule()
    own = [None if x is None else path_series(x, align_hz) for x in losses]
    present = [s for s in own if s is not None]
    if not present:
        return [None] * len(losses)
    n = min(s.size for s in present)
    both = _pool([s[:n] for s in present])[0] if len(present) > 1 else present[0][:n]
    z_both = both / max(robust_diff_sd(both), SD_FLOOR)
    window = 2 * math.ceil(0.025 * align_hz) + 1
    out: list[np.ndarray | None] = []
    for s in own:
        if s is None:
            out.append(None)
            continue
        series = np.concatenate([both, s[n:]])
        z = np.concatenate([z_both, s[n:] / max(robust_diff_sd(s), SD_FLOOR)])
        with np.errstate(invalid="ignore"):
            seeds = (series > rule.loss_thresh) & (z > rule.z_thresh)
            over = _dilate(seeds, window) & (series > rule.loss_thresh / 2)
        d = _erode(_dilate(over, window), window)
        d[: math.ceil(discard_initial_s * align_hz)] = True
        out.append(d)
    return out


_PATH = re.compile(r"(.*DMD)(\d+)")


def trial_paths(moco_dir: str | Path, stem: str) -> tuple[list[str], int]:
    """The stems of a trial's paths with an alignment file (E1T5DMD2 gives
    every E1T5DMD<n>, in order of n) and the index of stem among them; a stem
    without DMD<n> stands alone."""
    m = _PATH.fullmatch(stem)
    if m is None:
        return [stem], 0
    found = []
    for p in Path(moco_dir).glob(f"{m.group(1)}*_ALIGNMENTDATA.h5"):
        other = p.name[: -len("_ALIGNMENTDATA.h5")]
        mo = _PATH.fullmatch(other)
        if mo is not None and mo.group(1) == m.group(1):
            found.append((int(mo.group(2)), other))
    stems = [s for _, s in sorted(found)]
    if stem not in stems:
        stems.append(stem)
    return stems, stems.index(stem)


def trial_focus_discards(moco_dir: str | Path, stem: str, n_frames: int, rule: FocusRule | None = None,
                         discard_initial_s: float = 0.0) -> tuple[np.ndarray, dict]:
    """A trial-path's focal-shift discards (bool, n_frames), its trial's
    paths pooled, and where each path's loss came from ({stem: source}).

    Raises
    ------
    FileNotFoundError
        If the trial-path has neither saved statistics nor a registered movie.
    """
    stems, me = trial_paths(moco_dir, stem)
    got = [trial_path_loss(moco_dir, s) for s in stems]
    if got[me] is None:
        raise FileNotFoundError(f"{stem}: no loss of fine structure and no registered movie in {moco_dir}")
    hz = got[me][1]
    losses = [g[0] if g is not None and g[1] == hz else None for g in got]
    d = focus_discards(losses, hz, rule, discard_initial_s)[me]
    out = np.zeros(int(n_frames), bool)
    m = min(out.size, d.size)
    out[:m] = d[:m]
    out[: math.ceil(discard_initial_s * hz)] = True
    return out, {s: g[2] for s, g in zip(stems, got) if g is not None}
