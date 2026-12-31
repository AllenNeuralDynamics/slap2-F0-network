"""Changes that the whole field shares, frame by frame, read from the field's quiet pixels.

Registered GFP movies, in which nothing should change, do change: brightness goes up and down, structures move and go
in and out of focus, and each pixel follows such a shared change with a weight of its own. The weights are steady over
a recording (its other trials hold them, ``othertrials``), so only a few numbers per frame are unknown, and tens of
thousands of pixels measure them. A training window holds a small part of the field and one trial's noisy weights, and
the network had no time courses at all (docs/plan.md, "Are the inputs in a form that the network can use?").

For every frame, the movie's change from the mean image is fitted over the field with ``N_BASIS`` images (``BASIS``):
the mean image itself (brightness), the three modes that the recording's other trials share, and the mean image's
gradients and Laplacian (a shift and a change of focus). Pixels weigh by 1 / their variance, photon noise plus
``MODEL_ERROR`` of the pixel's brightness, and only quiet pixels count (``othertrials.quiet``), so that synchronous
activity does not enter. ``SharedField`` holds the images and the weights on a trial's grid and makes the sums of the
fit from the whole field's frames (``sums``); a window carries its part of the images and those sums. The network
(``model.shared_features``) takes the pixel's own box out of the sums before it solves them, so the blind spot stays:
the frame's values in the box enter the sums and are subtracted again, to the last bits of float32."""

from __future__ import annotations

from typing import Iterable, Optional, Sequence

import numpy as np

from .othertrials import MODES, quiet

FIT_FIELDS = ("fit_motion", "fit_slow")
"""What a window carries of the fit that is made before the network (``fieldfit``)."""

IMAGES = ("modes", "depth")
"""What stands between brightness and shift: the other trials' three modes, or the pixels' response to depth
(``depthimage``; ``ModelConfig.shared_images``). With ``depth`` the group's second and third image are 0, and the
network gets the field's brightness as slow changes only (``SLOW_FRAMES``)."""

GROUPS = ((0, 1), (1, 1 + len(MODES)), (1 + len(MODES), 4 + len(MODES)))
"""The images' groups: brightness, modes, shift and focus."""
N_BASIS = GROUPS[-1][1]
MAPS = ("var_ph", "fast_skew_rel", "others_fast_skew_rel") + MODES + ("others_n",)
"""The maps of a trial (``trialmaps.read_maps``) that a ``SharedField`` is made of."""
DEPTH_MAPS = ("var_ph", "fast_skew_rel", "others_fast_skew_rel", "depth_rel", "depth_n")
"""The same with the response to depth."""
SLOW_FRAMES = (40, 160)
"""SDs (frames; 0.5 and 2 s) of the Gaussians over which the field's brightness is averaged with ``depth``. Without
activity (GFP) the brightness of a field changes by 0.5% over 0.3 to 10 s, alike in both imaging paths (the laser), and
blood changes it by several percent over seconds; what quiet pixels share faster than that in sensor recordings is
synchronous activity."""
MODEL_ERROR = 0.05
"""What the fit leaves at a pixel beyond photon noise, as a share of its brightness: it keeps a few very bright pixels
from deciding the field's time courses."""
FIELDS = ("shared_basis", "shared_weight", "shared_n", "shared_rhs", "shared_gram", "shared_gram0", "shared_slow")
"""What a window carries (``SharedField.window``)."""
ALONE = "shared_slow_alone"
"""``shared_slow`` as without the image of the change with depth (``SharedField.window``)."""


def maps_of(images: str) -> tuple:
    """The maps of a trial that a ``SharedField`` with ``images`` is made of."""
    if images not in IMAGES:
        raise ValueError(f"shared images must be one of {', '.join(IMAGES)}, not {images!r}")
    return DEPTH_MAPS if images == "depth" else MAPS


def smoothed(values: np.ndarray, weights: np.ndarray, sd: float) -> np.ndarray:
    """``values`` averaged over time with a Gaussian of ``sd`` samples and the weights ``weights`` (0: no data); 0 where
    there is none within reach."""
    from scipy import ndimage

    f = lambda a: ndimage.gaussian_filter1d(np.asarray(a, np.float64), sd, mode="constant", truncate=4.0)  # noqa: E731
    w = f(weights)
    return np.where(w > 0, f(np.nan_to_num(values) * weights) / np.maximum(w, 1e-300), 0.0)


def basis_images(mean: np.ndarray, modes: Optional[np.ndarray]) -> np.ndarray:
    """The ``N_BASIS`` images ``(N_BASIS, rows, cols)`` of a mean image (NaN: no data) and the modes ``(3, rows,
    cols)`` (NaN or None: none there), 0 where they are not known: at a pixel without data and, for the gradients and
    the Laplacian, beside one (``model.mean_image_derivs``)."""
    ok = np.isfinite(mean) & (np.nan_to_num(mean) > 0)
    m = np.where(ok, mean, 0.0).astype(np.float64)
    out = np.zeros((N_BASIS,) + m.shape)
    out[0] = m
    s = GROUPS[2][0]
    if modes is not None:
        out[slice(*GROUPS[1])] = np.where(ok, np.nan_to_num(modes), 0.0)
    p, q = np.pad(m, 1), np.pad(ok, 1)
    up, dn, lf, rt = (slice(0, -2), slice(1, -1)), (slice(2, None), slice(1, -1)), (slice(1, -1), slice(0, -2)), \
        (slice(1, -1), slice(2, None))
    r, c = ok & q[up] & q[dn], ok & q[lf] & q[rt]
    out[s] = np.where(r, (p[dn] - p[up]) / 2, 0.0)
    out[s + 1] = np.where(c, (p[rt] - p[lf]) / 2, 0.0)
    out[s + 2] = np.where(r & c, p[dn] + p[up] + p[rt] + p[lf] - 4 * m, 0.0)
    return out


class SharedField:
    """The images, the weights and the sums of one trial (module docstring).

    Parameters
    ----------
    maps : dict
        ``MAPS`` on the trial's grid, ``(rows, cols)``, in the units of the movie.
    mean : ndarray
        The trial's mean image, NaN where a pixel is not valid: the change of a frame is from it.
    scale : float
        The trial's scale (``io.TrialFile.scale``): the fields are in units of it, as the network's inputs.
    exclude : ndarray of bool, optional
        Pixels to leave out besides those that are not quiet: known sources, in simulated and injected trials.
    kind : str
        ``modes`` or ``depth`` (``IMAGES``).
    """

    def __init__(self, maps: dict, mean: np.ndarray, scale: float, exclude: Optional[np.ndarray] = None,
                 kind: str = "modes"):
        maps_of(kind)
        self.kind = kind
        mean = np.asarray(mean, np.float64)
        var = np.asarray(maps["var_ph"], np.float64)
        ok = np.isfinite(mean) & (np.nan_to_num(mean) > 0) & np.isfinite(var) & (np.nan_to_num(var) > 0)
        use = quiet((maps["fast_skew_rel"], maps["others_fast_skew_rel"]), ok)
        if exclude is not None:
            use &= ~np.asarray(exclude, bool)
        if kind == "depth":
            change = np.asarray(maps["depth_rel"], np.float64) * mean
            images = basis_images(mean, np.stack([change, np.zeros_like(change), np.zeros_like(change)]))
        else:
            images = basis_images(mean, np.stack([maps[k] for k in MODES]))
        w = np.zeros(mean.shape)
        w[use] = 1.0 / (var[use] + (MODEL_ERROR * mean[use]) ** 2)
        size = np.sqrt((w * images * images).sum((1, 2)))  # each image has a photon noise of one per frame
        images /= np.where(size > 0, size, 1.0)[:, None, None]
        images[size <= 0] = 0.0
        self.shape, self.scale = mean.shape, float(scale)
        self.basis = (images / scale).astype(np.float32)
        self.weight = (w * scale ** 2).astype(np.float32)
        self._slow_of: list = []  # the last sums and what ``slow`` makes of them
        self.n = np.nan_to_num(np.asarray(maps["depth_n" if kind == "depth" else "others_n"], np.float64)).astype(np.float32)
        self._level = 1.0 / size[0] if size[0] > 0 else 0.0  # a brightness of one, as a fraction of the mean image
        self.px = np.flatnonzero(use)
        at = images.reshape(N_BASIS, -1)[:, self.px]
        wat = w.reshape(-1)[self.px] * at
        self._mean = np.where(ok, mean, 0.0).reshape(-1)[self.px].astype(np.float32)
        self._rhs = wat.T.astype(np.float32)  # (pixels, N_BASIS)
        self._i, self._j = np.triu_indices(N_BASIS)
        self._gram = (wat[self._i] * at[self._j]).T.astype(np.float32)  # (pixels, pairs)
        self.gram0 = self._square(self._gram.sum(0, dtype=np.float64)[None])[0]

    def _products(self, values: np.ndarray, part, mean: Optional[np.ndarray]) -> tuple:
        ok = np.isfinite(values)
        d = np.where(ok, values - (self._mean if mean is None else np.asarray(mean, np.float32))[part], np.float32(0))
        whole = ok.all()
        pairs = np.broadcast_to(self._gram[part].sum(0), (values.shape[0], self._gram.shape[1])) if whole \
            else ok.astype(np.float32) @ self._gram[part]
        return d.astype(np.float32, copy=False) @ self._rhs[part], pairs

    def _square(self, pairs: np.ndarray) -> np.ndarray:
        out = np.zeros((pairs.shape[0], N_BASIS, N_BASIS), np.float32)
        out[:, self._i, self._j] = pairs
        out[:, self._j, self._i] = pairs
        return out

    def sums_at(self, values: np.ndarray, mean: Optional[np.ndarray] = None) -> tuple:
        """``sums`` from the frames' values at the pixels ``px`` ``(frames, pixels)``, float32 (NaN: no data);
        ``mean``: the mean image there, if it is not the one given."""
        rhs, pairs = self._products(values, slice(None), mean)
        return rhs, self._square(pairs)

    def sums_of_pixels(self, chunks: Iterable, n: int) -> tuple:
        """``sums`` of ``n`` frames from the pixels ``px`` some at a time: ``chunks`` yields ``(slice of px, values
        (pixels, frames))``. The changes are from each pixel's mean over these values."""
        rhs, pairs = np.zeros((n, N_BASIS), np.float32), np.zeros((n, self._gram.shape[1]), np.float32)
        mean = np.zeros(self.px.size, np.float32)
        for part, v in chunks:
            ok = np.isfinite(v)
            mean[part] = np.where(ok, v, 0).sum(1, dtype=np.float64) / np.maximum(ok.sum(1), 1)
            r, p = self._products(v.T, part, mean)
            rhs += r
            pairs += p
        return rhs, self._square(pairs)

    def summing(self, n: int, skip: Optional[np.ndarray] = None) -> "FieldSums":
        """``sums`` of ``n`` frames given some at a time, with the changes from each pixel's mean over them (which is
        known only at the end); ``skip`` ``(n,)``: frames without data."""
        return FieldSums(self, n, skip)

    def sums(self, movie: np.ndarray, block: int = 128) -> tuple:
        """The sums of the fit of each frame of ``movie`` ``(frames, rows, cols)`` (the whole field, in the units of
        the mean image, NaN where there is no data): ``rhs`` ``(frames, N_BASIS)``, the weighted products of the
        images with the change from the mean image, and ``gram`` ``(frames, N_BASIS, N_BASIS)``, those of the images
        with each other over the pixels with data."""
        n = movie.shape[0]
        rhs, gram = np.zeros((n, N_BASIS), np.float32), np.zeros((n, N_BASIS, N_BASIS), np.float32)
        for a in range(0, n, block):
            x = np.asarray(movie[a:a + block], np.float32).reshape(min(block, n - a), -1)[:, self.px]
            rhs[a:a + block], gram[a:a + block] = self.sums_at(x)
        return rhs, gram

    def slow(self, rhs: np.ndarray, gram: np.ndarray, depth: bool = True) -> np.ndarray:
        """The field's brightness in each frame, as a fraction of its mean, averaged over ``SLOW_FRAMES``: ``(frames,
        2)`` from the sums of the trial's frames (zeros for ``modes``). A pixel's own box is not taken out: it is some
        1e-5 of what is averaged. ``depth`` False: as a trial without an image of its change with depth has it."""
        out = np.zeros((len(rhs), len(SLOW_FRAMES)), np.float32)
        if self.kind == "depth" and len(rhs):
            g, r = gram.astype(np.float64), rhs.astype(np.float64)
            if not depth:
                k = slice(*GROUPS[1])
                r[:, k] = g[:, k] = g[:, :, k] = 0
            value = self._level * np.linalg.solve(g + 1e-3 * np.eye(N_BASIS), r[..., None])[:, 0, 0]
            for k, sd in enumerate(SLOW_FRAMES):
                out[:, k] = smoothed(value, gram[:, 0, 0], sd)
        return out

    def slow_of(self, rhs: np.ndarray, gram: np.ndarray, depth: bool = True) -> np.ndarray:
        """``slow``, once for the windows or the parts of a field that come with the same sums (the same arrays): those
        of the last few are kept, as the two trials of a pair take turns."""
        for r, g, d, out in self._slow_of:
            if r is rhs and g is gram and d == depth:
                return out
        self._slow_of = [(rhs, gram, depth, self.slow(rhs, gram, depth))] + self._slow_of[:7]
        return self._slow_of[0][3]

    def window(self, box, rhs: np.ndarray, gram: np.ndarray, t0: int, nt: int, slow: Optional[np.ndarray] = None,
               alone: Optional[np.ndarray] = None) -> dict:
        """What a window carries (``FIELDS``): the images, weights and trial counts at ``box`` ``(r0, r1, c0, c1)`` of
        the grid (0 beyond it), and the sums ``rhs`` and ``gram`` of the trial's frames at its frames ``t0`` to
        ``t0 + nt - 1`` (0 beyond the trial); ``slow``: the brightness of the same frames as ``slow`` gives it, for
        sums that are only a part of the trial's. ``alone``: the same without the depth, which a training window
        carries as ``ALONE`` until it is known whether it keeps its image (``dropped``)."""
        def crop(a):
            r0, r1, c0, c1 = (int(v) for v in box)
            out = np.zeros(a.shape[:-2] + (r1 - r0, c1 - c0), np.float32)
            i0, i1, j0, j1 = max(r0, 0), min(r1, self.shape[0]), max(c0, 0), min(c1, self.shape[1])
            if i0 < i1 and j0 < j1:
                out[..., i0 - r0:i1 - r0, j0 - c0:j1 - c0] = a[..., i0:i1, j0:j1]
            return out

        out = {"shared_basis": crop(self.basis), "shared_weight": crop(self.weight), "shared_n": crop(self.n),
               "shared_rhs": np.zeros((nt, N_BASIS), np.float32),
               "shared_gram": np.zeros((nt, N_BASIS, N_BASIS), np.float32), "shared_gram0": self.gram0.copy(),
               "shared_slow": np.zeros((nt, len(SLOW_FRAMES)), np.float32)}
        a, b = max(t0, 0), min(t0 + nt, len(rhs))
        if a < b:
            if slow is None:
                slow = self.slow_of(rhs, gram)
            out["shared_slow"][a - t0:b - t0] = slow[a:b]
            if alone is not None:
                out[ALONE] = np.zeros_like(out["shared_slow"])
                out[ALONE][a - t0:b - t0] = alone[a:b]
            out["shared_rhs"][a - t0:b - t0], out["shared_gram"][a - t0:b - t0] = rhs[a:b], gram[a:b]
        return out


class FieldSums:
    """The sums of a trial whose frames come in blocks (``SharedField.summing``): what it keeps does not grow with
    frames x pixels. The changes are first taken from the field's mean image; each pixel's own mean is put in at the
    end, which takes only the pixels' mean changes and, for frames that miss some pixels, which ones they are."""

    def __init__(self, field: SharedField, n: int, skip: Optional[np.ndarray] = None):
        self.field, self.skip = field, None if skip is None else np.asarray(skip, bool)
        self.rhs = np.zeros((n, N_BASIS), np.float32)
        self.pairs = np.zeros((n, field._gram.shape[1]), np.float32)
        self.seen = np.zeros(n, bool)
        self.total, self.count = np.zeros(field.px.size, np.float64), np.zeros(field.px.size, np.int64)
        self.partial: dict = {}  # frame: its pixels with data, as bits

    def add(self, t0: int, block: np.ndarray) -> None:
        """The frames from ``t0`` on: ``block`` ``(frames, rows, cols)`` of the whole field, NaN without data."""
        f = self.field
        x = block.reshape(block.shape[0], -1)[:, f.px].astype(np.float32, copy=False)
        at = slice(t0, t0 + len(x))
        if self.skip is not None and self.skip[at].any():
            x[self.skip[at]] = np.nan
        self.rhs[at], self.pairs[at] = f._products(x, slice(None), None)
        ok = np.isfinite(x)
        self.total += np.where(ok, x - f._mean, np.float32(0)).sum(0, dtype=np.float64)
        self.count += ok.sum(0)
        some, whole = ok.any(1), ok.all(1)
        self.seen[at] = some
        for i in np.flatnonzero(some & ~whole):
            self.partial[t0 + int(i)] = np.packbits(ok[i])

    def done(self) -> tuple:
        """``rhs`` and ``gram`` as ``SharedField.sums``."""
        f = self.field
        by = (self.total / np.maximum(self.count, 1)).astype(np.float32)[:, None] * f._rhs
        rhs = self.rhs - np.where(self.seen[:, None], by.sum(0, dtype=np.float64), 0.0).astype(np.float32)
        for i, bits in self.partial.items():
            rhs[i] = self.rhs[i] - np.unpackbits(bits, count=f.px.size).astype(np.float32) @ by
        return rhs, f._square(self.pairs)


def trial_field(tr, maps: Optional[dict], kind: str = "modes") -> SharedField:
    """A trial's ``SharedField`` for prediction: ``tr`` as ``io.TrialFile`` gives the trial, ``maps`` with ``maps_of(kind)``
    on its grid."""
    missing = [k for k in maps_of(kind) if maps is None or k not in maps]
    if missing:
        raise ValueError(f"this model fits the changes that the field shares (shared_change): the trial's maps lack "
                         f"{', '.join(missing)}")
    if kind == "depth" and not np.isfinite(maps["depth_rel"]).any():
        print("this trial has no image of the change with depth (code/depth_images.py): the network does without it", flush=True)
    return SharedField(maps, np.where(tr.valid, tr.mean_image, np.nan), tr.scale, kind=kind)


def empty_window(rows: int, cols: int, nt: int) -> dict:
    """``FIELDS`` of a window that knows nothing of its field."""
    return {"shared_basis": np.zeros((N_BASIS, rows, cols), np.float32),
            "shared_weight": np.zeros((rows, cols), np.float32), "shared_n": np.zeros((rows, cols), np.float32),
            "shared_rhs": np.zeros((nt, N_BASIS), np.float32), "shared_gram": np.zeros((nt, N_BASIS, N_BASIS), np.float32),
            "shared_gram0": np.zeros((N_BASIS, N_BASIS), np.float32),
            "shared_slow": np.zeros((nt, len(SLOW_FRAMES)), np.float32)}


PLANES = ("shared_basis", "shared_weight", "shared_n") + FIT_FIELDS
"""The fields that are images (or a movie: ``fieldfit``): a loader that flips a window flips them too."""


def without_others(fields: dict, prefix: str = "") -> dict:
    """A window's fields as in a recording of one trial: without the modes of the other trials (and with every map
    ``others_...`` among them NaN); with ``depth`` images as in a recording without a reference stack."""
    out = dict(fields)
    a, b = GROUPS[1]
    for k in ("shared_basis", "shared_rhs", "shared_gram", "shared_gram0", "shared_n"):
        if prefix + k not in out:
            continue
        v = out[prefix + k] = np.array(out[prefix + k])
        if k == "shared_n":
            v[:] = 0
        elif k == "shared_basis":
            v[a:b] = 0
        else:
            v[..., a:b] = 0
            if k != "shared_rhs":
                v[..., a:b, :] = 0
    for k, v in out.items():
        if k.startswith(prefix + "others_"):
            out[k] = np.full_like(v, np.nan)
    return out


def dropped(fields: dict, drop: bool) -> dict:
    """A training window's fields as they are or, with ``drop``, ``without_others``; then its slow brightness is the one
    fitted without the depth, as such a recording has it. ``ALONE`` is taken out in both cases."""
    fields = dict(fields)
    alone = fields.pop(ALONE, None)
    if not drop:
        return fields
    out = without_others(fields)
    if alone is not None:
        out["shared_slow"] = alone
    return out


def flip_window(fields: dict, axes: Sequence[int]) -> dict:
    """A window's fields with its rows (axis 1 of the movie) or columns (axis 2) flipped: the images are flipped; the
    sums over the field do not change (the shift's images are used as images, with no direction of their own)."""
    out = dict(fields)
    for k in PLANES:
        if k in out:
            out[k] = np.ascontiguousarray(np.flip(out[k], [out[k].ndim - 3 + ax for ax in axes]))
    return out
