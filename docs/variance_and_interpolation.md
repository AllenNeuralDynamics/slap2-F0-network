# Variance Factors, Spatial Pooling, and Subpixel Interpolation in SLAP2

This document explains how SLAP2 registration forms 80 Hz frames from raw line samples, why `varFacDS` ("freshness") differs by up to $4\times$ from single-pixel sample variance, how `slap2-F0-network`'s `mu` and `sd` heads interact with `GIAnT-Python`'s localization and extraction stages, and what the optional motion-aware features (`--frame_varfac`, `--subpixel_features`) and low-RAM virtual SVD computation do.

---

## 1. Frame Formation vs Single-Voxel Sample Variance

During SLAP2 registration, a registered pixel $p = (r, c)$ at frame center $t$ is formed by temporal exponential weighting ($w_{ts} = \exp(-|s - t| / \Delta t)$) over nearby scan cycles followed by 2D bilinear interpolation at fractional motion shift $(f_r, f_c) = (\operatorname{mod}(m_r(t), 1),\, \operatorname{mod}(m_c(t), 1))$ across the four raw raster corners $k \in \{00, 01, 10, 11\}$ with coefficients $c_k$:

$$
y_t(p) = \frac{\sum_{k} c_k \sum_{s \in S(q_k)} w_{ts}\, x_s}{D_t(p)}, \qquad D_t(p) = \sum_{k} c_k F_{1,t}(q_k), \qquad F_{m,t}(q) = \sum_{s \in S(q)} w_{ts}^m.
$$

Registration records the **reciprocal summed weight**:

$$
\text{varFacDS}_t(p) = \frac{1}{D_t(p)}.
$$

By contrast, for independent raw line samples with shot-noise variance $g_2 \mu$, the **true single-voxel sample variance** is proportional to the sum of squared synthesis weights:

$$
\sum_{k, s} a_{ts}^2 = \frac{\sum_k c_k^2 F_{2,t}(q_k)}{D_t(p)^2} \approx \underbrace{\frac{1}{F_1}}_{\text{varFacDS}} \cdot \underbrace{\frac{F_2}{F_1}}_{\text{temporal kernel } (\approx 0.50\text{ at }80\text{ Hz})} \cdot \underbrace{Q(f_r)\,Q(f_c)}_{\text{subpixel bilinear } \in [0.25,\, 1.0]},
$$

where $Q(f) = (1 - f)^2 + f^2 = 1 - 2 f (1 - f) \in [0.5,\, 1]$.

### Why `varFacDS` intentionally omits $Q(f_r)\,Q(f_c)$

Bilinear interpolation attenuates each **individual** pixel's variance by $Q(f) = 1 - 2f(1-f)$, but simultaneously introduces positive nearest-neighbor covariance $f(1-f)$ with adjacent pixels. For 1D footprint weights $w_p$ over independent unit-variance raw pixels, the exact pooled variance is:

$$
\sum_p w_p^2 Q(f) + 2 \sum_p w_p w_{p+1}\, f(1 - f) = \sum_p w_p^2 - f(1 - f) \sum_p (w_{p+1} - w_p)^2.
$$

In the interior of a uniform ROI ($w_{p+1} = w_p$) the diagonal attenuation and off-diagonal covariances cancel identically ($Q(f) + 2f(1-f) = 1$); for a finite, smoothly varying footprint such as the separable $\sigma = 1.33\text{ px}$ Gaussian filter in `localize_sources`, the gradient residual $-f(1-f)\sum_p(w_{p+1}-w_p)^2$ leaves only a mild $\approx 0.873\times$ 2D reduction at half-pixel shifts ($f_r = f_c = 0.5$), compared to the $0.25\times$ single-voxel drop:

- **Single-voxel variance** (what `slap2-F0-network`'s `var` / `sd` head learns via Gaussian NLL on individual registered voxels!) contains the full $Q(f_r)\,Q(f_c) \in [0.25,\, 1]$.
- **Spatially pooled ROI variance** retains nearly unit variance across $(f_r, f_c)$ (`~0.87–1.0x` for $\sigma = 1.33\text{ px}$; residual nonuniform-footprint covariance is captured empirically by $\alpha$ in `localize_sources` and by per-frame WLS projection in `snr_mode='projected'`).

---

## 2. Discard-Masked `varfac` in Exports and Registered Movies

Previously, taking `np.nanmean(varFacDS, axis=0)` across all frames included motion-discarded frames (`frame/discard` / `recNegErr` spikes), where missing scan lines or extreme shifts produce large `varFacDS` outliers that contaminated the static `varfac` map on every retained frame.

Both `io.TrialFile` (for 3D `/varfac` exports) and `registered.load_registered` (for `slap2-f0 predict-registered` on `ALIGNMENTDATA.h5`) now average `varFacDS` in 256-frame blocks strictly over **non-discarded** frames (`~discard`), matching `GIAnT-Python`'s `export_f0` behavior.

---

## 3. Optional Motion-Aware Model Inputs (`--frame_varfac`, `--subpixel_features`)

Two opt-in `ModelConfig` flags (both `False` by default so existing checkpoints load unchanged and new checkpoints warm-start cleanly via `load_compatible`) expose registration's deterministic per-frame geometry to the network without violating the blind spot:

1. **`--frame_varfac` (`ModelConfig.frame_varfac`)**:
   - Passes 3D per-frame `varfac` `(frame, row, col)` (normalized by the trial's valid-pixel median `varfac_ref` and zeroed on invalid pixels and discarded frames) into `make_inputs`, which now accepts both 3D `(B, H, W)` and 4D `(B, T, H, W)` `varfac` tensors.
   - Feeds time-resolved `log(varfac_t)` into `CausalBranch`, `HalfPlaneBranch`, `normalised_channels`, and `SlabBlindSpotNet._features` at every frame (including online-compensation reference switches where scan coverage steps mid-trial), while seamlessly broadcasting 2D `varfac` when reading older 2D-only trial files.

2. **`--subpixel_features` (`ModelConfig.subpixel_features`)**:
   - Computes two bounded frame-level subpixel bilinear blur channels from whole-frame rigid motion `(motion_r[t], motion_c[t])`:
     $$
     b_r(t) = 4 f_r(t)\bigl(1 - f_r(t)\bigr) \in [0, 1], \qquad b_c(t) = 4 f_c(t)\bigl(1 - f_c(t)\bigr) \in [0, 1],
     $$
     which equal $0$ at integer shifts ($Q = 1$, no subpixel smoothing) and $1$ at half-pixel shifts ($Q = 0.5$ per axis, $0.25\times$ single-voxel shot-noise variance and $\sim 13\%$ Gaussian peak droop), and are symmetric under row/column flips ($f \mapsto 1 - f$).
   - Appended as the `"subpixel"` part of `ModelConfig.fusion_inputs()`, allowing the `var` head to track frame-by-frame $Q_r(t)\,Q_c(t)$ noise modulation and the `mu` head to compensate subpixel spatial smoothing on narrow dendrites.
   - Fully supported in both `predict_trial` and `StreamPredictor` (`ncdhw` and `cl` layouts).

---

## 4. How Downstream `GIAnT-Python` Consumes `baseline` and `sd`

Because the F0 network's `/sd` dataset predicts **single-voxel** 80 Hz noise SD (including $Q(f_r)\,Q(f_c)$), `GIAnT-Python` bridges single-voxel and pooled-ROI statistics at each stage:

- **Localization (`localize_sources`)**: Divides `/sd` by the empirical spatial correlation factor $\alpha = \operatorname{SD}(\text{gauss\_filter}(r / \text{sd}))$ measured on quiet frames before spatial matched filtering, preventing half-pixel motion epochs from producing false Z-score spikes.
- **Consensus alignment & baseline mapping (`plan.py`, `baseline_map.py`)**: Uses lower-bound-clamped Keys' bicubic interpolation (`cubic_clamped`) when mapping 80 Hz network `/baseline` and `/sd` onto consensus subproblem pixels so narrow dendritic peaks do not suffer a second round of bilinear droop while keeping non-negativity near dim borders.
- **200 Hz NMF solver (`apply_trial_sd_finv`, `variance_mode='kernel'`, `snr_mode='projected'`)**: Deattenuates `/sd^2` by the trial's retained-frame mean $Q_{80} = \langle Q(f_r)\,Q(f_c) \rangle_{\text{keep}}$ before scaling the 200 Hz pooling-conserved kernel `finv`, and computes source trace SNR from per-frame WLS projections of `y - b` with empirical short-lag autocorrelation.

---

## 5. Low-Memory Chunked Virtual SVD (`register_8bins`)

When `--svd_features` is enabled, the 8-frame rank-3 shared-mode SVD (`SVD_MAPS`) is a whole-field property and must be computed across the full registered FOV `(H, W)` rather than only on the local `102 x 102` training window. Rendering all four `(movie, quiet, truth, activity)` movies and float64 cumulant arrays across the full `(2400, ~300, ~1280)` FOV inside each DataLoader worker previously required ~25–30 GB of host RAM per worker.

`virtualdata.virtual_trial` now decouples local window rendering from full-field SVD:
1. Raw photon streams are simulated across the full field when `SVD_MAPS` are requested, but `movie`, `quiet`, `truth`, `activity`, and pixel cumulant `moments` are registered **only** on the cropped `inner` window (`102 x 102`).
2. `FrameEngine.register_8bins` accumulates the full-field mean image `mu` and non-overlapping 8-frame `float32` bin means `(n_bins, H * W)` plus `uint8` counts at the pixels with data, some pixels at a time, `stored_svd_geometry` takes the 8-frame variance geometry from the statistics file (`svd_geometry_from_engine` works it out from the raster for files that hold none), and `trialmaps.shared_modes_from_bins` extracts the exact same `SVD_MAPS` in 32,768-pixel column blocks. Including raw slot photon streams (`samples`, `movie_sums`, `freshness`) plus the retained `(n_bins, H * W)` bin arrays, peak working memory on a `(2400, 300, 1280)` trial is **~2.2–2.8 GB per worker** (~30 GB across 12 workers on a 128 GB node, down from ~25–30 GB per worker).
