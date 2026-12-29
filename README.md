# slap2-F0-network

A blind-spot network that estimates the baseline (F0) and the noise of SLAP2 glutamate (iGluSnFR4) movies. It is meant to replace the moving-median baseline that GIAnT's SiLo uses to localize sources. The baseline it predicts at a pixel and frame never sees that pixel's own recent frames, so an event cannot push the baseline up. Its noise estimate Z-scores events.

The network is trained and evaluated on **in vivo GFP control recordings with known synaptic events injected directly into the raw photon-counting stream** (`--mode gfp_copies`, kind `gfp`), alongside virtual trials rendered through real recordings' raw raster layouts (`virtual`) and activity-masked iGluSnFR4f sensor movies (`real`). Because a GFP brain expresses no glutamate sensor, every photon in the original recording is true baseline under real in vivo SLAP2 shot noise, PMT pulse-height variability, charge splitting, brain motion, registration, and sub-pixel interpolation—giving an exact event-free target (`movie − injected activity`) where real glutamate recordings have no ground truth. The network is integrated into GIAnT-Python (`giant silo --f0-ckpt` / `--baseline-dir`), writing 80 Hz baseline (`/baseline`) and noise SD (`/sd`) files next to the registered movies.

The design, measurements and phases are in [docs/plan.md](docs/plan.md), and the physics of SLAP2 registration variance factors (`varFacDS`), spatial ROI pooling, subpixel interpolation, and motion-aware network inputs (`--frame_varfac`, `--subpixel_features`) are documented in [docs/variance_and_interpolation.md](docs/variance_and_interpolation.md).

## Released checkpoints

The trained weights are assets of the GitHub releases [`iGluSnFR4f_80Hz_v1`](https://github.com/AllenNeuralDynamics/slap2-F0-network/releases/tag/iGluSnFR4f_80Hz_v1), [`s8_ft`](https://github.com/AllenNeuralDynamics/slap2-F0-network/releases/tag/s8_ft) and [`s7_ft`](https://github.com/AllenNeuralDynamics/slap2-F0-network/releases/tag/s7_ft), under this repository's MIT licence. A network's name says what it was trained for: the indicator, the frame rate and the version. The earlier `s8_ft`, `s7_ft` and `s6_ft` are for iGluSnFR4f at 80 Hz too:

| name | file | what | sha256 |
|---|---|---|---|
| `iGluSnFR4f_80Hz_v1` | `slap2_f0_iGluSnFR4f_80Hz_v1.pt` | **the current model** (2026-12-28): run `simfix`, Stage-2 step 1400. The inputs of `s8_ft`, with a cheaper network (past and future branches at 40 Hz, output at 80 Hz), trained on 35 iGluSnFR4f sessions, three GFP recordings with injected events, and virtual trials with the fast brightness changes that recordings have (docs/plan.md, "Without simulations, and with repaired ones") | `aced7de06985bcb6483b25b66604541cc77d49e2b3a46b195dfa62c839ab82ca` |
| `s8_ft` | `slap2_f0_s8_ft.pt` | the model before it (locked in 2026-12-03): run `enc_v2`, Stage-2 step 800, trained on GFP recordings with injected events (`gfp`), raw-layout virtual trials (`virtual`) and masked sensor movies (`real`), with the per-trial registration statistics encoder (`--stats_width 24`: Campbell cumulant, sample-count and 8-frame shared-mode SVD maps), valid-frame branch masking, pre-convolution half-plane modulation, quiet-weighted surround pooling, and sub-pixel alignment blur features (docs/plan.md, S8) | `c7b17ed845d92c5aa5ffe79db7b815c80d65c6e210c35793a31dba1e9b48df22` |
| `s7_ft` | `slap2_f0_s7_ft.pt` | an earlier model (locked in 2026-11-30): run S7_mask, fine-tuned for 1700 steps with the loss masked during activity (docs/plan.md, S7); kept for recordings without `*_REGSTATS-80Hz.h5` sidecars and to reproduce results made with it | `196353df71c591e811eb1b69b76dee7398d0e0e71e28eb9ef98c08e9667b8e51` |
| `s6_ft` | `slap2_f0_s6_ft.pt` | earlier model (locked in 2026-11-26): run S6_full, fine-tuned for 1700 steps (docs/plan.md, S6); kept to reproduce results made with it | `7f0658ef51e4c32a0332586bfa495a97bd13c44f3a62fbc9ef35fab731fb543d` |

Each file (1.9–2.2 MB) holds the weights, the model configuration and the window settings, with no optimizer state.

How to use them:
- **By name:** `--ckpt` takes the name in place of a path, for example `slap2-f0 predict-registered MOCO_DIR --ckpt iGluSnFR4f_80Hz_v1 --out DIR --sd --fast`. The first use downloads the file into `$SLAP2_F0_CKPT_CACHE` (default `~/.cache/slap2_f0/checkpoints`) and checks its sha256; later uses take the cached file.
- **As a path:** `slap2-f0 checkpoint iGluSnFR4f_80Hz_v1` downloads it the same way and prints the path, for programs that need a file, such as `giant silo TABLE --f0-ckpt "$(slap2-f0 checkpoint iGluSnFR4f_80Hz_v1)"`.
- **Registration statistics sidecar:** `iGluSnFR4f_80Hz_v1` and `s8_ft` read each trial's `<stem>_REGSTATS-80Hz.h5` beside the registered movie (`giant register` writes it automatically; `giant reg-stats TABLE` computes it for earlier registrations). For movies without registration statistics, use `s7_ft`.
- **Loading:** prediction (`predict`, `predict-registered`) loads a checkpoint file or released name with `torch.load(..., weights_only=True)`: tensors and plain values only, so with torch 2.6 or later such a file from elsewhere cannot run code when it is loaded. Older torch (the Code Ocean images have 2.4) has a hole in that check (CVE-2025-32434). A released name is still safe there, because its sha256 is checked; a file given by path gets a warning. `avg:` specs and the training and evaluation commands (`train --init`, `evaluate`, `average`) still use full pickle loading, so give them only checkpoints you trust.

### What they are built for

All four checkpoints were trained for one indicator, one frame rate and one blind window. Use them only on recordings that match all three:

- **Indicator: iGluSnFR4f.** Every training session is a SLAP2 multi-ROI raster recording of iGluSnFR4f. s6_ft was trained on the 40 exported sessions (`sessions/export_phase1.csv`, `export_phase2.csv`), all of which are in `sessions/slap2_iglusnfr4f_multiroi.csv`. s7_ft was trained on the re-extraction's 38 exports of such sessions (docs/plan.md, S7), and s8_ft adds virtual trials rendered from their raster layouts plus a 41-trial GFP control recording with nine injected-event copies (docs/plan.md, S8). `iGluSnFR4f_80Hz_v1` was trained on 35 sessions exported again with the online motion correction taken into account, and on three GFP recordings. The red channel (jRGECO1a, RCaMP3 or none) is not used.
- **Frame rate: 80 Hz.** The network reads GIAnT's registered 80 Hz movies (`*_REGISTERED_DOWNSAMPLED-80Hz`), 12.5 ms per frame.
- **Blind window: 8 frames on each side, within a 9 × 9 pixel box** (`ModelConfig.gap` = 8, `box_radius` = 4). The baseline at a pixel and frame t never sees the movie at that pixel, or at the pixels within 4 rows and columns of it, in frames t − 8 to t + 8: 17 frames, 212.5 ms, ±100 ms around the output frame. Pixels further away are seen in every frame, the output frame included. The whole-trial maps among the inputs (mean image, variance, registration statistics) contain every frame with weight 1/T, a negligible temporal leak for trials of thousands of frames.
- **Context:** 263 frames (3.3 s) on each side (`t_reach`; 270 in `iGluSnFR4f_80Hz_v1`); the blind window statistics cover 8 < |dt| ≤ 262 frames. In space, the convolutions reach 27 pixels in `iGluSnFR4f_80Hz_v1` and `s8_ft` (`ModelConfig.spatial_reach` = 27) and 23 pixels in `s7_ft` / `s6_ft` (`s_reach`, the halo each tile carries around its 48 × 48 output pixels). The pooled same-frame features use squares of half-width 8, 16 and 32 and the whole window.

The blind window only keeps events out of the baseline while they are shorter than it; its size was chosen for iGluSnFR4f's kinetics. With a slower indicator (iGluSnFR4s, RCaMP3) the events outlast the window and leak into the baseline, so such recordings need their own checkpoint (issue #32).

**Very bright objects.** F0 is less reliable on pixels more than about 100 times as bright as the recording's median pixel, such as a strip scanned across the cell body: training held few of them (docs/plan.md, "Extremely bright objects").

**Indicator metadata and slower indicators.** A checkpoint records the indicator it was trained for (key `indicator`: `name`, `tau_s`, `frame_hz`, `gap`; `train --indicator`, `--indicator_tau_s`); checkpoints without it (`s8_ft`, `s7_ft` and `s6_ft`) read as iGluSnFR4f, 0.024 s, 80 Hz and their own gap. `predict` and `predict-registered` (also `--fast`) print it and write it on the baseline files as the attributes `f0_indicator`, `f0_tau_s`, `f0_gap` and `f0_frame_hz` (on the root of `<stem>_BASELINE-80Hz.h5`; on each `baseline/<name>` dataset of `predict`'s viewer files), so GIAnT-Python can warn when they do not match the recording. The rule that gave 8 frames for 4f gives gap = 1 + ceil(3.6 τ · 80 Hz). An iGluSnFR4s checkpoint (τ = 153 ms) is trained with `--gap 46 --event_margin 46 --indicator iGluSnFR4s --indicator_tau_s 0.153`, its injected and virtual events with `--gfpinj_tau_s 0.153 --gfpinj_rise_s 0 --gfpinj_min_interval_s 0.6 --gfpinj_edge_s 0.6` (re-measure `--gfpinj_keep` with `tools/inject_parity.py`, which reports the stored copy's frame-peak shares) and `--virtual_tau_s 0.153` (4f templates, 4s events). `--real_share 837963,832049=0.375` gives the few real 4s recordings that share of the real windows, among the many of 4f. All of these default to iGluSnFR4f's values. `train --init` logs a change of gap or indicator. The 4s stored copies are `gfp_copies --spec 4s` (`inj847983_4s`, the loader's parity copy) and the `qc_inject` sets `g890_4s_base`, `g890_4s_small_busy`, `g895_4s_base`, `g895_4s_small_busy`.

## Status

| Piece | State |
|---|---|
| Ground-truth GFP + injected-events pipeline (`code/gfp_copies.py`, `run --mode gfp_copies`) | Production: 41-trial GFP control recording with 9 injected-event copies (`base`, `sparse`, `busy`, `small`, `large`, `dense`, `dense_busy`, `small_busy`, `sync`); trials 4 & 5 held out for `tools/injection_invariance.py` |
| Sensor & layout training-data export (`giant export-f0`, `giant export-f0-layout`, `code/matlab/exportF0TrainingData.m`) | Production: 38 re-extracted iGluSnFR4f sessions (`f0v3`), paired `*_REGSTATS-80Hz.h5` statistics, and raw-sample `*_F0LAYOUT.h5` pulse/raster templates |
| Released F0 network (`iGluSnFR4f_80Hz_v1`, `code/slap2_f0`) | Released (`slap2_f0_iGluSnFR4f_80Hz_v1.pt`): 3-kind curriculum (`gfp` + `virtual` + `real`), registration-statistics encoder, sub-pixel blur features, and ~3× faster streaming prediction (`--fast`) |
| Integration into GIAnT | Integrated into GIAnT-Python (`giant silo --f0-ckpt` / `--baseline-dir`, using `/baseline` and `/sd` in localization and NMF extraction) |

## Repository layout

The repository is laid out as a Code Ocean capsule. Two capsules run its code: the data capsule (linked to this repository; MATLAB environment, large-memory CPU machine) runs the MATLAB export, and a GPU capsule (PyTorch starter environment, GPU machine; code fetched via `--f0_ref` or pushed to it) runs GFP copy generation, registration, training, evaluation, and baseline prediction.

```
code/
  run                  capsule entry point: --mode export (default), gfp_copies, qc_inject, layout, register, predict_registered, train, eval, predict or probe
  gfp_copies.py        in vivo GFP control + raw-sample event injection, re-registration, and exact ground-truth export
  qc_inject.py         GIAnT source-extraction QC's injected ground-truth sets, rebuilt from raw recordings (recipes vendored in qc_inject/)
  run_export.m         per session: trial table -> trim -> MultiRoiRegistration -> SILo -> export
  startup.m            MATLAB path for the capsule (SLAP2 reader, NoRMCorre, Fast_Tiff_Write)
  matlab/              exportF0TrainingData.m, trimTrialTableSLAP2.m
  slap2_f0/            Python package: io, stats, simulate, rawsim, virtual, trialmaps, virtualdata, gfpinject, regmaps, data, mixdata, model, losses, train, ceiling, predict, stream, registered, checkpoints, view, cli
  tests/               pytest (blind-spot exactness, GFP copies, virtual renderer, streaming parity, likelihoods, reader, training smoke tests)
environment/           Dockerfile and postInstall (MATLAB R2023b, Slap2DataReader, GIAnT-MATLAB, PyTorch)
.codeocean/            the capsule's machine (each capsule keeps its own; see below)
metadata/              Code Ocean capsule metadata
sessions/              list of qualifying sessions and the survey scripts that made it
tools/                 ground-truth and held-out benchmarks (injection_invariance.py, inject_parity.py, trusted_scores.py, gfp_check.py, gfp_mse.py, measure/)
docs/                  plan.md (design, phases, S6–S8 results) and variance_and_interpolation.md
```

## Training data

### Ground truth with realistic noise: GFP recordings with injected events (`--mode gfp_copies`)

In real iGluSnFR4f recordings the true baseline beneath active synapses is unobserved: subtracting GIAnT's fitted activity leaves behind unextracted sub-threshold release and solver biases, while purely synthetic movies miss real in vivo nuisance fluctuations.

A SLAP2 recording of a **GFP mouse** solves both problems at once. Because GFP has no glutamate response, the uninjected recording has **zero synaptic activity** while retaining every physical source of real SLAP2 noise and drift: single-photon PMT pulse-height distributions, charge splitting between consecutive line samples, online and offline brain motion, out-of-focus fluctuations, DMD-curtain edge masking, and sub-pixel registration variance changes.

`code/run --mode gfp_copies` (`code/gfp_copies.py`, calling GIAnT-Python) turns a raw GFP session into exact ground-truth training and evaluation data:

1. **Original registration (`orig`).** Builds the trial table, registers the uninjected raw `.dat` files on the GPU with online motion compensation (`giant register --compensate-online`, writing `*_REGSTATS-80Hz.h5`), and exports the raw raster layouts (`giant export-f0-layout`).
2. **Raw-sample event injection across regimes (`COPIES`).** For each copy, known synaptic events (iGluSnFR4f kinetics, $\tau = 24\text{ ms}$, footprint $\sigma = 1.33\text{ px}$) are injected directly into a copy of the raw photon-counting `.dat` stream (`python -m giant_python.simulation.injection inject`), spanning nine regimes of event rate, amplitude, source density, and synchrony:
   - `base` (1 Hz, sizes 0.25–8, 60 sources/path, ≥6 px apart), `sparse` (0.3 Hz), and `busy` (3 Hz);
   - `small` (sizes 0.25–1 at 1 Hz) and `small_busy` (3 Hz), where faint events add little excess variance relative to a bright spine's shot noise;
   - `large` (sizes 2–16 at 1 Hz);
   - `dense` (150 sources/path, ≥3 px apart, 1 Hz) and `dense_busy` (3 Hz);
   - `sync` (1 Hz with ~50% of events at path-wide synchronous onsets, testing resistance to field-wide flashes).
3. **Independent re-registration and exact target export.** Each injected raw copy is registered from scratch the same way as a real session (so registration itself experiences the injected activity), compared against the original grid (`injection compare` → `injection_truth.h5`), and exported with `giant export-f0-injected --expected` (kind `gfp_injected`). Frames are discarded by that GIAnT-Python's rule: by `recNegErr` up to the mode's default `giant_python_ref` (72664df), by the loss of in-focus structure (SILo's default since 17 December 2026) with a ref that has GIAnT-Python#152 (each trial file records it as `motionDiscards`). Each trial file's **`movie − activity` is the exact event-free GFP movie** under the recording's real noise, motion, and sampling.
4. **Held-out ground-truth trials (`--keep_movie_trials 4,5`, `--gfp_holdout 4,5`).** Every copy injects all trials of the session, while training holds out trials 4 and 5 (`--gfp_holdout 4,5`): the held-out `gfp_injected` trial files score exact 8-frame MSE and `/sd` calibration (`gfp_mse8`, `gfp_z_var`), and their kept registered movies and alignment files let `tools/injection_invariance.py` measure baseline bias, activity leak, temporal event following, control stability, and copy-vs-original `/sd` variance invariance against the uninjected `orig` movie.
5. **Whole-recording builds.** A run builds each recording's folder whole (the original and every copy) in `OUT/_staging/<session>` and moves it into place with one rename only if everything succeeded; on any failure nothing is published and the logs go to `OUT/_failed/`. An existing `OUT/<session>` is refused: to build the recording anew, move it away or give another OUT (no run changes or deletes a published folder). A run claims a recording by making its `_staging` folder; one left by an interrupted run stops the next run and is deleted by hand. Each run works in a scratch folder of its own (outside OUT, or under the default `OUT/_work`); names starting with `_` are reserved for these folders.

### Sensor exports and raw-layout templates

- **GIAnT-Python exports (current, S7/S8):** `giant export-f0 RUN OUT --activity-mask` exports each trial's registered 80 Hz movie, fitted activity rendered through the exact 80 Hz `getImages` kernel, and `mask/activity` (`f0v3` assets); `giant register` (or `giant reg-stats`) writes `<stem>_REGSTATS-80Hz.h5`; and `giant export-f0-layout` (`code/run --mode layout`) writes `<stem>_F0LAYOUT.h5` (raster sample geometry, motion, and measured single-photon pulse-height histograms) so `slap2_f0/virtual.py` renders virtual trials through the recording's true scan.
- **Legacy MATLAB export (S0–S6):**
  - **On Code Ocean**, the `run --mode export` parameters are:
  - `giant_ref` (GIAnT commit; default `main`);
  - `max_duration_s` (seconds kept from the start of each session; default 900; 0 keeps everything);
  - `datasets` (`all`, or comma-separated mount names);
  - `n_workers` (GIAnT's parallel workers; 12 or fewer for long 2026 sessions, which ran out of memory with 32), `channels` (default `1`);
  - `export_workers` (trials exported at once, default 8, at most `n_workers`; about 15 GB each);
  - `compensate_online`, `peak_method`, `wmf_peakth` (GIAnT's `compensateOnline`, `peakMethod`, `wmfPeakth`; defaults 1, `wmf`, 3), `save_tif` (0: registered movies as deflated HDF5), `stats` (1: each trial's stats next to it);
  - `keep_giant_outputs` (`summary`, `all` or `none`).
- **Locally**, after SiLo has run on a session:

```matlab
addpath('code/matlab')   % with GIAnT-MATLAB (minus its tests folder) and the SLAP2 reader on the path
exportF0TrainingData('<session>/trial_table.h5', '<out>', 'rawDir', '<raw data folder>', 'nWorkers', 8)
```

### Output format

One HDF5 file per trial and imaging path, `<session>/Path<k>/trial_<NNN>.h5`. Shapes are as h5py reads them:

| Dataset | Shape | |
|---|---|---|
| `movie` | (channel, frame, row, col) | 80 Hz registered movie, NaN where a pixel is not imaged or a frame is discarded |
| `activity` | (channel, frame, row, col) | GIAnT's fitted activity on the same grid and timing; **target = movie − activity** |
| `mean_image` | (channel, row, col) | |
| `varfac` | (row, col) | SLAP2 variance factor, per-pixel mean (or (frame, row, col) with `varFac='full'`) |
| `mask/valid`, `mask/labeled`, `mask/footprint_support` | (row, col) | |
| `frame/discard`, `frame/motion_row`, `frame/motion_col`, `frame/rec_neg_err`, `frame/onlineMotion*shift`, `frame/valid_mean` | (frame,) | `frame/discard`: SILo's motion discards by the run's rule (GIAnT-Python exports record it as `motionDiscards` with its thresholds; exports before 17 December 2026, `f0v3` and the MATLAB exporter's included, discarded by `recNegErr`) |
| `sources/peak_row`, `sources/peak_col` | (source,) | 0-based, in the crop |

Root attributes hold provenance (session, path, trial, GIAnT commit, crop origin), the mapping that was used, and QC:
- `shiftRC`, `blurSigma`, `activityGain`: the footprint offset, blur and gain applied to the activity. It is 1 in exports that have `activitySlope`. Older exports multiplied the activity by a fitted slope; divide by `activityGain` to get GIAnT's activity back;
- `blurShapeRatio`: at the chosen blur, the movie-on-activity slope of the flux in each source's core (≤ 1.5 px) over that of the flux 1.5–3.5 px out (median over sources; near 1);
- `activitySlope`: movie on activity for the flux in a 4 px disk, high-passed, at blur 0 (median over sources). This is the slope that older exports applied as `activityGain`, clamped to 0.5–1.5. It is a QC number, not a scale: a least-squares slope sits near the movie–activity correlation;
- `peakSlope`, `peakR`: movie on activity at source peak pixels, high-passed, for the activity as written (after `activityGain`);
- `diskSlope`, `diskR`: the same for the flux in a 4 px disk;
- `eventResidualFraction`: the residual's event-triggered peak relative to the movie's, with events picked on the activity (near 0 when the activity is removed);
- `eventRatioCore`, `eventRatio2px`: activity / movie event amplitude at ≤ 1.5 px and 1.5–2.5 px from each source. Events are picked on the movie 3–5 px away, so neither the core's noise nor the activity's selects them; sources touching GIAnT fit artifacts are left out. Both are near 1 when the activity has the movie's size. The selection favours spatially broad events. `eventRatioSources`, `eventRatioEvents` and `eventRatioArtifactSources` count what went in. The exporter computes them with `code/matlab/ringEventRatios.m`. Its tested Python reference is `slap2_f0/ringqc.py`; `python -m slap2_f0.ringqc <folder>` prints the same ratios for any export, old ones included (the activity divided by `activityGain`).

### How the activity is put on the movie's grid

GIAnT fits footprints H and traces at 200 Hz on its consensus canvas. The export maps H·X onto each trial's 80 Hz movie in three steps, and does not change its scale:

- **Time.** It uses the same kernel that made the movie: SLAP2 `getImages` weights the samples within max(3·dt, linesPerCycle) lines of a frame by exp(−|Δline|/dt), with dt = ceil(line rate / alignHz).
- **Space.** It applies the sub-pixel trial offset that best aligns the movie with the activity.
- **Blur.** It applies the Gaussian blur (from `blurSigmas`) for which the movie-on-activity slope of the flux in each source's core (≤ 1.5 px) equals that of the flux 1.5–3.5 px out. Scaling the activity scales both slopes, so the choice depends only on the shape of the activity, not on its size. The 80 Hz frames are slightly blurrier than the 200 Hz data the footprints were fitted to.

Older exports (without `activitySlope`) also scaled the activity by the disk-flux slope (`activityGain`, median 0.63), and chose the blur that made the peak-pixel slope match it. A least-squares slope of the movie on a noisy activity sits near their correlation, so that gain removed about half of GIAnT's activity (`docs/plan.md`, "Activity in the training targets").

## Training

`slap2-f0 train <folder>` trains the slab blind-spot network on the exported trials under `<folder>`.

- **Architecture** (`docs/figures/network_architecture.svg`): the deep architecture by default. Pointwise residual blocks follow every dilated block (`--branch_mlp 1`) and the fusion (`--fuse_blocks 4`), starting as the identity (`--pointwise_init zero_out`); `--fuse_blocks 0 --branch_mlp 0` gives the shallow model (v9, the S4 control). A shallow `--init` checkpoint gets the new blocks as identities, so it starts out computing what it did.

- **Data and the three-kind curriculum (`--shares` vs legacy `--data`):**
  - **Three-kind training (`--shares`, used for `s8_ft`):** mixes windows from three complementary sources (`slap2_f0/mixdata.py`), with Stage 1 pretraining on exact-target kinds (`--shares gfp=0.4,virtual=0.6`) and Stage 2 fine-tuning on all three (`--shares real=0.5,virtual=0.25,gfp=0.25 --activity_mask --mask_support`):
    - **`gfp` (`--gfp_root`, `--gfp_holdout 4,5`):** in vivo GFP recordings with events injected into raw samples (`gfp_injected`). Every valid pixel—at active injected synapses and on quiet dendrite alike—has an exact event-free ground-truth target under real SLAP2 noise, motion, and registration.
    - **`virtual` (`--layouts`, `--regstats`):** virtual trials rendered on the fly from real sensor sessions' raster layouts, motion trajectories, and measured pulse-height models (`slap2_f0/virtual.py`, `virtualdata.py`), including unannotated sub-threshold background release (`--sub_rate_factor`) and synchronous bursts (`--sync_prob`) and the fast brightness changes that neighbouring pixels of recordings share (on by default since 2026-12-27; `--no-virtual_fast` for trials as `s8_ft` was trained on), and, with `--virtual_bright SHARE` (off by default), a very bright object like the strip that many recordings scan across the cell body in that share of the trials (`--virtual_bright_peak 30,1000`: its peak in units of the trial's median pixel; docs/plan.md, "Very bright objects in the virtual trials"), and, with `--virtual_modes SHARE` (off by default), the changes that the recording's own pixels share across its trials in place of smooth random ones in that share of the trials (they hold its motion through focus), with exact baseline targets across 30 diverse brains.
    - **`real` (`--activity_mask`, `--mask_support`):** exported iGluSnFR4f sensor movies trained directly against the movie on quiet frames outside active footprint supports, anchoring real-sensor quiet-frame baseline and `/sd` calibration while leaving active-synapse supervision to `gfp` and `virtual`.
    - **`gfpinj` (`--gfpinj_root`, S9 plan 1b; off unless named in `--shares`):** GFP recordings' original registrations (registered movie, alignment, statistics and layout files) with events injected by the loader (`slap2_f0/gfpinject.py`): the original registered window plus the frame engine's render of the events' photons on the original registration (frames are an exact linear map of the raw samples), with the trial's maps recomputed with the events (`--gfpinj_maps recompute`, or the events' cumulants added, `cumulant`). The events are drawn per rendered trial from the nine `gfp_copies` designs (`--gfpinj_designs`, `--gfpinj_design_weights`), placed and sized as GIAnT-Python's injection tool does (`--gfpinj_photons tool`, or the recording's pulse model, `model`). The target is the original recording, so the original and the injected window share every photon of the recording; with `pairs` the items carry the original window too (`pair_*`) for a paired loss. `--gfpinj_holdout` (all sessions `4,5`, or per session prefix `847983=4,5`) gives the kind its own validation set. What it leaves out against a stored copy (re-registration, invalid samples, detector saturation) is measured by `tools/inject_parity.py` on the nine stored 847983 copies.
  - **Legacy two-stage mode (`--data`, used up to `s7_ft`):**
    - `sim` (default): simulated windows built from exported trials (`slap2_f0/simulate.py`), for pretraining.
    - `real`: real windows with movie − activity as the target (or movie alone with `--activity_mask`, S7), for fine-tuning (`--init best.pt`).
- **Simulation (`simulate.py` and `virtual.py`).** In the movie-level simulator (`simulate.py`, used by `--data sim` and the `sim`/`free`/`fast`/`motion` evaluation sets), each window is built on a random real trial:
  - **Baseline:** its whole-trial mean minus its mean activity, times a slow drift (bleaching up to 5%, fluctuations up to 2%).
  - **Events:** its own fitted activity, shifted in time and rescaled.
  - **Noise:** photon noise matched to the trial's measured gain, temporal and spatial correlations, long-average inflation and skew (`slap2_f0/stats.py`).
  - **Excess:** bright pixels of real trials vary more than photon noise explains, frame to frame and over seconds. The simulator matches each pixel's residual variance of single frames and of 64-frame means: a fast part scales the photon noise, and a slow part is added to the baseline as smooth fluctuations over 1–20 s (`SimConfig.excess = 0` turns it off). Without it, the pretrained network over-subtracted on the brightest sessions.
  - **Check:** `slap2-f0 simcheck <folder>` compares the simulated noise statistics with the real ones.
- **Model.** The branches see the movie and three whole-trial maps:
  - the mean image;
  - SiLo's variance factor (masked to non-discarded frames);
  - the trial's variance relative to photon noise, which marks pixels with events.

  With `--session_maps` (S9 plan 3a, off by default) the statistics encoder also reads the same features made from the session's maps (`slap2_f0/sessionmaps.py`, `sess_<map>`): the frame-weighted means over the session's trials of the path of their registration maps, each trial's maps moved onto the trial's own grid by the shift that aligns the mean images, counts summed, shared-mode weights as sign-free sizes. A part of the encoder's input of its own, whose weights start at zero when a checkpoint without it is loaded (exact warm start from `s8_ft`). `trialmaps.read_maps` serves the `sess_` names from the statistics files beside a trial's, so exports, stored copies, the loader's fields, `predict-registered` and the stream engine read them alike; virtual trials are sessions of one trial, and the `gfpinj` kind adds the injected events' change (`--gfpinj_session fixed`: fixed sources, every trial with events, the whole change; `cumulant`: the trial's share).
  With `--shared_change` (off by default; box models, needs `--regstats`) the network also gets the changes that the whole field shares, frame by frame (`slap2_f0/sharedchange.py`): brightness, the three modes that the recording's other trials have in common, shift and focus are fitted in every frame to the field's quiet pixels, without the pixel's own box, and each pixel gets its part of them. They enter the fusion and, through learned gates, the correction. With `--others_maps` the statistics encoder reads slow variance and shared modes from the recording's other trials (`slap2_f0/othertrials.py`, `others_<map>`) instead of the trial's own maps, which hold the noise of the frames it predicts. `--others_drop SHARE` trains some windows as in a recording of one trial. Both read the statistics files beside the trial's own, in training and prediction (docs/plan.md, "Shared changes as an input").
  In `s8_ft`, a 2-D registration-statistics encoder (`--stats_width 24`, reading `<stem>_REGSTATS-80Hz.h5`) adds slow/fast excess-variance and skewness maps, Campbell cumulant amplitude/activity proxies (`--campbell_features`), sample-count maps (`--count_features`), and length-normalised 8-frame shared-mode SVD weights (`--svd_features`), modulating both the half-plane branches (`--hp_mod_in`) and the pointwise fusion; frame-by-frame sub-pixel alignment blur features (`--subpixel_features`) also feed the fusion and `/sd` head. The fusion layers get the blind window mean and variance at the output frame plus quiet-weighted surround pools (`--quiet_pool_weight`). The baseline is the mean image, plus a learned mix toward the window mean (bounded to ±1) and a learned correction (a factor of 0.5–2). Both start at zero, so the untrained network predicts the mean image.
- **Loss.** For the baseline: squared error weighted by 1 / photon variance, which is minimized by the mean, so it is unbiased at any brightness. For the noise: a Gaussian likelihood around the detached baseline, weighted by `--w_var`.
- **Paired injection-invariance loss (`--pair_w_mu`, `--pair_w_var`; S9 plan 2a-2b, off by default).** The `gfpinj` windows then carry their original window, and the loss adds `pair_w_mu` x the squared difference of the baseline on the injected window and on its original (`f(injected) - stopgrad(f(original))`, weighted by 1 / photon variance as the baseline loss is) and `pair_w_var` x the squared difference of their log variances, over the paired items' loss voxels. The original runs without gradients. Both windows hold the same photons of the recording, so the difference holds no photon noise: the small events' leak, and the variance they add to `/sd`, become a strong signal. Validation reports, on paired windows, `pair_mu`, `pair_var`, `pair_leak` (the baseline's change over the injected activity at the footprints) and `pair_vratio` (the predicted variance with over without the events there).
- **Where real windows have loss:** every valid pixel, labeled pixels outside every footprint included (`--w_unfitted`, default 1). GIAnT fits no activity there, so the target is the movie itself. Runs up to S4 used 0. No loss at GIAnT fit artifacts, in the first and last `--real_edge_s` seconds of a trial, or on discarded frames.
- **Validation split:** whole sessions are held out when there are at least 3, otherwise whole trials.
- **Every `--val_every` steps** it evaluates fixed windows: real (`real_*`) and simulated (`sim_*`) from the held-out files, and simulated or real from the training files (`tr_*`).
  - **Baselines compared:** the network, the mean image, the window mean and SiLo's moving median.
  - **Oracles,** which know the activity: the mean image minus the trial's mean activity (`oracle`, the best constant) and the blind window mean of movie − activity (`oracle_blind`).
  - **Scales:** per frame and on 8-frame averages (`mse8_*`, what SiLo Z-scores).
  - **Pixel classes:** all, footprint support (`sup_`), background (`bg_`) and labeled pixels outside every footprint (`lab_`). The last counts only where it has loss weight. That means with `--w_unfitted` > 0 (the default since 2026-11-25), in a session without sources, and in simulated windows.
  - **Noise calibration:** `z_*`, and `r8`, which converts per-frame σ to SiLo's.
- **best.pt** is picked on held-out windows of the training data kind (`--select`). The default, `balanced`, is the network's 8-frame MSE relative to the mean image's, averaged over support and background pixels. The per-frame loss is too noisy to pick checkpoints on real data. The untrained network counts (score 1), so best.pt is never worse than the mean image.
- **Outputs** in `--out`: `config.json`, `metrics.csv`, `best.pt`, `last.pt` and `stats/` (cached whole-trial statistics).
- **Hardware:** on a GPU it uses mixed precision (bf16 where supported). A CPU manages about one step a minute even with a narrow model, so real training needs the GPU.
- **Per-session scores:** `slap2-f0 evaluate <folder> --ckpt name=best.pt ...` scores checkpoints on fixed real and simulated windows of every session (`eval.csv`, same metrics as validation). It also reports each session's residual variance over photon noise (`excess.csv`). With the training seed and the training's `--w_unfitted`, a held-out session gets the windows its training validation used.
  - `--w_unfitted` (default 1) applies to every checkpoint, whatever it was trained with, so old and new checkpoints are scored on the same pixels.
  - `--w_unfitted 0` reproduces evaluations made before 2026-11-25: their windows, and their all-pixel numbers on real windows (`mse*_*`, `bias_*`, `loss`, calibration). Checkpoints up to S4 store 0; a negative value uses each checkpoint's own.
  - The support and background classes (`sup_`, `bg_`), and with them the balanced scores, count the same pixels either way. Their numbers are identical on identical windows, but a window with under 5% weighted pixels is drawn again, so the weights can change the windows. The balanced selectors also fall back to the all-pixel ratio when a validation set has neither class.
- **Ground-truth evaluation on GFP (`tools/injection_invariance.py`):** on held-out trials of a GFP control recording (`orig`) and an independently registered copy with known injected events (`copy`), `tools/injection_invariance.py --truth` measures baseline bias against the true event-free movie, the share of injected mean activity absorbed into the baseline (`leak`), 8-frame temporal event following, control stability, and event-invariance of the predicted `/sd` noise variance. It reads the sets of GIAnT source-extraction QC as `code/run --mode qc_inject` stores them (`--inj <asset>/qc_inject --copy <set>`: the original from the set's `recipe.json`, the movie in the channel the events were injected into, the stems and the discard rule from the truth and baseline files), so one stored build serves SILo QC, the integration tests and the network's evaluation. An uninjected GFP session exported directly has zero activity everywhere, so all its valid pixels also have exact targets with loss weight 1 (`lab_bias_*` measures spurious ΔF).
- **Ceiling:** `slap2-f0 ceiling <folder> --smooth 8` measures how much any baseline could gain over the mean image, using oracle references.

### Viewing the training data and baselines

`slap2-f0 view` shows exported trials (the training data) or `slap2-f0 predict` output in a browser, frame by frame.

```bash
slap2-f0 view --codeocean                     # the export data assets on Code Ocean, downloaded on demand (CODEOCEAN_API_TOKEN)
slap2-f0 view <export folder>                 # exported trials on disk
```

- **Training data** (a folder of exported trials without predict output, `--data export`, or `--codeocean`).
  - **Panels:** the movie; GIAnT's fit (its activity); the training target (movie − activity); and the target minus its trial mean.
  - **Loss mask:** "Blank what the loss ignores" blanks, in the target panels, the pixels and frames that real windows give no loss. These are GIAnT fit artifacts (`stats.unfit_pixels`, computed while the trial loads), the first and last `--edge_s` seconds, and discarded frames. With `--w_unfitted 0`, as in training up to S4, they also include labeled pixels outside every footprint. Traces shade those frames. The QC line counts the labeled pixels outside every footprint and says whether they are in the loss.
  - **QC line:** calibration QC, and whether training uses the trial. The trial filter (`--min_peak_r`, `--min_path_trials`) is applied over the session's `export_summary.json` when there is one; the session's role comes from `sessions/export_phase*.csv`.
  - **Code Ocean:** `--codeocean` finds the assets by search (`--co_query`, `--co_name`), so no asset IDs are needed. Trials download in parallel ranges into `--cache_dir`/slap2_f0_downloads (default `$SLAP2_F0_TRIAL_CACHE` or `D:/f0_trial_cache`). Beyond `--cache_gb` the least recently used are deleted, but only from that folder.
  - **Navigation:** pick a session and a trial; Page Up and Page Down step through trials. The session's next trial loads in the background.

`slap2-f0 predict` runs saved checkpoints over whole trials and adds SiLo's baseline; `slap2-f0 view` shows the result.

```bash
slap2-f0 predict <export folder> --ckpt v6=<best.pt> v5b=<best.pt> --files 878030_2026-08-28_14-41-35/Path1/trial_002 --out <predictions>
slap2-f0 view <predictions> --models v6,v5b   # opens http://127.0.0.1:8765; --models lists those first
```

- **predict** tiles each trial in the checkpoint's training width (`out_px` pixels plus the model's reach), so every pixel sees the same kind of window as in training, and by default each tile spans the whole trial (or as many frames as fit in GPU memory), placed to cover the valid pixels with few tiles. On a GPU it runs the model in fp16 (`--precision`; within 3e-4 of fp32). It writes one file per trial, `<predictions>/<session>/<path>/<trial>.h5`, with the movie, GIAnT's activity and each baseline at the trial's valid pixels (float16). A checkpoint path can be `avg:SPEC;SPEC;...`, a weighted average made in memory as in `evaluate` (say, a WiSE-FT blend of a fine-tuning run's kept steps). It needs a GPU: on an A10G v6 takes 45–110 s per trial of the five viewer trials, on a CPU about 30× longer. `--gain movie` takes the trial's photon gain from the movie alone, for trials without GIAnT activity. On Code Ocean: `--mode predict --predict_args "--ckpt name=<path> ... --files ..."` (results in `/results/predict`). To add a checkpoint later, run it alone with `--no_movie --no_silo`; the viewer merges files for the same trial.
- **view** shows, per frame, the data, the data minus GIAnT's activity, and each model's baseline and residual (data − activity − F0, data − F0, ΔF/F, or data − activity − F0 in units of photon noise, √(gain · F0 / frames averaged)). Images can be shown linear or square-root scaled. Baselines are blanked on discarded frames, where no network was trained and outputs mean nothing. Scroll over the images to step through time, average up to 64 frames, or play. Ctrl + scroll zooms all panels together, and drag pans. Clicking a pixel plots its traces (or a small ROI's) over the whole trial: data, baselines and residuals, with smoothing, zoom and hover values.

### Baselines for SiLo's localization

`slap2-f0 predict-registered <motion_correction folder> --ckpt <best.pt> --out <dir>` runs a checkpoint over GIAnT's registered 80 Hz movies (`*_REGISTERED_DOWNSAMPLED-80Hz.tif` or `.h5`, the HDF5 movies GIAnT-Python writes by default, with `*_ALIGNMENTDATA.h5`), prepared as SiLo prepares them for localization (motion-discarded frames, valid pixels), and writes `<dir>/<trial stem>_BASELINE-80Hz.h5` (`/baseline`, frame × A × B float16; MATLAB's `h5read` gives SiLo's orientation). The GIAnT-MATLAB branch `localization-network-baseline` (local) reads these when `params.localizationBaselineDir` is set and uses them in `localizeSources_vIM` instead of the 4 s moving median.

Frames are discarded as SILo discards them (`--motion_discards`). Since 17 December 2026 (GIAnT-Python#151) SILo's default is `focus`: a frame is discarded when it has lost at least 10% of the in-focus structure of its 10 s mean image (`--focus_loss_thresh`), 4 robust SDs above the trial's frame-to-frame noise (`--focus_z_thresh`), with both channels and the trial's paths pooled (`code/slap2_f0/focus.py`, a port of GIAnT-Python's statistic and rule that gives its values exactly). The loss is read from the alignment file (`focusLoss`, saved by GIAnT-Python's registration since that date), else from GIAnT's sidecar (`<stem>_FOCUS-80Hz.h5`, written by `giant focus-stats` and by `giant silo` before it predicts), else computed from the registered movies (8 to 37 s per trial-path; the report's `focus_computed` lists them). `--motion_discards recnegerr` discards by the registration's `recNegErr` above `--motion_thresh`, MATLAB's rule and SILo's before then. Each baseline file records the rule (`motion_discards` and its thresholds), and `giant silo` refuses baselines predicted with another rule than its own. `tools/localization_eval/locnet_*` compare baselines in localization on single trials (simulated with known sources, or real). To check whether a SILo run's sources are real, `source_patches.py` cuts movie patches around two runs' sources (plus matched control pixels) and `source_flash_check.py` tests each for a synapse-sized flash with sensor decay, measured outside the window used to pick its events; `activity_viewer.py` writes a self-contained HTML page comparing runs' activity images and sources, with those test results.

**Two-colour recordings (`--unmix_alpha A`, 0 by default).** Red bleed-through in the activity channel is signal the network cannot tell from its own: it goes into F0, and SILo's unmixing then subtracts it from the events a second time. With `--unmix_alpha`, the other channel's excess over its level between transients, times `A`, is taken out of the activity channel frame by frame before the network reads it (`code/slap2_f0/redfree.py`, a port of GIAnT-Python's `preclean_activity_movie_80hz` for the imaged pixels, checked against it in `code/tests/test_redfree.py`). The static bleed-through stays, as F0 includes it. The noise this adds is left out of `/sd`, because SILo adds the other channel's noise itself. `A` is `M[0][1] / M[1][1]` of SILo's `unmixing_matrix` (0.224 for iGluSnFR4f with RCaMP3). `giant silo --f0-ckpt` passes it whenever it unmixes (`f0_unmix`); the files record it (`unmix_alpha`). Not with `--through_cuts`.

**Continuous recordings (`--through_cuts`, off by default; S9 plan 3b).** The trial-table builder cuts a continuous acquisition (one recording per path in `-CYCLE-` chunks: 885233, WISC_TEST_REC, the GFP sessions of December 2026) into trials, so their ends are artificial. With `--through_cuts`, where the session's trial table (`--trial_table`, default `trial_table.h5` beside the motion-correction folder) shows that a trial and its neighbour read the same recording and follow on line for line, the neighbour's frames next to the cut (the network's temporal reach) are moved onto the trial's grid by the offset the two registrations' motion shows (`code/slap2_f0/cuts.py`; WISC: 0.3-1.4 px between contiguous trials) and read as the trial's context, with their own discards; the trial's mean image, variance and maps stay its own, and only its own frames are written (the file records `through_cuts`). Both engines; real trial boundaries (a file per trial) keep today's behaviour. It costs the network 2 x reach frames more per trial-path (about +23% on 30 s trials). The `gfpinj` kind's training windows read through cuts the same way (`train --through_cuts`).

**Faster prediction (all off by default; slap2-F0-network#33).** `--fast` turns on the options below that keep the baselines (to float16 rounding), all but `--cudnn_benchmark`:
- `--engine stream` (`code/slap2_f0/stream.py`) runs each causal branch once over the trial, in chunks of `--stream_frames` frames with each block's state carried over. It does this on rectangles that cover the tiles' windows, instead of once per tile window. The half-plane branches run per chunk with their reach as a halo. The pooled features are computed per tile on the tile's own window, as in the reference, so the result does not depend on the rectangles. The fusion runs at the output pixels only. `--stream_layout cl` (the default with this engine) keeps frames channels-last and runs the convolutions as 2-D convolutions and matrix products.
- `--prefetch N` prepares the next N trial-paths in worker processes while the GPU works.
- `--async_write` writes the files in a worker process.
- `--valid_stats` computes the mean image and variance at the valid pixels only.
- `--fast_read` reads HDF5 movies chunk by chunk. h5py's strided read of one channel is several times slower.
- `--fused_ops` (with `--engine stream` and `--stream_layout cl`) does the network's elementwise steps in fewer passes over the frames: GELU in place, and residuals and modulation in one pass each. On a T4 the network took 13% less time (801381, 82 trial-paths, `s8_ft`).
- `--compile_ops` (with `--engine stream`; includes `--fused_ops`) also joins GELU to the residual add and to the concatenation with torch.compile: 17% less time in the same test, after about 13 s once per run. `--fast` turns it on where it can work: on a CUDA device under Linux with Triton, which PyTorch's Linux packages install. A step that does not compile prints why and runs as with `--fused_ops`.
- `--sparse` (with `--engine stream` and `--stream_layout cl`; `code/slap2_f0/sparse.py`) computes the branches only at pixels that carry data, instead of on whole rectangles around the dendrites, which hold 7 to 10 pixels for every valid one. Every valid pixel is still computed at every frame. At a pixel that is not valid the inputs of `iGluSnFR4f_80Hz_v1` and `s8_ft` are zero in every frame, so away from the valid pixels the features are constant in time and are computed once. This needs a checkpoint with masked inputs (`mask_branch_inputs`, without `pool_to_arms`): `--fast` turns it on for `iGluSnFR4f_80Hz_v1` and `s8_ft`, and leaves `s7_ft` and `s6_ft` on the rectangles. The network took half the time on a T4 (two trial-paths of 776270) and 2.4 to 4.5 times less on a 4060 Ti, with more GPU memory (9 GB instead of 4.7 on the T4; docs/plan.md).
- `--cudnn_benchmark` lets cuDNN time its algorithms once per shape. On the 8 GB display GPU it was slower.

`--valid_stats` and `--fast_read` give identical values. `--fused_ops` and `--compile_ops` change the baselines by float16 rounding (at most 0.4% in any value of two trial-paths checked, and less than 0.001% on average); `--sparse` changes them by float16 rounding too (more than 0.2% only in isolated values, the largest where the baseline is close to zero). `--fast --no-sparse --no-fused_ops` gives the baselines that `--fast` gave before it included them, bit for bit, and `--fast --no-compile_ops` leaves out only the compiled steps. The report records all three (`fused_ops`, `compile_ops`, `sparse`). `code/tests/test_stream.py`, `test_sparse.py` and `test_registered_speed.py` check the rest. On Code Ocean: `--f0_args "--fast --prefetch 2"` in the `predict_registered` mode.

### Registration and baselines on the GPU, without MATLAB

`code/run --mode register` runs on the GPU capsule. For every attached raw SLAP2 session, GIAnT-Python (branch `giant_python_ref`, fetched at the start with SLAP2_Utils and its pure-Python dependencies) builds the trial table (its port of `buildTrialTableSLAP2`, trimmed to `--max_duration_s`) and registers it (its port of `MultiRoiRegistration`, `--compensate_online`); with `--ckpt`, `predict-registered` then writes the baselines. Results per session are in `/results/register/<session>`: `trial_table.h5` (with the `motion_correction` group) and `trial_table_untrimmed.h5`, `motion_correction/` (alignment data; the registered movies are deleted unless `--keep_registered 1`), `baselines/` and `run_info.json` (GIAnT-Python commit, trim, registration settings, times, GPU, peak memory, the statistics sidecars `<stem>_REGSTATS-80Hz.h5`, which GIAnT-Python `dev` writes during registration); `/results/register/summary.json` lists every session, `/results/register/stage_asset.json` says what the folder is (kind `registration`), and `/results/logs/usage.txt` follows memory, disk and GPU use.

### Staged path: registration and baselines as data assets

On Code Ocean the network's baseline reaches SILo in three stages joined by data assets, so that registration is done once per session and setting while the prediction is repeated for each new checkpoint:

1. **Registration.** `code/run --mode register --keep_registered 1 --giant_python_ref <dev SHA> --compensate_online 0` (no `--ckpt`) on a GPU machine. Make the data asset (`giantreg_<session>_<trim>s`) from the computation's `register` folder, so that its root holds `stage_asset.json` and one folder per session (trial tables, `run_info.json`, `motion_correction/` with the alignment files, the registered HDF5 movies and the statistics sidecars).
2. **Prediction.** `code/run --mode predict_registered --ckpt /root/capsule/data/<checkpoint asset>/<file>.pt --ckpt_label <name>`, on a GPU machine with registration assets and the checkpoint attached. `code/predict_registered.py` finds every registered session under `/data` and predicts its kept trial-paths. It uses GIAnT-Python's `predict_baselines`, the step `giant silo --f0-ckpt` runs, so the `slap2-f0 predict-registered` command line and SILo's trial preparation are the same (activity channel, `nan_thresh` 0.33, `motion_thresh` 2, `discard_initial_s` 0, and the focal-shift discards `motion_discards` focus with `focus_loss_thresh` 0.1 and `focus_z_thresh` 4: SiloParams' defaults, or `--channel`, `--motion_discards` etc. to `predict_registered.py`; the run parameter `motion_discards` passes `recnegerr` for SILo runs with MATLAB's rule). For a two-colour session that SILo unmixes, give the SILo run's matrix (`--unmixing_matrix '[[1.0,0.224],[0.090,1.0]]'`): the activity channel is then predicted without the other channel's bleed-through, as `giant silo --f0-ckpt` does (`giant_python_ref` with `SiloParams.f0_unmix`). A registration asset does not hold the rig's metadata, so without the option the channel is read as recorded, and the log says so. The step needs GIAnT-Python#152 or later, which passes the rule to slap2-f0 and records it with the trial's other paths. Until #152 is merged into dev (this mode's default `giant_python_ref`), give a ref that has it; with an earlier ref the step stops rather than discarding frames otherwise than that SILo. Registration assets cannot be written, so trial-paths registered before 17 December 2026 have their loss computed from the movie in each prediction. It needs neither MATLAB nor the raw recording. Results in `/results/baselines/<session>`:
   - `<stem>_BASELINE-80Hz.h5`, slap2-f0's file;
   - `<stem>_BASELINE-80Hz.json`, giant silo's record. It holds the checkpoint's SHA-256, the settings, and the baseline, movie and alignment files' SHA-256, so that SILo can still check the files once they are data assets, whose files carry upload times;
   - `predict_report.jsonl`, per trial-path: load, stats, network and write seconds, tile size, peak GPU and host memory;
   - `run_info.json`, with the GPU, the registration asset's id (`--asset_ids mount=id`) and the registration's records.

   `--datasets` and `--trial_paths E1T1DMD1,...` take a subset; `--out_frames` sets the network's tile (default: sized to the free GPU memory). Make the baseline asset (`f0base_<session>_<checkpoint>`) from the `baselines` folder.
3. **SILo** on a CPU machine with the raw recording and both assets attached: `giant silo <trial table> --baseline-dir <baseline asset>/<session>`, with the registration asset's `motion_correction` folder. In the GIAnT integration-test capsule, the options `Capsule.registrationAsset=true` and `Capsule.baselineAsset=true` do this.

### On Code Ocean

The GPU capsule can't share the data capsule's environment: Code Ocean has no starter environment with both MATLAB and GPU support, and training doesn't need MATLAB.

1. **Create the capsule from a starter, not from Git.** Use the newest PyTorch starter with GPU (CUDA 12) support. Add the pip package `h5py`, and `numpy` if the starter lacks it. Choose a GPU machine: g5.4xlarge (one A10G with 24 GB, 16 vCPUs for data loading, 64 GB of memory) is a good start.
2. **Push the code into it.** The capsule's own git remote takes this repository's `main`, merged so that the capsule keeps its own `environment/` and `.codeocean/`. The capsule isn't linked to GitHub, so nothing flows back.
3. **Attach the training data.** Each export run's results are saved as a data asset (`f0train_<session>`); attach those to the capsule.
4. **Run.** For example, `--mode train --train_args "--data sim --steps 4000 --batch 2 --out_frames 192 --out_px 48 --max_hours 2.5"`. Then fine-tune with `--data real --init <best.pt>`, with the pretraining results attached as a data asset. Checkpoints and metrics go to `/results/train`, and the log to `/results/logs/train.log`. With `--finetune_args`, fine-tuning follows in the same run (`/results/finetune`); with `--eval_args "--windows 192"`, the best checkpoints are then scored on every session (`/results/eval`). `--mode eval --eval_args "--ckpt name=<path> ..."` scores checkpoints from earlier runs attached as data assets.

## Python

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv -e ".[dev]"     # CPU torch: add --index-url https://download.pytorch.org/whl/cpu
.venv/Scripts/python -m pytest                 # Windows; .venv/bin/python elsewhere
slap2-f0 inspect <export folder>
slap2-f0 train <export folder> --out results/train
```
